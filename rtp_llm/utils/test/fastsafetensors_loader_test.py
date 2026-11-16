"""Stdlib-only adapter tests: no Torch, muse or native extension execution."""

import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location(
    "weight_transport_adapter", Path(__file__).parents[1] / "fastsafetensors_loader.py"
)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class WeightTransportTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.loader = Mock()
        self.loader.iterate_weights.return_value = iter([("weight", object())])
        self.loader.get_stats.return_value = {"gdr_bytes": 8, "tcp_bytes": 0}
        self.modern = Mock(return_value=self.loader)
        self.legacy = Mock(return_value=self.loader)
        self.package = SimpleNamespace(
            AutoLoader=self.modern, ParallelLoader=self.legacy
        )
        self.modules = patch.dict("sys.modules", {"fastsafetensors": self.package})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.pg = SimpleNamespace(size=lambda: 1)

    def iterate(self, **kwargs):
        return adapter.iterate_weights(
            self.pg,
            ["a.safetensors"],
            device="cuda:0",
            use_tqdm_on_load=False,
            **kwargs
        )

    def modern_config(self):
        os.environ["FASTSAFETENSORS_CONFIG_JSON"] = '{"loader":"fuse-shm-v2"}'

    def test_legacy_is_default_even_when_auto_loader_is_installed(self):
        list(self.iterate(required_tensor_names={"weight"}))
        self.modern.assert_not_called()
        self.assertEqual(self.legacy.call_args.kwargs["bbuf_size_kb"], 2097152)
        self.assertTrue(self.legacy.call_args.kwargs["use_shm"])
        self.loader.close.assert_called_once()

    def test_legacy_nogds_is_preserved(self):
        os.environ["FASTSAFETENSORS_NOGDS"] = "1"
        list(self.iterate())
        self.assertTrue(self.legacy.call_args.kwargs["nogds"])
        self.assertFalse(self.legacy.call_args.kwargs["use_shm"])

    def test_legacy_per_expert_loader_is_preserved(self):
        expert = Mock(return_value=self.loader)
        module = SimpleNamespace(PerExpertParallelLoader=expert)
        with patch.dict(
            "sys.modules", {"rtp_llm.model_loader.per_expert_parallel_loader": module}
        ):
            list(self.iterate(stacked_key_config={"stacked": "expert.{expert_id}"}))
        self.assertEqual(expert.call_args.args, ({"stacked": "expert.{expert_id}"},))
        self.modern.assert_not_called()

    def test_explicit_config_cannot_silently_use_old_wheel(self):
        self.modern_config()
        self.package.AutoLoader = None
        with self.assertRaisesRegex(RuntimeError, "matching AutoLoader wheel"):
            list(self.iterate())
        self.legacy.assert_not_called()

    def test_explicit_nogds_conflict_fails_before_construction(self):
        self.modern_config()
        os.environ["FASTSAFETENSORS_NOGDS"] = "1"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            list(self.iterate())
        self.modern.assert_not_called()

    def test_planning_excludes_resident_tables_and_keeps_stacked_sources(self):
        self.modern_config()
        split = {"stacked": "expert.{expert_id}"}
        list(
            self.iterate(
                required_tensor_names={"weight", "expert.0"}, stacked_key_config=split
            )
        )
        kw = self.modern.call_args.kwargs
        self.assertIs(kw["stacked_moe_tensors"], split)
        self.assertTrue(kw["tensor_filter"]("stacked"))
        self.assertTrue(kw["tensor_filter"]("weight"))
        self.assertFalse(kw["tensor_filter"]("layers.1.engram.embed.weight"))
        self.assertTrue(kw["local_copyout_filter"]("expert.0"))
        self.assertFalse(kw["local_copyout_filter"]("expert.1"))

    def test_rank_local_expert_maps_form_global_planning_union(self):
        self.modern_config()
        self.pg = SimpleNamespace(size=lambda: 2)
        calls = []

        def gather(output, value, group):
            self.assertIs(group, self.pg)
            calls.append(value)
            output[:] = (
                [value, "different"] if isinstance(value, str) else [value, ["remote"]]
            )

        list(
            self.iterate(
                required_tensor_names={"local"},
                distributed=SimpleNamespace(all_gather_object=gather),
            )
        )
        kw = self.modern.call_args.kwargs
        self.assertEqual(len(calls), 2)
        self.assertTrue(kw["tensor_filter"]("remote"))
        self.assertFalse(kw["local_copyout_filter"]("remote"))

    def test_identical_rank_maps_only_exchange_digests(self):
        self.modern_config()
        self.pg = SimpleNamespace(size=lambda: 2)
        gather = Mock(
            side_effect=lambda out, value, group: out.__setitem__(
                slice(None), [value, value]
            )
        )
        list(
            self.iterate(
                required_tensor_names={"weight"},
                distributed=SimpleNamespace(all_gather_object=gather),
            )
        )
        self.assertEqual(gather.call_count, 1)
        self.assertEqual(len(gather.call_args.args[1]), 64)

    def test_success_stats_are_observed_after_close(self):
        self.modern_config()
        events = []
        self.loader.close.side_effect = lambda: events.append("close")
        list(self.iterate(stats_callback=lambda stats: events.append(stats)))
        self.assertEqual(events, ["close", {"gdr_bytes": 8, "tcp_bytes": 0}])

    def test_read_error_preserved_when_close_also_fails(self):
        self.modern_config()
        self.loader.iterate_weights.side_effect = RuntimeError("read uncertain")
        self.loader.close.side_effect = RuntimeError("fence failed")
        stats = Mock()
        with self.assertLogs(level="WARNING"), self.assertRaisesRegex(
            RuntimeError, "read uncertain"
        ):
            list(self.iterate(stats_callback=stats))
        self.loader.close.assert_called_once()
        stats.assert_not_called()

    def test_successful_read_with_failed_close_is_not_success(self):
        self.modern_config()
        self.loader.close.side_effect = RuntimeError("fence failed")
        stats = Mock()
        with self.assertRaisesRegex(RuntimeError, "fence failed"):
            list(self.iterate(stats_callback=stats))
        stats.assert_not_called()

    def test_early_stop_closes_without_success_stats(self):
        self.modern_config()
        stats = Mock()
        iterator = self.iterate(stats_callback=stats)
        next(iterator)
        iterator.close()
        self.loader.close.assert_called_once()
        stats.assert_not_called()

    def test_consumer_failure_closes_producer_immediately(self):
        self.modern_config()
        with self.assertRaisesRegex(RuntimeError, "conversion failed"):
            with adapter.closing_weight_iterator(self.iterate()) as iterator:
                next(iterator)
                raise RuntimeError("conversion failed")
        self.loader.close.assert_called_once()

    def test_stats_failure_is_nonfatal_after_close(self):
        self.modern_config()
        self.loader.get_stats.side_effect = RuntimeError("no stats")
        stats = Mock()
        with self.assertLogs(level="WARNING"):
            list(self.iterate(stats_callback=stats))
        stats.assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()
