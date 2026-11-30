import json
import os
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.models_py.triton_kernels.sparse_mla.prefill_pivot import PrefillPivotConfig
from rtp_llm.models_py.triton_kernels.sparse_mla.prefill_pivot_policy import (
    GLM5_INDEX_REUSE_ENV,
    resolve_glm53_index_reuse_mode,
    resolve_prefill_pivot_layers,
)

FULL_LAYERS = (0, 1, 2, *range(6, 78, 4))
SHARED_LAYERS = tuple(i for i in range(78) if i not in FULL_LAYERS)


def model_config():
    return SimpleNamespace(
        num_layers=78,
        is_mtp=False,
        indexer_types=["full" if i in FULL_LAYERS else "shared" for i in range(78)],
        attn_config=SimpleNamespace(
            use_mla=True,
            is_sparse=True,
            indexer_head_num=32,
            indexer_head_dim=128,
            indexer_topk=2048,
        ),
    )


class PrefillPivotPolicyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "layers.json"
        self.path.write_text(
            json.dumps({"default": "native", "layers": {"2": "G4P4K"}})
        )
        env = patch.dict(
            os.environ,
            {
                GLM5_INDEX_REUSE_ENV: "",
                "GLM5_PREFILL_PIVOT_MODE": "layerwise",
                "GLM5_PREFILL_PIVOT_LAYER_CONFIG": str(self.path),
                "GLM5_PREFILL_PIVOT_NATIVE_LAYERS": "",
                "GLM5_DECODE_PIVOT_MODE": "off",
                "GLM5_INDEXER_POOL_REUSE_STEPS": "0",
                "ENABLE_FUSE_KERNELS": "0",
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def test_physical_layer_ids_defaults_and_immutable_snapshot(self):
        settings = resolve_prefill_pivot_layers(model_config())
        self.assertIsInstance(settings, tuple)
        self.assertEqual(len(settings), 78)
        self.assertEqual(
            [i for i, v in enumerate(settings) if v is not None], list(FULL_LAYERS)
        )
        self.assertEqual(settings[2], "G4P4K")
        self.assertEqual(settings[6], "native")
        self.assertIsNone(settings[3])
        self.path.write_text('{"default":"G4P4K","layers":{"6":"native"}}')
        updated = resolve_prefill_pivot_layers(model_config())
        self.assertEqual(settings[0], "native")
        self.assertEqual(updated[0], "G4P4K")
        self.assertEqual(updated[6], "native")

    def test_env_native_layers_only_changes_query_group_policy(self):
        os.environ["GLM5_PREFILL_PIVOT_NATIVE_LAYERS"] = "62, 38,34"
        del os.environ["GLM5_PREFILL_PIVOT_LAYER_CONFIG"]
        settings = resolve_prefill_pivot_layers(model_config())
        self.assertEqual(
            {i for i, s in enumerate(settings) if s == "native"}, {34, 38, 62}
        )
        self.assertEqual(
            {i for i, s in enumerate(settings) if s == "G4P4K"},
            set(FULL_LAYERS) - {34, 38, 62},
        )
        self.assertTrue(
            all(settings[i] is None for i in range(78) if i not in FULL_LAYERS)
        )
        os.environ["GLM5_PREFILL_PIVOT_NATIVE_LAYERS"] = "35"
        with self.assertRaisesRegex(ValueError, "not an indexer layer"):
            resolve_prefill_pivot_layers(model_config())

    def test_glm53_builtin_policy_with_unset_or_stale_environment(self):
        config = model_config()
        config._is_glm52_architecture = True
        expected = tuple(
            None
            if i not in FULL_LAYERS
            else "native"
            if i in (34, 38, 62)
            else "G4P4K"
            for i in range(78)
        )
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_prefill_pivot_layers(config), expected)
            os.environ["GLM5_PREFILL_PIVOT_MODE"] = "off"
            os.environ["GLM5_PREFILL_PIVOT_NATIVE_LAYERS"] = "2"
            self.assertEqual(resolve_prefill_pivot_layers(config), expected)
            os.environ["GLM5_PREFILL_PIVOT_LAYER_CONFIG"] = str(self.path)
            self.path.write_text('{"default":"G4P4K","layers":{"6":"native"}}')
            settings = resolve_prefill_pivot_layers(config)
            self.assertEqual(
                [i for i, setting in enumerate(settings) if setting == "native"],
                [6, 34, 38, 62],
            )

    def test_glm5_index_reuse_mode_four_modes_and_aliases(self):
        config = model_config()
        config._is_glm52_architecture = True
        self.path.write_text("invalid json ignored when GLM5_INDEX_REUSE_MODE is set")
        expected_native_by_mode = {
            "baseline": set(FULL_LAYERS),
            "all_g4p4k": set(),
            "native_3": {34, 38, 62},
            "native_7": {34, 38, 42, 46, 50, 54, 62},
        }
        aliases = {
            "baseline": ("baseline", "NATIVE", " off ", "mode1", "1"),
            "all_g4p4k": ("all_g4p4k", "G4P4K", "all_reuse", "mode2", "2"),
            "native_3": ("native_3", "native_34_38_62", "mode3", "3"),
            "native_7": ("native_7", "native_34_38_42_46_50_54_62", "mode4", "4"),
        }
        for canonical, raw_values in aliases.items():
            expected_native = expected_native_by_mode[canonical]
            expected_g4p4k = set(FULL_LAYERS) - expected_native
            for raw in raw_values:
                with self.subTest(canonical=canonical, raw=raw):
                    self.assertEqual(resolve_glm53_index_reuse_mode(raw), canonical)
                    with patch.dict(
                        os.environ,
                        {
                            GLM5_INDEX_REUSE_ENV: raw,
                            "GLM5_PREFILL_PIVOT_MODE": "off",
                            "GLM5_PREFILL_PIVOT_LAYER_CONFIG": str(self.path),
                            "GLM5_PREFILL_PIVOT_NATIVE_LAYERS": "2",
                        },
                    ):
                        settings = resolve_prefill_pivot_layers(config)
                        self.assertEqual(len(settings), 78)
                        self.assertEqual(
                            {i for i, s in enumerate(settings) if s == "native"},
                            expected_native,
                        )
                        self.assertEqual(
                            {i for i, s in enumerate(settings) if s == "G4P4K"},
                            expected_g4p4k,
                        )
                        self.assertTrue(
                            all(settings[i] is None for i in SHARED_LAYERS)
                        )
                        mtp_cfg = model_config()
                        mtp_cfg.is_mtp, mtp_cfg.num_layers = True, 1
                        self.assertEqual(
                            resolve_prefill_pivot_layers(mtp_cfg), ("native",)
                        )

        for bad in ("unknown", "native_5", "mode0", "mode5", "34,38,62"):
            with self.subTest(bad=bad):
                with patch.dict(os.environ, {GLM5_INDEX_REUSE_ENV: bad}):
                    with self.assertRaisesRegex(ValueError, GLM5_INDEX_REUSE_ENV):
                        resolve_prefill_pivot_layers(config)
                    mtp_cfg = model_config()
                    mtp_cfg.is_mtp, mtp_cfg.num_layers = True, 1
                    with self.assertRaisesRegex(ValueError, GLM5_INDEX_REUSE_ENV):
                        resolve_prefill_pivot_layers(mtp_cfg)

        wrong_layers_cfg = model_config()
        wrong_layers_cfg.num_layers = 61
        wrong_layers_cfg.indexer_types = wrong_layers_cfg.indexer_types[:61]
        with patch.dict(os.environ, {GLM5_INDEX_REUSE_ENV: "all_g4p4k"}):
            with self.assertRaisesRegex(ValueError, "78-layer GLM-5.3"):
                resolve_prefill_pivot_layers(wrong_layers_cfg)

    def test_invalid_configuration_fails_instead_of_silent_fallback(self):
        invalid = [
            "[]",
            '{"default":"G8P4K"}',
            '{"defaults":"native"}',
            '{"layers":[]}',
            '{"layers":{"3":"G4P4K"}}',
            '{"layers":{"78":"native"}}',
            '{"layers":{"-1":"native"}}',
            '{"layers":{"02":"G4P4K"}}',
            '{"layers":{"x":"native"}}',
            '{"layers":{"2":true}}',
            '{"layers":{"2":{"mode":"native"}}}',
            '{"layers":{"2":"native","2":"G4P4K"}}',
            '{"default":"native","default":"G4P4K"}',
            "{bad json",
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                self.path.write_text(raw)
                with self.assertRaises(ValueError):
                    resolve_prefill_pivot_layers(model_config())
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            resolve_prefill_pivot_layers(model_config())
        with patch.dict(os.environ, {"GLM5_PREFILL_PIVOT_LAYER_CONFIG": ""}):
            with self.assertRaisesRegex(ValueError, "is required"):
                resolve_prefill_pivot_layers(model_config())

    def test_wrong_architecture_rejected_and_mtp_ignores_target_layer_ids(self):
        config = model_config()
        config.attn_config.indexer_head_num = 64
        with self.assertRaisesRegex(ValueError, "requires MLA"):
            resolve_prefill_pivot_layers(config)
        config = model_config()
        config.is_mtp, config.num_layers = True, 1
        self.path.unlink()
        self.assertEqual(resolve_prefill_pivot_layers(config), ("native",))

    def test_legacy_modes_ignore_layer_file_and_keep_global_settings(self):
        self.path.write_text("invalid; legacy modes must not read this")
        with patch.dict(os.environ, {"GLM5_PREFILL_PIVOT_MODE": "off"}):
            self.assertIsNone(resolve_prefill_pivot_layers(model_config()))
            self.assertIsNone(PrefillPivotConfig.resolve(2048))
        with patch.dict(
            os.environ,
            {
                "GLM5_PREFILL_PIVOT_MODE": "refine",
                "GLM5_PREFILL_PIVOT_GROUP_SIZE": "2",
                "GLM5_PREFILL_PIVOT_CANDIDATES": "8192",
                "GLM5_PREFILL_PIVOT_LOCAL_WINDOW": "8",
                "GLM5_PREFILL_PIVOT_MIN_KV_LEN": "40000",
            },
        ):
            self.assertIsNone(resolve_prefill_pivot_layers(model_config()))
            self.assertEqual(
                PrefillPivotConfig.resolve(2048), PrefillPivotConfig(2, 8192, 8, 40000)
            )
            self.assertEqual(
                PrefillPivotConfig.resolve(2048, "G4P4K"), PrefillPivotConfig()
            )
            self.assertIsNone(PrefillPivotConfig.resolve(2048, "native"))
        with self.assertRaisesRegex(ValueError, "model initializer"):
            PrefillPivotConfig.resolve(2048)

    def _build_mocked_glm53_model(self, config):
        from rtp_llm.models_py.model_desc import generic_moe as module

        config.quant_config = None
        config.layernorm_eps = 1e-6
        config.moe_layer_index = []
        config.activation_type = None
        attn = config.attn_config
        for key, value in dict(
            head_num=64,
            nope_head_dim=128,
            rope_head_dim=64,
            kv_lora_rank=512,
            v_head_dim=128,
            q_lora_rank=0,
            kernel_tokens_per_block=64,
            tokens_per_block=64,
        ).items():
            setattr(attn, key, value)
        attn.rope_config = SimpleNamespace(indexer_is_neox_style=True)
        weights = SimpleNamespace(
            weights=[defaultdict(lambda: torch.ones(128)) for _ in range(78)],
            global_weights=defaultdict(lambda: torch.ones(128)),
            get_global_weight=lambda key: torch.ones(128),
        )
        parallel = SimpleNamespace(get_attn_tp_size=lambda: 8)
        moe = SimpleNamespace(moe_strategy="")

        def init_base(obj, model_cfg, *args, **kwargs):
            nn.Module.__init__(obj)
            obj.layer_num = model_cfg.num_layers

        with (
            patch.object(module.GptModelBase, "__init__", init_base),
            patch.object(
                module.LinearFactory,
                "create_linear_from_weights",
                side_effect=lambda *a, **k: nn.Identity(),
            ),
            patch.object(
                module, "Embedding", side_effect=lambda *a, **k: nn.Identity()
            ),
            patch.object(module, "DenseMLP", side_effect=lambda *a, **k: nn.Identity()),
            patch.object(module, "resolve_glm5_cmp_enabled", return_value=False),
        ):
            return module.GenericMoeModel(config, parallel, weights, moe, 4)

    def test_real_model_construction_and_graph_clones_keep_each_layer_choice(self):
        from rtp_llm.models_py.model_desc import generic_moe as module
        from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel

        for default, overrides in [
            ("native", {}),
            ("G4P4K", {}),
            ("native", {"2": "G4P4K", "74": "G4P4K"}),
        ]:
            with self.subTest(default=default, overrides=overrides):
                self.path.write_text(
                    json.dumps({"default": default, "layers": overrides})
                )
                config = model_config()
                model = self._build_mocked_glm53_model(config)
                for i, layer in enumerate(model.layers):
                    indexer = layer.self_attn.indexer
                    if i not in FULL_LAYERS:
                        self.assertIsNone(indexer)
                        continue
                    expected = (
                        PrefillPivotConfig()
                        if overrides.get(str(i), default) == "G4P4K"
                        else None
                    )
                    self.assertEqual(indexer.indexer_op._prefill_pivot, expected)
                    clone = layer.clone_for_cuda_graph()
                    self.assertIs(clone.self_attn.indexer, indexer)

        mtp_cfg = model_config()
        mtp_cfg._is_glm52_architecture = True
        mtp_cfg.quant_config = None
        mtp_cfg.layernorm_eps = 1e-6
        mtp_cfg.moe_layer_index = []
        mtp_cfg.activation_type = None
        attn = mtp_cfg.attn_config
        for key, value in dict(
            head_num=64,
            nope_head_dim=128,
            rope_head_dim=64,
            kv_lora_rank=512,
            v_head_dim=128,
            q_lora_rank=0,
            kernel_tokens_per_block=64,
            tokens_per_block=64,
        ).items():
            setattr(attn, key, value)
        attn.rope_config = SimpleNamespace(indexer_is_neox_style=True)
        mtp_cfg.is_mtp, mtp_cfg.num_layers = True, 1
        weights = SimpleNamespace(
            weights=[defaultdict(lambda: torch.ones(128))],
            global_weights=defaultdict(lambda: torch.ones(128)),
            get_global_weight=lambda key: torch.ones(128),
        )
        parallel = SimpleNamespace(get_attn_tp_size=lambda: 8)
        moe = SimpleNamespace(moe_strategy="")

        def init_base(obj, model_cfg, *args, **kwargs):
            nn.Module.__init__(obj)
            obj.layer_num = model_cfg.num_layers

        with (
            patch.object(module.GptModelBase, "__init__", init_base),
            patch.object(
                module.LinearFactory,
                "create_linear_from_weights",
                side_effect=lambda *a, **k: nn.Identity(),
            ),
            patch(
                "rtp_llm.models_py.model_desc.generic_moe_mtp.Embedding",
                side_effect=lambda *a, **k: nn.Identity(),
            ),
            patch.object(module, "DenseMLP", side_effect=lambda *a, **k: nn.Identity()),
            patch.object(module, "resolve_glm5_cmp_enabled", return_value=False),
        ):
            mtp = GenericMoeMTPModel(mtp_cfg, parallel, weights, moe, 4)
            self.assertIsNone(mtp.layers[0].self_attn.indexer.indexer_op._prefill_pivot)

    def test_group_index_reuse_preserves_cross_layer_topk_sharing(self):
        """Verify all 4 GLM5_INDEX_REUSE_MODE modes keep cross-layer Top-2048 sharing intact."""
        expected_native_by_mode = {
            "baseline": set(FULL_LAYERS),
            "all_g4p4k": set(),
            "native_3": {34, 38, 62},
            "native_7": {34, 38, 42, 46, 50, 54, 62},
        }
        fmha_impl = SimpleNamespace(
            is_sparse=lambda: True,
            fmha_params=None,
            attn_inputs=SimpleNamespace(is_prefill=True),
            cp_params=None,
        )
        num_queries = 9
        hidden = torch.zeros(num_queries, 128)

        for mode_name, native_set in expected_native_by_mode.items():
            with self.subTest(mode=mode_name):
                with patch.dict(os.environ, {GLM5_INDEX_REUSE_ENV: mode_name}):
                    cfg = model_config()
                    cfg._is_glm52_architecture = True
                    model = self._build_mocked_glm53_model(cfg)

                prev_topk = None
                latest_full_layer = None
                latest_full_tensor = None
                for layer_idx, decoder_layer in enumerate(model.layers):
                    attn_mod = decoder_layer.self_attn
                    if layer_idx in FULL_LAYERS:
                        self.assertFalse(attn_mod.reuse_topk_indices)
                        self.assertIsNotNone(attn_mod.indexer)
                        expected_pivot = (
                            None if layer_idx in native_set else PrefillPivotConfig()
                        )
                        self.assertEqual(
                            attn_mod.indexer.indexer_op._prefill_pivot, expected_pivot
                        )
                        # Simulate full layer (native or G4P4K) returning [num_queries, 2048]
                        tag = 100000 + layer_idx * 10 + (0 if expected_pivot is None else 1)
                        produced = torch.full(
                            (num_queries, 2048), tag, dtype=torch.int32
                        )
                        with patch.object(
                            attn_mod.indexer, "forward", return_value=produced
                        ) as mocked_idx:
                            out_topk = attn_mod._run_sparse_indexer(
                                hidden,
                                hidden,
                                hidden,
                                None,
                                fmha_impl,
                                prev_topk_indices=prev_topk,
                            )
                            mocked_idx.assert_called_once()
                        self.assertIs(out_topk, produced)
                        prev_topk = out_topk
                        latest_full_layer = layer_idx
                        latest_full_tensor = produced
                    else:
                        self.assertTrue(attn_mod.reuse_topk_indices)
                        self.assertIsNone(attn_mod.indexer)
                        # Shared layers 3..5 reuse 2, 7..9 reuse 6, ..., 75..77 reuse 74
                        self.assertEqual((layer_idx - 2) // 4 * 4 + 2, latest_full_layer)
                        out_topk = attn_mod._run_sparse_indexer(
                            hidden,
                            hidden,
                            hidden,
                            None,
                            fmha_impl,
                            prev_topk_indices=prev_topk,
                        )
                        self.assertIs(out_topk, latest_full_tensor)
                        prev_topk = out_topk

    def test_decode_and_mtp_dispatch_never_calls_prefill(self):
        from rtp_llm.models_py.modules.hybrid.indexer import Indexer

        for setting in ("native", "G4P4K"):
            for flags in (
                dict(is_prefill=False),
                dict(is_prefill=True, is_target_verify=True),
                dict(is_prefill=True, is_draft_extend=True),
            ):
                op = SimpleNamespace(
                    _prefill_pivot=PrefillPivotConfig.resolve(2048, setting),
                    _get_topk_paged=Mock(return_value="decode"),
                )
                obj = SimpleNamespace(
                    indexer_op=op, _prefill_cp_enabled=Mock(side_effect=AssertionError)
                )
                self.assertEqual(
                    Indexer._compute_topk(
                        obj, None, None, None, None, SimpleNamespace(**flags), None
                    ),
                    "decode",
                )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PrefillPivotPolicyGpuTest(unittest.TestCase):
    def setUp(self):
        from rtp_llm.models_py.modules.base.cuda.indexer_op import IndexerOp
        from rtp_llm.models_py.modules.hybrid.indexer import Indexer

        torch.manual_seed(20261113)
        self.Indexer = Indexer
        env = patch.dict(
            os.environ,
            {
                GLM5_INDEX_REUSE_ENV: "",
                "GLM5_DECODE_PIVOT_MODE": "off",
                "GLM5_INDEXER_POOL_REUSE_STEPS": "0",
                "GLM5_PREFILL_PIVOT_GROUP_SIZE": "4",
                "GLM5_PREFILL_PIVOT_CANDIDATES": "4096",
                "GLM5_PREFILL_PIVOT_LOCAL_WINDOW": "4",
                "GLM5_PREFILL_PIVOT_MIN_KV_LEN": "32768",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        with patch.dict(os.environ, {"GLM5_PREFILL_PIVOT_MODE": "off"}):
            self.legacy_native = IndexerOp(32, 128, 2048, 64)
        with patch.dict(os.environ, {"GLM5_PREFILL_PIVOT_MODE": "refine"}):
            self.legacy_pivot = IndexerOp(32, 128, 2048, 64)
        with patch.dict(os.environ, {"GLM5_PREFILL_PIVOT_MODE": "layerwise"}):
            self.native = IndexerOp(32, 128, 2048, 64, prefill_pivot_setting="native")
            self.pivot = IndexerOp(32, 128, 2048, 64, prefill_pivot_setting="G4P4K")

    def compute(self, op, q, w, cache, params, inputs, qs=None):
        obj = SimpleNamespace(indexer_op=op, _prefill_cp_enabled=lambda: False)
        return self.Indexer._compute_topk(
            obj, q, w, cache, params, inputs, None, q_scale=qs
        )

    def assert_same_indices(self, actual, expected):
        # Native TopK does not promise an ordering. Require the exact selected
        # set and padding, including when comparing eager and graph replay.
        actual_sorted = actual.sort(dim=-1).values
        expected_sorted = expected.sort(dim=-1).values
        torch.testing.assert_close(actual_sorted, expected_sorted, rtol=0, atol=0)

    def test_multirequest_prefill_matches_legacy_with_mixed_lengths_and_tails(self):
        # Mock only cache transport; run production dispatch, proxy, recall,
        # refine, native fallback and TopK kernels on the actual GPU.
        from rtp_llm.models_py.modules.base.cuda import indexer_op as module
        from rtp_llm.models_py.modules.hybrid.mla_attention import MlaAttention

        for batch in (1, 2, 4):
            with self.subTest(batch=batch):
                lengths = [40000, 33000, 50000, 200][:batch]
                rows = [9, 7, 8, 5][:batch]
                n, total = sum(rows), sum(lengths)
                q = torch.randn(n, 32, 128, device="cuda").to(torch.float8_e4m3fn)
                qs = torch.exp2(torch.randint(-3, 3, (n, 32), device="cuda").float())
                w = torch.randn(n, 32, device="cuda") * qs / 32
                k = torch.randn(total, 128, device="cuda").to(torch.float8_e4m3fn)
                sf = torch.rand(total, device="cuda") + 0.5
                starts, ends, origin = [], [], 0
                for length, count in zip(lengths, rows):
                    starts.extend([origin] * count)
                    ends.extend(range(origin + length - count + 1, origin + length + 1))
                    origin += length
                ks = torch.tensor(starts, dtype=torch.int32, device="cuda")
                ke = torch.tensor(ends, dtype=torch.int32, device="cuda")
                params = SimpleNamespace(
                    ks=ks,
                    ke=ke,
                    topk_indices_offset=torch.zeros_like(ks),
                    prefill_total_kv_tokens=total,
                    prefill_max_kv_len=max(lengths),
                )
                inputs = SimpleNamespace(is_prefill=True, cu_kv_seqlens=None)
                cache = SimpleNamespace(
                    kv_scale_base=torch.empty(0, dtype=torch.uint8, device="cuda")
                )

                def gather(cache, key, scale, table, cu):
                    key.copy_(k)
                    scale.view(torch.float32).copy_(sf[:, None])

                with (
                    patch.object(
                        module, "_prefill_physical_block_table", return_value=None
                    ),
                    patch.object(
                        module.rtp_llm_ops,
                        "cp_gather_indexer_k_quant_cache",
                        side_effect=gather,
                    ),
                ):
                    for old, new in (
                        (self.legacy_native, self.native),
                        (self.legacy_pivot, self.pivot),
                    ):
                        expected = self.compute(old, q, w, cache, params, inputs, qs)
                        actual = self.compute(new, q, w, cache, params, inputs, qs)
                        self.assert_same_indices(actual, expected)
                        valid = actual >= 0
                        self.assertTrue(
                            ((~valid) | (actual < (ke - ks)[:, None])).all().item()
                        )
                        for i, count in enumerate((ke - ks).tolist()):
                            ids = actual[i][valid[i]]
                            self.assertEqual(ids.numel(), min(2048, count))
                            self.assertEqual(ids.unique().numel(), ids.numel())

                        # Verify real GPU G4P4K/native Top-2048 indices are directly
                        # consumable by the 3 subsequent shared DSA layers & MTP share.
                        fmha_stub = SimpleNamespace(is_sparse=lambda: True)
                        prev = actual
                        for shared_offset in (1, 2, 3):
                            shared_attn = SimpleNamespace(
                                layer_idx=6 + shared_offset,
                                reuse_topk_indices=True,
                                indexer=None,
                            )
                            reused = MlaAttention._run_sparse_indexer(
                                shared_attn,
                                None,
                                None,
                                None,
                                None,
                                fmha_stub,
                                prev_topk_indices=prev,
                            )
                            self.assertIs(reused, actual)
                            prev = reused

    def test_decode_graph_replay_multiple_batch_sizes_and_changing_inputs(self):
        for batch in (1, 2, 4, 8):
            with self.subTest(batch=batch):
                pages, page_size = 128, 64
                blocks = batch * pages
                k = torch.randn(blocks, page_size, 128, device="cuda").to(
                    torch.float8_e4m3fn
                )
                sf = torch.rand(blocks, page_size, device="cuda") + 0.5
                packed = (
                    torch.cat(
                        [
                            k.view(torch.uint8).reshape(blocks, -1),
                            sf.view(torch.uint8).reshape(blocks, -1),
                        ],
                        dim=1,
                    )
                    .contiguous()
                    .view(blocks, page_size, 132)
                )
                cache = SimpleNamespace(kv_scale_base=packed)
                table = (
                    torch.randperm(blocks, device="cuda")
                    .to(torch.int32)
                    .reshape(batch, pages)
                )
                lengths = torch.full((batch,), 6000, dtype=torch.int32, device="cuda")
                q = torch.randn(batch, 32, 128, device="cuda").to(torch.float8_e4m3fn)
                w = torch.randn(batch, 32, device="cuda") / 32
                inputs = SimpleNamespace(
                    is_prefill=False, kv_cache_kernel_block_id_device=table
                )
                params = SimpleNamespace(expanded_seq_lens=lengths, kvlen_d=lengths)

                def run():
                    return tuple(
                        self.compute(op, q, w, cache, params, inputs)
                        for op in (self.native, self.pivot)
                    )

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        run()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs = run()
                for step in range(3):
                    q.copy_(torch.randn(batch, 32, 128, device="cuda").to(q.dtype))
                    w.normal_()
                    lengths.copy_(
                        torch.arange(batch, device="cuda", dtype=torch.int32) * 7
                        + 1500
                        + step * 2000
                    )
                    table.copy_(
                        torch.randperm(blocks, device="cuda")
                        .to(torch.int32)
                        .reshape(batch, pages)
                    )
                    expected = self.compute(
                        self.legacy_native, q, w, cache, params, inputs
                    )
                    graph.replay()
                    for actual in outputs:
                        self.assert_same_indices(actual, expected)


if __name__ == "__main__":
    unittest.main()
