"""Optional modern weight transport; keep the legacy loader as the default.

No accelerator/native package is imported until a loader is requested. Resident
Engram storage owns its own reader and is not part of this adapter.
"""

import hashlib
import json
import logging
import os
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Generator,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
)


def configured_auto_loader() -> bool:
    return any(
        os.environ.get(name, "").strip()
        for name in ("FASTSAFETENSORS_CONFIG_JSON", "FASTSAFETENSORS_CONFIG")
    )


def _close(loader: Any, *, preserving_error: bool = False) -> None:
    try:
        close = getattr(loader, "close", None)
        if close is None:
            close = loader.loader.close
        close()
    except BaseException:
        if not preserving_error:
            raise
        logging.warning(
            "FastSafeTensors close failed while preserving active error",
            exc_info=True,
        )


@contextmanager
def closing_weight_iterator(
    iterator: Iterator[Tuple[str, Any]],
) -> Generator[Iterator[Tuple[str, Any]], None, None]:
    """Close even when weight conversion fails while the producer is active."""
    try:
        yield iterator
    except BaseException:
        close = getattr(iterator, "close", None)
        if close is not None:
            try:
                close()
            except BaseException:
                logging.warning("Weight iterator close failed", exc_info=True)
        raise
    else:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def _global_names(names: Iterable[str], pg: Any, distributed: Any) -> FrozenSet[str]:
    """Identical planning filter on every rank, including rank-local experts."""
    local_names = frozenset(names)
    if pg.size() == 1:
        return local_names
    # Usually model maps are identical. Exchange a digest first rather than
    # replicating all weight names on every rank for that common case.
    digest = hashlib.sha256(json.dumps(sorted(local_names)).encode()).hexdigest()
    digests: List[Optional[str]] = [None] * pg.size()
    distributed.all_gather_object(digests, digest, group=pg)
    if all(value == digest for value in digests):
        return local_names
    gathered: List[List[str]] = [[] for _ in range(pg.size())]
    distributed.all_gather_object(gathered, sorted(local_names), group=pg)
    return frozenset(name for rank_names in gathered for name in rank_names)


def iterate_weights(
    pg: Any,
    files: List[str],
    *,
    device: str,
    use_tqdm_on_load: bool,
    stacked_key_config: Optional[Dict[str, str]] = None,
    required_tensor_names: Optional[Iterable[str]] = None,
    distributed: Any = None,
    stats_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Iterator[Tuple[str, Any]]:
    import fastsafetensors

    modern = configured_auto_loader()
    if modern:
        if os.environ.get("FASTSAFETENSORS_NOGDS", "0") == "1":
            raise ValueError(
                "Explicit AutoLoader config conflicts with FASTSAFETENSORS_NOGDS=1"
            )
        factory = getattr(fastsafetensors, "AutoLoader", None)
        if not callable(factory):
            raise RuntimeError(
                "Explicit fastsafetensors configuration requires a matching "
                "AutoLoader wheel; the installed legacy wheel cannot enable GDR"
            )
        keep = local_keep = None
        if required_tensor_names is not None:
            local_names = frozenset(required_tensor_names)
            # The planner filters original names before expanding stacked MoE
            # tensors. Copyout filters the expanded expert names afterwards.
            names = _global_names(
                local_names | set(stacked_key_config or {}), pg, distributed
            )
            keep, local_keep = names.__contains__, local_names.__contains__
        loader = factory(
            pg,
            files,
            device=device,
            stacked_moe_tensors=stacked_key_config,
            tensor_filter=keep,
            local_copyout_filter=local_keep,
        )
    else:
        factory = fastsafetensors.ParallelLoader
        if stacked_key_config:
            from rtp_llm.model_loader.per_expert_parallel_loader import (
                PerExpertParallelLoader,
            )

            factory = lambda **kwargs: PerExpertParallelLoader(
                stacked_key_config, **kwargs
            )
        nogds = os.environ.get("FASTSAFETENSORS_NOGDS", "0") == "1"
        loader = factory(
            pg=pg,
            hf_weights_files=files,
            device=device,
            use_tqdm_on_load=use_tqdm_on_load,
            bbuf_size_kb=1024 * 1024 * 2,
            use_shm=not nogds,
            nogds=nogds,
        )
    try:
        yield from loader.iterate_weights()
    except BaseException:
        _close(loader, preserving_error=True)
        raise
    else:
        _close(loader)
        try:
            get_stats = getattr(loader, "get_stats", None)
            stats = dict(get_stats()) if get_stats else {}
        except Exception:
            logging.warning("FastSafeTensors stats unavailable", exc_info=True)
            stats = {}
        transport = {
            key: value
            for key, value in stats.items()
            if key.startswith("gdr_") or key in ("tcp_bytes", "h2d_bytes")
        }
        if transport:
            logging.info("FastSafeTensors transport: %s", transport)
        if stats_callback is not None:
            stats_callback(stats)
