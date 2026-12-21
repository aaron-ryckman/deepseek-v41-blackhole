"""Unrestricted copy-through-staging policy and unrecoverable write fail-stop."""

import json
import os
from pathlib import Path
import tempfile

_REPORT_FD = None
_REPORT_PATH = None
_FAILED_OWNERS = []


def validate_transfer_policy(expert_transfer, table_publication):
    if expert_transfer not in ("cq", "dma"):
        raise ValueError("expert_transfer must be cq or dma")
    if table_publication not in ("ttnn", "regions"):
        raise ValueError("table_publication must be ttnn or regions")


def validate_serving_transfer(
    expert_transfer, table_publication, source_cache_mode, source_cache_bytes, retain_source_pages=None
):
    validate_transfer_policy(expert_transfer, table_publication)
    if expert_transfer == "dma" and (
        source_cache_mode != "bounded"
        or retain_source_pages is True
        or type(source_cache_bytes) is not int
        or not 0 < source_cache_bytes <= 128 * 1024**3
    ):
        raise ValueError("DMA staging requires explicit bounded source cache in 1..128GiB without full retention")


def configure_dma_abort_report(path=None):
    """Open durable diagnostics before any direct write can begin."""
    global _REPORT_FD, _REPORT_PATH
    selected = Path(
        os.environ.get("DS41_DMA_ABORT_REPORT")
        or path
        or (Path(tempfile.gettempdir()) / f"ds41-dma-abort-{os.getpid()}.json")
    )
    if _REPORT_FD is not None and _REPORT_PATH == selected:
        return selected
    selected.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(selected, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fsync(fd)
    parent = os.open(selected.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    if _REPORT_FD is not None:
        os.close(_REPORT_FD)
    _REPORT_FD, _REPORT_PATH = fd, selected
    os.environ["DS41_DMA_ABORT_REPORT"] = str(selected)
    return selected


def admit_transfer_runtime(expert_transfer, table_publication, native, report_path=None):
    """CPU-only capability admission; never substitute a different transfer."""
    validate_transfer_policy(expert_transfer, table_publication)
    if table_publication == "regions" and not callable(getattr(native, "experimental_write_device_regions", None)):
        raise RuntimeError("Regions publication requires its qualified native runtime")
    if expert_transfer == "dma":
        if any(
            not callable(getattr(native, name, None))
            for name in ("experimental_prepare_direct_regions", "experimental_direct_dma_capabilities")
        ):
            raise RuntimeError("DMA staging requires its qualified native runtime")
        configure_dma_abort_report(report_path)


def abort_dma_execution(owner, error, cq_id):
    """Terminate without unwinding, fencing, freeing, or closing unknown DMA."""
    try:
        _FAILED_OWNERS.append(owner)
        evidence = dict(
            event="DMA_EXECUTION_ABORT",
            layer=getattr(owner, "layer_id", None),
            cq_id=cq_id,
            error_type=type(error).__name__,
            quiescence="unknown",
            hardware_recovery_required=True,
            automatic_retry=False,
            prepared_owner_retained=getattr(owner, "_failed_direct_transfer", None) is not None,
            transfer_info=summarize_transfer_info(getattr(owner, "last_transfer_info", None)),
            staging_capabilities=getattr(owner, "dma_capabilities", None),
        )
        raw = (json.dumps(evidence, sort_keys=True) + "\n").encode()
        try:
            os.write(2, raw)
        except OSError:
            pass
        if _REPORT_FD is not None:
            os.write(_REPORT_FD, raw)
            os.fsync(_REPORT_FD)
    finally:
        # Even diagnostic failure must not reach an outer GPU cleanup handler.
        os._exit(1)


def summarize_transfer_info(info):
    if info is None:
        return None
    result = {key: value for key, value in info.items() if key != "destinations"}
    if "destinations" in info:
        result["destination_count"] = len(info["destinations"])
        result["owner_chips"] = sorted({item["chip"] for item in info["destinations"]})
    return result


def transfer_provenance(drive, num_command_queues):
    """Effective policy and last actual native capabilities, without device IO."""
    blocks = getattr(getattr(drive, "model", None), "blocks", ())
    backends = [block.ffn.backend for block in blocks if hasattr(getattr(block, "ffn", None), "backend")]
    requested = dict(
        expert_transfer=getattr(drive, "expert_transfer", "cq"),
        table_publication=getattr(drive, "table_publication", "ttnn"),
    )
    resolved = [
        dict(expert_transfer=backend.transfer, table_publication=backend.table_publication) for backend in backends
    ]
    if resolved and any(policy != requested for policy in resolved):
        raise RuntimeError("resolved expert paging policy differs from requested policy")
    return dict(
        requested_transport=requested,
        resolved_transport=resolved[0] if resolved else None,
        resolved_backend_count=len(resolved),
        expert_transfer=getattr(drive, "expert_transfer", "cq"),
        table_publication=getattr(drive, "table_publication", "ttnn"),
        dma_policy="copy-through-staging" if getattr(drive, "expert_transfer", "cq") == "dma" else "command-queue",
        dma_pinned_buffers=None,
        num_command_queues=num_command_queues,
        source_cache_bytes=getattr(drive, "source_cache_bytes", None),
        staging_capabilities=getattr(drive, "dma_capabilities", None),
        foreground_table_publication=(
            "regions-then-ttnn-table+membership-refresh"
            if getattr(drive, "table_publication", "ttnn") == "regions"
            else "ttnn+membership"
        ),
        native_table_publication=(
            "regions-then-CQ1-ttnn-table+membership-refresh"
            if getattr(drive, "table_publication", "ttnn") == "regions"
            else "ttnn+CQ1-membership-refresh"
        ),
        last_transfer_info={
            backend.layer_id: summarize_transfer_info(getattr(backend, "last_transfer_info", None))
            for backend in backends
        },
        last_paging_timings_ms={
            backend.layer_id: getattr(backend, "last_paging_timings_ms", None) for backend in backends
        },
        source_policy_by_layer={
            backend.layer_id: getattr(backend, "variant_metadata", {}).get("source_pages") for backend in backends
        },
    )
