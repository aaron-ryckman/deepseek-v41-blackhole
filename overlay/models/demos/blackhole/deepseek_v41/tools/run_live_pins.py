"""Shared device option definitions and validation used by the serving entry point."""


def add_model_options(parser):
    from ..tt.serving_bias import validate_bias

    parser.add_argument(
        "--bias", type=validate_bias, default=0.0, help="Physical-residency selection bonus fraction; zero is exact"
    )
    parser.add_argument("--zero-stall", action="store_true", help="Resident-only decode with background paging")
    parser.add_argument("--zero-stall-publication-mode", choices=("boundary", "rolling"), default=None)
    parser.add_argument("--residency-seed-profile")
    parser.add_argument("--residency-seed-root")
    parser.add_argument("--engram-lock-mode", choices=("off", "auto", "required"), default=None)
    parser.add_argument("--engram-tables", help="Checkpoint holding packed 4-bit Engram embed tables")
    parser.add_argument(
        "--lock-engram", action="store_true", help="Lock the complete Engram shards after combined RAM admission"
    )
    parser.add_argument("--zero-stall-batch-publication", action="store_true")
    parser.add_argument(
        "--cpu-misses",
        nargs="?",
        const="hybrid",
        default=False,
        choices=("hybrid", "cpu", "wait"),
        help="No substitution on one row: compute a miss on the host, with or without the pager, or wait for its load",
    )
    parser.add_argument("--card-slices", help="Store of expert slices: every pick the full bank lacks runs on the cards")
    parser.add_argument("--zero-stall-pager-queue", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--device-index-capacity",
        type=int,
        default=0,
        help="Compressed rows kept on the cards for host-free decode; zero keeps the host compressor and indexer",
    )
    parser.add_argument(
        "--device-token-max",
        action="store_true",
        help="Greedy decode reads each card's largest logit instead of gathering and reading the vocabulary row",
    )
    parser.add_argument("--expert-slots", type=int, choices=range(1, 97), default=32)
    parser.add_argument(
        "--late-expert-slots",
        type=int,
        choices=range(1, 97),
        default=None,
        help="Slots per owner from --late-expert-from on; a rank-1 miss there breaks words",
    )
    parser.add_argument("--late-expert-from", type=int, choices=range(40), default=36)
    parser.add_argument("--expert-transfer", choices=("cq", "dma"), default="cq")
    parser.add_argument("--table-publication", choices=("ttnn", "regions"), default="ttnn")
    parser.add_argument("--serving-pieces", action="store_true")
    parser.add_argument("--hc-backend", choices=("host", "fused"), default="fused")
    parser.add_argument("--ffn-input-quantization", action="store_true")
    parser.add_argument("--routed-fp32", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--retain-source-pages", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--source-cache-bytes", type=int, default=128 * 1024**3)
    parser.add_argument("--source-headroom-bytes", type=int, default=32 * 1024**3)
    parser.add_argument("--source-cache-mode", choices=("auto", "bounded", "full"), default="auto")
    parser.add_argument("--source-verify-workers", type=int, choices=range(1, 5), default=1)


def model_options(arguments):
    from ..tt.streaming_support import validate_headroom_bytes

    def switch(value):
        return None if value == "auto" else value == "on"

    if getattr(arguments, "zero_stall_batch_publication", False) and not getattr(arguments, "zero_stall", False):
        raise ValueError("Batched publication requires zero-stall mode")
    zero = getattr(arguments, "zero_stall", False)
    publication_mode = getattr(arguments, "zero_stall_publication_mode", None) or ("rolling" if zero else "boundary")
    if publication_mode == "rolling" and (not zero or getattr(arguments, "zero_stall_pager_queue", 1) != 1):
        raise ValueError("Rolling publication requires zero-stall mode and CQ1")
    profile = getattr(arguments, "residency_seed_profile", None)
    seed_root = getattr(arguments, "residency_seed_root", None)
    if (profile is None) != (seed_root is None):
        raise ValueError("Startup seeding requires both explicit profile and seed root")
    lock_mode = getattr(arguments, "engram_lock_mode", None)
    if (
        lock_mode is None
        and getattr(arguments, "engine", None) == "device"
        and not getattr(arguments, "lock_engram", False)
    ):
        lock_mode = "auto"
    fp32 = switch(arguments.routed_fp32)
    return dict(
        residency_bias=getattr(arguments, "bias", 0.0),
        zero_stall=zero,
        zero_stall_publication_mode=publication_mode,
        residency_seed_profile=profile,
        residency_seed_root=seed_root,
        lock_engram=getattr(arguments, "lock_engram", False),
        engram_lock_mode=lock_mode,
        engram_tables=getattr(arguments, "engram_tables", None),
        zero_stall_pager_queue=getattr(arguments, "zero_stall_pager_queue", 1),
        cpu_misses=getattr(arguments, "cpu_misses", False),
        card_slices=getattr(arguments, "card_slices", None),
        zero_stall_batch_publication=getattr(arguments, "zero_stall_batch_publication", False),
        device_index_capacity=getattr(arguments, "device_index_capacity", 0),
        device_token_max=getattr(arguments, "device_token_max", False),
        expert_slots=getattr(arguments, "expert_slots", 32),
        late_expert_slots=getattr(arguments, "late_expert_slots", None),
        late_expert_from=getattr(arguments, "late_expert_from", 36),
        expert_transfer=getattr(arguments, "expert_transfer", "cq"),
        table_publication=getattr(arguments, "table_publication", "ttnn"),
        serving_pieces=arguments.serving_pieces,
        hc_backend=arguments.hc_backend,
        ffn_input_quantization=arguments.ffn_input_quantization,
        routed_compute_options=None if fp32 is None else {"fp32_dest_acc_en": fp32},
        retain_source_pages=switch(arguments.retain_source_pages),
        source_cache_bytes=arguments.source_cache_bytes,
        source_headroom_bytes=validate_headroom_bytes(getattr(arguments, "source_headroom_bytes", 32 * 1024**3)),
        source_cache_mode=arguments.source_cache_mode,
        source_verify_workers=arguments.source_verify_workers,
    )
