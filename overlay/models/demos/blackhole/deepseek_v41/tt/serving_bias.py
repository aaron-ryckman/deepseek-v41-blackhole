"""Calibrated physical-residency selection bias without additional router work."""

from copy import deepcopy
from math import isfinite


def _make_controller(*args, **kwargs):
    from .moe_residency_bias import ResidencyBias

    return ResidencyBias(*args, **kwargs)


CALIBRATED_TOP6_MEAN = 16.547635650634767
CALIBRATION_PROVENANCE = (
    "Frozen mean top-six selection score from 40 layers and 42 code-prompt rows; not held-out calibration"
)


def validate_bias(value):
    value = float(value)
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("bias must be a finite fraction in 0..1")
    return value


def install_serving_bias(backend, base_bias, epsilon, *, zero_stall=False):
    epsilon = validate_bias(epsilon)
    backend.residency_bias_metadata = dict(
        epsilon=epsilon,
        scale_mode="calibrated",
        calibrated_top6_mean=CALIBRATED_TOP6_MEAN,
        scale_provenance=CALIBRATION_PROVENANCE,
        extra_router_operations=0,
        prefill_policy="same calibrated policy as decode",
        exact=epsilon == 0,
    )
    if zero_stall:
        backend.residency_bias_metadata.update(
            zero_stall_requested=True,
            zero_stall_active=False,
            mode="calibrated" if epsilon else "exact",
            true_top6_recorded=False,
        )
    if epsilon == 0 and not zero_stall:
        backend._after_membership_commit = None
        return
    controller = _make_controller(
        base_bias, epsilon=epsilon, calibrated_top6_mean=CALIBRATED_TOP6_MEAN, scale_provenance=CALIBRATION_PROVENANCE
    )

    def publish(*, cq_id):
        if backend._poisoned or not backend._membership_current:
            raise RuntimeError("residency bias requires completed physical membership")
        controller.publish(backend, cq_id=cq_id)

    backend.residency_bias = controller
    backend._after_membership_commit = publish
    # Construction precedes any capture; the initial physical map is authoritative.
    with backend._lock:
        publish(cq_id=0)


def enable_zero_stall(backend):
    """Activate only at a quiescent decode boundary, before trace capture."""
    with backend._lock:
        controller = getattr(backend, "residency_bias", None)
        if controller is None or not backend.residency_bias_metadata.get("zero_stall_requested"):
            raise RuntimeError("zero-stall capability was not configured")
        # Validate the active map before allocating or changing device state.
        from .moe_residency_bias import physical_mask

        if int(physical_mask(backend.residency).sum()) < 6:
            raise ValueError("resident-only selection requires at least six active experts")
        if not hasattr(backend.router, "_true_bias"):
            backend.router.enable_zero_stall(controller.base_bias)
        else:
            backend.router._zero_stall = True
        controller.resident_only = True
        try:
            backend._after_membership_commit(cq_id=0)
        except BaseException:
            backend._poisoned = True
            raise
        backend.residency_bias_metadata.update(
            mode="resident-only",
            exact=False,
            zero_stall_active=True,
            true_top6_recorded=True,
            selection_mask="negative infinity for inactive experts",
            extra_router_operations="second tail from shared logits; no second projection",
        )


def _controllers(drive):
    found = []
    blocks = getattr(getattr(drive, "model", None), "blocks", ()) or ()
    for block in blocks:
        backend = getattr(getattr(block, "ffn", None), "backend", None)
        controller = getattr(backend, "residency_bias", None) if backend is not None else None
        if controller is not None:
            found.append((backend, controller))
    return found


def bias_needs_exact(drive):
    """True when a published bonus or a resident-only mask still changes a non-slice route."""
    return any(controller.epsilon or controller.resident_only for _, controller in _controllers(drive))


def _sync_bias_metadata(backend, controller):
    meta = getattr(backend, "residency_bias_metadata", None)
    if not isinstance(meta, dict):
        return
    resident_only = bool(controller.resident_only)
    epsilon = float(controller.epsilon)
    meta["epsilon"] = epsilon
    meta["exact"] = epsilon == 0.0 and not resident_only
    if resident_only:
        meta["mode"] = "resident-only"
        meta["selection_mask"] = "negative infinity for inactive experts"
    else:
        meta["mode"] = "exact" if epsilon == 0.0 else "calibrated"
        meta["selection_mask"] = None


def _republish_bias(pairs):
    """Copy every layer's bias, then one mesh sync. Caller has already set the controller flags."""
    import ttnn

    if not pairs:
        return
    prepared = []
    for backend, controller in pairs:
        host, metadata = controller.prepare_publication(backend)
        prepared.append((backend, controller, host, metadata))
    mesh = prepared[0][0].mesh
    for backend, controller, host, metadata in prepared:
        ttnn.copy_host_to_device_tensor(host, backend.router.bias, cq_id=0)
        controller.last_publication = metadata
        _sync_bias_metadata(backend, controller)
    ttnn.synchronize_device(mesh, cq_id=0)


def use_exact_bias(drive):
    """Publish the checkpoint bias: epsilon 0 and no resident-only mask.

    Returns a thunk that restores the previous flags and republishes. No
    controllers is a no-op. Call only while no token is running; preparation
    refuses a reserved segment. The thunk has the same requirement: a replay
    still holds the permit until that token commits. With deferred commits,
    the next draft flushes the token.
    """
    pairs = _controllers(drive)
    if not pairs:
        return lambda: None
    saved_drive = getattr(drive, "residency_bias", 0.0)
    saved = [
        (backend, controller, controller.epsilon, bool(controller.resident_only)) for backend, controller in pairs
    ]
    for _, controller, _, _ in saved:
        controller.epsilon = 0.0
        controller.resident_only = False
    drive.residency_bias = 0.0
    _republish_bias([(backend, controller) for backend, controller, _, _ in saved])

    def restore():
        for backend, controller, epsilon, resident_only in saved:
            controller.epsilon = epsilon
            controller.resident_only = resident_only
        drive.residency_bias = saved_drive
        _republish_bias([(backend, controller) for backend, controller, _, _ in saved])

    return restore


def disable_zero_stall(backend):
    """Restore exact selection after releasing every dependent capture."""
    with backend._lock:
        if not backend.residency_bias_metadata.get("zero_stall_active", False):
            return
        controller = backend.residency_bias
        controller.resident_only = False
        backend.router._zero_stall = False
        try:
            backend._after_membership_commit(cq_id=0)
        except BaseException:
            backend._poisoned = True
            raise
        backend.residency_bias_metadata.update(
            mode="calibrated" if controller.epsilon else "exact",
            exact=controller.epsilon == 0,
            zero_stall_active=False,
            true_top6_recorded=False,
            selection_mask=None,
            extra_router_operations=0,
        )


def bias_provenance(drive):
    policies = [
        block.ffn.backend.residency_bias_metadata
        for block in drive.model.blocks
        if hasattr(getattr(block, "ffn", None), "backend")
    ]
    if policies and any(policy != policies[0] for policy in policies):
        raise RuntimeError("nonuniform resolved residency bias policy")
    if policies and policies[0]["epsilon"] != getattr(drive, "residency_bias", 0.0):
        raise RuntimeError("Resolved residency bias differs from requested epsilon")
    return dict(
        requested_epsilon=getattr(drive, "residency_bias", 0.0),
        resolved_backend_count=len(policies),
        policy=deepcopy(policies[0]) if policies else None,
    )


def capture_paging(drive):
    """Bias makes physical cache and LRU state part of the sequence contract."""
    if not (getattr(drive, "residency_bias", 0) or getattr(drive, "preserve_paging_state", False)):
        return None
    native = getattr(drive, "_native_live_plan", None)
    if native is not None:
        with native.pager.cv:
            native.pager.cv.wait_for(lambda: not native.pager.active or native.pager.failure is not None)
            if native.pager.failure is not None or native.pager.pending:
                raise RuntimeError("Paging checkpoint requires a quiescent healthy worker")
    result = []
    for layer, block in enumerate(drive.model.blocks):
        backend, pager = block.ffn.backend, block.ffn.pager
        with pager._lock, backend._lock:
            if backend._poisoned or pager._poisoned:
                raise RuntimeError("Cannot checkpoint poisoned bias cache")
            resident = [list(owner) for owner in backend.residency]
            age = (
                dict(pager._age)
                if native is None
                else {
                    expert: native.pager.age.get((layer, expert), 0)
                    for owner in resident
                    for expert in owner
                    if expert is not None
                }
            )
            # LRU compares only within a layer; global counter offsets carry
            # no eviction information. Preserve every ordered age bucket/tie.
            buckets = {stamp: rank for rank, stamp in enumerate(sorted(set(age.values())))}
            age = {expert: buckets[stamp] for expert, stamp in age.items()}
            result.append(
                dict(
                    residency=resident,
                    age=age,
                    clock=max(age.values(), default=0),
                    required=(
                        sorted(getattr(pager, "_required", set()))
                        if native is None
                        else sorted(native.pager.required.get(layer, set()))
                    ),
                )
            )
    return result


def restore_paging(drive, saved):
    if not (getattr(drive, "residency_bias", 0) or getattr(drive, "preserve_paging_state", False)):
        return
    if not isinstance(saved, list) or len(saved) != len(drive.model.blocks):
        raise ValueError("Biased continuation requires complete physical cache state")
    native = getattr(drive, "_native_live_plan", None)
    if native is not None:
        with native.pager.cv:
            native.pager.cv.wait_for(lambda: not native.pager.active or native.pager.failure is not None)
            if native.pager.failure is not None or native.pager.pending:
                raise RuntimeError("Paging restore requires a quiescent healthy worker")
    for block, state in zip(drive.model.blocks, saved):
        target = state["residency"]
        current = block.ffn.backend.residency
        if len(target) != 4 or any(len(owner) != len(current[die]) for die, owner in enumerate(target)):
            raise ValueError("Checkpoint residency geometry differs")
        ids = [expert for owner in target for expert in owner if expert is not None]
        if len(ids) != len(set(ids)) or any(
            type(expert) is not int or not 0 <= expert < 384 or expert // 96 != die
            for die, owner in enumerate(target)
            for expert in owner
            if expert is not None
        ):
            raise ValueError("Checkpoint physical expert mapping is invalid")
        if (
            type(state["clock"]) is not int
            or state["clock"] < 0
            or set(state["age"]) != set(ids)
            or any(type(age) is not int or not 0 <= age <= state["clock"] for age in state["age"].values())
            or not set(state["required"]).issubset(ids)
        ):
            raise ValueError("Checkpoint residency ages or required picks differ from physical slots")
    try:
        for layer, (block, state) in enumerate(zip(drive.model.blocks, saved)):
            backend, pager = block.ffn.backend, block.ffn.pager
            with pager._lock:
                restore = lambda: backend.restore_residency(state["residency"], pager.loader)
                if native is not None:
                    native.residency.mutate(layer, restore)
                else:
                    restore()
                pager.residency = [list(owner) for owner in backend.residency]
                pager._age, pager._clock = dict(state["age"]), state["clock"]
                pager._required = set(state["required"])
                if native is not None:
                    with native.pager.cv:
                        native.pager.age = {key: value for key, value in native.pager.age.items() if key[0] != layer}
                        native.pager.age.update({(layer, expert): age for expert, age in state["age"].items()})
                        native.pager.required[layer] = set(state["required"])
    except BaseException:
        for layer, block in enumerate(drive.model.blocks):
            block.ffn.backend._poisoned = True
            block.ffn.backend._membership_current = False
            if native is not None:
                native.residency.poison(layer)
        raise
    if native is not None:
        native.pager.clock = max(state["clock"] for state in saved)
