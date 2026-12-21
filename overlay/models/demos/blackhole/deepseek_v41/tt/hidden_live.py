# SPDX-License-Identifier: Apache-2.0
"""On-device 128-d projection of the router input for hidden eviction.

The frozen basis is one signed bucket per feature: input[perm[i]] * signs[i]
adds into feature i // 40. That is a matrix with a single nonzero in each row,
so a layer reduces with one projection instead of a 5120-d readback. The
projection and the per-layer slots are built only when
``QWEN38_DS41_FID_EVICT_HIDDEN_LIVE`` is on together with
``QWEN38_DS41_FID_EVICT=hidden``. Otherwise nothing here runs and the trace is
the default trace.

A pass with several rows (the seed plus drafts, or a prompt chunk) keeps row 0.
That is the seed token on a decode pass. One ``(layers, 128)`` buffer is read
back after the trace the step already waits for.
"""

from __future__ import annotations

import json

import numpy as np

from .evict_hidden import FEAT, ROUTER_DIM, _BUCKET, load_hidden_model
from .evict_route import N_LAYER
from .fid_layer_read import LayerBatch
from .fidelity import env_str, hidden_live_enabled

_LOGGED = False


def basis_matrix(perm, signs):
    """``(5120, 128)`` matrix. ``vector @ basis_matrix(perm, signs)`` is the bucket sum."""
    order = np.asarray(perm, dtype=np.int64).reshape(-1)
    scale = np.asarray(signs, dtype=np.float64).reshape(-1)
    if order.shape != (ROUTER_DIM,) or scale.shape != (ROUTER_DIM,):
        raise ValueError("projection basis must be a permutation and signs of length %d" % ROUTER_DIM)
    if order.min() < 0 or order.max() >= ROUTER_DIM or np.unique(order).size != ROUTER_DIM:
        raise ValueError("projection perm must be a permutation of the router input")
    matrix = np.zeros((ROUTER_DIM, FEAT), dtype=np.float64)
    matrix[order, np.arange(ROUTER_DIM) // _BUCKET] = scale
    return matrix


def project_with_basis(vector, perm, signs, quantize=None):
    """Project one router input. ``quantize`` rounds the input and the basis first.

    ``None`` is the exact bucket sum. ``numpy.float16`` is the rounding the CPU
    test compares. The device stores both in bfloat16 and accumulates in fp32.
    """
    values = np.asarray(vector, dtype=np.float64).reshape(-1)
    if values.shape != (ROUTER_DIM,):
        raise ValueError("a router input is %d values" % ROUTER_DIM)
    matrix = basis_matrix(perm, signs)
    if quantize is not None:
        kind = np.dtype(quantize)
        values = values.astype(kind).astype(np.float32)
        matrix = matrix.astype(kind).astype(np.float32)
    return np.asarray(values @ matrix, dtype=np.float64).reshape(FEAT)


def assemble_offer(values, mean):
    """``(layers, 128)`` readback as a full ``(40, 128)`` offer.

    A shorter prefix is an encoder pass: layers that did not run stay at the
    training mean, which is the bias column of the hidden head.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != FEAT or array.shape[0] < 1 or array.shape[0] > N_LAYER:
        raise ValueError("hidden readback must be (layers, 128) with layers in 1..40")
    if array.shape[0] == N_LAYER:
        return np.ascontiguousarray(array)
    full = np.array(mean, dtype=np.float64, copy=True)
    if full.shape != (N_LAYER, FEAT):
        raise ValueError("hidden mean must be (40, 128)")
    full[: array.shape[0]] = array
    return full


def _log(armed, layers=None):
    global _LOGGED
    if _LOGGED:
        return
    _LOGGED = True
    body = {"event": "fid_evict_hidden_live", "armed": 1 if armed else 0}
    if armed and layers is not None:
        body["layers"] = int(layers)
    print(json.dumps(body, sort_keys=True), flush=True)


def prepare_hidden_state(plan):
    """Upload the basis and one 128-d slot per layer. No device work when the switch is off.

    A missing basis leaves the slots unset, so capture does not record the projection.
    """
    if not hidden_live_enabled():
        return False
    import torch
    import ttnn

    from .moe_shared import interleaved_program

    path = env_str("QWEN38_DS41_FID_EVICT_MODEL", "")
    try:
        packed = load_hidden_model(path)
        if packed["perm"] is None or packed["signs"] is None:
            raise ValueError("hidden model has no projection basis")
    except (OSError, ValueError):
        _log(False)
        return False
    matrix = basis_matrix(packed["perm"], packed["signs"]).astype(np.float32)
    # Same layout as the router gate: [K, N] in DRAM, replicated. The slots stay
    # on the plan's ordinary upload path; each one is a single 128-d vector.
    plan._hidden_basis = ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(matrix)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=plan.mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(plan.mesh),
    )
    plan._hidden_slots = [
        plan.upload(torch.zeros(1, 1, 1, FEAT, dtype=torch.bfloat16)) for _ in range(plan.layers)
    ]
    plan._hidden_mean = np.array(packed["mean"], dtype=np.float64, copy=True)
    plan._hidden_program = interleaved_program(plan.mesh, ROUTER_DIM, FEAT)
    plan._hidden_compute = ttnn.init_device_compute_kernel_config(
        plan.mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    if plan.rows > 1:
        # Row 0 is the seed. Draft rows are masked out before the readback.
        mask = torch.zeros(1, 1, plan.rows, 1, dtype=torch.bfloat16)
        mask[0, 0, 0, 0] = 1
        plan._hidden_row_mask = plan.upload(mask)
    else:
        plan._hidden_row_mask = None
    # Seat on the shared side-channel hook. The decode read packs this with
    # the router ids when that switch is on, and reads this buffer alone when
    # it is not.
    plan._fid_hidden_batch = LayerBatch(plan.layers, FEAT, fill=0.0)
    batches = getattr(plan, "_fid_layer_batches", None)
    if batches is None:
        plan._fid_layer_batches = []
        batches = plan._fid_layer_batches
    batches.append(plan._fid_hidden_batch)
    _log(True, plan.layers)
    return True


def project_router_row(x, basis, slot, program, compute, row_mask):
    """Write row 0's 128-d projection into ``slot``. Device ops only; no host read.

    Called from the captured trace, and only after ``prepare_hidden_state`` has
    uploaded ``basis`` and ``slot``. One to 32 rows use ``ttnn.linear`` and the
    router's one-row multicast. A taller activation uses the router's plain
    matmul. Either way a multi-row activation is reduced to row 0 on device,
    so the later readback is one 128-d vector per layer.
    """
    import ttnn

    rows = int(x.shape[2])
    if rows <= 32:
        projected = ttnn.linear(
            x,
            basis,
            dtype=ttnn.float32,
            compute_kernel_config=compute,
            program_config=program,
        )
    else:
        projected = ttnn.matmul(
            x,
            basis,
            dtype=ttnn.float32,
            compute_kernel_config=compute,
        )
    stored = ttnn.typecast(projected, ttnn.bfloat16)
    if row_mask is not None:
        stored = ttnn.sum(ttnn.multiply(stored, row_mask), dim=2, keepdim=True)
    ttnn.copy(ttnn.reshape(stored, (1, 1, 1, FEAT)), slot)
