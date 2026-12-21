# SPDX-License-Identifier: Apache-2.0
"""Opt-in host bias publication; fused router program and unbiased weights stay unchanged.

Decode rows=1 only. A frozen externally calibrated top-six mean needs no online
score readback. Optional dynamic mode requires an explicit current-row score
observation and includes its separate host/readback cost. Epsilon zero remains
exact and is the default. Calibration never reads future serving inputs.
"""

from math import isfinite
from threading import RLock

import torch


def physical_mask(residency):
    if len(residency) != 4:
        raise ValueError("expected four physical owners")
    mask = [False] * 384
    for owner, slots in enumerate(residency):
        for expert in slots:
            if expert is None:
                continue
            if not isinstance(expert, int) or not 0 <= expert < 384 or expert // 96 != owner or mask[expert]:
                raise ValueError("invalid physical residency")
            mask[expert] = True
    return torch.tensor(mask, dtype=torch.bool)


def selection_bias(base_bias, scores, resident, *, epsilon=0.0, calibrated_top6_mean=None, resident_only=False):
    """Return FP32 effective bias and current-row baseline top-six mean.

    Scale is the mean of top-six unbiased-residency *selection* scores, i.e.
    scores+original correction bias, before adding any residency bonus. Device
    selection evaluates scores+(base_bias+bonus), matching the existing bias
    operand and its FP32 rounding; weights always gather from original scores.
    """
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    base = torch.as_tensor(base_bias).detach().cpu().float()
    if base.shape != (384,) or not torch.isfinite(base).all():
        raise ValueError("base bias must be finite [384]")
    if resident_only:
        mask = torch.as_tensor(resident, dtype=torch.bool)
        if mask.shape != (384,) or int(mask.sum()) < 6:
            raise ValueError("resident-only selection requires at least six active experts")
        return base.masked_fill(~mask, -torch.inf), None
    if epsilon == 0:
        return base.clone(), None
    mask = torch.as_tensor(resident, dtype=torch.bool)
    if calibrated_top6_mean is not None:
        if not isfinite(calibrated_top6_mean) or calibrated_top6_mean < 0 or mask.shape != (384,):
            raise ValueError("finite nonnegative calibrated mean and [384] mask required")
        return base + mask.float() * (epsilon * calibrated_top6_mean), float(calibrated_top6_mean)
    score = torch.as_tensor(scores).detach().cpu().float()
    if score.shape != (384,) or mask.shape != (384,) or not torch.isfinite(score).all() or (score < 0).any():
        raise ValueError("current row scores and mask must have shape [384]")
    mean = (score + base).topk(6).values.mean()
    return base + mask.float() * (epsilon * mean), float(mean)


def biased_routes(scores, base_bias, resident, *, epsilon=0.0, calibrated_top6_mean=None, resident_only=False):
    score = torch.as_tensor(scores).detach().cpu().float()
    if score.shape != (384,):
        raise ValueError("current row scores must have shape [384]")
    bias, mean = selection_bias(
        base_bias,
        score,
        resident,
        epsilon=epsilon,
        calibrated_top6_mean=calibrated_top6_mean,
        resident_only=resident_only,
    )
    picks = torch.argsort(score + bias, descending=True, stable=True)[:6]
    total = torch.zeros((), dtype=torch.float32)
    for value in score[picks]:
        total = total + value
    weights = score[picks] / total * 1.5
    return weights, picks, mean


class ResidencyBias:
    """Immutable base bias, explicit current row epoch, transactional CQ1 upload.

    Calibrated mode freezes an externally supplied scalar and only updates masks
    at publication. Dynamic mode requires stage_row before each row, followed by
    invalidate_row. Pacing/native transaction ownership is external;
    publication_hook runs inside BackgroundPager's transaction.
    """

    def __init__(
        self, base_bias, *, epsilon=0.0, rows=1, calibrated_top6_mean=None, scale_provenance=None, resident_only=False
    ):
        if rows != 1:
            raise ValueError("residency bias supports rows=1 decode only")
        self._base_bias, _ = selection_bias(base_bias, None, None, epsilon=0)
        if not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        if calibrated_top6_mean is not None and (not isfinite(calibrated_top6_mean) or calibrated_top6_mean < 0):
            raise ValueError("calibrated mean must be finite and nonnegative")
        self.resident_only = bool(resident_only)
        self.epsilon = epsilon
        self.calibrated_top6_mean = calibrated_top6_mean
        self.scale_provenance = scale_provenance or (
            "explicit frozen calibration scalar" if calibrated_top6_mean is not None else "explicit current-row scores"
        )
        self._row_id, self._scores = None, None
        self._lock = RLock()
        self.last_publication = None

    @property
    def base_bias(self):
        return self._base_bias.clone()

    def stage_row(self, row_id, scores):
        if row_id is None:
            raise ValueError("explicit row identity required")
        score = torch.as_tensor(scores).detach().cpu().float().clone()
        if score.shape != (384,) or not torch.isfinite(score).all() or (score < 0).any():
            raise ValueError("finite nonnegative current-row [384] scores required")
        with self._lock:
            self._row_id, self._scores = row_id, score

    def invalidate_row(self):
        with self._lock:
            self._row_id, self._scores = None, None

    def host_bias(self, residency, *, row_id=None):
        with self._lock:
            if (
                not self.resident_only
                and self.epsilon
                and self.calibrated_top6_mean is None
                and (row_id is None or row_id != self._row_id)
            ):
                raise RuntimeError("current row score observation missing or stale")
            return selection_bias(
                self._base_bias,
                self._scores,
                physical_mask(residency),
                epsilon=self.epsilon,
                calibrated_top6_mean=self.calibrated_top6_mean,
                resident_only=self.resident_only,
            )

    def prepare_publication(self, backend, *, residency=None, row_id=None):
        """Build owned host bytes without enqueueing or publishing metadata."""
        import ttnn

        if backend.router.rows != 1:
            raise ValueError("residency bias supports rows=1 decode only")
        with backend._lock, self._lock:
            if getattr(backend, "_zero_segment_active", False) or (
                getattr(backend, "_zero_token_running", False)
                and not getattr(backend, "_zero_rolling_publication", False)
            ):
                raise RuntimeError("bias preparation requires an unreserved segment publication permit")
            owner = getattr(backend, "_native_residency_owner", None)
            if owner is not None and getattr(backend, "_native_residency_transaction", None) is not owner:
                raise RuntimeError("attached bias publication requires ResidencyTransactions.mutate")
            effective, mean = self.host_bias(backend.residency if residency is None else residency, row_id=row_id)
            padded = torch.nn.functional.pad(
                effective, (0, 128), value=-torch.inf if self.resident_only else -1e9
            ).reshape(1, 1, 1, 512)
            host = ttnn.from_torch(padded, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            metadata = dict(
                row_id=row_id,
                epsilon=self.epsilon,
                resident_only=self.resident_only,
                top6_mean=mean,
                scale_provenance=self.scale_provenance,
                scale_mode="calibrated" if self.calibrated_top6_mean is not None else "current_row",
            )
            return host, metadata

    def publish(self, backend, *, row_id=None, cq_id=1):
        import ttnn

        with backend._lock, self._lock:
            host, metadata = self.prepare_publication(backend, row_id=row_id)
            ttnn.copy_host_to_device_tensor(host, backend.router.bias, cq_id=cq_id)
            ttnn.synchronize_device(backend.mesh, cq_id=cq_id)
            self.last_publication = metadata

    def publication_hook(self, backend, *, cq_id=1):
        """Install as pager hook only while staged row is the pacing owner's row."""
        with self._lock:
            row_id = self._row_id
        self.publish(backend, row_id=row_id, cq_id=cq_id)
