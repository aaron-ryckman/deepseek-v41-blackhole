"""Hyper-Connections with device-fused or explicit host Sinkhorn coefficients."""

import os

import torch


def hc_fast_enabled():
    """HC row kernels with no RISC-V loops over values. QWEN38_DS41_HC_FAST=1 from a job, since only QWEN38_* reaches the server."""
    return (os.environ.get("DS41_HC_FAST") or os.environ.get("QWEN38_DS41_HC_FAST", "0")) == "1"


_ANNOUNCED = []


def row_kernels(layer=None):
    """Mixes, pre and post for streams [1,R,4,D]. QWEN38_DS41_HC_FAST_OPS picks which fast ones run (mixes,pre,post)."""
    from .fused import hc_rows

    below = int(os.environ.get("DS41_HC_FAST_BELOW") or os.environ.get("QWEN38_DS41_HC_FAST_BELOW", "99"))
    if not hc_fast_enabled() or (layer is not None and layer >= below):
        return hc_rows.hc_mixes_rows, hc_rows.hc_pre_rows, hc_rows.hc_post_rows
    from .fused import hc_fast

    ops = os.environ.get("DS41_HC_FAST_OPS") or os.environ.get("QWEN38_DS41_HC_FAST_OPS", "mixes,pre,post")
    chosen = (
        hc_fast.hc_mixes_rows if any(name in ops for name in ("mixes", "project", "sinkhorn")) else hc_rows.hc_mixes_rows,
        hc_fast.hc_pre_rows if "pre" in ops else hc_rows.hc_pre_rows,
        hc_fast.hc_post_rows if "post" in ops else hc_rows.hc_post_rows,
    )
    shadow = (os.environ.get("DS41_HC_FAST_SHADOW") or os.environ.get("QWEN38_DS41_HC_FAST_SHADOW", "0")) == "1"
    if not _ANNOUNCED:
        _ANNOUNCED.append(True)
        print(f"HC_KERNELS fast {ops} pad={hc_fast.PAD} shadow={shadow}", flush=True)
    if shadow:
        # Bench only: the fast kernels run and their results are dropped; the row kernels' results go on. Strays here
        # mean a fast kernel touches something besides its own outputs.
        def shadowed(fast, rows):
            def call(*args, **kwargs):
                fast(*args, **kwargs)
                return rows(*args, **kwargs)

            return call

        rows = (hc_rows.hc_mixes_rows, hc_rows.hc_pre_rows, hc_rows.hc_post_rows)
        return tuple(shadowed(fast, row) for fast, row in zip(chosen, rows))
    return chosen


def validate_hc_backend(config, backend):
    if backend not in ("host", "fused"):
        raise ValueError("HC backend must be host or fused")
    if backend == "fused" and (config.hc_mult != 4 or config.hc_sinkhorn_iters != 20 or config.hc_eps != 1e-6):
        raise ValueError("fused HC requires hc=4, iterations=20 and eps=1e-6")


def pack_hc_constants(scale, base):
    scale, base = scale.detach().float().reshape(-1), base.detach().float().reshape(-1)
    if scale.numel() != 3 or base.numel() != 24:
        raise ValueError("HC constants require three scales and 24 offsets")
    rows = []
    for values in (scale, base):
        row = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
        row.flatten()[: values.numel()] = values
        rows.append(row)
    return tuple(rows)


def sinkhorn_host(mixes, scale, base, hc=4, iterations=20, eps=1e-6):
    pre = torch.sigmoid(mixes[..., :hc].float() * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc].float() * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :].float() * scale[2] + base[2 * hc :]).reshape(*mixes.shape[:-1], hc, hc)
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre_host(x, pre):
    return (pre.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)


def hc_post_host(x, residual, post, comb):
    return (post.unsqueeze(-1) * x.unsqueeze(-2) + (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(-3)).to(x.dtype)


class HyperConnections:
    """One decode row, replicated stream [1,1,4,D], FP32 coefficient projection."""

    def __init__(self, weights, mesh, layer, stage, config, *, hc_backend="fused", prefix=None):
        validate_hc_backend(config, hc_backend)
        import ttnn

        self.mesh, self.config, self.hc_backend = mesh, config, hc_backend
        stages = os.environ.get("DS41_HC_STAGES", "composed")
        if stages not in ("composed", "fused"):
            raise ValueError("DS41_HC_STAGES must be composed or fused")
        self.fused_stages = hc_backend == "fused" and stages == "fused"
        prefix = f"{prefix or f'layers.{layer}'}.hc_{stage}"
        self.fn = weights.device(prefix + "_fn", mesh, transpose=True, dtype=ttnn.float32)
        # Fast projection reads columns [24,20480]. The transposed matrix stays for the old kernel.
        self.fn_columns = weights.device(prefix + "_fn", mesh, dtype=ttnn.float32) if hc_fast_enabled() else None
        self.scale = weights.tensor(prefix + "_scale").float()
        self.base = weights.tensor(prefix + "_base").float()
        if hc_backend == "fused":
            self.fused_scale, self.fused_base = (
                ttnn.from_torch(
                    row,
                    device=mesh,
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
                for row in pack_hc_constants(self.scale, self.base)
            )
        if self.fused_stages:
            from .fused.hc_project import hc_project_prepare

            hc_project_prepare(mesh)
        self.kernel = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    def project(self, stream):
        if self.fused_stages:
            from .fused.hc_project import hc_project

            return hc_project(stream, self.fn, norm_eps=self.config.norm_eps)
        import ttnn

        c = self.config
        flat = ttnn.reshape(ttnn.typecast(stream, ttnn.float32), (1, 1, 1, c.hc_mult * c.dim))
        inv = ttnn.rsqrt(ttnn.add(ttnn.mean(ttnn.square(flat), dim=-1, keepdim=True), c.norm_eps))
        projection = ttnn.linear(flat, self.fn, dtype=ttnn.float32, compute_kernel_config=self.kernel)
        return ttnn.multiply(projection, inv)

    def mixes(self, stream):
        return self.split(self.project(stream))

    def split(self, mixes):
        """Return FP32 pre/post/comb, with no host boundary in fused mode."""
        import ttnn

        width = (2 + self.config.hc_mult) * self.config.hc_mult
        if tuple(mixes.shape) != (1, 1, 1, width) or mixes.dtype != ttnn.float32 or mixes.layout != ttnn.TILE_LAYOUT:
            raise ValueError("HC split requires a FP32 TILE one-row coefficient projection")
        if self.hc_backend == "fused":
            if self.fused_stages:
                from .fused.hc_stages.sinkhorn import hc_split_sinkhorn

                return hc_split_sinkhorn(mixes, self.fused_scale, self.fused_base)
            return self._split_fused(mixes)

        host = ttnn.to_torch(ttnn.get_device_tensors(mixes)[0]).reshape(1, 1, -1)
        pre, post, comb = sinkhorn_host(
            host, self.scale, self.base, self.config.hc_mult, self.config.hc_sinkhorn_iters, self.config.hc_eps
        )

        def upload(value):
            while value.ndim < 4:
                value = value.unsqueeze(0)
            return ttnn.from_torch(
                value,
                device=self.mesh,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

        return upload(pre), upload(post), upload(comb)

    def _split_fused(self, mixes):
        import ttnn
        from .fused.hc_sinkhorn import hc_split_sinkhorn

        # Materialize the eight zero columns explicitly; the projection's tile
        # padding is not a logical width-32 input or a validated zero region.
        rows = ttnn.to_layout(mixes, ttnn.ROW_MAJOR_LAYOUT)
        padded = ttnn.pad(rows, [(0, 0), (0, 0), (0, 0), (0, 8)], 0.0)
        padded = ttnn.to_layout(padded, ttnn.TILE_LAYOUT)
        pre, post, comb = hc_split_sinkhorn(padded, self.fused_scale, self.fused_base)

        def unpack(tensor, width, shape):
            # Row-major reshape preserves the feature order when the 16 comb
            # columns become four rows; a tiled reshape cannot assume that view.
            row = ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT)
            live = row[..., :width]
            return ttnn.to_layout(ttnn.reshape(live, shape), ttnn.TILE_LAYOUT)

        return (unpack(pre, 4, (1, 1, 1, 4)), unpack(post, 4, (1, 1, 1, 4)), unpack(comb, 16, (1, 1, 4, 4)))

    def pre(self, stream, pre):
        if self.fused_stages:
            from .fused.hc_stages import hc_pre

            return hc_pre(stream, pre)
        import ttnn

        return ttnn.matmul(
            pre, ttnn.typecast(stream, ttnn.float32), dtype=ttnn.bfloat16, compute_kernel_config=self.kernel
        )

    def post(self, x, residual, post, comb, *, x_row=0):
        if self.fused_stages:
            from .fused.hc_stages import hc_post

            return hc_post(x, residual, post, comb, x_row=x_row)
        import ttnn

        if x.shape[-2] != 1:
            x = x[:, :, x_row : x_row + 1, :]

        residual_mix = ttnn.matmul(
            ttnn.transpose(comb, -1, -2),
            ttnn.typecast(residual, ttnn.float32),
            dtype=ttnn.float32,
            compute_kernel_config=self.kernel,
        )
        expanded = ttnn.multiply(ttnn.transpose(post, -1, -2), ttnn.typecast(x, ttnn.float32))
        return ttnn.typecast(ttnn.add(residual_mix, expanded), ttnn.bfloat16)
