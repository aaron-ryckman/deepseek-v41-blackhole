"""Replicated final RMS norm and vocabulary-parallel output projection."""


class Head:
    def __init__(self, weights, mesh, config):
        import ttnn

        self.config = config
        from .model import row_norm_weight

        self.norm = weights.device("norm.weight", mesh, dtype=ttnn.bfloat16)
        self.row_norm = row_norm_weight(weights.dense("norm.weight"), mesh)
        self.weight = weights.device("head.weight", mesh, transpose=True, dtype=ttnn.bfloat16)
        self.kernel = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    def local(self, x):
        """This card's share of the vocabulary row."""
        import ttnn

        from .model import row_norm

        normalized = row_norm(x, self.row_norm, epsilon=self.config.norm_eps, kernel=self.kernel)
        return ttnn.linear(normalized, self.weight, dtype=ttnn.float32, compute_kernel_config=self.kernel)

    def __call__(self, x):
        import ttnn

        return ttnn.all_gather(
            self.local(x), dim=3, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
