"""Host mmap embedding lookup; upload into a stable trace input buffer."""

import torch


def embedding_row(table, token_id, hc_mult=4):
    if not 0 <= token_id < table.shape[0]:
        raise ValueError("Token id outside the checkpoint vocabulary")
    return table[token_id].bfloat16().reshape(1, 1, 1, -1).expand(1, 1, hc_mult, -1).contiguous()


class Embedding:
    def __init__(self, weights, mesh, config):
        import ttnn

        # A private copy: an mmap of this table page faults on every new token.
        self.table = weights.tensor("embed.weight").clone()
        self.mesh, self.config = mesh, config
        self.buffer = ttnn.from_torch(
            torch.zeros(1, 1, config.hc_mult, config.dim, dtype=torch.bfloat16),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def prepare(self, token_id):
        import ttnn

        row = ttnn.from_torch(
            embedding_row(self.table, token_id, self.config.hc_mult),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(row, self.buffer)
        return self.buffer
