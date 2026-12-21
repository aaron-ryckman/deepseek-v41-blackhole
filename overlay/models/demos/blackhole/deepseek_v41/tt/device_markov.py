# SPDX-License-Identifier: Apache-2.0
"""Bounded device candidate scoring; host retains greedy serial control."""

import json

import torch


class DeviceMarkovScorer:
    """Five persistent FP32 buffers, allocated/warmed before row trace capture.

    Only gathered candidate rows are staged. No full vocabulary table is made
    resident. All copies/operations/readback use CQ0 after draft completion, so
    the next serial row cannot overwrite operands still being consumed.
    """

    def __init__(self, plan, *, rank, candidates):
        import ttnn

        if rank < 1 or not 1 <= candidates <= 2048:
            raise ValueError("Device Markov needs a positive rank and at most 2048 candidates")
        self.plan, self.rank, self.candidates = plan, rank, candidates
        self.k = (rank + 31) // 32 * 32
        self.n = (candidates + 31) // 32 * 32
        self.bytes = (self.k * self.n + 32 * self.k + 3 * 32 * self.n) * 4
        if self.bytes > 16 * 1024**2:
            raise ValueError("Device Markov operands exceed the 16 MiB/card payload cap")
        self.host_head = torch.zeros(1, 1, self.k, self.n, dtype=torch.float32)
        self.host_seed = torch.zeros(1, 1, 1, self.k, dtype=torch.float32)
        self.host_base = torch.zeros(1, 1, 1, self.n, dtype=torch.float32)
        self.head = plan.upload(self.host_head, dtype=ttnn.float32)
        self.seed = plan.upload(self.host_seed, dtype=ttnn.float32)
        self.base = plan.upload(self.host_base, dtype=ttnn.float32)
        self.product = plan.upload(torch.zeros_like(self.host_base), dtype=ttnn.float32)
        self.scores = plan.upload(torch.zeros_like(self.host_base), dtype=ttnn.float32)
        self.compute()  # Compile/warm before any live trace owns allocator intermediates.
        print(
            json.dumps(
                dict(
                    event="device_markov_alloc",
                    rank=rank,
                    candidates=candidates,
                    bytes_per_card=self.bytes,
                    greedy_only=True,
                )
            ),
            flush=True,
        )

    def compute(self):
        import ttnn

        ttnn.matmul(
            self.seed,
            self.head,
            dtype=ttnn.float32,
            compute_kernel_config=self.plan.model.head.kernel,
            optional_output_tensor=self.product,
        )
        ttnn.add(self.product, self.base, output_tensor=self.scores)

    def score(self, base, head, previous_embedding):
        count = base.numel()
        if (
            not 1 <= count <= self.candidates
            or head.shape != (count, self.rank)
            or previous_embedding.numel() != self.rank
        ):
            raise ValueError("Device Markov input exceeds or differs from its captured operand capacity")
        if any(value.device.type != "cpu" for value in (base, head, previous_embedding)):
            raise ValueError("Device Markov staging requires host operands")
        self.host_head.zero_()
        self.host_seed.zero_()
        self.host_base.zero_()
        self.host_head[0, 0, : self.rank, :count] = head.float().T
        self.host_seed[0, 0, 0, : self.rank] = previous_embedding.float().reshape(-1)
        self.host_base[0, 0, 0, :count] = base.float().reshape(-1)
        self.plan.write(self.host_head, self.head)
        self.plan.write(self.host_seed, self.seed)
        self.plan.write(self.host_base, self.base)
        self.compute()
        return self.plan.read(self.scores).reshape(-1)[:count].clone()
