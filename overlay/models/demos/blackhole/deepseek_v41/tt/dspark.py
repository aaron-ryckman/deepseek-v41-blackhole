# SPDX-License-Identifier: Apache-2.0
"""Checkpoint DSpark joint-row drafter, without constructing a CPU backbone.

This adapter executes the three published draft blocks on the host. The target
model supplies its input-layer taps; embedding and output weights are the same
checkpoint tensors used by the target. Device verification remains independent.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch


@contextmanager
def _draft_default_dtype():
    """Upstream blocks allocate with the default dtype; the server must not inherit it."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


MARKOV_CANDIDATES = 256


class DSparkDrafter:
    """Run the checkpoint's five-row DSpark pass and serial Markov sampling."""

    target_layer_ids = (37, 38, 39)
    block_size = 5

    def __init__(self, model, upstream=None, args=None, **loader_options):
        if upstream is None:
            loaded = type(self).from_checkpoint(model, **loader_options)
            self.__dict__.update(loaded.__dict__)
            return
        if tuple(args.dspark_target_layer_ids) != self.target_layer_ids:
            raise ValueError("DSpark requires input taps at layers 37, 38, and 39")
        if args.n_mtp_layers != 3 or args.dspark_block_size != self.block_size:
            raise ValueError("Expected the three-layer, five-row DSpark checkpoint")
        if args.get_moe_config(args.n_layers) != (128, 3):
            raise ValueError("DSpark requires 128 routed experts and top-3 routing")
        self.model, self.upstream, self.args = model, upstream, args
        self.seeded = False
        self.device, self.embedding_table = None, None
        self._sampled_request = False

    @classmethod
    def from_checkpoint(cls, checkpoint, *, max_seq_len=8192, kernel_mode="fast", cache_bytes=8 * 1024**3):
        """Map draft weights plus shared tables; allocate no backbone or vision blocks.

        The existing reference CPU kernels retain checkpoint activation rounding.
        ``fast`` uses their bounded lazy dequantization cache. This is a host
        drafter, not an alternative CPU serving model.
        """
        from ..reference.loader import MappedCheckpoint, _materialize_buffers, dequantize_weight, upstream_model

        checkpoint = Path(checkpoint)
        upstream = upstream_model()
        config = json.loads((checkpoint / "inference/config.json").read_text())
        config.update(max_seq_len=max_seq_len, max_batch_size=1, temperature=0)
        args = upstream.ModelArgs(**config)
        with _draft_default_dtype():
            upstream.world_size, upstream.rank = 1, 0
            upstream.default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
            with torch.device("meta"):
                model = torch.nn.Module()
                model.embed = upstream.ParallelEmbedding(args.vocab_size, args.dim)
                model.head = upstream.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
                model.mtp = torch.nn.ModuleList(
                    upstream.DSparkBlock(args.n_layers + index, args) for index in range(args.n_mtp_layers)
                )
            mapped = MappedCheckpoint(checkpoint)
            for name, parameter in list(model.named_parameters()):
                value = mapped.tensor(name)
                if name.endswith("wo_a.weight"):
                    value = dequantize_weight(value, mapped.tensor(name.replace("weight", "scale"))).bfloat16()
                elif parameter.dtype == torch.float4_e2m1fn_x2:
                    value = value.view(torch.float4_e2m1fn_x2)
                elif value.dtype != parameter.dtype:
                    value = value.to(parameter.dtype)
                if value.shape != parameter.shape:
                    raise ValueError(f"Shape mismatch for {name}: {value.shape} != {parameter.shape}")
                owner, _, key = name.rpartition(".")
                model.get_submodule(owner)._parameters[key] = torch.nn.Parameter(value, requires_grad=False)
            for module in model.modules():
                if isinstance(module, upstream.Linear) and module.scale is not None:
                    module.weight.scale = module.scale
            for block in model.mtp:
                block.embed, block.head = model.embed, model.head
            model.engram_layout = None
            _materialize_buffers(model, args, None, upstream)
            model._mapped_checkpoint = mapped
            model.eval()
            # Upstream binds kernel functions by name, so use its existing mode switch.
            import sys

            sys.modules["kernel"].set_mode(kernel_mode, cache_bytes=cache_bytes)
        return cls(model, upstream, args)

    @staticmethod
    def concatenate_taps(taps):
        """Collapse HC streams at the input of each target layer, in layer order.

        Each value is [batch, sequence, hc, hidden], or already collapsed
        [batch, sequence, hidden]. The result is [batch, sequence, 3*hidden].
        """
        values = []
        for layer in DSparkDrafter.target_layer_ids:
            value = taps[layer]
            if value.ndim == 4:
                value = value.mean(dim=2)
            if value.ndim != 3:
                raise ValueError("Each DSpark tap must be a sequence of hidden rows")
            values.append(value)
        return torch.cat(values, dim=-1)

    def reset(self):
        for block in self.model.mtp:
            block.attn.window_kv_cache.zero_()
        self.seeded = False

    def _main_hidden(self, main_hidden):
        if main_hidden.ndim != 3 or main_hidden.shape[0] != 1 or main_hidden.shape[-1] != self.args.dim * 3:
            raise ValueError("DSpark main hidden must have shape [1, sequence, 3*hidden]")
        return main_hidden.to(device="cpu", dtype=torch.bfloat16)

    @torch.inference_mode()
    def seed(self, main_hidden):
        """Seed each draft attention ring from the complete committed prompt taps."""
        main_hidden = self._main_hidden(main_hidden)
        self.reset()
        first = self.model.mtp[0]
        main_x = first.main_norm(first.main_proj(main_hidden))
        for block in self.model.mtp:
            block.attn(None, 0, main_x)
        self.seeded = True

    def prefill(self, base_taps, position=0):
        if position != 0:
            raise ValueError("DSpark prefill starts at position zero")
        self.seed(base_taps)

    @torch.inference_mode()
    def commit(self, base_taps, position, *, host=False):
        """Publish every committed base tap, including accepted intermediate rows.

        Attention uses a ring only for target KV. Candidate KV is local to the
        joint forward pass and never requires a speculative snapshot.
        """
        if not self.seeded:
            raise RuntimeError("Prefill DSpark before committing target rows")
        base_taps = self._main_hidden(base_taps)
        if type(position) is not int or position < 0 or position + base_taps.shape[1] > self.args.max_seq_len:
            raise ValueError("Committed taps exceed DSpark position capacity")
        first = self.model.mtp[0]
        main_x = first.main_norm(first.main_proj(base_taps))
        rows = []
        for block in self.model.mtp:
            attention = block.attn
            kv = attention.kv_norm(attention.wkv(main_x))
            rd = attention.rope_head_dim
            self.upstream.apply_rotary_emb(kv[..., -rd:], attention.freqs_cis[position : position + kv.shape[1]])
            self.upstream.act_quant(
                kv, self.upstream.fp8_block_size, self.upstream.scale_fmt, self.upstream.scale_dtype, True
            )
            rows.append(kv)
            if self.device is None or host:
                for row in range(kv.shape[1]):
                    attention.window_kv_cache[:, (position + row) % attention.window_size] = kv[:, row]
        if self.device is not None and not host:
            self.device.queue(rows, position)

    def _resident_markov(self, markov):
        """Copy the mmap-backed Markov matrices once. A pass gathers rows from them."""
        import os

        if os.environ.get("QWEN38_DS41_MARKOV_RESIDENT") != "1" or getattr(self, "_markov_resident", False):
            return
        embed = markov.embed.weight.detach().contiguous().clone()
        head = markov.head.weight.detach().contiguous().clone()
        markov.embed.weight.data = embed
        markov.head.weight.data = head
        self._markov_resident = True
        print(
            json.dumps({"event": "markov_resident", "bytes": int(embed.nbytes + head.nbytes)}),
            flush=True,
        )

    def draft(self, input_token, main_hidden, position, *, count=None, head=None, overlap=None):
        """Return up to ``count`` draft ids; ``head`` maps normalized rows to full logits.

        The serial Markov step scores only each row's best candidates. A dense
        Markov product per row reads a 53 MB matrix and costs more than the rest
        of the head.
        """
        count = self.block_size if count is None else count
        last = self.model.mtp[-1]
        self._resident_markov(last.markov_head)
        with _draft_default_dtype(), torch.inference_mode():
            self.last_alts = []
            if self.device is not None:
                rows = self.device.run(
                    int(input_token),
                    position,
                    self.embedding_table,
                    last.attn.freqs_cis,
                    self.args.dspark_noise_token_id,
                    overlap=overlap,
                )
                hidden_confidence = getattr(self.device, "hidden_confidence", None)
            else:
                h, pre_mix = self._blocks(input_token, main_hidden, position)
                collapsed = last.hc_pre(h, pre_mix)
                normalized = last.norm(collapsed)[:, :count]
                logits = head(normalized) if head is not None else last.head(normalized, full_logits=True)
                rows = [logits[0, row, : self.args.vocab_size].topk(MARKOV_CANDIDATES) for row in range(count)]
                # The cards return this share. On the host it is the same projection of the collapsed row.
                weight = last.confidence_head.proj.weight[0, : self.args.dim].float()
                hidden_confidence = (collapsed[0, :count].float() @ weight).tolist()
            token = int(input_token)
            result, alts = [], []
            self.last_confidence = []
            markov = last.markov_head
            import os

            direct = os.environ.get("QWEN38_DS41_MARKOV_DIRECT") == "1"
            if direct and not getattr(self, "_markov_direct_logged", False):
                self._markov_direct_logged = True
                print(json.dumps({"event": "markov_direct"}), flush=True)
            embed_weight = markov.embed.weight
            head_weight = markov.head.weight
            markov_weight = last.confidence_head.proj.weight[0, self.args.dim :].float()
            # The confidence bias was trained against the full model.
            no_markov = os.environ.get("QWEN38_DS41_DRAFT_NO_MARKOV", "").strip() == "1"
            if not getattr(self, "_markov_logged", False):
                print(f"DRAFT_MARKOV {'off' if no_markov else 'on'}", flush=True)
                self._markov_logged = True
            for row in range(count):
                values, candidates = rows[row]
                device_markov = (
                    os.environ.get("QWEN38_DS41_DEVICE_MARKOV") == "1"
                    and self.device is not None
                    and getattr(self.device, "markov_scorer", None) is not None
                    and not getattr(self, "_sampled_request", True)
                    and not no_markov
                )
                if device_markov:
                    # Keep every unsorted per-core/card candidate and its position.
                    embed = embed_weight[token] if direct else markov.embed(torch.tensor([[token]], dtype=torch.long))
                    base = values.float()
                    scores = self.device.score_markov(base, head_weight[candidates], embed)
                else:
                    if direct:
                        # One row of the embedding, then the 256 candidate rows. No token tensor.
                        embed = embed_weight[token]
                        bias = head_weight[candidates] @ embed.float()
                    else:
                        embed = markov.embed(torch.tensor([[token]], dtype=torch.long))
                        bias = torch.nn.functional.linear(embed.float(), head_weight[candidates]).reshape(-1)
                    base = values.float()
                    scores = base if no_markov else base + bias
                order = scores.topk(min(2, scores.numel()))
                best, alt_at = int(order.indices[0]), int(order.indices[-1])
                token = int(candidates[best])
                alts.append(
                    dict(
                        token=token,
                        alt=int(candidates[alt_at]),
                        margin=round(float(order.values[0] - order.values[-1]), 3),
                        rank=int((base > base[best]).sum()),
                    )
                )
                result.append(token)
                if row == count - 1:
                    from .engram_hash_last import notify_last_markov

                    notify_last_markov(self, result)
                if hidden_confidence is not None:
                    markov_share = float(embed.float().reshape(-1) @ markov_weight)
                    self.last_confidence.append(hidden_confidence[row] + markov_share)
            self.last_alts = alts
        return result

    @torch.inference_mode()
    def _blocks(self, input_ids, main_hidden, position):
        """Run the three joint blocks; return the stream before the head."""
        if not self.seeded:
            raise RuntimeError("Seed DSpark with prompt taps before drafting")
        if type(position) is not int or position <= 0 or position + self.block_size >= self.args.max_seq_len:
            raise ValueError("DSpark draft position is outside its RoPE capacity")
        main_hidden = self._main_hidden(main_hidden)
        if main_hidden.shape[1] != 1:
            raise ValueError("Drafting requires exactly one committed target tap")
        input_ids = torch.as_tensor(input_ids, device="cpu", dtype=torch.long).reshape(-1)
        if input_ids.shape != (1,):
            raise ValueError("DSpark drafting currently supports one sequence")
        with _draft_default_dtype():
            h, main_x = self.model.mtp[0].forward_embed(main_hidden, input_ids)
            pre_mix = self.upstream.make_identity_pre_mix(h, self.args.hc_mult)
            for block in self.model.mtp:
                h, pre_mix = block(h, position, pre_mix, main_x)
        return h, pre_mix

    @torch.inference_mode()
    def draft_with_logits(self, input_ids, main_hidden, position):
        """Return seed plus five candidates, biased logits, and confidence logits.

        ``position`` is the absolute position of the one committed target tap.
        The five draft rows occupy positions ``position+1`` through ``+5``.
        Only committed target rows enter the draft rings, so rejected candidate
        rows need no rollback here.
        """
        h, pre_mix = self._blocks(input_ids, main_hidden, position)
        input_ids = torch.as_tensor(input_ids, device="cpu", dtype=torch.long).reshape(-1)
        with _draft_default_dtype():
            return self.model.mtp[-1].forward_head(h, pre_mix, input_ids)
