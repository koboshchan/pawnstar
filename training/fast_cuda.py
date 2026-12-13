"""Zero-overhead CUDA Graph BF16 inference engine for Pawnstar PolicyValue models.

Eliminates ~160-240 per-eval Python/CUDA kernel launch overheads by rewriting
PolicyValue blocks with F.scaled_dot_product_attention and capturing bucketed
CUDA Graphs with pinned-memory H2D/D2H transfers.

Safe for serving (zero training.rl imports).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _FastBlockBF16(nn.Module):
    def __init__(self, src: nn.TransformerEncoderLayer):
        super().__init__()
        self.heads = src.self_attn.num_heads
        self.dim = src.self_attn.embed_dim
        self.head_dim = self.dim // self.heads
        self.eps = src.norm1.eps
        self.norm1_w = nn.Parameter(src.norm1.weight.detach().to(torch.bfloat16))
        self.norm1_b = nn.Parameter(src.norm1.bias.detach().to(torch.bfloat16))
        self.qkv_w = nn.Parameter(src.self_attn.in_proj_weight.detach().to(torch.bfloat16))
        self.qkv_b = nn.Parameter(src.self_attn.in_proj_bias.detach().to(torch.bfloat16))
        self.out_w = nn.Parameter(src.self_attn.out_proj.weight.detach().to(torch.bfloat16))
        self.out_b = nn.Parameter(src.self_attn.out_proj.bias.detach().to(torch.bfloat16))
        self.norm2_w = nn.Parameter(src.norm2.weight.detach().to(torch.bfloat16))
        self.norm2_b = nn.Parameter(src.norm2.bias.detach().to(torch.bfloat16))
        self.fc1_w = nn.Parameter(src.linear1.weight.detach().to(torch.bfloat16))
        self.fc1_b = nn.Parameter(src.linear1.bias.detach().to(torch.bfloat16))
        self.fc2_w = nn.Parameter(src.linear2.weight.detach().to(torch.bfloat16))
        self.fc2_b = nn.Parameter(src.linear2.bias.detach().to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.layer_norm(x, (self.dim,), self.norm1_w, self.norm1_b, self.eps)
        qkv = F.linear(z, self.qkv_w, self.qkv_b)
        bsz, seq, _ = qkv.shape
        q, k, v = qkv.view(bsz, seq, 3, self.heads, self.head_dim).unbind(dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + F.linear(y.transpose(1, 2).reshape(bsz, seq, self.dim), self.out_w, self.out_b)
        z = F.layer_norm(x, (self.dim,), self.norm2_w, self.norm2_b, self.eps)
        return x + F.linear(F.gelu(F.linear(z, self.fc1_w, self.fc1_b)), self.fc2_w, self.fc2_b)


class FastPolicyValueBF16(nn.Module):
    """Exact BF16 rewrite of PolicyValue with zero autocast/nested-tensor dispatch overhead."""

    def __init__(self, src: nn.Module):
        super().__init__()
        self.dim = src.config.width
        self.eps = src.norm.eps
        self.token_w = nn.Parameter(src.token.weight.detach().to(torch.bfloat16))
        self.pos = nn.Parameter(src.position.detach().to(torch.bfloat16))
        self.blocks = nn.ModuleList([_FastBlockBF16(b) for b in src.blocks])
        self.norm_w = nn.Parameter(src.norm.weight.detach().to(torch.bfloat16))
        self.norm_b = nn.Parameter(src.norm.bias.detach().to(torch.bfloat16))
        self.pol_w = nn.Parameter(src.policy.weight.detach().to(torch.bfloat16))
        self.pol_b = nn.Parameter(src.policy.bias.detach().to(torch.bfloat16))
        self.val_w = nn.Parameter(src.value.weight.detach().to(torch.bfloat16))
        self.val_b = nn.Parameter(src.value.bias.detach().to(torch.bfloat16))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.embedding(tokens, self.token_w) + self.pos
        for block in self.blocks:
            x = block(x)
        x = F.layer_norm(x, (self.dim,), self.norm_w, self.norm_b, self.eps).mean(dim=1)
        logits = F.linear(x, self.pol_w, self.pol_b).float()
        value_logits = F.linear(x, self.val_w, self.val_b).squeeze(-1).float()
        return logits, value_logits


class _CapturedGraph:
    def __init__(self, fast_model: nn.Module, batch_size: int, device: torch.device):
        self.bs = batch_size
        self.static_x = torch.ones((batch_size, 69), dtype=torch.long, device=device)
        self.host_x = torch.empty((batch_size, 69), dtype=torch.long, pin_memory=True)
        self.host_pol = torch.empty((batch_size, 1968), dtype=torch.float32, pin_memory=True)
        self.host_val = torch.empty((batch_size,), dtype=torch.float32, pin_memory=True)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                self.static_pol, self.static_val = fast_model(self.static_x)
        torch.cuda.current_stream(device=device).wait_stream(stream)
        torch.cuda.synchronize(device=device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            self.static_pol, self.static_val = fast_model(self.static_x)
        torch.cuda.synchronize(device=device)

    def run(self, tokens_np: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        self.host_x[:n].copy_(torch.from_numpy(tokens_np[:n]))
        if n < self.bs:
            self.host_x[n:self.bs].fill_(1)
        self.static_x.copy_(self.host_x, non_blocking=True)
        self.graph.replay()
        self.host_pol[:n].copy_(self.static_pol[:n], non_blocking=True)
        self.host_val[:n].copy_(self.static_val[:n], non_blocking=True)
        torch.cuda.synchronize()
        return self.host_pol[:n].numpy().copy(), self.host_val[:n].numpy().copy()


class CudaGraphEngine:
    """Bucketed CUDA Graph executor for arbitrary batch sizes (lazy capture per bucket)."""

    DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)

    def __init__(self, src_model: nn.Module, device: str | torch.device = "cuda", buckets=None, prewarm=(1,)):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CudaGraphEngine requires a CUDA device")
        self.fast_model = FastPolicyValueBF16(src_model).to(self.device).eval().requires_grad_(False)
        self.buckets = tuple(sorted(buckets or self.DEFAULT_BUCKETS))
        self.max_bucket = self.buckets[-1]
        self._graphs: dict[int, _CapturedGraph] = {}
        for b in prewarm:
            if b in self.buckets:
                self._get_graph(b)

    def _pick_bucket(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        return self.max_bucket

    def _get_graph(self, bucket: int) -> _CapturedGraph:
        g = self._graphs.get(bucket)
        if g is None:
            g = _CapturedGraph(self.fast_model, bucket, self.device)
            self._graphs[bucket] = g
        return g

    def evaluate_tokens(self, tokens_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate int64/uint8 token array of shape (N, 69) -> (policy_logits [N,1968], value_logits [N])."""
        arr = np.asarray(tokens_np, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        total = len(arr)
        if total == 0:
            return np.empty((0, 1968), dtype=np.float32), np.empty((0,), dtype=np.float32)
        if total <= self.max_bucket:
            g = self._get_graph(self._pick_bucket(total))
            return g.run(arr, total)

        pol_chunks, val_chunks = [], []
        for start in range(0, total, self.max_bucket):
            sub = arr[start:start + self.max_bucket]
            g = self._get_graph(self._pick_bucket(len(sub)))
            p, v = g.run(sub, len(sub))
            pol_chunks.append(p)
            val_chunks.append(v)
        return np.concatenate(pol_chunks, axis=0), np.concatenate(val_chunks, axis=0)
