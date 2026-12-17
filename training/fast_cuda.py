"""Zero-overhead CUDA Graph FP16/BF16 & fast CPU inference engine for Pawnstar PolicyValue models.

Eliminates ~160-240 per-eval Python/CUDA kernel launch overheads by rewriting
PolicyValue blocks with F.scaled_dot_product_attention and capturing bucketed
CUDA Graphs with single-DMA packed pinned-memory H2D/D2H transfers and event sync.

Safe for serving (zero training.rl imports).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _FastBlock(nn.Module):
    def __init__(self, src: nn.TransformerEncoderLayer, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.heads = src.self_attn.num_heads
        self.dim = src.self_attn.embed_dim
        self.head_dim = self.dim // self.heads
        self.eps = src.norm1.eps
        self.norm1_w = nn.Parameter(src.norm1.weight.detach().to(dtype))
        self.norm1_b = nn.Parameter(src.norm1.bias.detach().to(dtype))
        self.qkv_w = nn.Parameter(src.self_attn.in_proj_weight.detach().to(dtype))
        self.qkv_b = nn.Parameter(src.self_attn.in_proj_bias.detach().to(dtype))
        self.out_w = nn.Parameter(src.self_attn.out_proj.weight.detach().to(dtype))
        self.out_b = nn.Parameter(src.self_attn.out_proj.bias.detach().to(dtype))
        self.norm2_w = nn.Parameter(src.norm2.weight.detach().to(dtype))
        self.norm2_b = nn.Parameter(src.norm2.bias.detach().to(dtype))
        self.fc1_w = nn.Parameter(src.linear1.weight.detach().to(dtype))
        self.fc1_b = nn.Parameter(src.linear1.bias.detach().to(dtype))
        self.fc2_w = nn.Parameter(src.linear2.weight.detach().to(dtype))
        self.fc2_b = nn.Parameter(src.linear2.bias.detach().to(dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.layer_norm(x, (self.dim,), self.norm1_w, self.norm1_b, self.eps)
        qkv = F.linear(z, self.qkv_w, self.qkv_b)
        bsz, seq, _ = qkv.shape
        q, k, v = qkv.view(bsz, seq, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + F.linear(y.transpose(1, 2).reshape(bsz, seq, self.dim), self.out_w, self.out_b)
        z = F.layer_norm(x, (self.dim,), self.norm2_w, self.norm2_b, self.eps)
        return x + F.linear(F.gelu(F.linear(z, self.fc1_w, self.fc1_b)), self.fc2_w, self.fc2_b)


class FastPolicyValue(nn.Module):
    """Exact FP16/BF16/FP32 rewrite of PolicyValue with zero autocast/nested-tensor overhead."""

    def __init__(self, src: nn.Module, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.dim = src.config.width
        self.eps = src.norm.eps
        self.token_w = nn.Parameter(src.token.weight.detach().to(dtype))
        self.pos = nn.Parameter(src.position.detach().to(dtype))
        self.blocks = nn.ModuleList([_FastBlock(b, dtype=dtype) for b in src.blocks])
        self.norm_w = nn.Parameter(src.norm.weight.detach().to(dtype))
        self.norm_b = nn.Parameter(src.norm.bias.detach().to(dtype))
        # Fuse policy (1968) + value (1) heads into a single 1969-output linear projection
        # so both heads compute in one GEMM and transfer in one contiguous D2H memcpy.
        head_w = torch.cat([src.policy.weight.detach(), src.value.weight.detach()], dim=0).to(dtype)
        head_b = torch.cat([src.policy.bias.detach(), src.value.bias.detach()], dim=0).to(dtype)
        self.head_w = nn.Parameter(head_w)
        self.head_b = nn.Parameter(head_b)

    def forward_packed(self, tokens: torch.Tensor) -> torch.Tensor:
        x = F.embedding(tokens, self.token_w) + self.pos
        for block in self.blocks:
            x = block(x)
        x = F.layer_norm(x, (self.dim,), self.norm_w, self.norm_b, self.eps).mean(dim=1)
        out = F.linear(x, self.head_w, self.head_b)
        return out if out.dtype == torch.float32 else out.float()

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_packed(tokens)
        return out[:, :1968], out[:, 1968]


class FastPolicyValueBF16(FastPolicyValue):
    """Backwards-compatible BF16 FastPolicyValue."""

    def __init__(self, src: nn.Module):
        super().__init__(src, dtype=torch.bfloat16)


class _CapturedGraph:
    def __init__(self, fast_model: FastPolicyValue, batch_size: int, device: torch.device):
        self.bs = batch_size
        self.device = device
        # Transfer 69-token rows as uint8 (8x smaller H2D DMA than int64); cast to int64 inside captured GPU graph.
        self.static_x = torch.ones((batch_size, 69), dtype=torch.uint8, device=device)
        self.host_x = torch.ones((batch_size, 69), dtype=torch.uint8, pin_memory=True)
        self.host_out = torch.empty((batch_size, 1969), dtype=torch.float32, pin_memory=True)
        self._host_x_np = self.host_x.numpy()
        self._host_out_np = self.host_out.numpy()
        self._done_event = torch.cuda.Event()

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                self.static_out = fast_model.forward_packed(self.static_x.long())
        torch.cuda.current_stream(device=device).wait_stream(stream)
        torch.cuda.synchronize(device=device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            self.static_out = fast_model.forward_packed(self.static_x.long())
        torch.cuda.synchronize(device=device)

    def run(self, tokens_np: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        self._host_x_np[:n] = tokens_np[:n]
        # Rows are independent and unused slots in static_x already hold valid token IDs (>=1),
        # so we only H2D-copy the active prefix [:n].
        self.static_x[:n].copy_(self.host_x[:n], non_blocking=True)
        self.graph.replay()
        self.host_out[:n].copy_(self.static_out[:n], non_blocking=True)
        self._done_event.record()
        self._done_event.synchronize()
        out = self._host_out_np[:n].copy()
        return out[:, :1968], out[:, 1968]


class CudaGraphEngine:
    """Bucketed CUDA Graph executor for arbitrary batch sizes (lazy capture per bucket)."""

    DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)

    def __init__(
        self,
        src_model: nn.Module,
        device: str | torch.device = "cuda",
        buckets=None,
        prewarm=(1,),
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CudaGraphEngine requires a CUDA device")
        self.dtype = dtype
        self.fast_model = FastPolicyValue(src_model, dtype=dtype).to(self.device).eval().requires_grad_(False)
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
        arr = tokens_np if (isinstance(tokens_np, np.ndarray) and tokens_np.dtype == np.uint8) else np.asarray(tokens_np, dtype=np.uint8)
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
