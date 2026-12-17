"""Bidirectional, pre-normalized policy/value encoder."""
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    width: int = 384
    layers: int = 6
    heads: int = 6
    dropout: float = 0.0

CONFIGS = {
    "small": Config(384, 6, 6),
    "medium": Config(640, 10, 10),
    "large": Config(896, 16, 14),
}

class PolicyValue(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(25, config.width)
        self.position = nn.Parameter(torch.randn(69, config.width) * .02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(config.width, config.heads,
                dim_feedforward=4*config.width, dropout=config.dropout,
                activation="gelu", batch_first=True, norm_first=True)
            for _ in range(config.layers)])
        self.norm = nn.LayerNorm(config.width)
        self.policy = nn.Linear(config.width, 1968)
        self.value = nn.Linear(config.width, 1)

    def forward(self, tokens):
        x = self.token(tokens.long()) + self.position
        heads = self.config.heads
        width = self.config.width
        head_dim = width // heads
        drop_p = self.config.dropout if self.training else 0.0
        for b in self.blocks:
            z = b.norm1(x)
            qkv = F.linear(z, b.self_attn.in_proj_weight, b.self_attn.in_proj_bias)
            bsz, seq, _ = qkv.shape
            q, k, v = qkv.view(bsz, seq, 3, heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
            attn = attn.transpose(1, 2).reshape(bsz, seq, width)
            out = F.linear(attn, b.self_attn.out_proj.weight, b.self_attn.out_proj.bias)
            x = x + (F.dropout(out, drop_p, True) if drop_p else out)
            z = b.norm2(x)
            ff = F.gelu(F.linear(z, b.linear1.weight, b.linear1.bias))
            if drop_p:
                ff = F.dropout(ff, drop_p, True)
            ff = F.linear(ff, b.linear2.weight, b.linear2.bias)
            x = x + (F.dropout(ff, drop_p, True) if drop_p else ff)
        x = self.norm(x).mean(dim=1)
        return self.policy(x), self.value(x).squeeze(-1)


def build_adamw(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.05,
    betas: tuple[float, float] = (0.9, 0.999),
    decouple_wd: bool = True,
    ref_opt_state: dict | None = None,
) -> torch.optim.AdamW:
    """Build AdamW with decoupled weight decay (0 WD on LayerNorm, biases, and embeddings)
    and automatic CUDA kernel fusion. Use `load_adamw_state` to restore legacy 1-group or
    2-group optimizer states while preserving all exp_avg / exp_avg_sq moments.
    """
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    legacy_single_group = (
        ref_opt_state is not None
        and len(ref_opt_state.get("param_groups", ())) == 1
    )
    if legacy_single_group or not decouple_wd or weight_decay <= 0.0:
        groups = [{"params": [p for _, p in params], "weight_decay": weight_decay}]
    else:
        decay, no_decay = [], []
        for name, p in params:
            if p.ndim >= 2 and name not in ("token.weight", "position"):
                decay.append(p)
            else:
                no_decay.append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
    use_fused = bool(params) and all(p.is_cuda and p.dtype == torch.float32 for _, p in params)
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)


def load_adamw_state(
    optimizer: torch.optim.AdamW,
    model: nn.Module,
    opt_state: dict | None,
    weight_decay: float,
) -> None:
    """Restore AdamW state_dict across 1-group -> 2-group (decoupled WD) upgrades and CPU/CUDA
    `fused` transitions without losing any parameter's exp_avg / exp_avg_sq / step moments.
    """
    if opt_state is None:
        return
    saved_groups = opt_state.get("param_groups", ())
    saved_state = opt_state.get("state", {})
    target_fused = bool(optimizer.param_groups and optimizer.param_groups[0].get("fused", False))
    params = [p for _, p in model.named_parameters() if p.requires_grad]

    if len(saved_groups) == 1 and len(optimizer.param_groups) == 2:
        legacy_ids = saved_groups[0].get("params", ())
        if len(legacy_ids) == len(params):
            optimizer.state.clear()
            for pid, p in zip(legacy_ids, params):
                st = saved_state.get(pid)
                if st is None and isinstance(pid, int):
                    st = saved_state.get(str(pid))
                if not st or ("exp_avg" in st and st["exp_avg"].shape != p.shape):
                    continue
                new_st = {}
                for k, v in st.items():
                    if torch.is_tensor(v):
                        if k == "step":
                            new_st[k] = (
                                v.to(device=p.device, dtype=torch.float32)
                                if target_fused
                                else v.to(device="cpu", dtype=torch.float32)
                            )
                        else:
                            new_st[k] = v.to(device=p.device, dtype=p.dtype)
                    else:
                        new_st[k] = v
                optimizer.state[p] = new_st
            optimizer.param_groups[0]["weight_decay"] = float(weight_decay)
            optimizer.param_groups[1]["weight_decay"] = 0.0
            return

    optimizer.load_state_dict(opt_state)
    if len(optimizer.param_groups) == 2:
        optimizer.param_groups[0]["weight_decay"] = float(weight_decay)
        optimizer.param_groups[1]["weight_decay"] = 0.0
    elif len(optimizer.param_groups) == 1:
        optimizer.param_groups[0]["weight_decay"] = float(weight_decay)
    for pg in optimizer.param_groups:
        pg["fused"] = target_fused
        for p in pg["params"]:
            st = optimizer.state.get(p)
            if st and "step" in st and torch.is_tensor(st["step"]):
                st["step"] = (
                    st["step"].to(device=p.device, dtype=torch.float32)
                    if target_fused
                    else st["step"].to(device="cpu", dtype=torch.float32)
                )
