"""A GPT whose design choices are all config switches, so each one can be tested on its own."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4097
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 8
    d_model: int = 256
    dropout: float = 0.0
    pos: str = "learned"          # learned | rope
    norm: str = "layernorm"       # layernorm | rmsnorm
    mlp: str = "gelu"             # gelu | swiglu
    qk_norm: bool = False
    attn: str = "manual"          # manual | sdpa
    tie_embeddings: bool = True
    rope_base: float = 10000.0
    kernels: str = "simple"       # simple | fast  (same maths; fast uses fewer GPU kernels)

    def __post_init__(self):
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2 and self.pos == "rope":
            raise ValueError("RoPE needs an even head size")
        for name, allowed in (("pos", ("learned", "rope")), ("norm", ("layernorm", "rmsnorm")),
                              ("mlp", ("gelu", "swiglu")), ("attn", ("manual", "sdpa")),
                              ("kernels", ("simple", "fast"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def swiglu_hidden(self) -> int:
        return int(round(8 * self.d_model / 3 / 32)) * 32


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, fast: bool = False):
        super().__init__()
        self.eps = eps
        self.fast = fast
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        if self.fast:  # PyTorch's own RMSNorm: one fused operation instead of six
            # The weight must match the input's dtype, or PyTorch falls back to the unfused version.
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def make_norm(kind: str, dim: int, fast: bool = False) -> nn.Module:
    return RMSNorm(dim, fast=fast) if kind == "rmsnorm" else nn.LayerNorm(dim, bias=False)


def rope_tables(head_dim: int, length: int, base: float):
    inv = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    ang = torch.outer(torch.arange(length, dtype=torch.float32), inv)  # (T, D/2)
    return ang.cos(), ang.sin()


def apply_rope_complex(x, cis):
    """Same rotation as apply_rope, done as one complex multiplication per pair: (a + ib)(cos + i sin)."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * cis).flatten(-2).type_as(x)


def apply_rope(x, cos, sin):
    """Rotate each pair (x[2i], x[2i+1]) by its position angle. x: (B, H, T, D)."""
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.type_as(x)


class KVCache:
    def __init__(self, n_layer: int):
        self.k: list = [None] * n_layer
        self.v: list = [None] * n_layer

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[2]


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        fast = cfg.kernels == "fast"
        self.q_norm = RMSNorm(cfg.head_dim, fast=fast) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, fast=fast) if cfg.qk_norm else None
        self.drop = nn.Dropout(cfg.dropout)
        self.capture = False      # set True to keep attention weights for analysis
        self.last_att = None

    def forward(self, x, rope=None, cache: KVCache | None = None, layer: int = 0):
        B, T, C = x.shape
        H, D = self.cfg.n_head, self.cfg.head_dim
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v))
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            if len(rope) == 1:
                q, k = apply_rope_complex(q, rope[0]), apply_rope_complex(k, rope[0])
            else:
                cos, sin = rope
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache.k[layer] is not None:
                k = torch.cat((cache.k[layer], k), dim=2)
                v = torch.cat((cache.v[layer], v), dim=2)
            cache.k[layer], cache.v[layer] = k, v
        Tk = k.shape[2]
        p = self.cfg.dropout if self.training else 0.0

        if self.cfg.attn == "sdpa" and not self.capture:
            if T == Tk:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
            else:
                mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
            mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)
            att = att.masked_fill(~mask, float("-inf"))
            att = F.softmax(att.float(), dim=-1).type_as(q)
            if self.capture:
                self.last_att = att.detach()
            y = self.drop(att) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.kind = cfg.mlp
        if cfg.mlp == "swiglu":
            h = cfg.swiglu_hidden
            self.gate = nn.Linear(cfg.d_model, h, bias=False)
            self.up = nn.Linear(cfg.d_model, h, bias=False)
            self.down = nn.Linear(h, cfg.d_model, bias=False)
        else:
            self.up = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
            self.down = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if self.kind == "swiglu":
            return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))
        return self.drop(self.down(F.gelu(self.up(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        fast = cfg.kernels == "fast"
        self.n1 = make_norm(cfg.norm, cfg.d_model, fast)
        self.attn = Attention(cfg)
        self.n2 = make_norm(cfg.norm, cfg.d_model, fast)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None, cache=None, layer=0):
        x = x + self.attn(self.n1(x), rope, cache, layer)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.block_size, cfg.d_model) if cfg.pos == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = make_norm(cfg.norm, cfg.d_model, cfg.kernels == "fast")
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok.weight
        if cfg.pos == "rope":
            cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
            self.register_buffer("rope_cis", torch.polar(torch.ones_like(cos), torch.atan2(sin, cos)),
                                 persistent=False)
        self.apply(self._init)
        scale = 0.02 / math.sqrt(2 * cfg.n_layer)
        for b in self.blocks:
            nn.init.normal_(b.attn.proj.weight, 0.0, scale)
            nn.init.normal_(b.mlp.down.weight, 0.0, scale)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    # ---------- parameter counts ----------
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied weights are counted once

    def num_nonembedding(self) -> int:
        n = self.num_params() - self.tok.weight.numel()
        if self.pos is not None:
            n -= self.pos.weight.numel()
        if not self.cfg.tie_embeddings:
            n -= self.head.weight.numel()
        return n

    # ---------- forward ----------
    def forward(self, idx, targets=None, cache: KVCache | None = None, reduction: str = "mean"):
        B, T = idx.shape
        start = cache.length if cache is not None else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"Sequence of {start + T} tokens exceeds block_size {self.cfg.block_size}")
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(start, start + T, device=idx.device))
        rope = None
        if self.cfg.pos == "rope":
            if self.cfg.kernels == "fast":
                rope = (self.rope_cis[start:start + T],)
            else:
                rope = (self.rope_cos[start:start + T], self.rope_sin[start:start + T])
        x = self.drop(x)
        for i, b in enumerate(self.blocks):
            x = b(x, rope, cache, i)
        x = self.norm(x)
        if targets is None:
            return self.head(x), None
        logits = self.head(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), reduction=reduction)
        return logits, loss

    # ---------- generation ----------
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.8, top_k: int | None = 50,
                 top_p: float | None = None, seed: int | None = None, use_cache: bool = True,
                 stop_id: int | None = None):
        """Sample new tokens. With temperature 0 it picks the most likely token (greedy)."""
        self.eval()
        g = None
        if seed is not None:
            g = torch.Generator(device=idx.device).manual_seed(seed)
        bs = self.cfg.block_size
        cache = KVCache(self.cfg.n_layer) if use_cache else None
        pending = idx[:, -bs:]
        for _ in range(max_new_tokens):
            if cache is not None and cache.length + pending.shape[1] <= bs:
                logits, _ = self(pending, cache=cache)
            else:
                # Once the window is full, the oldest token must drop out every step, which a cache cannot do.
                # Recompute on the last bs tokens, exactly as the uncached path does.
                cache = None
                logits, _ = self(idx[:, -bs:])
            logits = logits[:, -1, :].float()
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                if top_p is not None and top_p < 1.0:
                    sp, si = probs.sort(-1, descending=True)
                    drop = sp.cumsum(-1) - sp > top_p
                    sp = sp.masked_fill(drop, 0.0)
                    probs = torch.zeros_like(probs).scatter(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1, generator=g)
            idx = torch.cat((idx, nxt), dim=1)
            pending = nxt
            if stop_id is not None and bool((nxt == stop_id).all()):
                break
        return idx

    def config_dict(self) -> dict:
        return asdict(self.cfg)
