"""Continuous Spatiotemporal Transformer (CST), a compact re-implementation.

Inputs: scalar weather features (one token each) and continuous coordinates (lat, lon, time)
that become one extra "position token" through a Fourier encoding. A Transformer encoder mixes
the tokens; a Transformer decoder with one learned query per target (T2M, PRECTOTCORR) reads
the encoder output. Coordinates enter the graph differentiably so a Sobolev loss can penalise
derivatives of the output with respect to them.
Attention is written out with need_weights=True so double backward works (needed for order 2).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelCfg

# time periods in days: year, half-year, day, half-day
TIME_PERIODS_DAYS = (366.0, 183.0, 1.0, 0.5)


class FourierEncoding(nn.Module):
    """coords (B, 3) = lat/10, lon/10, days -> sin/cos features."""

    def __init__(self, n_freq: int):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq))
        self.register_buffer("periods", torch.tensor(TIME_PERIODS_DAYS))
        self.out_dim = 2 * 2 * n_freq + 2 * len(TIME_PERIODS_DAYS) + 2

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        ll = coords[:, :2].unsqueeze(-1) * self.freqs  # (B, 2, n_freq)
        t = 2 * math.pi * coords[:, 2:3] / self.periods  # (B, n_periods)
        return torch.cat([ll.sin().flatten(1), ll.cos().flatten(1), t.sin(), t.cos(),
                          coords[:, :2]], dim=1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, d_ff: int, cross: bool):
        super().__init__()
        self.n1, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = cross
        if cross:
            self.n2 = nn.LayerNorm(d)
            self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.self_attn(h, h, h, need_weights=True)[0]
        if self.cross:
            h = self.n2(x)
            x = x + self.cross_attn(h, memory, memory, need_weights=True)[0]
        return x + self.ff(self.n3(x))


class CST(nn.Module):
    def __init__(self, n_features: int, n_targets: int = 2, cfg: ModelCfg | None = None):
        super().__init__()
        cfg = cfg or ModelCfg()
        d = cfg.d_model
        self.fourier = FourierEncoding(cfg.n_freq)
        self.pos_proj = nn.Sequential(nn.Linear(self.fourier.out_dim, d), nn.GELU(),
                                      nn.Linear(d, d))
        # per-feature token: x_i * w_i + b_i
        self.tok_w = nn.Parameter(torch.randn(n_features, d) * 0.1)
        self.tok_b = nn.Parameter(torch.zeros(n_features, d))
        self.encoder = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.d_ff, cross=False) for _ in range(cfg.n_layers))
        self.queries = nn.Parameter(torch.randn(n_targets, d) * 0.1)
        self.decoder = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.d_ff, cross=True) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """x (B, F) standardised features; coords (B, 3). Returns (B, n_targets), standardised."""
        feat_tokens = x.unsqueeze(-1) * self.tok_w + self.tok_b  # (B, F, d)
        pos = self.pos_proj(self.fourier(coords)).unsqueeze(1)  # (B, 1, d)
        mem = torch.cat([feat_tokens, pos], dim=1)
        for blk in self.encoder:
            mem = blk(mem)
        q = self.queries.unsqueeze(0).expand(x.shape[0], -1, -1) + pos
        for blk in self.decoder:
            q = blk(q, mem)
        return self.head(self.norm(q)).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
