"""Shared attention components (GaussianBias, QXXAttention, Attention) used by the SpectralFormer variants."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianBias(nn.Module):
    """Learnable Gaussian positional bias for self-attention."""

    def __init__(
        self,
        num_heads: int,
        max_len: int,
        cls_token: bool = True,
        init_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if max_len <= 0:
            raise ValueError("max_len must be positive")
        self.num_heads = num_heads
        self.max_len = max_len
        self.cls_token = cls_token

        init = math.log(math.expm1(max(init_sigma, 1e-3)))
        self.log_sigma = nn.Parameter(torch.full((num_heads,), init))

        positions = torch.arange(max_len, dtype=torch.float32)
        dist2 = (positions.unsqueeze(0) - positions.unsqueeze(1)).pow(2)
        self.register_buffer("dist2", dist2, persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        """Return a (num_heads, seq_len, seq_len) additive bias tensor."""
        if seq_len > self.max_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds max_len ({self.max_len})"
            )
        n = seq_len - 1 if self.cls_token else seq_len
        dist2 = self.dist2[:n, :n]

        sigma = F.softplus(self.log_sigma) + 1e-4
        bias = -dist2.unsqueeze(0) / (2.0 * sigma.view(-1, 1, 1).pow(2))

        if self.cls_token:
            out = bias.new_zeros((self.num_heads, seq_len, seq_len))
            out[:, 1:, 1:] = bias
            return out
        return bias


class QXXAttention(nn.Module):
    """Lightweight multi-head self-attention -- "QXX" variant that only projects the query."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads "
                f"({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass."""
        if x.dim() != 3:
            raise ValueError(f"Expected (B, L, D) input, got {tuple(x.shape)}")
        B, L, D = x.shape
        if D != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {D}")

        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(x).reshape(B, L, H, Dh).transpose(1, 2)
        kv = x.reshape(B, L, H, Dh).transpose(1, 2)

        attn = torch.matmul(q, kv.transpose(-2, -1)) * self.scale
        if bias is not None:
            if bias.shape != (H, L, L):
                raise ValueError(
                    f"bias has shape {tuple(bias.shape)}, expected "
                    f"({H}, {L}, {L})"
                )
            attn = attn + bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, kv)
        out = out.transpose(1, 2).reshape(B, L, D)
        out = self.out_proj(out)
        out = self.proj_drop(out)
        return out



class Attention(nn.Module):
    """Standard multi-head self-attention with optional positional bias."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads "
                f"({num_heads})"
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass."""
        if x.dim() != 3:
            raise ValueError(f"Expected (B, L, D) input, got {tuple(x.shape)}")

        B, L, D = x.shape

        if D != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {D}")

        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(x).reshape(B, L, H, Dh).transpose(1, 2)
        k = self.k_proj(x).reshape(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(x).reshape(B, L, H, Dh).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if bias is not None:
            if bias.shape != (H, L, L):
                raise ValueError(
                    f"bias has shape {tuple(bias.shape)}, expected "
                    f"({H}, {L}, {L})"
                )
            attn = attn + bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, L, D)

        out = self.out_proj(out)
        out = self.proj_drop(out)

        return out