"""Patch-wise SpectralFormer model with Group-wise Spectral Embedding (GSE) and Cross-layer Adaptive Fusion (CAF)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models._attention import GaussianBias, Attention

class GroupSpectralEmbedding(nn.Module):
    """Embeds groups of neighbouring spectral bands jointly (GSE), optionally falling back to per-band linear embedding."""

    def __init__(
        self,
        bands: int,
        embed_dim: int,
        patch_size: Optional[int] = None,
        group_size: int = 3,
        stride: int = 1,
        use_gse: bool = True,
    ) -> None:
        super().__init__()
        self.bands = bands
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.group_size = group_size if use_gse else 1
        self.stride = stride if use_gse else 1
        self.use_gse = use_gse

        if self.bands < self.group_size:
            raise ValueError(
                f"bands ({bands}) must be >= group_size ({self.group_size})"
            )

        if use_gse:
            if patch_size is None:
                self.proj = nn.Linear(self.group_size, embed_dim)
            else:
                self.proj = nn.Linear(
                    patch_size * patch_size * self.group_size,
                    embed_dim,
                )
            self.num_tokens = (self.bands - self.group_size) // self.stride + 1
        else:
            self.num_tokens = self.bands
            if patch_size is None:
                self.per_band_weight = nn.Parameter(torch.empty(bands, embed_dim))
            else:
                self.per_band_weight = nn.Parameter(
                    torch.empty(bands, patch_size * patch_size, embed_dim)
                )
            self.per_band_bias = nn.Parameter(torch.zeros(bands, embed_dim))
            nn.init.trunc_normal_(self.per_band_weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.patch_size is None:
            if x.dim() != 2:
                raise ValueError(
                    "Per-pixel GSE expects (B, bands) input, "
                    f"got shape {tuple(x.shape)}"
                )
            B, bands = x.shape
            if bands != self.bands:
                raise ValueError(f"Expected {self.bands} bands, got {bands}")
            if self.use_gse:
                groups = x.unfold(dimension=1, size=self.group_size, step=self.stride)
                return self.proj(groups)
            return x.unsqueeze(-1) * self.per_band_weight + self.per_band_bias
        else:
            if x.dim() != 4:
                raise ValueError(
                    "Expected (B, patch_size, patch_size, bands) input, "
                    f"got shape {tuple(x.shape)}"
                )
            B, H, W, bands = x.shape
            if H != self.patch_size or W != self.patch_size:
                raise ValueError(
                    f"Expected spatial patch ({self.patch_size}, {self.patch_size}), "
                    f"got ({H}, {W})"
                )
            if bands != self.bands:
                raise ValueError(f"Expected {self.bands} bands, got {bands}")
            if self.use_gse:
                groups = x.unfold(dimension=3, size=self.group_size, step=self.stride)
                groups = groups.permute(0, 3, 1, 2, 4).reshape(B, self.num_tokens, -1)
                return self.proj(groups)
            x_flat = x.permute(0, 3, 1, 2).reshape(B, bands, -1)
            return torch.einsum("btn,tnd->btd", x_flat, self.per_band_weight) + self.per_band_bias

class TransformerBlock(nn.Module):
    """Standard pre-norm Transformer encoder block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = Attention(
            embed_dim,
            num_heads,
            attn_dropout=attn_dropout,
            proj_dropout= dropout,
        )
        self.drop1 = nn.Dropout(attn_dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if attn_bias is not None:
            B = x.size(0)
            mask = attn_bias.repeat(B, 1, 1).to(dtype=h.dtype)
        else:
            mask = None
        x = x + self.drop1(self.attn(self.norm1(x), bias=attn_bias))
        x = x + self.mlp(self.norm2(x))
        return x


class SpectralFormerPatchwise(nn.Module):
    """Spatial-Spectral SpectralFormer that unfolds the spatial patch into spectral tokens processed with GSE, CAF, and a Transformer encoder."""

    def __init__(
        self,
        bands: int,
        num_classes: int,
        patch_size: int = 7,
        embed_dim: int = 64,
        depth: int = 5,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        band_group_size: int = 3,
        band_group_stride: int = 1,
        use_gse: bool = True,
        use_caf: bool = True,
        caf_per_channel: bool = False,
        use_gaussian_bias: bool = False,
        gaussian_init_sigma: float = 1.0,
        spatial_depth: int = 1,
        spatial_num_heads: Optional[int] = None,
    ) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {patch_size}")

        self.bands = bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.use_caf = use_caf
        self.use_gaussian_bias = use_gaussian_bias
        self.num_heads = num_heads
        self.spatial_depth = spatial_depth
        self.spatial_num_heads = spatial_num_heads
        self.center_idx = (patch_size // 2) * patch_size + (patch_size // 2)

        self.gse = GroupSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=patch_size,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
        )
        num_tokens = self.gse.num_tokens

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        if use_gaussian_bias:
            self.gaussian_bias = GaussianBias(
                num_heads=num_heads,
                max_len=num_tokens + 1,
                cls_token=True,
                init_sigma=gaussian_init_sigma,
            )
        else:
            self.gaussian_bias = None

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(depth)
            ]
        )

        num_fusions = max(0, depth - 2) if use_caf else 0
        self.num_fusions = num_fusions
        if num_fusions > 0:
            channels = num_tokens + 1
            self.caf_skipcat = nn.ModuleList(
                [
                    nn.Conv2d(channels, channels, kernel_size=(1, 2), stride=1, padding=0)
                    for _ in range(num_fusions)
                ]
            )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        B, H, W, bands = x.shape
        if H != self.patch_size or W != self.patch_size:
            raise ValueError(
                f"Expected spatial patch ({self.patch_size}, {self.patch_size}), "
                f"got ({H}, {W})"
            )
        if bands != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {bands}")

        tokens = self.gse(x)

        cls = self.cls_token.expand(B, -1, -1)
        z = torch.cat([cls, tokens], dim=1)
        z = z + self.pos_embed
        z = self.pos_drop(z)

        bias = self.gaussian_bias(z.size(1)) if self.gaussian_bias is not None else None
        last_input: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            last_input.append(z)
            if self.use_caf and i >= 2:
                j = i - 2
                pair = torch.stack([z, last_input[j]], dim=3)
                z = self.caf_skipcat[j](pair).squeeze(3)
            z = blk(z, attn_bias=bias)

        z = self.norm(z)
        return self.head(z[:, 0])