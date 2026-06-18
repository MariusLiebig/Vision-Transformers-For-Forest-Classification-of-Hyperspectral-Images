"""Patch-wise SpectralFormer implementation with GSE and CAF."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models._attention import GaussianBias, Attention


class GroupSpectralEmbedding(nn.Module):
    """Embeds groups of neighbouring spectral bands jointly (GSE), per-pixel or spatial-flat."""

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
                self.proj = nn.Linear(1, embed_dim)
            else:
                self.proj = nn.Linear(patch_size * patch_size, embed_dim)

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
            return self.proj(x.unsqueeze(-1))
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
            return self.proj(x_flat)


class CenterAwareSpectralEmbedding(nn.Module):
    """Center-aware low-rank spectral embedding using distance-weighted spatial pooling for patch-wise inputs."""

    def __init__(
        self,
        bands: int,
        embed_dim: int,
        patch_size: int,
        group_size: int = 3,
        stride: int = 1,
        use_gse: bool = True,
        center_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {patch_size}")
        if center_sigma <= 0:
            raise ValueError(f"center_sigma must be > 0, got {center_sigma}")

        self.bands = bands
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.group_size = group_size if use_gse else 1
        self.stride = stride if use_gse else 1
        self.use_gse = use_gse

        if bands < self.group_size:
            raise ValueError(
                f"bands ({bands}) must be >= group_size ({self.group_size})"
            )

        self.num_tokens = (bands - self.group_size) // self.stride + 1 if use_gse else bands

        num_pixels = patch_size * patch_size
        self.spatial_w = nn.Parameter(torch.empty(num_pixels))
        yy, xx = torch.meshgrid(
            torch.arange(patch_size, dtype=torch.float32),
            torch.arange(patch_size, dtype=torch.float32),
            indexing="ij",
        )
        d2 = ((yy - patch_size // 2) ** 2 + (xx - patch_size // 2) ** 2).flatten()
        self.spatial_w.data = torch.exp(-d2 / (2.0 * center_sigma**2))

        if use_gse:
            self.proj_spec = nn.Linear(self.group_size, embed_dim)
        else:
            self.per_band_weight = nn.Parameter(torch.empty(bands, embed_dim))
            self.per_band_bias = nn.Parameter(torch.zeros(bands, embed_dim))
            nn.init.trunc_normal_(self.per_band_weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
            groups = groups.permute(0, 3, 1, 2, 4).reshape(
                B, self.num_tokens, self.patch_size * self.patch_size, self.group_size
            )
            pooled = (groups * self.spatial_w[None, None, :, None]).sum(dim=2)
            return self.proj_spec(pooled)

        x_flat = x.permute(0, 3, 1, 2).reshape(B, bands, -1)
        pooled = (x_flat * self.spatial_w[None, None, :]).sum(dim=2)
        return pooled.unsqueeze(-1) * self.per_band_weight + self.per_band_bias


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
        x = x + self.attn(self.norm1(x), bias=attn_bias)
        x = x + self.mlp(self.norm2(x))
        return x



class SpectralFormerCenter(nn.Module):
    """Center-aware one-stage SpectralFormer with a low-rank tokeniser and a center-pixel-derived CLS token."""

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
        center_sigma: float = 1.0,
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

        self.gse = CenterAwareSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=patch_size,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
            center_sigma=center_sigma,
        )
        self.center_gse = GroupSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=None,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
        )
        num_tokens = self.gse.num_tokens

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
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        center_pixel = x[:, self.patch_size // 2, self.patch_size // 2, :]
        center_tokens = self.center_gse(center_pixel)
        cls = center_tokens.mean(dim=1, keepdim=True)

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


class SpectralFormerHybrid(nn.Module):
    """Hybrid model fusing a patch branch and a center spectral branch."""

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
        center_depth: Optional[int] = None,
        center_num_heads: Optional[int] = None,
        fusion: str = "concat",
    ) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {patch_size}")

        self.bands = bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.use_caf = use_caf
        self.fusion = fusion.lower()
        if self.fusion not in {"concat", "gated"}:
            raise ValueError(f"fusion must be 'concat' or 'gated', got {fusion}")

        self.patch_branch = SpectralFormer(
            bands=bands,
            num_classes=num_classes,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            band_group_size=band_group_size,
            band_group_stride=band_group_stride,
            use_gse=use_gse,
            use_caf=use_caf,
            caf_per_channel=caf_per_channel,
            use_gaussian_bias=use_gaussian_bias,
            gaussian_init_sigma=gaussian_init_sigma,
        )
        self.patch_branch.head = nn.Identity()

        self.center_depth = center_depth if center_depth is not None else depth
        self.center_num_heads = (
            center_num_heads if center_num_heads is not None else num_heads
        )

        self.center_gse = GroupSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=None,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
        )
        center_tokens = self.center_gse.num_tokens
        self.center_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.center_pos_embed = nn.Parameter(torch.zeros(1, center_tokens + 1, embed_dim))
        self.center_pos_drop = nn.Dropout(dropout)

        if use_gaussian_bias:
            self.center_gaussian_bias = GaussianBias(
                num_heads=self.center_num_heads,
                max_len=center_tokens + 1,
                cls_token=True,
                init_sigma=gaussian_init_sigma,
            )
        else:
            self.center_gaussian_bias = None

        self.center_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=self.center_num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(self.center_depth)
            ]
        )

        center_num_fusions = max(0, self.center_depth - 2) if use_caf else 0
        self.center_num_fusions = center_num_fusions
        if center_num_fusions > 0:
            channels = center_tokens + 1
            self.center_caf_skipcat = nn.ModuleList(
                [
                    nn.Conv2d(channels, channels, kernel_size=(1, 2), stride=1, padding=0)
                    for _ in range(center_num_fusions)
                ]
            )

        self.center_norm = nn.LayerNorm(embed_dim)
        if self.fusion == "concat":
            self.head = nn.Linear(2 * embed_dim, num_classes)
        else:
            self.head = nn.Linear(embed_dim, num_classes)
            self.fusion_gate = nn.Parameter(torch.zeros(1))

        self._init_center_weights()

    def _init_center_weights(self) -> None:
        nn.init.trunc_normal_(self.center_cls_token, std=0.02)
        nn.init.trunc_normal_(self.center_pos_embed, std=0.02)
        modules = [self.center_gse, self.center_blocks, self.center_norm, self.head]
        for module in modules:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def _encode_center(self, pixels: torch.Tensor) -> torch.Tensor:
        B = pixels.size(0)
        tokens = self.center_gse(pixels)
        cls = self.center_cls_token.expand(B, -1, -1)
        z = torch.cat([cls, tokens], dim=1)
        z = z + self.center_pos_embed
        z = self.center_pos_drop(z)

        bias = (
            self.center_gaussian_bias(z.size(1))
            if self.center_gaussian_bias is not None
            else None
        )
        last_input: list[torch.Tensor] = []
        for i, blk in enumerate(self.center_blocks):
            last_input.append(z)
            if self.use_caf and i >= 2:
                j = i - 2
                pair = torch.stack([z, last_input[j]], dim=3)
                z = self.center_caf_skipcat[j](pair).squeeze(3)
            z = blk(z, attn_bias=bias)
        z = self.center_norm(z)
        return z[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        patch_embed = self.patch_branch._encode_patch(x)
        center_pixel = x[:, self.patch_size // 2, self.patch_size // 2, :]
        center_embed = self._encode_center(center_pixel)

        if self.fusion == "concat":
            fused = torch.cat([patch_embed, center_embed], dim=-1)
            return self.head(fused)

        gate = torch.sigmoid(self.fusion_gate)
        fused = gate * patch_embed + (1.0 - gate) * center_embed
        return self.head(fused)





class SpectralFormerPatchwiseV2(nn.Module):
    """Two-stage patch-wise SpectralFormer: per-pixel spectral encoding followed by spatial encoding across pixels."""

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
        self.bands = bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.use_caf = use_caf
        self.use_gaussian_bias = use_gaussian_bias
        self.num_heads = num_heads
        self.spatial_depth = spatial_depth
        self.spatial_num_heads = spatial_num_heads if spatial_num_heads is not None else num_heads

        self.center_idx = (patch_size // 2) * patch_size + (patch_size // 2)

        self.gse = GroupSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=None,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
        )
        num_spectral_tokens = self.gse.num_tokens

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.spectral_pos_embed = nn.Parameter(
            torch.zeros(1, num_spectral_tokens + 1, embed_dim)
        )
        self.spectral_pos_drop = nn.Dropout(dropout)

        if use_gaussian_bias:
            self.gaussian_bias = GaussianBias(
                num_heads=num_heads,
                max_len=num_spectral_tokens + 1,
                cls_token=True,
                init_sigma=gaussian_init_sigma,
            )
        else:
            self.gaussian_bias = None

        self.spectral_blocks = nn.ModuleList(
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

        if use_caf and depth > 1:
            shape = (embed_dim,) if caf_per_channel else (1,)
            self.caf_alpha = nn.ParameterList(
                [nn.Parameter(torch.ones(*shape)) for _ in range(depth - 1)]
            )
            self.caf_beta = nn.ParameterList(
                [nn.Parameter(torch.ones(*shape)) for _ in range(depth - 1)]
            )
            self.caf_norms = nn.ModuleList(
                [nn.LayerNorm(embed_dim) for _ in range(depth - 1)]
            )

        self.spectral_norm = nn.LayerNorm(embed_dim)

        num_spatial_tokens = patch_size * patch_size
        self.spatial_pos_embed = nn.Parameter(
            torch.zeros(1, num_spatial_tokens, embed_dim)
        )
        self.spatial_pos_drop = nn.Dropout(dropout)

        self.spatial_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=self.spatial_num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(spatial_depth)
            ]
        )
        self.spatial_norm = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.spectral_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _spectral_encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Run Stage 1 spectral encoding on a batch of pixels, returning CLS embeddings."""
        N = pixels.size(0)

        tokens = self.gse(pixels)

        cls = self.cls_token.expand(N, -1, -1)
        z = torch.cat([cls, tokens], dim=1)
        z = z + self.spectral_pos_embed
        z = self.spectral_pos_drop(z)

        prev: Optional[torch.Tensor] = None
        bias = (
            self.gaussian_bias(z.size(1)) if self.gaussian_bias is not None else None
        )
        for i, blk in enumerate(self.spectral_blocks):
            out = blk(z, attn_bias=bias)
            if self.use_caf and i > 0:
                alpha = self.caf_alpha[i - 1]
                beta = self.caf_beta[i - 1]
                fused = alpha * out + beta * prev
                out = self.caf_norms[i - 1](fused)
            prev = out
            z = out

        z = self.spectral_norm(z)
        return z[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing classification logits."""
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

        num_pixels = H * W

        pixels = x.reshape(B * num_pixels, bands)
        cls_embeddings = self._spectral_encode(pixels)
        spatial_tokens = cls_embeddings.reshape(B, num_pixels, self.embed_dim)

        z = spatial_tokens + self.spatial_pos_embed
        z = self.spatial_pos_drop(z)

        for blk in self.spatial_blocks:
            z = blk(z)

        z = self.spatial_norm(z)

        center = z[:, self.center_idx]
        return self.head(center)


class SpectralFormerPatchwiseV4(nn.Module):
    """V3 with a center-pixel-derived ``[CLS]`` token instead of a free learnable parameter."""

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
        center_sigma: float = 1.0,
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

        self.gse = CenterAwareSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=patch_size,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
            center_sigma=center_sigma,
        )
        self.center_gse = GroupSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=None,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
        )
        num_tokens = self.gse.num_tokens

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
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        center_pixel = x[:, self.patch_size // 2, self.patch_size // 2, :]
        center_tokens = self.center_gse(center_pixel)
        cls = center_tokens.mean(dim=1, keepdim=True)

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
