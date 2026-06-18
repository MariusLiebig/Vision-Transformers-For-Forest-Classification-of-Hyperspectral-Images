"""Tiny Recursive Model variant of the patch-wise SpectralFormer."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.models._attention import GaussianBias, Attention
from src.models.spectralformer_average import GroupSpectralEmbedding
from src.models.spectralformer_v3 import CenterAwareSpectralEmbedding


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

class TinyReasoner(nn.Module):
    """A small Transformer encoder used as the recursion kernel."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        num_tokens: float,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        use_caf: bool = True,
        caf_per_channel: bool = False,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"TinyReasoner depth must be >= 1, got {depth}")
        self.depth = depth
        self.use_caf = use_caf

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

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = x

        last_input: list[torch.Tensor] = []

        for i, blk in enumerate(self.blocks):
            last_input.append(z)
            if self.use_caf and i >= 2:
                j = i - 2
                pair = torch.stack([z, last_input[j]], dim=3)
                z = self.caf_skipcat[j](pair).squeeze(3)
            z = blk(z, attn_bias=bias)

        return z


class SpectralFormerTRM(nn.Module):
    """Patch-wise SpectralFormer with a Tiny Recursive Model backbone."""

    def __init__(
        self,
        bands: int,
        num_classes: int,
        patch_size: int = 7,
        embed_dim: int = 64,
        depth: int = 2,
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
        trm_inner_steps: int = 6,
        trm_outer_steps: int = 3,
        trm_tiny_depth: Optional[int] = None,
        trm_detach_states: bool = True,
        trm_deep_supervision: bool = True,
        trm_halt_patience: int = 0,
    ) -> None:
        super().__init__()
        if trm_inner_steps < 0:
            raise ValueError(
                f"trm_inner_steps must be >= 0, got {trm_inner_steps}"
            )
        if trm_outer_steps < 1:
            raise ValueError(
                f"trm_outer_steps must be >= 1, got {trm_outer_steps}"
            )

        self.bands = bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.use_caf = use_caf
        self.use_gaussian_bias = use_gaussian_bias

        self.trm_inner_steps = int(trm_inner_steps)
        self.trm_outer_steps = int(trm_outer_steps)
        self.trm_tiny_depth = int(trm_tiny_depth) if trm_tiny_depth is not None else int(depth)
        self.trm_detach_states = bool(trm_detach_states)
        self.trm_deep_supervision = bool(trm_deep_supervision)
        self.trm_halt_patience = int(trm_halt_patience)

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

        self.tiny = TinyReasoner(
            embed_dim=embed_dim,
            depth=self.trm_tiny_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            use_caf=use_caf,
            caf_per_channel=caf_per_channel,
            num_tokens = num_tokens,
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

    def _classify(self, y: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(y)[:, 0])

    def _setup_tokens(self, x: torch.Tensor):
        B = x.size(0)
        tokens = self.gse(x)
        cls = self.cls_token.expand(B, -1, -1)
        z0 = torch.cat([cls, tokens], dim=1)
        z0 = z0 + self.pos_embed
        z0 = self.pos_drop(z0)
        bias = self.gaussian_bias(z0.size(1)) if self.gaussian_bias is not None else None
        return z0, bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {x.shape[-1]}")
        z0, bias = self._setup_tokens(x)
        y, z = z0, torch.zeros_like(z0)
        halt_active = (
            (not self.training)
            and self.trm_halt_patience > 0
            and self.trm_outer_steps > 1
        )
        prev_pred: Optional[torch.Tensor] = None
        stable_count = 0
        last_logits: Optional[torch.Tensor] = None
        for t in range(self.trm_outer_steps):
            for _ in range(self.trm_inner_steps):
                z = self.tiny(y + z, bias=bias)
            y = self.tiny(y + z, bias=bias)
            if self.trm_detach_states and t < self.trm_outer_steps - 1:
                y, z = y.detach(), z.detach()
            if halt_active:
                last_logits = self._classify(y)
                cur_pred = last_logits.argmax(dim=-1)
                if prev_pred is not None and torch.equal(cur_pred, prev_pred):
                    stable_count += 1
                else:
                    stable_count = 0
                prev_pred = cur_pred
                if stable_count >= self.trm_halt_patience:
                    return last_logits
        if halt_active and last_logits is not None:
            return last_logits
        return self._classify(y)

    def forward_iter(self, x: torch.Tensor):
        """Yield per-cycle logits for memory-efficient training."""
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {x.shape[-1]}")
        z0, bias = self._setup_tokens(x)
        y, z = z0, torch.zeros_like(z0)
        for i in range(self.trm_outer_steps):
            curr_bias = bias if i == 0 else (bias.detach() if bias is not None else None)
            for _ in range(self.trm_inner_steps):
                z = self.tiny(y + z, bias=curr_bias)
            y = self.tiny(y + z, bias=curr_bias)
            yield self._classify(y)
            y, z = y.detach(), z.detach()
    



class SpectralFormerTRM_average(nn.Module):
    """Patch-wise SpectralFormer with a Tiny Recursive Model backbone."""

    def __init__(
        self,
        bands: int,
        num_classes: int,
        patch_size: int = 7,
        embed_dim: int = 64,
        depth: int = 2,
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
        trm_inner_steps: int = 6,
        trm_outer_steps: int = 3,
        trm_tiny_depth: Optional[int] = None,
        trm_detach_states: bool = True,
        trm_deep_supervision: bool = True,
        trm_halt_patience: int = 0,
    ) -> None:
        super().__init__()
        if trm_inner_steps < 0:
            raise ValueError(
                f"trm_inner_steps must be >= 0, got {trm_inner_steps}"
            )
        if trm_outer_steps < 1:
            raise ValueError(
                f"trm_outer_steps must be >= 1, got {trm_outer_steps}"
            )

        self.bands = bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.use_caf = use_caf
        self.use_gaussian_bias = use_gaussian_bias

        self.trm_inner_steps = int(trm_inner_steps)
        self.trm_outer_steps = int(trm_outer_steps)
        self.trm_tiny_depth = int(trm_tiny_depth) if trm_tiny_depth is not None else int(depth)
        self.trm_detach_states = bool(trm_detach_states)
        self.trm_deep_supervision = bool(trm_deep_supervision)
        self.trm_halt_patience = int(trm_halt_patience)

        self.gse = GroupSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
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

        self.tiny = TinyReasoner(
            embed_dim=embed_dim,
            depth=self.trm_tiny_depth,
            num_heads=num_heads,
            num_tokens=num_tokens,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            use_caf=use_caf,
            caf_per_channel=caf_per_channel,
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

    def _classify(self, y: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(y)[:, 0])

    def _setup_tokens(self, x: torch.Tensor):
        B = x.size(0)
        spec = x.mean(dim=(1, 2))
        tokens = self.gse(spec)
        cls = self.cls_token.expand(B, -1, -1)
        z0 = torch.cat([cls, tokens], dim=1)
        z0 = z0 + self.pos_embed
        z0 = self.pos_drop(z0)
        bias = self.gaussian_bias(z0.size(1)) if self.gaussian_bias is not None else None
        return z0, bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {x.shape[-1]}")
        z0, bias = self._setup_tokens(x)
        y, z = z0, torch.zeros_like(z0)
        halt_active = (
            (not self.training)
            and getattr(self, 'trm_halt_patience', 0) > 0
            and self.trm_outer_steps > 1
        )
        prev_pred = None
        stable_count = 0
        last_logits = None
        for t in range(self.trm_outer_steps):
            for _ in range(self.trm_inner_steps):
                z = self.tiny(y + z, bias=bias)
            y = self.tiny(y + z, bias=bias)
            if self.trm_detach_states and t < self.trm_outer_steps - 1:
                y, z = y.detach(), z.detach()
            if halt_active:
                last_logits = self._classify(y)
                cur_pred = last_logits.argmax(dim=-1)
                if prev_pred is not None and torch.equal(cur_pred, prev_pred):
                    stable_count += 1
                else:
                    stable_count = 0
                prev_pred = cur_pred
                if stable_count >= self.trm_halt_patience:
                    return last_logits
        if halt_active and last_logits is not None:
            return last_logits
        return self._classify(y)

    def forward_iter(self, x: torch.Tensor):
        """Yield per-cycle logits for memory-efficient training."""
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {x.shape[-1]}")
        z0, bias = self._setup_tokens(x)
        y, z = z0, torch.zeros_like(z0)
        for i in range(self.trm_outer_steps):
            curr_bias = bias if i == 0 else (bias.detach() if bias is not None else None)
            for _ in range(self.trm_inner_steps):
                z = self.tiny(y + z, bias=curr_bias)
            y = self.tiny(y + z, bias=curr_bias)
            yield self._classify(y)
            y, z = y.detach(), z.detach()

class SpectralFormerTRM_reduction(nn.Module):
    """Patch-wise SpectralFormer with a Tiny Recursive Model backbone."""

    def __init__(
        self,
        bands: int,
        num_classes: int,
        patch_size: int = 7,
        embed_dim: int = 64,
        depth: int = 2,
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
        trm_inner_steps: int = 6,
        trm_outer_steps: int = 3,
        trm_tiny_depth: Optional[int] = None,
        trm_detach_states: bool = True,
        trm_deep_supervision: bool = True,
        trm_halt_patience: int = 0,
        spatial_depth: int = 1,
        spatial_num_heads: Optional[int] = None,
        center_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if trm_inner_steps < 0:
            raise ValueError(
                f"trm_inner_steps must be >= 0, got {trm_inner_steps}"
            )
        if trm_outer_steps < 1:
            raise ValueError(
                f"trm_outer_steps must be >= 1, got {trm_outer_steps}"
            )

        self.bands = bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.use_caf = use_caf
        self.use_gaussian_bias = use_gaussian_bias

        self.spatial_depth = spatial_depth
        self.spatial_num_heads = spatial_num_heads
        self.center_idx = (patch_size // 2) * patch_size + (patch_size // 2)

        self.trm_inner_steps = int(trm_inner_steps)
        self.trm_outer_steps = int(trm_outer_steps)
        self.trm_tiny_depth = int(trm_tiny_depth) if trm_tiny_depth is not None else int(depth)
        self.trm_detach_states = bool(trm_detach_states)
        self.trm_deep_supervision = bool(trm_deep_supervision)
        self.trm_halt_patience = int(trm_halt_patience)

        self.gse = CenterAwareSpectralEmbedding(
            bands=bands,
            embed_dim=embed_dim,
            patch_size=patch_size,
            group_size=band_group_size,
            stride=band_group_stride,
            use_gse=use_gse,
            center_sigma=center_sigma,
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

        self.tiny = TinyReasoner(
            embed_dim=embed_dim,
            depth=self.trm_tiny_depth,
            num_heads=num_heads,
            num_tokens=num_tokens,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            use_caf=use_caf,
            caf_per_channel=caf_per_channel,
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

    def _classify(self, y: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(y)[:, 0])

    def _setup_tokens(self, x: torch.Tensor):
        B = x.size(0)
        tokens = self.gse(x)
        cls = self.cls_token.expand(B, -1, -1)
        z0 = torch.cat([cls, tokens], dim=1)
        z0 = z0 + self.pos_embed
        z0 = self.pos_drop(z0)
        bias = self.gaussian_bias(z0.size(1)) if self.gaussian_bias is not None else None
        return z0, bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {x.shape[-1]}")
        z0, bias = self._setup_tokens(x)
        y, z = z0, torch.zeros_like(z0)
        halt_active = (
            (not self.training)
            and getattr(self, 'trm_halt_patience', 0) > 0
            and self.trm_outer_steps > 1
        )
        prev_pred = None
        stable_count = 0
        last_logits = None
        for t in range(self.trm_outer_steps):
            for _ in range(self.trm_inner_steps):
                z = self.tiny(y + z, bias=bias)
            y = self.tiny(y + z, bias=bias)
            if self.trm_detach_states and t < self.trm_outer_steps - 1:
                y, z = y.detach(), z.detach()
            if halt_active:
                last_logits = self._classify(y)
                cur_pred = last_logits.argmax(dim=-1)
                if prev_pred is not None and torch.equal(cur_pred, prev_pred):
                    stable_count += 1
                else:
                    stable_count = 0
                prev_pred = cur_pred
                if stable_count >= self.trm_halt_patience:
                    return last_logits
        if halt_active and last_logits is not None:
            return last_logits
        return self._classify(y)

    def forward_iter(self, x: torch.Tensor):
        """Yield per-cycle logits for memory-efficient training."""
        if x.dim() != 4:
            raise ValueError(
                f"Expected input of shape (B, ps, ps, bands), got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {x.shape[-1]}")
        z0, bias = self._setup_tokens(x)
        y, z = z0, torch.zeros_like(z0)
        for i in range(self.trm_outer_steps):
            curr_bias = bias if i == 0 else (bias.detach() if bias is not None else None)
            for _ in range(self.trm_inner_steps):
                z = self.tiny(y + z, bias=curr_bias)
            y = self.tiny(y + z, bias=curr_bias)
            yield self._classify(y)
            y, z = y.detach(), z.detach()
    