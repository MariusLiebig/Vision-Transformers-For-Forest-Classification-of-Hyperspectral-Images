"""LightningModule wrapping :class:`SpectralFormer`."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.spectralformer import (
    SpectralFormerCenter,
    SpectralFormerHybrid,
    SpectralFormerPatchwiseV2,
    SpectralFormerPatchwiseV4,
)

from src.models.spectralformer_average import SpectralFormer
from src.models.spectralformer_v3 import SpectralFormerPatchwiseV3
from src.models.spectralformer_patchwise import SpectralFormerPatchwise

from src.models.spectralformer_qxx import SpectralFormerQXX, SpectralFormerQXX_average, SpectralFormerQXX_reduction
from src.models.spectralformer_trm import SpectralFormerTRM, SpectralFormerTRM_average, SpectralFormerTRM_reduction
from src.models.spectralformer_trm_qxx import SpectralFormerTRMxQXX, SpectralFormerTRMxQXX_reduction, SpectralFormerTRMxQXX_average
from src.utils.metrics import all_metrics, average_accuracy, kappa, overall_accuracy, per_class_accuracy, soft_nll, soft_ece
from src.models.ViT import ViT

class _GradReverse(torch.autograd.Function):
    """Gradient reversal layer for adversarial domain adaptation."""
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()
    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class _HeadInputHook:
    """Forward hook that captures the input to the classification head."""
    def __init__(self):
        self.features: Optional[torch.Tensor] = None

    def __call__(self, module, inp, out):
        self.features = inp[0]


_TRM_TYPES = (
    SpectralFormerTRM,
    SpectralFormerTRM_average,
    SpectralFormerTRM_reduction,
    SpectralFormerTRMxQXX,
    SpectralFormerTRMxQXX_average,
    SpectralFormerTRMxQXX_reduction,
)

MODEL_REGISTRY = {
    "spectralformer": SpectralFormer,
    "spectralformer_patchwise": SpectralFormerPatchwise,
    "spectralformer_patchwise_v2": SpectralFormerPatchwiseV2,
    "spectralformer_patchwise_v1c": SpectralFormerCenter,
    "spectralformer_patchwise_v3": SpectralFormerPatchwiseV3,
    "spectralformer_patchwise_v4": SpectralFormerPatchwiseV4,
    "spectralformer_patchwise_hybrid": SpectralFormerHybrid,
    "spectralformer_qxx": SpectralFormerQXX,
    "spectralformer_qxx_reduction": SpectralFormerQXX_reduction,
    "spectralformer_trm": SpectralFormerTRM,
    "spectralformer_trm_average": SpectralFormerTRM_average,
    "spectralformer_trm_reduction": SpectralFormerTRM_reduction,
    "spectralformer_trm_qxx": SpectralFormerTRMxQXX,
    "spectralformer_trm_qxx_average": SpectralFormerTRMxQXX_average,
    "spectralformer_trm_qxx_reduction": SpectralFormerTRMxQXX_reduction,
    "spectralformer_qxx_average": SpectralFormerQXX_average,
    "spectralformer_qxx_reduction":SpectralFormerQXX_reduction,
    "vit": ViT, 
}


def _build_model(model_cfg, num_bands: int, num_classes: int) -> nn.Module:
    """Instantiate the model selected by ``model_cfg.name``."""
    name = str(getattr(model_cfg, "name", "spectralformer_patchwise")).lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model name '{name}'. Available: {sorted(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[name]

    kwargs = dict(
        bands=num_bands,
        num_classes=num_classes,
        patch_size=int(getattr(model_cfg, "patch_size", 7)),
        embed_dim=int(model_cfg.embed_dim),
        depth=int(model_cfg.depth),
        num_heads=int(model_cfg.num_heads),
        mlp_ratio=float(model_cfg.mlp_ratio),
        dropout=float(model_cfg.dropout),
        attn_dropout=float(model_cfg.attn_dropout),
        band_group_size=int(model_cfg.band_group_size),
        band_group_stride=int(model_cfg.band_group_stride),
        use_gse=bool(model_cfg.use_gse),
        use_caf=bool(model_cfg.use_caf),
        caf_per_channel=bool(getattr(model_cfg, "caf_per_channel", False)),
        use_gaussian_bias=bool(getattr(model_cfg, "use_gaussian_bias", False)),
        gaussian_init_sigma=float(getattr(model_cfg, "gaussian_init_sigma", 1.0)),
    )
    if cls in {
        SpectralFormerTRM,
        SpectralFormerTRM_average,
        SpectralFormerTRM_reduction,
        SpectralFormerTRMxQXX,
        SpectralFormerTRMxQXX_average,
        SpectralFormerTRMxQXX_reduction,
    }:
        kwargs.update(
            trm_inner_steps=int(getattr(model_cfg, "trm_inner_steps", 6)),
            trm_outer_steps=int(getattr(model_cfg, "trm_outer_steps", 3)),
            trm_tiny_depth=(
                int(getattr(model_cfg, "trm_tiny_depth"))
                if getattr(model_cfg, "trm_tiny_depth", None) is not None
                else None
            ),
            trm_detach_states=bool(getattr(model_cfg, "trm_detach_states", True)),
            trm_deep_supervision=bool(
                getattr(model_cfg, "trm_deep_supervision", True)
            ),
            trm_halt_patience=int(getattr(model_cfg, "trm_halt_patience", 0)),
        )
    if cls in {SpectralFormerTRM_reduction, SpectralFormerTRMxQXX_reduction}:
        kwargs.update(
            center_sigma=float(getattr(model_cfg, "center_sigma", 1.0)),
        )
    if cls is SpectralFormerPatchwise:
        kwargs.update(
            spatial_depth=int(getattr(model_cfg, "spatial_depth", 1)),
            spatial_num_heads=(
                int(getattr(model_cfg, "spatial_num_heads"))
                if getattr(model_cfg, "spatial_num_heads", None) is not None
                else None
            ),
        )
    if cls is SpectralFormerCenter:
        kwargs.update(
            center_sigma=float(getattr(model_cfg, "center_sigma", 1.0)),
        )
    if cls in {SpectralFormerPatchwiseV3, SpectralFormerPatchwiseV4}:
        kwargs.update(
            spatial_depth=int(getattr(model_cfg, "spatial_depth", 1)),
            spatial_num_heads=(
                int(getattr(model_cfg, "spatial_num_heads"))
                if getattr(model_cfg, "spatial_num_heads", None) is not None
                else None
            ),
            center_sigma=float(getattr(model_cfg, "center_sigma", 1.0)),
        )
    if cls is SpectralFormerHybrid:
        kwargs.update(
            center_depth=(
                int(getattr(model_cfg, "center_depth"))
                if getattr(model_cfg, "center_depth", None) is not None
                else None
            ),
            center_num_heads=(
                int(getattr(model_cfg, "center_num_heads"))
                if getattr(model_cfg, "center_num_heads", None) is not None
                else None
            ),
            fusion=str(getattr(model_cfg, "fusion", "concat")),
        )
    if cls is ViT:
        ps = int(getattr(model_cfg, "patch_size", 7))
        kwargs = dict(
            image_size=ps,
            near_band=int(model_cfg.band_group_stride),
            num_patches=num_bands,
            num_classes=num_classes,
            dim=int(model_cfg.embed_dim),
            depth=int(model_cfg.depth),
            heads=int(model_cfg.num_heads),
            mlp_dim=int(float(model_cfg.embed_dim) * float(model_cfg.mlp_ratio)),
            dropout=float(model_cfg.dropout),
            emb_dropout=float(model_cfg.attn_dropout),
            mode="CAF" if bool(model_cfg.use_caf) else "ViT",
        )
    return cls(**kwargs)


class LitSpectralFormer(pl.LightningModule):
    """LightningModule for training/evaluation of SpectralFormer."""

    def __init__(
        self,
        model_cfg,
        optim_cfg,
        num_bands: int,
        num_classes: int,
        class_weights=None,
    ):
        super().__init__()
        self.save_hyperparameters(
            {
                "model": dict(model_cfg) if not isinstance(model_cfg, dict) else model_cfg,
                "optim": dict(optim_cfg) if not isinstance(optim_cfg, dict) else optim_cfg,
                "num_bands": num_bands,
                "num_classes": num_classes,
            }
        )
        self.optim_cfg = optim_cfg
        self.num_classes = num_classes

        self.model = _build_model(
            model_cfg=model_cfg,
            num_bands=num_bands,
            num_classes=num_classes,
        )

        self._is_trm = isinstance(self.model, _TRM_TYPES)
        if self._is_trm:
            self.automatic_optimization = False
        self._manual_scheduler = None

        if class_weights is not None:
            w = (
                class_weights.float()
                if isinstance(class_weights, torch.Tensor)
                else torch.tensor(class_weights, dtype=torch.float32)
            )
        else:
            w = None
        self.register_buffer("_class_weights", w, persistent=False)

        self._num_scenes = int(getattr(optim_cfg, "num_scenes", 0))
        self._adv_lambda = float(getattr(optim_cfg, "adv_lambda", 0.1))
        if self._num_scenes > 1:
            embed_dim = int(model_cfg.embed_dim)
            self._scene_head = nn.Linear(embed_dim, self._num_scenes)
            self._head_hook = _HeadInputHook()
            self.model.head.register_forward_hook(self._head_hook)
        else:
            self._scene_head = None
            self._head_hook = None

        self._purity_loss_alpha = float(getattr(optim_cfg, "purity_loss_alpha", 0.0))
        self._specmix_alpha = float(getattr(optim_cfg, "specmix_alpha", 0.0))
        self._forest_entropy_coeff = float(getattr(optim_cfg, "forest_entropy_coeff", 0.0))
        _fc = getattr(optim_cfg, "forest_class_indices", [])
        self._forest_class_indices: List[int] = list(_fc) if _fc else []

        _cv_raw = getattr(optim_cfg, "collapsed_views", None) or []
        self._collapsed_views: List[Any] = list(_cv_raw)

        self._collapsed_ce_coeff = float(getattr(optim_cfg, "collapsed_ce_coeff", 0.0))
        self._collapsed_ce_replace = bool(getattr(optim_cfg, "collapsed_ce_replace", False))
        self._collapsed_ce_gamma = float(getattr(optim_cfg, "collapsed_ce_gamma", 0.0))
        if self._collapsed_ce_coeff > 0.0:
            view_name = str(getattr(optim_cfg, "collapsed_ce_view", "trees_only"))
            keep = None
            for v in self._collapsed_views:
                if str(v.get("name")) == view_name:
                    keep = [int(i) for i in (v.get("keep_individual", []) or [])]
                    break
            if not keep:
                keep = list(self._forest_class_indices)
            M = torch.zeros(self.num_classes, len(keep) + 1)
            M[:, 0] = 1.0
            for new_idx, orig in enumerate(keep):
                if 0 <= orig < self.num_classes:
                    M[orig, 0] = 0.0
                    M[orig, new_idx + 1] = 1.0
            self.register_buffer("_collapsed_ce_map", M, persistent=False)
            cw = getattr(optim_cfg, "collapsed_ce_weights", None)
            if cw is not None:
                self.register_buffer(
                    "_collapsed_ce_w",
                    torch.tensor([float(x) for x in cw], dtype=torch.float32),
                    persistent=False,
                )
            else:
                self._collapsed_ce_w = None
        else:
            self._collapsed_ce_map = None
            self._collapsed_ce_w = None

        self._val_y: List[np.ndarray] = []
        self._val_p: List[np.ndarray] = []
        self._test_y: List[np.ndarray] = []
        self._test_p: List[np.ndarray] = []
        self._val_soft_y: List[np.ndarray] = []
        self._val_logits: List[np.ndarray] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _compute_ce_loss(
        self, logits: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """CE loss with optional per-sample purity weighting."""
        per_sample = F.cross_entropy(
            logits, y, weight=self._class_weights, reduction="none"
        )
        if self._purity_loss_alpha > 0.0 and y.dim() == 2:
            purity = y.max(dim=1).values
            w = purity.pow(self._purity_loss_alpha)
            w = w / w.mean().clamp_min(1e-8)
            per_sample = per_sample * w
        return per_sample.mean()

    def _collapsed_ce_loss(
        self, logits: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """Soft CE in the collapsed label space (background = non-kept classes)."""
        if self._collapsed_ce_map is None:
            return logits.new_zeros(1)
        M = self._collapsed_ce_map
        p_col = (F.softmax(logits, dim=1) @ M).clamp_min(1e-8)
        if y.dim() == 2:
            t_col = y @ M
        else:
            t_col = F.one_hot(y.long(), self.num_classes).float() @ M
        t_col = t_col / t_col.sum(dim=1, keepdim=True).clamp_min(1e-8)
        log_p = p_col.log()
        if self._collapsed_ce_w is not None:
            log_p = log_p * self._collapsed_ce_w
        per_sample = -(t_col * log_p).sum(dim=1)
        if self._collapsed_ce_gamma > 0.0:
            p_true = (t_col * p_col).sum(dim=1)
            per_sample = per_sample * (1.0 - p_true).clamp_min(0.0).pow(self._collapsed_ce_gamma)
        return per_sample.mean()

    def _total_ce(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Standard CE, optionally augmented/replaced by the collapse-aware CE."""
        if self._collapsed_ce_coeff <= 0.0:
            return self._compute_ce_loss(logits, y)
        coll = self._collapsed_ce_loss(logits, y)
        if self._collapsed_ce_replace:
            return coll
        return self._compute_ce_loss(logits, y) + self._collapsed_ce_coeff * coll

    def _forest_entropy_penalty(
        self, logits: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """Entropy regularization for confusable forest classes."""
        if self._forest_entropy_coeff <= 0.0 or not self._forest_class_indices:
            return logits.new_zeros(1)
        target_hard = y.argmax(dim=1) if y.dim() == 2 else y
        mask = torch.zeros(y.size(0), dtype=torch.bool, device=y.device)
        for fc in self._forest_class_indices:
            mask |= (target_hard == fc)
        if not mask.any():
            return logits.new_zeros(1)
        fc_idx = torch.tensor(self._forest_class_indices, device=logits.device)
        forest_logits = logits[mask][:, fc_idx]
        probs = F.softmax(forest_logits, dim=1)
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=1).mean()
        return -self._forest_entropy_coeff * entropy

    def _apply_specmix(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple:
        """Within-class spectral Mixup (SpecMix)."""
        if self._specmix_alpha <= 0.0:
            return x, y
        hard = y.argmax(dim=1) if y.dim() == 2 else y
        N = x.size(0)
        perm = torch.arange(N, device=x.device)
        for c in hard.unique():
            idx = (hard == c).nonzero(as_tuple=True)[0]
            if len(idx) > 1:
                perm[idx] = idx[torch.randperm(len(idx), device=x.device)]
        lam = (
            torch.distributions.Beta(self._specmix_alpha, self._specmix_alpha)
            .sample((N,))
            .to(x.device)
        )
        x_mix = lam.view(-1, 1, 1, 1) * x + (1 - lam.view(-1, 1, 1, 1)) * x[perm]
        if y.dim() == 2:
            y_mix = lam.unsqueeze(1) * y + (1 - lam.unsqueeze(1)) * y[perm]
        else:
            y_mix = y
        return x_mix, y_mix

    def _adversarial_scene_loss(
        self, scene_ids: torch.Tensor
    ) -> torch.Tensor:
        """Adversarial scene-invariance penalty via gradient reversal."""
        if self._scene_head is None or self._head_hook is None:
            return torch.zeros(1, device=self.device)
        features = self._head_hook.features
        if features is None:
            return torch.zeros(1, device=self.device)
        rev = _GradReverse.apply(features, self._adv_lambda)
        scene_logits = self._scene_head(rev)
        return F.cross_entropy(scene_logits, scene_ids.long())

    def _step(self, batch, stage: str):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y, weight=self._class_weights)

        target_hard = y.argmax(dim=1) if y.dim() == 2 else y

        preds = logits.argmax(dim=1)
        acc = (preds == target_hard).float().mean()
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log(f"{stage}_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss, preds, target_hard

    def training_step(self, batch, batch_idx):
        if len(batch) == 3:
            x, y, scene_ids = batch
            scene_ids = scene_ids.to(self.device)
        else:
            x, y = batch
            scene_ids = None
        x, y = self._apply_specmix(x, y)
        target_hard = y.argmax(dim=1) if y.dim() == 2 else y

        if not self._is_trm:
            logits = self(x)
            loss = (
                self._total_ce(logits, y)
                + self._forest_entropy_penalty(logits, y)
            )
            if scene_ids is not None:
                loss = loss + self._adversarial_scene_loss(scene_ids)
            preds = logits.argmax(dim=1)
            acc = (preds == target_hard).float().mean()
            self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
            self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
            return loss

        opt = self.optimizers()
        opt.zero_grad()

        T = self.model.trm_outer_steps
        total_ce = torch.zeros(1, device=self.device)
        final_ce = None
        final_logits = None
        for t, logits in enumerate(self.model.forward_iter(x)):
            ce = self._total_ce(logits, y)
            ent = self._forest_entropy_penalty(logits, y) if t == T - 1 else logits.new_zeros(1)
            adv = (
                self._adversarial_scene_loss(scene_ids)
                if t == 0 and scene_ids is not None
                else logits.new_zeros(1)
            )
            w = 0.5 / T + (0.5 if t == T - 1 else 0.0)
            self.manual_backward(w * ce + ent + adv)
            total_ce = total_ce + ce.detach()
            final_ce = ce.detach()
            final_logits = logits.detach()

        if self.trainer.gradient_clip_val:
            self.clip_gradients(
                opt,
                gradient_clip_val=self.trainer.gradient_clip_val,
                gradient_clip_algorithm=getattr(self.trainer, "gradient_clip_algorithm", None) or "norm",
            )
        opt.step()

        logged_loss = 0.5 * final_ce + 0.5 * total_ce / T
        preds = final_logits.argmax(dim=1)
        acc = (preds == target_hard).float().mean()
        self.log("train_loss", logged_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y, weight=self._class_weights)
        target_hard = y.argmax(dim=1) if y.dim() == 2 else y
        preds = logits.argmax(dim=1)
        acc = (preds == target_hard).float().mean()
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        self._val_y.append(target_hard.detach().cpu().numpy())
        self._val_p.append(preds.detach().cpu().numpy())
        if y.dim() == 2:
            self._val_soft_y.append(y.detach().cpu().numpy())
            self._val_logits.append(logits.detach().cpu().numpy())

    def _log_collapsed_metrics(
        self, y: np.ndarray, p: np.ndarray, prefix: str
    ) -> None:
        """Log OA/AA/kappa for each collapsed-background view."""
        for view in self._collapsed_views:
            name = str(view.get("name", "collapsed"))
            keep_individual = [int(i) for i in (view.get("keep_individual", []) or [])]
            exclude_classes = [int(i) for i in (view.get("exclude_classes", []) or [])]

            mask = ~np.isin(y, exclude_classes)
            if not mask.any():
                continue

            y_f, p_f = y[mask], p[mask]
            mapping = np.zeros(self.num_classes, dtype=np.int64)
            for new_idx, orig_idx in enumerate(keep_individual):
                if 0 <= orig_idx < self.num_classes:
                    mapping[orig_idx] = new_idx + 1

            y_c = mapping[np.clip(y_f, 0, self.num_classes - 1)]
            p_c = mapping[np.clip(p_f, 0, self.num_classes - 1)]
            num_collapsed = len(keep_individual) + 1

            m = all_metrics(y_c, p_c, num_collapsed)
            self.log(f"{prefix}_collapsed_{name}_oa", m["oa"])
            self.log(f"{prefix}_collapsed_{name}_aa", m["aa"])
            self.log(f"{prefix}_collapsed_{name}_kappa", m["kappa"])

            pca = per_class_accuracy(y_c, p_c, num_collapsed)
            collapsed_names = ["bg"] + [str(c) for c in keep_individual]
            for k in range(num_collapsed):
                self.log(f"{prefix}_collapsed_{name}_recall_{collapsed_names[k]}", float(pca[k]))

    def on_validation_epoch_end(self) -> None:
        if not self._val_y:
            return
        y = np.concatenate(self._val_y)
        p = np.concatenate(self._val_p)
        m = all_metrics(y, p, self.num_classes)
        self.log("val_oa", m["oa"], prog_bar=True)
        self.log("val_aa", m["aa"], prog_bar=True)
        self.log("val_kappa", m["kappa"], prog_bar=True)
        if self._collapsed_views:
            self._log_collapsed_metrics(y, p, "val")
        self._val_y.clear()
        self._val_p.clear()

        if self._val_soft_y:
            ys = np.concatenate(self._val_soft_y)
            ls = np.concatenate(self._val_logits)
            ps = np.exp(ls - ls.max(axis=1, keepdims=True))
            ps = ps / ps.sum(axis=1, keepdims=True).clip(1e-8)
            self.log("val_soft_nll", soft_nll(ys, ls), prog_bar=True)
            self.log("val_soft_ece", soft_ece(ys, ps), prog_bar=False)
            self._val_soft_y.clear()
            self._val_logits.clear()

    def test_step(self, batch, batch_idx):
        _, preds, y = self._step(batch, "test")
        self._test_y.append(y.detach().cpu().numpy())
        self._test_p.append(preds.detach().cpu().numpy())

    def on_test_epoch_end(self) -> None:
        if not self._test_y:
            return
        y = np.concatenate(self._test_y)
        p = np.concatenate(self._test_p)
        m = all_metrics(y, p, self.num_classes)
        self.log("test_oa", m["oa"])
        self.log("test_aa", m["aa"])
        self.log("test_kappa", m["kappa"])
        if self._collapsed_views:
            self._log_collapsed_metrics(y, p, "test")

    def configure_optimizers(self) -> Dict[str, Any]:
        cfg = self.optim_cfg
        name = str(cfg.optimizer).lower()
        if name == "adam":
            opt = torch.optim.Adam(
                self.parameters(),
                lr=float(cfg.lr),
                weight_decay=float(cfg.weight_decay),
            )
        elif name == "adamw":
            opt = torch.optim.AdamW(
                self.parameters(),
                lr=float(cfg.lr),
                weight_decay=float(cfg.weight_decay),
            )
        elif name == "sgd":
            opt = torch.optim.SGD(
                self.parameters(),
                lr=float(cfg.lr),
                momentum=float(cfg.momentum),
                weight_decay=float(cfg.weight_decay),
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

        sched = str(cfg.scheduler).lower()
        if sched == "none":
            return {"optimizer": opt}

        max_epochs = int(self.trainer.max_epochs) if self.trainer is not None else 100
        if sched == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, max_epochs)
            )
        elif sched == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                opt,
                step_size=int(cfg.step_size),
                gamma=float(cfg.step_gamma),
            )
        else:
            raise ValueError(f"Unknown scheduler: {cfg.scheduler}")

        if self._is_trm:
            self._manual_scheduler = scheduler
            return {"optimizer": opt}
        return {"optimizer": opt, "lr_scheduler": scheduler}

    def on_train_epoch_end(self) -> None:
        if self._manual_scheduler is not None:
            self._manual_scheduler.step()
