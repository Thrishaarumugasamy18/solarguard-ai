"""Shared-backbone multi-task network (matches the architecture diagram).

  image -> shared backbone (ResNet, conv stem + residual blocks) -> pooled latent feature vector
        -> classification head (FC)   -> logits over the unified EL/IR class space
        -> severity head (FC)         -> logits over Normal / Mild / Moderate / Critical
        -> modality head (FC)         -> EL / IR / RGB (auxiliary task)
        -> cell-type head (FC)        -> ELPV mono / poly (auxiliary EL task)

The website export retains backbone / defect_head / severity_head; the auxiliary modality head is
used during training only and is omitted from website checkpoints. An ELPV cell-type head is also
training-only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from . import labels as L


class SharedBackboneMTL(nn.Module):
    def __init__(self, backbone: str = "resnet50", pretrained: bool = True, n_classes: int = L.N_CLASSES, n_severity: int = L.N_SEVERITY, dropout: float = 0.2):
        super().__init__()
        weights = None
        if pretrained:
            weights = getattr(models, backbone.replace("resnet", "ResNet") + "_Weights").DEFAULT
        try:
            net = getattr(models, backbone)(weights=weights)
        except Exception as exc:  # no internet for the weight download etc.
            print(f"[model] could not load pretrained weights ({exc}); falling back to random initialisation")
            net = getattr(models, backbone)(weights=None)
        feat = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.drop = nn.Dropout(dropout)
        self.defect_head = nn.Linear(feat, n_classes)
        self.severity_head = nn.Linear(feat, n_severity)
        self.modality_head = nn.Linear(feat, L.N_MODALITIES)
        self.cell_type_head = nn.Linear(feat, L.N_CELL_TYPES)
        self.feat_dim = feat

    def forward(self, x):
        f = self.drop(self.backbone(x))        # shared latent feature (global-average-pooled layer4)
        return {
            "defect": self.defect_head(f),
            "severity": self.severity_head(f),
            "modality": self.modality_head(f),
            "cell_type": self.cell_type_head(f),
        }

    def n_params(self, heads=("defect", "severity", "modality", "cell_type")) -> int:
        n = sum(p.numel() for p in self.backbone.parameters())
        if "defect" in heads: n += sum(p.numel() for p in self.defect_head.parameters())
        if "severity" in heads: n += sum(p.numel() for p in self.severity_head.parameters())
        if "modality" in heads: n += sum(p.numel() for p in self.modality_head.parameters())
        if "cell_type" in heads: n += sum(p.numel() for p in self.cell_type_head.parameters())
        return n


def valid_masks(device) -> torch.Tensor:
    """(N_MODALITIES, N_CLASSES) bool: row m = classes supervised for modality m."""
    return torch.tensor(
        [L.valid_class_mask(modality) for modality in range(L.N_MODALITIES)],
        dtype=torch.bool,
        device=device,
    )


def mask_class_logits(logits: torch.Tensor, modality: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~masks[modality], -1e4)
