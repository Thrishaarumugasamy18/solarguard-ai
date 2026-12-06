"""Shared-backbone multi-task network for the EL/IR experiment pipeline."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from . import labels as L


class MultiTaskNet(nn.Module):
    def __init__(self, backbone: str = "efficientnet_b0", n_cls: int = len(L.CLS_NAMES), n_sev: int = len(L.SEV_NAMES),
                 pretrained: bool = False):
        super().__init__()
        if backbone not in ("efficientnet_b0", "resnet18", "resnet34", "resnet50"):
            raise ValueError("backbone must be efficientnet_b0, resnet18, resnet34 or resnet50")
        ctor = getattr(models, backbone)
        net = ctor(weights=models.get_model_weights(backbone).DEFAULT) if pretrained else ctor(weights=None)
        if backbone.startswith("resnet"):
            feat = net.fc.in_features
            net.fc = nn.Identity()
        else:
            feat = net.classifier[-1].in_features
            net.classifier = nn.Identity()
        self.backbone_name = backbone
        self.backbone = net
        self.defect_head = nn.Linear(feat, n_cls)
        self.severity_head = nn.Linear(feat, n_sev)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)
        return {"defect": self.defect_head(f), "severity": self.severity_head(f)}

    def cam_layer(self) -> nn.Module:
        return self.backbone.layer4 if self.backbone_name.startswith("resnet") else self.backbone.features[-1]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
