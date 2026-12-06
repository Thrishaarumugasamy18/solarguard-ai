"""PyTorch Dataset: grayscale -> (optional augmentation) -> 224x224 -> 3 channels -> ImageNet normalisation."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data import Index, load_gray

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def augment(x: torch.Tensor) -> torch.Tensor:
    """x: (1, H, W) in [0, 1]. Light, label-preserving augmentation suited to both EL cells and thermal crops."""
    _, h, w = x.shape
    s = float(torch.empty(1).uniform_(0.85, 1.0))                       # random crop covering 85-100% of each side
    ch, cw = max(8, int(h * s)), max(8, int(w * s))
    top = int(torch.randint(0, h - ch + 1, (1,))); left = int(torch.randint(0, w - cw + 1, (1,)))
    x = x[:, top:top + ch, left:left + cw]
    if torch.rand(1) < 0.5: x = x.flip(-1)
    if torch.rand(1) < 0.5: x = x.flip(-2)
    c = float(torch.empty(1).uniform_(0.85, 1.15)); b = float(torch.empty(1).uniform_(-0.08, 0.08))
    x = ((x - 0.5) * c + 0.5 + b)
    x = x + 0.02 * torch.randn_like(x)
    return x.clamp(0.0, 1.0)


class SolarDataset(Dataset):
    """Images are cached in RAM as uint8 (EL 300x300 + IR ~24x40 -> a few hundred MB at most)."""

    def __init__(self, index: Index, size: int = 224, train: bool = False):
        self.index, self.size, self.train = index, size, train
        self.images = [load_gray(p) for p in index.paths]
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.index)

    def prepare(self, gray_u8) -> torch.Tensor:
        x = torch.from_numpy(gray_u8).float().div_(255.0).unsqueeze(0)  # (1, H, W)
        if self.train:
            x = augment(x)
        x = F.interpolate(x.unsqueeze(0), size=(self.size, self.size), mode="bilinear", align_corners=False,
                          antialias=True)[0]
        return (x.expand(3, -1, -1) - self.mean) / self.std

    def __getitem__(self, i: int):
        return (self.prepare(self.images[i]), int(self.index.cls[i]), int(self.index.sev[i]),
                int(self.index.modality[i]))


def normalise_gray_batch(gray: torch.Tensor) -> torch.Tensor:
    """(N, H, W) in [0, 1] -> (N, 3, H, W) normalised, for the XAI deletion/insertion tests."""
    mean = torch.tensor(MEAN, device=gray.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=gray.device).view(1, 3, 1, 1)
    return (gray.unsqueeze(1).expand(-1, 3, -1, -1) - mean) / std
