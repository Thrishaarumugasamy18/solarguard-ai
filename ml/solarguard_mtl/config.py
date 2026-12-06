"""All tunable settings in one place. The notebook builds a Config and passes it around."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    # ---- data
    el_root: str = os.getenv("SOLARGUARD_EL_ROOT", str(PROJECT_ROOT / "ml" / "data" / "elpv-dataset"))
    ir_root: str = os.getenv("SOLARGUARD_IR_ROOT", str(PROJECT_ROOT / "ml" / "data" / "InfraredSolarModules"))
    rgb_root: str = os.getenv("SOLARGUARD_RGB_ROOT", str(PROJECT_ROOT / "ml" / "data" / "solar_dataset"))
    rgb_cache_root: str = os.getenv("SOLARGUARD_RGB_CACHE_ROOT", str(PROJECT_ROOT / "ml" / "data" / "cache" / "rgb"))
    use_rgb: bool = _env_flag("SOLARGUARD_USE_RGB")
    rgb_quick_per_split: int = 120
    fcd_root: str = str(PROJECT_ROOT / "ml" / "data" / "SolarFCD")              # folder with <Train|Test>/<Healthy|Electrical_Fault|...>/ images
    mismatch_root: str = str(PROJECT_ROOT / "ml" / "data" / "PV_Mismatch")     # "Experimental data for Mismatching Faults of PV Modules" folder
    results_dir: str = str(PROJECT_ROOT / "ml" / "results")
    ir_severity_mode: str = "rule"          # "rule" (weak labels from labels.IR_SEVERITY_RULE) or "none" (IR severity masked out)
    ir_max_per_class: int | None = 1500     # cap per IR anomaly class (None = use all)
    ir_normal_cap: int | None = 3000        # cap for IR "No-Anomaly" (None = use all 10,000)
    # ---- model
    backbone: str = "resnet50"
    pretrained: bool = True                 # ImageNet weights (needs internet the first time)
    image_size: int = 224
    # ---- training
    seed: int = 42
    epochs: int = 20
    batch_size: int = 32
    lr_backbone: float = 1e-4
    lr_heads: float = 1e-3
    weight_decay: float = 1e-4
    w_cls: float = 1.0
    w_sev: float = 0.5
    w_modality: float = 0.25                # auxiliary EL / IR / RGB modality objective
    w_cell_type: float = 0.1                # auxiliary ELPV mono / poly objective
    patience: int = 5                       # early stopping on validation score
    num_workers: int = 0 if os.name == "nt" else 2   # 0 on Windows (spawn is slow with in-RAM caches)
    modality_balance: bool = True           # balance present EL, IR, and RGB samples within each epoch
    quick_run: bool = False                 # tiny subset + 1-2 epochs, only to prove the pipeline runs
    # ---- XAI
    cam_method: str = "gradcam"             # "gradcam" or "gradcampp"
    xai_eval_samples: int = 60              # per modality, for the deletion test
    bootstrap: int = 500

    def apply_quick(self) -> "Config":
        if self.quick_run:
            self.epochs, self.patience = 2, 2
            self.ir_max_per_class, self.ir_normal_cap = 40, 80
            self.rgb_quick_per_split = 24
            self.xai_eval_samples, self.bootstrap = 8, 100
        return self

    def to_dict(self) -> dict:
        return asdict(self)
