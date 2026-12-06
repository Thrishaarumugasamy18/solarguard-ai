"""Unified label space for the two datasets.

ELPV (electroluminescence)  : 2,624 cells, a defect probability in {0, 1/3, 2/3, 1}, module type.
InfraredSolarModules (IR)   : ~20,000 thermal module crops, 12 classes (one is "No-Anomaly").

Facts that shape the design (and are repeated in the README so nothing is over-claimed):
  * The datasets are NOT paired - an EL cell and an IR image never show the same cell. Each sample belongs to
    exactly one modality, so the model is trained on both with ONE shared backbone and a joint loss.
  * Only ELPV carries a severity-like label. IR samples have no severity annotation, so the severity loss is
    MASKED for IR samples. No IR severity is ever invented.
  * Neither dataset has labels for "short circuit" or "discoloration". Those categories are not modelled.
"""
from __future__ import annotations

import numpy as np

MODALITY_EL, MODALITY_IR = 0, 1
MODALITY_NAMES = ["EL", "IR"]

IR_CLASSES = ["Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi", "Hot-Spot", "Hot-Spot-Multi",
              "Offline-Module", "Shadowing", "Soiling", "Vegetation"]
IR_NORMAL_NAME = "No-Anomaly"

# Unified classification head (index = output unit)
CLS_NAMES = ["Normal", "EL defect"] + IR_CLASSES
CLS_NORMAL = 0
CLS_EL_DEFECT = 1
IR_CLS_OFFSET = 2
EL_CLASSES = {CLS_NORMAL, CLS_EL_DEFECT}
IR_CLASSES_IDX = {CLS_NORMAL} | set(range(IR_CLS_OFFSET, len(CLS_NAMES)))

# Severity head. Level = round(3 * ELPV defect probability).
SEV_NAMES = ["Normal", "Mild", "Moderate", "Critical"]
SEV_TIERS = ["normal", "mild", "moderate", "critical"]
SEV_DATASET_LABELS = ["0.0", "0.3333", "0.6667", "1.0"]
SEV_IGNORE = -1  # target value meaning "no severity label for this sample" (IR) -> masked out of the loss

# Defect classes whose severity estimate is supervised/validated (EL). Used by the app so it does not show
# an unvalidated severity for IR findings.
SEVERITY_VALID_CLASSES = ["Normal", "EL defect"]


def el_severity_level(prob: float) -> int:
    """ELPV defect probability (0, 1/3, 2/3, 1) -> severity level 0..3. Raises on unexpected values."""
    level = int(round(float(prob) * 3.0))
    if abs(float(prob) * 3.0 - level) > 0.05 or not 0 <= level <= 3:
        raise ValueError(f"Unexpected ELPV defect probability {prob!r}; expected one of 0, 0.3333, 0.6667, 1.0")
    return level


def el_class(prob: float, defect_min_prob: float = 0.0) -> int:
    """Classification target for an EL cell: defective if the annotated probability is above the threshold.

    Default 0.0 keeps classification and severity consistent (Normal <-> level 0). The EL benchmark literature also
    uses 0.5 for a binary task; pass 0.5 to reproduce that convention.
    """
    return CLS_EL_DEFECT if float(prob) > defect_min_prob else CLS_NORMAL


def ir_class(name: str) -> int:
    if name == IR_NORMAL_NAME:
        return CLS_NORMAL
    if name not in IR_CLASSES:
        raise ValueError(f"Unknown IR class '{name}'. Expected {IR_NORMAL_NAME} or one of {IR_CLASSES}")
    return IR_CLS_OFFSET + IR_CLASSES.index(name)


def cls_modality_mask() -> np.ndarray:
    """(2, n_cls) boolean: which classification outputs are possible for each modality."""
    m = np.zeros((2, len(CLS_NAMES)), dtype=bool)
    for i in EL_CLASSES:
        m[MODALITY_EL, i] = True
    for i in IR_CLASSES_IDX:
        m[MODALITY_IR, i] = True
    return m
