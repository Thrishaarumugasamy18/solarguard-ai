"""Label spaces and label derivation for EL/IR defect tasks and the auxiliary RGB modality task.

ONE shared defect head covers EL and IR. RGB examples do not receive defect or severity labels;
they train a separate auxiliary modality head. Defect logits are masked to valid classes.

    index  name                 valid for
    0      Normal               EL, IR
    1      EL-Defective         EL only
    2..12  IR:<anomaly class>   IR only   (11 anomaly classes; Raptor Maps "No-Anomaly" -> Normal)
    RGB images have no valid outputs in this defect-class head.

Severity head: 4 ordered levels  Normal(0) < Mild(1) < Moderate(2) < Critical(3).
  * ELPV   : derived from the dataset's own defect probability (0 / 0.3333 / 0.6667 / 1.0).
  * IR     : the Raptor Maps dataset has NO severity labels. IR_SEVERITY_RULE below is an
             ILLUSTRATIVE engineering rule (weak labels). It must be reviewed by a domain expert,
             and IR severity results are reported separately and labelled as rule-derived.
"""
from __future__ import annotations

EL, IR, RGB = 0, 1, 2
N_MODALITIES = 3
MODALITY_NAMES = {EL: "EL", IR: "IR", RGB: "RGB"}

IR_ANOMALY_CLASSES = [
    "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi", "Hot-Spot",
    "Hot-Spot-Multi", "Offline-Module", "Shadowing", "Soiling", "Vegetation",
]
NO_ANOMALY = "No-Anomaly"

CLASS_NAMES = ["Normal", "EL-Defective"] + [f"IR:{c}" for c in IR_ANOMALY_CLASSES]
CLASS_INDEX = {n: i for i, n in enumerate(CLASS_NAMES)}
N_CLASSES = len(CLASS_NAMES)

SEVERITY_NAMES = ["Normal", "Mild", "Moderate", "Critical"]
N_SEVERITY = len(SEVERITY_NAMES)
SEVERITY_TIERS = ["normal", "mild", "moderate", "critical"]   # tier keys used by the SolarGuard website
CELL_TYPES = {"mono": 0, "poly": 1}
CELL_TYPE_NAMES = ["mono", "poly"]
N_CELL_TYPES = len(CELL_TYPE_NAMES)

VALID_CLASSES = {
    EL: [0, 1],
    IR: [0] + list(range(2, N_CLASSES)),
    RGB: [],
}

# Illustrative, editable. Rationale: scope (single cell vs many cells) and loss of a bypass-diode
# string / whole module raise severity. NOT validated against measured power loss.
IR_SEVERITY_RULE = {
    NO_ANOMALY: 0,
    "Soiling": 1, "Shadowing": 1, "Vegetation": 1, "Cell": 1,
    "Cell-Multi": 2, "Hot-Spot": 2, "Cracking": 2,
    "Hot-Spot-Multi": 3, "Diode": 3, "Diode-Multi": 3, "Offline-Module": 3,
}


def el_labels(prob: float) -> tuple[int, int]:
    """ELPV defect probability -> (class index, severity index). Uses the dataset's own 4 levels."""
    p = round(float(prob), 3)
    if p == 0.0:
        return 0, 0
    if p <= 0.334:
        sev = 1          # 0.3333 "possibly defective"
    elif p <= 0.667:
        sev = 2          # 0.6667 "likely defective"
    else:
        sev = 3          # 1.0    "defective"
    return 1, sev


def ir_labels(anomaly: str, severity_mode: str = "rule") -> tuple[int, int, bool]:
    """Raptor Maps anomaly class -> (class index, severity index, severity_is_supervised).

    severity_mode "rule": use IR_SEVERITY_RULE (weak labels).  "none": IR severity is masked out.
    """
    if anomaly == NO_ANOMALY:
        return 0, 0, severity_mode == "rule"
    if anomaly not in IR_ANOMALY_CLASSES:
        raise ValueError(f"Unknown IR anomaly class '{anomaly}'. Expected one of {[NO_ANOMALY] + IR_ANOMALY_CLASSES}")
    cls = CLASS_INDEX[f"IR:{anomaly}"]
    if severity_mode == "rule":
        return cls, IR_SEVERITY_RULE[anomaly], True
    return cls, 0, False


def valid_class_mask(modality: int) -> list[bool]:
    keep = set(VALID_CLASSES[modality])
    return [i in keep for i in range(N_CLASSES)]


def maintenance_action(severity_idx: int) -> tuple[str, str]:
    """(priority, suggested action) - a recommendation for engineer review, never a decision."""
    return {
        0: ("None", "No defect-related action indicated by the model; continue routine inspection."),
        1: ("Low", "Monitor; include in the next routine inspection and compare with earlier images."),
        2: ("Medium", "Schedule a follow-up inspection and confirm with a second method (visual, I-V, repeat imaging)."),
        3: ("High - urgent", "Prioritise for urgent on-site verification by an engineer."),
    }[severity_idx]
