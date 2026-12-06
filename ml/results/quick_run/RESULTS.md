# Results (auto-generated from the notebook run)

*Generated from the files in this folder. Run settings: backbone `resnet50`, pretrained=True, epochs<=2, seed=42, w_cls=1.0, w_sev=0.5, w_modality=0.0, IR severity mode `rule`, quick_run=True.*

> **QUICK RUN** - tiny subset, 1-2 epochs. These numbers only prove the pipeline runs; do not report them as results.

## 1. Data

- EL (ELPV) images used: **160**; IR images available: 20000, used after class caps: **520**; RGB modality-only images available/used: **0/0**.
- Split (EL/IR stratified by modality, class and severity; RGB stratified by source folder, seed 42): train 476 / val 102 / test 102.
- EL and IR defect/severity tasks use their existing labels. RGB images train only the auxiliary EL/IR/RGB modality head; their folder labels are not treated as defect or severity labels.
- EL and IR are *different physical modules*; no image has both an EL and an IR version, so this is **joint training, not image-level fusion**.
- ELPV labels carry no module id, so cells of the same module can land in different splits; this can inflate EL scores slightly.

## 2. Multi-task model - test results

| Modality | Task | Accuracy | Macro-P | Macro-R | Macro-F1 (95% CI) | Weighted-F1 | n |
|---|---|---|---|---|---|---|---|
| EL | classification | 0.583 | 0.583 | 0.586 | 0.580 [0.392, 0.749] | 0.586 | 24 |
| EL | severity (dataset labels) | 0.583 | 0.146 | 0.250 | 0.184 [0.157, 0.377] | 0.430 | 24 |
| IR | classification | 0.064 | 0.016 | 0.069 | 0.026 [0.002, 0.048] | 0.024 | 78 |
| IR | severity (rule-derived) | 0.308 | 0.216 | 0.271 | 0.235 [0.151, 0.307] | 0.265 | 78 |

### Normal vs defective detection, severity quality and calibration

| Modality | AUROC | Sensitivity | Specificity | Severity QWK | Severity MAE (levels) | Critical recall | ECE |
|---|---|---|---|---|---|---|---|
| EL | 0.579 | 0.600 | 0.571 | 0.000 | 1.042 | 0.000 | 0.072 |
| IR | 0.297 | 1.000 | 0.000 | 0.008 | 1.218 | 0.625 | 0.055 |

Critical recall = share of truly *Critical* images that were also predicted Critical (missing one is the costly error). ECE = expected calibration error (lower is better).

> IR severity numbers measure **agreement with the illustrative rule in `labels.py`**, not with measured power loss. They show the model can reproduce that mapping from thermal images; they do not validate the mapping.

## 3. Multi-task vs single-task baselines (same backbone, recipe and test split)

| Model | Modality | Task | Macro-F1 | Accuracy |
|---|---|---|---|---|
| Multi-task (shared backbone) | EL | classification | 0.580 | 0.583 |
| Single-task: classification | EL | classification | 0.580 | 0.583 |
| Multi-task (shared backbone) | EL | severity | 0.184 | 0.583 |
| Single-task: severity | EL | severity | 0.286 | 0.625 |
| Multi-task (shared backbone) | IR | classification | 0.026 | 0.064 |
| Single-task: classification | IR | classification | 0.025 | 0.077 |
| Multi-task (shared backbone) | IR | severity | 0.235 | 0.308 |
| Single-task: severity | IR | severity | 0.163 | 0.282 |

- EL classification macro-F1: multi-task 0.580 is about the same as single-task 0.580 (difference +0.000). A single run on one split - see the confidence intervals before drawing conclusions.
- EL severity macro-F1: multi-task 0.184 is lower than single-task 0.286 (difference -0.102). A single run on one split - see the confidence intervals before drawing conclusions.
- IR classification macro-F1: multi-task 0.026 is about the same as single-task 0.025 (difference +0.000). A single run on one split - see the confidence intervals before drawing conclusions.
- IR severity macro-F1: multi-task 0.235 is higher than single-task 0.163 (difference +0.072). A single run on one split - see the confidence intervals before drawing conclusions.

**Cost.** One shared model: 23.5 M parameters, 271.2 ms per image on `cpu` for *both* outputs. Two separate single-task models would need 47.1 M parameters and about 482.1 ms (two forward passes).

## 4. Explainability (Grad-CAM / Grad-CAM++ on the shared backbone)

Deletion test on correctly predicted test images: lower AUC than the random-order baseline means blanking the highlighted pixels hurts the prediction more than blanking random pixels (the map is faithful to the model).

| Modality | Head | Method | n | Deletion AUC (CAM) | Deletion AUC (random) | Share of images where CAM beats random |
|---|---|---|---|---|---|---|
| EL | classification | gradcam | 8 | 0.523 | 0.516 | 0.50 |
| EL | classification | gradcampp | 8 | 0.525 | 0.516 | 0.50 |

- EL: classification-head and severity-head heatmaps correlate at r = 0.367 and overlap (IoU of top-20% regions) = 0.245 (n=8).
| IR | classification | gradcam | 5 | 0.109 | 0.084 | 0.00 |
| IR | classification | gradcampp | 5 | 0.107 | 0.083 | 0.00 |
| IR | severity | gradcam | 8 | 0.265 | 0.242 | 0.25 |
| IR | severity | gradcampp | 8 | 0.257 | 0.243 | 0.38 |

- IR: classification-head and severity-head heatmaps correlate at r = 0.363 and overlap (IoU of top-20% regions) = 0.258 (n=8).

## 5. Limitations that apply to every number above

- RGB metrics evaluate modality recognition only, not RGB defect classification. The source folder class is used only to preserve source proportions across splits.
- Single train/val/test split and a single seed; use the confidence intervals, and repeat with other seeds before claiming a difference.
- ELPV severity is the dataset's annotation of defect probability, not measured power loss. IR severity is rule-derived.
- IR images are low-resolution thermal crops; the published Raptor Maps multiclass benchmarks (ResNet-18/EfficientNet/ViT/Swin, ~0.69-0.73 accuracy) used different splits and are context, not a like-for-like comparison.
- Grad-CAM shows model attention. It is not evidence of a physical defect location.
- GAN-based augmentation from the architecture diagram is **not** used in this run (classical augmentation only).
- Website export check: {"EL": {"max_abs_diff": 2.9802322387695312e-08, "web_prediction": "EL-Defective", "gradcam_available": true}, "IR": {"max_abs_diff": 1.4901161193847656e-08, "web_prediction": "Hot-Spot-Multi", "gradcam_available": true}}
