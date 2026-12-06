# SolarGuard EL+IR multi-task experiment summary

## Run information

**QUICK MODE - NOT REPORT-QUALITY**

```
{
  "quick_mode": true,
  "device": "cpu",
  "torch": "2.15.0+cpu",
  "python": "3.12.8",
  "seeds": [
    42
  ],
  "split_seed": 42,
  "backbone": "resnet18",
  "pretrained": true,
  "epochs": 2,
  "samples_per_epoch": 640,
  "w_sev": 1.0,
  "ir_max_per_class": 200,
  "el_defect_min_prob": 0.0,
  "n_el": 2624,
  "n_ir": 2375,
  "split_sha1": "c179ac26ef9e5707638e3d1ed7a94cd36d8e18b0"
}
```

## Data split

| split | EL | IR | total |
|---|---|---|---|
| train | 1838 | 1663 | 3501 |
| val | 393 | 356 | 749 |
| test | 393 | 356 | 749 |

## Classification (main model)

| Subset | N | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|---|
| All test images | 749 | 0.4152 | 0.1486 | 0.1993 | 0.1482 | 0.3829 |
| EL images | 393 | 0.6845 | 0.7026 | 0.6475 | 0.6423 | 0.6607 |
| IR images | 356 | 0.118 | 0.0563 | 0.1167 | 0.0605 | 0.0612 |

## Single-task vs multi-task

| Experiment | Cls macro-F1 (all) | Cls accuracy | EL normal-vs-defect AUC | IR 11-class acc. | Severity macro-F1 | Severity QWK | Severity MAE (levels) |
|---|---|---|---|---|---|---|---|
| Multi-task (EL+IR) | 0.148 | 0.415 | 0.667 | 0.135 | 0.350 | 0.340 | 0.779 |
| Classification only | 0.180 | 0.419 | 0.733 | 0.172 | n/a | n/a | n/a |
| Severity only (EL) | n/a | n/a | n/a | n/a | 0.323 | 0.397 | 0.957 |
| Multi-task (EL only) | 0.613 | 0.618 | 0.768 | n/a | 0.265 | 0.236 | 1.326 |

- Classification macro-F1 of the multi-task model is lower (-0.032) than the classification-only baseline (0.148 vs 0.180).
- Severity macro-F1 of the multi-task model is higher (+0.028) than the severity-only baseline (0.350 vs 0.323); quadratic weighted kappa 0.340 vs 0.397.
- Adding infrared data changes EL severity macro-F1 to higher (+0.085) relative to training on EL alone (0.350 vs 0.265), and EL normal-vs-defective AUC is 0.667 vs 0.768.
- Only 1 training run(s) per experiment were used, so differences of this size may be noise; repeat with at least 3 seeds before drawing conclusions.

## Efficiency

| Setup | Parameters (M) | Latency (ms / image) | Std (ms) |
|---|---|---|---|
| One multi-task network | 11.185 | 115.756 | 16.601 |
| Two single-task networks | 22.37 | 209.675 | 23.246 |

## XAI faithfulness

| Modality | Map | Images | Deletion AUC (lower = better) | Insertion AUC (higher = better) |
|---|---|---|---|---|
| EL | Grad-CAM | 8 | 0.294 ± 0.047 | 0.418 ± 0.047 |
| EL | Grad-CAM++ | 8 | 0.280 ± 0.039 | 0.373 ± 0.049 |
| EL | Random (reference) | 8 | 0.538 ± 0.070 | 0.537 ± 0.070 |
| IR | Grad-CAM | 8 | 0.221 ± 0.022 | 0.266 ± 0.030 |
| IR | Grad-CAM++ | 8 | 0.256 ± 0.022 | 0.257 ± 0.027 |
| IR | Random (reference) | 8 | 0.104 ± 0.031 | 0.104 ± 0.031 |

- EL: with gradcam, the predicted-class probability falls faster than a random map when the most salient pixels are removed (deletion AUC 0.294 vs 0.538; insertion AUC 0.418 vs 0.537; n=8 images).
- EL: with gradcampp, the predicted-class probability falls faster than a random map when the most salient pixels are removed (deletion AUC 0.280 vs 0.538; insertion AUC 0.373 vs 0.537; n=8 images).
- IR: with gradcam, the predicted-class probability falls not faster than a random map when the most salient pixels are removed (deletion AUC 0.221 vs 0.104; insertion AUC 0.266 vs 0.104; n=8 images).
- IR: with gradcampp, the predicted-class probability falls not faster than a random map when the most salient pixels are removed (deletion AUC 0.256 vs 0.104; insertion AUC 0.257 vs 0.104; n=8 images).

## XAI randomisation check

| Weights re-initialised up to | Mean Spearman correlation with original map | SEM | n |
|---|---|---|---|
| classifier heads | 0.033 | 0.095 | 7 |
| layer4 | -0.142 | 0.064 | 8 |
| layer3 | -0.279 | 0.076 | 8 |
| layer2 | -0.218 | 0.063 | 8 |
| layer1 | -0.097 | 0.066 | 7 |
| stem (conv1+bn1) | -0.074 | 0.07 | 8 |

## Maintenance priorities (test set)

| Recommended priority | EL | IR |
|---|---|---|
| Critical | 43 | 0 |
| Moderate | 0 | 0 |
| Mild | 22 | 0 |
| Defective - severity not estimated | 0 | 356 |
| Normal | 328 | 0 |

## Limitations to state in the report

- EL and IR images are not paired; the model shares a backbone across modalities but does not fuse them.
- Severity is supervised on EL only (levels derived from ELPV annotation probability); it is not a physically validated severity scale and is not estimated for IR.
- No labelled data for short circuits or discoloration; they are not modelled.
- ELPV has no module identifier, so the split may leak module-level similarity.
- No ground-truth defect masks, so saliency localisation (IoU) was not measured; faithfulness tests were used instead.
- The GAN-based augmentation in the architecture diagram was not implemented; classical augmentation (crop, flips, brightness/contrast, noise) was used.
