# Connecting your trained model

SolarGuard AI **never trains a model and never substitutes another one.** It loads the checkpoint you provide, once,
when the backend starts. Until you do, the app shows *Model not configured* and refuses to produce predictions.

## 1. Place the files

```
model/
  model_config.json            <- you create this (copy one of the *.example.json files)
  checkpoints/
    solar_multitask.pth        <- your trained weights
```

`model_config.json` and `checkpoints/*` are git-ignored.

## 2. Describe the model in `model_config.json`

| Field | Meaning |
|---|---|
| `checkpoint` | Path to the weights, relative to the project root. |
| `architecture` | `resnet18/34/50` (one head), `multitask_resnet18/34/50` (shared backbone + defect + severity heads), `torchscript`, or `custom`. |
| `input_size`, `input_channels`, `mean`, `std` | **Exactly** the preprocessing used in training. Images are resized (bilinear), converted to 1 or 3 channels (grayscale is replicated to RGB), scaled to 0-1 and normalised. |
| `heads.defect.classes` | Class names **in output-index order**. Exactly one or more must have `"is_normal": true`. |
| `heads.severity.classes` | Class names in output-index order, each with a `tier`: `normal`, `mild`, `moderate` or `critical`. Optional `dataset_label`. Leave the whole `severity` head out if your model has none. |
| `gradcam` | `target_layer` (a convolutional layer, default `layer4`), `method` (`gradcam` / `gradcampp`), `target_head`. |

Optional `"severity_applies_to_defect_classes": ["Normal", "EL defect"]` limits severity to findings whose predicted defect class is in
the list (use it when severity was trained on one image type only, e.g. electroluminescence). For any other finding the app says severity was
not validated instead of showing a number. A ready-made config for the EL + infrared model is `model_config.el_ir.example.json`
(produced by `training/`).

Only the heads you declare are activated. A model with no `severity` head shows
*"Severity prediction unavailable - model not configured"* and defective cells are shown as
*"Defective - severity not estimated"*. The app never turns a defect probability into a severity score.

### Important honesty notes

* **Defect categories.** The desired categories (micro-cracks, dust/soiling, hotspots, short circuits, discoloration) are shown **only if your trained model outputs them**. The ELPV EL dataset provides a per-cell defect probability (0, 0.3333, 0.6667, 1.0) and a module type - not separate labels for each physical defect type, and EL images cannot show thermal hotspots. Declare only the classes you really trained.
* **Severity tiers.** Mapping ELPV labels to Mild/Moderate/Critical (see `model_config.example.json`) is a *project decision*. It is dataset-derived and is not a physically validated engineering severity scale. The app labels it that way.

## 3. Checkpoint formats

The default loader uses `torch.load(..., weights_only=True)` for safety, so save a **state dict**:

```python
torch.save(model.state_dict(), "model/checkpoints/solar_multitask.pth")
# or a dict containing it:  {"model_state_dict": model.state_dict(), "epoch": 30}
```

Keys beginning with `module.` (from `DataParallel`) are handled. For `multitask_*` architectures the keys must be
`backbone.*`, `defect_head.*`, `severity_head.*` - the notebook `notebooks/connect_trained_model.ipynb` contains a class that produces exactly that.
If you only have a fully pickled model, either re-save `state_dict()` or (only for files you created yourself)
set `"allow_unsafe_pickle": true`.

## 4. Custom architectures

```json
{ "architecture": "custom", "custom_module": "model/my_model.py", "checkpoint": "...", "heads": { ... } }
```

```python
# model/my_model.py
def build_model(config: dict):      # config = {"heads": {"defect": [names], ...}, "input_channels": 3, "input_size": [h, w]}
    return MyNet(...)               # forward() returns a tensor (one head) or {"defect": logits, "severity": logits}
```

For Grad-CAM, `gradcam.target_layer` is the dotted name of a conv layer, e.g. `"features.28"`.

## 5. Check it

Start the backend, then open **Settings** in the web app (or `GET /api/model-status`). After changing files, press
**Reload model** (or `POST /api/model/reload`) - no restart needed. Errors name the exact missing file or mismatching class count.
