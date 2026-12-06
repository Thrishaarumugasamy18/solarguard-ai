# EL + IR shared-backbone multi-task experiments

> This is the legacy EL/IR-only experiment pipeline. The current RGB modality-head integration lives in [`../ml/`](../ml/)
> and is documented in [`../ml/README.md`](../ml/README.md); use [`../notebooks/realtime_project_xai_mtl.ipynb`](../notebooks/realtime_project_xai_mtl.ipynb)
> for the EL/IR/RGB workflow.

This folder turns the architecture in your review deck into runnable code that produces the **results chapter** of the
real-time project. Open `notebooks/SolarGuard_EL_IR_MTL_Experiments.ipynb`.

```
EL image (ELPV)  ┐                                         ┌─ Classification head ─ 13 classes ─┐
                 ├─ normalise + augment ─ SHARED BACKBONE ─┤                                    ├─ joint loss  L = w1·L_cls + w2·L_sev
IR image (thermal)┘   (EfficientNet-B0 by default; ResNet-18/34/50 supported)
                                                           └─ Severity head ─ Normal/Mild/Moderate/Critical (EL labels only)
                                      │
                       Grad-CAM / Grad-CAM++ on both heads -> heatmap fusion -> defect type + severity + overlay + maintenance priority
```

## What is new compared with the base paper and the single-task literature in your deck

| Gap in your "Problem identified / base paper" slides | What this implementation does about it | How it is *measured* |
|---|---|---|
| Single modality (EL **or** IR) | One backbone trained on **both** ELPV (EL) and Infrared Solar Modules (IR) | EL-only vs EL+IR experiment |
| No multi-task learning | Classification + severity heads, masked joint loss | multi-task vs classification-only vs severity-only |
| Duplicated computation | One feature extractor serves both tasks | parameters and latency of 1 model vs 2 models |
| Black-box predictions | Grad-CAM + Grad-CAM++ on both heads, fused overlay | **deletion/insertion AUC vs a random map**, **weight-randomisation sanity check** |
| Manual maintenance decisions | Priority recommendation + the SolarGuard website | priority distribution; EL heads-disagreement rate |

The scientifically interesting question the notebook answers with data (not assertions): *does sharing a backbone across
two imaging modalities and two tasks help, hurt, or make no difference?* Whatever the answer is, it is reported.

## Design decisions you must be able to defend in the viva

1. **The datasets are not paired.** An ELPV cell and an infrared image never show the same cell, so there is no per-sample "fusion". Each
   image is one modality; the model learns a *shared representation* (shared backbone) across both.
2. **Severity exists only for EL.** ELPV gives a defect probability (0, 1/3, 2/3, 1) which is mapped to Normal / Mild / Moderate / Critical.
   The infrared dataset has no severity labels, so the severity loss is **masked** for IR. The website therefore shows severity for EL
   findings only. This is a dataset-derived label, not a physically validated severity measure.
3. **Classification classes.** 13 outputs: `Normal`, `EL defect`, and the 11 IR fault types (`Cell, Cell-Multi, Cracking, Diode, Diode-Multi,
   Hot-Spot, Hot-Spot-Multi, Offline-Module, Shadowing, Soiling, Vegetation`). Mapping to your abstract:
   micro-cracks ≈ `Cracking`, dust/soiling = `Soiling`, hotspots = `Hot-Spot(-Multi)`. **Short circuits and discoloration have no labels in
   either dataset and are not modelled** - update the abstract/objective wording or add a dataset that has them.
4. **GAN augmentation** (diagram box "Normalisation & Augmentation (GAN)") is *not* implemented; classical augmentation is used. Say so, or
   list GAN augmentation as future work.
5. **Framework.** The code uses PyTorch (the website's model loader is PyTorch). Your deck lists TensorFlow/Keras; change the "Tools" slide.
6. **ELPV split caveat.** `labels.csv` has no module id, so cells of one module can be in different splits.
7. **Selection on validation only.** The test split is touched once per run, after training.

## Setup

```powershell
cd solar-guard-ai
py -3.11 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install torch torchvision                # or the CUDA build, see requirements-train.txt
pip install -r training\requirements-train.txt
git clone https://github.com/zae-bayern/elpv-dataset data\elpv
# download + unzip the Raptor Maps InfraredSolarModules dataset into data\infrared  (module_metadata.json + images/)
jupyter lab notebooks\SolarGuard_EL_IR_MTL_Experiments.ipynb
```

1. Run everything once with `QUICK = True` (minutes, CPU is fine) - this only proves the pipeline works.
2. Set `QUICK = False` and run again on a GPU (Google Colab / Kaggle T4: roughly 1-2 hours for the full table with 3 seeds; on a CPU expect days).
3. Copy figures and tables from `results/el_ir_mtl/` into the report (`summary.md` collects them; every figure is a PNG, every table a CSV).
4. The last sections export `model/model_config.json` + the checkpoint so the SolarGuard website uses your trained model.

The experiment notebook uses pretrained EfficientNet-B0 for both quick and full runs. Quick-mode metrics are only a
pipeline smoke test; compare report-quality runs on identical splits and seeds before claiming an accuracy improvement.
The website loader supports the matching `multitask_efficientnet_b0` checkpoint and Grad-CAM target.

## What is produced (`results/el_ir_mtl/`)

`fig_data_*.png` dataset audit · `fig_training_curves.png` · `fig_cls_confusion_all.png`, `fig_ir_confusion.png`, `fig_sev_confusion.png` ·
`fig_*_per_class_f1.png` · `fig_calibration_cls.png` · `fig_confident_errors.png` · `fig_comparison.png` · `fig_xai_gallery_EL|IR.png` ·
`fig_xai_faithfulness.png` · `table_comparison.csv` · `table_efficiency.csv` · `table_xai_faithfulness.csv` · `table_xai_randomisation.csv` ·
`table_maintenance_priority.csv` · `run_info.json` · `split.json` · `main_model_test_results.json` · `summary.md` · `runs/*.json` (per-seed histories).

## Writing the results chapter honestly

* Quote numbers only from a `QUICK = False` run with ≥ 3 seeds; report mean ± std (the tables already do).
* The generated "what the numbers say" sentences use *higher / lower / about the same*; if multi-task is not better, write that - a measured
  negative or neutral result with a clear explanation (different tasks/modalities competing for capacity, small EL set) is a valid finding.
* Do not compare your IR accuracy with published numbers as if the protocol were identical; splits differ.
* Grad-CAM is evidence about the model, not proof of a defect. No defect masks exist, so localisation accuracy was not measured.
* Cite: Buerhop-Lutz et al. 2018 / Deitsch et al. 2019 (ELPV, CC BY-NC-SA 4.0); the Infrared Solar Modules dataset (Raptor Maps) per its page; Selvaraju et al. 2017 (Grad-CAM); Chattopadhay et al. 2018 (Grad-CAM++); Petsiuk et al. 2018 (deletion/insertion); Adebayo et al. 2018 (sanity checks).

## Code map

| File | Role |
|---|---|
| `sgtrain/labels.py` | unified label space, ELPV probability -> severity level |
| `sgtrain/data.py` | dataset indexing, stratified splits, sampling weights |
| `sgtrain/model.py`, `torch_data.py`, `train.py` | network (same layout the website loads), data pipeline, training loop, Grad-CAM, faithfulness, latency |
| `sgtrain/evaluation.py`, `metrics.py` | all metrics (numpy, cross-checked against scikit-learn in the tests) |
| `sgtrain/xai_eval.py` | deletion/insertion curves |
| `sgtrain/report.py` | tables, figures, auto-generated findings |
| `sgtrain/experiments.py`, `export.py` | run an experiment over seeds; write checkpoint + website config |

Tests (no PyTorch needed): `cd training && python -m unittest discover -s tests -v`
