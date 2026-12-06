# ml/ - shared-backbone training (ELPV EL + Raptor Maps IR + RGB modality task) with Grad-CAM

Implements the architecture from the Review deck. **Run `notebooks/realtime_project_xai_mtl.ipynb`.**
It trains on your machine and writes real results to `ml/results/<quick_run|full_run>/` - nothing is pre-filled.

## 1. Get the datasets (put them in `ml/data/`)

| Dataset | What it is | Expected layout |
|---|---|---|
| **ELPV** (EL images) | 2,624 grayscale 300x300 cells, defect probability 0 / 0.3333 / 0.6667 / 1.0, mono/poly type | `ml/data/elpv-dataset/` containing `labels.csv` (columns: image path, probability, type) and `images/` |
| **Raptor Maps InfraredSolarModules** (IR thermal) | 20,000 small thermal module crops, 12 classes: No-Anomaly (10,000), Cell, Cell-Multi, Cracking, Diode, Diode-Multi, Hot-Spot, Hot-Spot-Multi, Offline-Module, Shadowing, Soiling, Vegetation | `ml/data/InfraredSolarModules/` containing `module_metadata.json` (`image_filepath`, `anomaly_class` per image) and `images/` |
| **RGB PV datasets** | PV Panel Defect Dataset + Detect_solar_dust; folder labels are used only to balance the split | A root containing `PV Panel Defect Dataset/` and `Detect_solar_dust/` |

The notebook can try to download both (`AUTO_DOWNLOAD`). The class list and counts above were confirmed from a 2025 paper that uses
the IR data; the **file layouts are from my knowledge of the two repositories and could not be checked from my build environment**.
The loaders validate what they find and stop with an explicit message if a layout differs - they never guess labels.
Check each dataset's licence/terms before using it in a submitted report, and cite each source dataset and the base paper.

ELPV mono/poly labels train an **auxiliary cell-type head** on EL images. The RGB images train an
**auxiliary EL/IR/RGB modality head** on the shared backbone. Their folder labels are not
mapped to the existing defect or severity heads: this project does not claim RGB defect-class predictions. The website
exports still contain the existing EL and IR defect/severity heads; the cell-type and modality heads are training-only.
This objective is opt-in with `SOLARGUARD_USE_RGB=1`; the default EL/IR training behavior is unchanged.

The RGB preparation code is the project-adapted version of the supplied `prepare_data.py` workflow. It does not import
the missing external `config.py`; it resizes images to 256x256, removes near-duplicates, and writes a train/val/test
manifest consumed by `solarguard_mtl.data`.

### 1b. Two extra datasets: SolarFCD and PV mismatching faults

Put them in `ml/data/SolarFCD/` and `ml/data/PV_Mismatch/` (any folder names work if you pass the path).

| Dataset | Layout the loader expects | Loader |
|---|---|---|
| **SolarFCD** | `<Train/Test>/<Healthy, Electrical_Fault, Structural_Fault, Surface_Obstruction>/*.jpg` | `pv_datasets.load_solarfcd_records` |
| **Experimental data for Mismatching Faults of PV Modules** | `ProcessedData/<module>/ThermalData/Panel<N>_<Clean,Dirt,Shadow>.csv` and `.../ElectricalData/Panel<N>_<condition>*` | `pv_datasets.load_mismatch_records`, `mismatch_table` |

**Check what the loaders can read before using them:**

```
cd ml
python -m solarguard_mtl.pv_datasets --fcd "data/SolarFCD" --mismatch "data/PV_Mismatch"
```

The loaders were written from folder and file names, not from the file contents. The `ElectricalData` summary files
(`Panel1_Clean` etc.) showed as an Access-type file in Windows; if yours is `.mdb/.accdb`, export it to CSV from Access
(External Data > Export > Text File) and the loader will read it. Raw electrical files (`RawData/<module>/ElectricalData/PanelA_Clean` ...) are ~3.5 MB Access-type files; export them to CSV the same way. The inventory also reports **possible train/test leakage** in SolarFCD: file names like `Electrical (1)`, `Electrical (1)-E`, `Electrical (1)-EE` look like augmented copies of one photo, so if copies sit in both Train and Test your accuracy is inflated; check and fix before reporting results. The mismatch data has about 3 conditions per panel, so it is
for analysis (temperature rise, power loss vs the Clean run), **not** for training a network. SolarFCD has its own four
classes and no severity labels; the existing 13-class head is unchanged, so training on SolarFCD needs a separate head or
run (not done here).

## 2. Run

From PowerShell at the project root, configure the user-provided data locations and prepare the RGB cache:

```powershell
pip install -r ml\requirements.txt          # plus the PyTorch build for your machine
$env:SOLARGUARD_EL_ROOT = 'C:\Users\Star hp\Desktop\elpv-dataset'
$env:SOLARGUARD_RGB_ROOT = 'C:\Users\Star hp\Desktop\solar_dataset'
$env:SOLARGUARD_USE_RGB = '1'
python ml\prepare_data.py
jupyter notebook notebooks\realtime_project_xai_mtl.ipynb
```

The IR root defaults to `ml/data/InfraredSolarModules`. To replace it, set `SOLARGUARD_IR_ROOT` before launching
Jupyter. Start the notebook in the same PowerShell session so it inherits these variables.
The cache command refuses to overwrite an existing cache; use `python ml\prepare_data.py --overwrite` after changing
the source images or preprocessing options.

First run `QUICK_RUN = True` (pipeline check only), then `False`. A GPU (own or Colab/Kaggle) is strongly advised for ResNet-50.
Tests of the non-PyTorch logic: `cd ml && python -m unittest discover -s tests -v`.

## 3. What the notebook produces

`RESULTS.md` (all tables, written from the run), `results.json`, EL/IR confusion matrices (classification and severity),
held-out EL/IR/RGB modality-classification metrics,
multi-task vs single-task comparison with cost (parameters, ms/image), training curves, calibration plot, Grad-CAM gallery
(classification map, severity map, fused overlay), deletion-test faithfulness plot, maintenance-recommendation CSV and chart,
and two website exports (`model/model_config.el.json`, `model/model_config.ir.json` + checkpoints), checked by loading them with the
website's own backend.

## 4. Design decisions you should be able to defend in the viva

* **One shared ResNet-50, four training heads:** a unified 13-class EL/IR defect head, an EL/IR severity head, and auxiliary EL/IR/RGB modality and ELPV mono/poly cell-type heads. The website export retains only the original defect and severity heads.
* **Joint loss** `L = w_cls*L_cls + w_sev*L_sev + w_modality*L_modality + w_cell_type*L_cell_type` (defaults 1.0 / 0.5 / 0.25 / 0.1), class-weighted; severity labels are used only when available, and cell-type labels only for ELPV images.
* **Three input modalities, no pairing.** EL and IR use their existing defect/severity labels; RGB contributes only to modality recognition. This is joint training, not image-level fusion.
* **Severity labels:** ELPV's own probability levels; IR severity is a rule (`labels.py`) because the IR dataset has none - reported separately and labelled weak.
* **Baselines** share backbone, recipe and split, so differences come from multi-task learning, not tuning.
* **XAI:** Grad-CAM and Grad-CAM++ on both heads, fusion by averaging, and a quantitative deletion test against random order.
* **Not done:** RGB defect classification, GAN augmentation (diagram), thermal-hotspot claims from EL, physical power-loss estimation, repeated seeds/cross-validation.

## 5. Verification status

| Part | Status |
|---|---|
| Unit tests: label mapping, metrics, splits, dataset parsing, RGB cache integration, evaluation and reports | **29 passed** with `python -m unittest discover -s tests -v` from `ml/` |
| RGB preprocessing | **2,668 images cached**; 1,468 near-duplicates removed, 0 unreadable; split into 1,866 train / 401 validation / 401 test images |
| PyTorch model and real images | One real EL, IR and RGB image loaded and transformed; ResNet-18 CPU forward/backward smoke test passed. Full-cache loading and ResNet-50 training have not been run |
| Accuracy/F1 results | **None reported** - run the notebook to produce held-out metrics |
