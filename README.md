# SolarGuard AI - Intelligent Solar Cell Inspection & Maintenance

Web application for an MCA project: **XAI-Guided Multi-Task Deep Learning Framework for Solar Cell Defect
Classification and Severity Estimation**. A solar-farm engineer uploads cell images, the *trained* model predicts the
defect class (and severity, if the model has that output), Grad-CAM shows what influenced the prediction, and the engineer
records review and maintenance decisions.

```
React + TypeScript + Tailwind (frontend)  <--REST-->  FastAPI (backend)  -->  PyTorch model + Grad-CAM
                                                                         -->  SQLite (history)  /  PDF + CSV reports
```

## What is real and what is not (please read)

* **No model is included.** You provide your trained checkpoint (see [`model/README.md`](model/README.md)). Until then the
  app shows **"Model not configured"** and refuses to analyse - it never shows sample or fake predictions.
* Only the classes/heads declared in `model/model_config.json` are shown. If your model has no severity head, the UI says
  *"Severity prediction unavailable - model not configured"*. The app never derives severity from a defect probability.
* The EL dataset (ELPV, 2,624 grayscale cells) has a defect-probability label (0, 0.3333, 0.6667, 1.0), not separate labels
  for micro-cracks, soiling, hotspots, short circuits or discoloration. Do not declare those classes unless you trained and
  validated them. EL images cannot show thermal hotspots.
* The ELPV-to-Mild/Moderate/Critical mapping is a *project baseline*, not a physically validated severity scale.
* Grad-CAM shows model attention; it is not proof of a defect. Every result carries an "AI-assisted - engineer must verify" notice.
* Dashboard inspection analytics use **only saved inspections**. The Model quality chart shows saved held-out test-set metrics from the SolarAI training reports, not accuracy on live inspections. There is no demo data and nothing is reported about energy loss or money.
* **Tested here vs. not:** see [Verification status](#verification-status).


## Prediction models

The backend prediction service uses the trained SolarAI project models in
`model/checkpoints/solar_ai/`: the modality classifier routes images to the EL or RGB
model, and predictions use the same EfficientNet-B0 architecture, ImageNet
normalization, EL severity/binary fusion, and Grad-CAM path as `solar_ai/predict.py`.
IR uses the SolarAI IR checkpoint when present; otherwise it falls back to the
website's configured IR model (`model/model_config.ir.json`). The checked-in
SolarAI project copy currently has no IR checkpoint, so this fallback is needed.
If neither IR checkpoint is available, the backend reports that IR prediction is
unavailable rather than inventing a result. The fallback config path can be
changed with `SOLAR_AI_IR_MODEL_CONFIG`.

The SolarAI RGB dataset has no severity labels. For display only, the app maps
Clean to Normal, Bird-drop/Dusty/Snow-covered to Mild, and Physical-damage/
Electrical-damage to Critical. The result labels this as a rule-based proxy and
shows the defect-model confidence as its source; it is not a trained or validated
severity prediction.

SolarAI checkpoints are copied into the project so inference does not depend on a
separate `solar_ai` folder. To use different SolarAI weights, set
`SOLAR_AI_MODELS_DIR` to a directory containing `modality/best.pt`,
`defect/best.pt`, and `el/best.pt` (and optionally `ir/best.pt`) before starting
the backend. These checkpoints were trained with the SolarAI dataset preparation
workflow; prediction does not require the raw dataset or frontend.

The saved SolarAI test reports currently show 81.7% RGB defect accuracy (macro-F1
0.758), 74.6% EL severity accuracy (macro-F1 0.550), 86.3% EL binary accuracy,
and 100% modality accuracy. These are dataset test-split results, not a guarantee
of real-world accuracy; use the reports produced by your current training run.

The separate `ml/` and `notebooks/realtime_project_xai_mtl.ipynb` workflow remains
available for training/exporting the shared-backbone model. See [`ml/README.md`](ml/README.md).

## Sign-in, administrator and attendance log

The website now requires sign-in. There are two roles:

| Role | Can do |
|---|---|
| **Administrator** (you) | Everything an employee can, plus the **Administration** page: create / deactivate employee accounts, reset passwords, end a person's session, view and export the **login / logout log**. Only admins can reload the model, clear stored images or delete all inspections. |
| **Employee** | Inspect, batch, history, analytics, maintenance planner, reports. |

**First start:** the backend creates one administrator using `ADMIN_USERNAME` / `ADMIN_PASSWORD` from `.env`
(see `.env.example`). If you leave `ADMIN_PASSWORD` empty, a random one-time password is printed in the backend console
- there is never a built-in default password. Sign in, open **Administration**, and add your employees.

**Attendance log:** every sign-in adds a row; it is closed with the reason *Signed out*, *Session expired*
(`SESSION_HOURS`, default 12), *Ended by admin* or *Account changed* (deactivation / password reset). Export it as CSV.
Passwords are stored as salted PBKDF2 hashes, session tokens only as hashes, 5 wrong passwords lock a username for 15 minutes,
and the last active administrator cannot be removed. Set `AUTH_REQUIRED=false` only for a private local demo.
Run the HTTPS site with `COOKIE_SECURE=true`.

## Folder structure

```
solar-guard-ai/
  backend/            FastAPI app (app/main.py), services, SQLite repository, tests, requirements.txt
  frontend/           React + Vite + TypeScript + Tailwind source
  model/              model_config.example.json, README.md, checkpoints/ (your weights go here)
  notebooks/          connect_trained_model.ipynb (template)
  data/               created at runtime: solarguard.db and stored images   (git-ignored)
  reports/            reserved for exported files
  .env.example
```

## Install on Windows

Prerequisites: **Python 3.10, 3.11 or 3.12** (PyTorch wheels lag behind the newest Python - avoid 3.13+ unless you checked),
**Node.js 20 or newer**, Git optional. Commands are for PowerShell, run from the project folder.

### 1. Backend

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

# PyTorch (choose ONE - see https://pytorch.org/get-started/locally/)
pip install torch torchvision                                         # CPU
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU

cd ..
copy .env.example .env
copy model\model_config.example.json model\model_config.json         # then edit it to match YOUR model
# put your checkpoint at model\checkpoints\solar_multitask.pth (or the path in model_config.json)

cd backend
uvicorn app.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000/docs> for interactive API docs and <http://127.0.0.1:8000/api/model-status> to see whether the
model loaded. If the model is missing the backend still starts and says exactly what to fix.

### 2. Frontend (second terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. In development Vite forwards `/api` to port 8000.

*Single-port alternative:* `npm run build` in `frontend`, then just run the backend - it serves `frontend/dist` at <http://127.0.0.1:8000>.

### 3. Connect your trained model

Follow [`model/README.md`](model/README.md) (config fields, checkpoint formats, custom architectures) or run
`notebooks/connect_trained_model.ipynb` from Jupyter (`pip install jupyter` in the same environment). After copying files,
press **Settings -> Reload model**; no restart is needed. Model loads **once** at start-up and is reused for every request.

### 4. Run the tests

```powershell
cd backend
python -m unittest discover -s tests -v
```

## Using the app

| Page | What it does |
|---|---|
| Dashboard | Saved test-set model accuracy, inspection totals, defect and severity charts, activity, priority list, model status; filters by date, batch, severity. Inspection analytics show an empty state until you save inspections. |
| Inspect Solar Cell | Drag-and-drop or choose a JPG/PNG, preview, **Analyze Solar Cell**, view prediction, heatmap, recommendation; then save (you choose whether images are kept), download PDF, or analyse another. |
| Batch Inspection | Many images, per-image status, failures do not stop the batch, summary, critical rows highlighted, CSV export. |
| Inspection History | Search, filter, sort, details drawer, notes, review and maintenance status, delete with confirmation. |
| Defect Analytics | Class and severity distribution, trend, critical findings by batch, maintenance status, batch comparison. |
| Maintenance Planner | Findings grouped Critical / Moderate / Mild / Normal; set pending, under maintenance, resolved, planned date and notes. |
| Reports | PDF per inspection, CSV export. |
| Settings | Profile (stored in the browser), model status and reload, storage controls (delete images / everything). |

**Storage behaviour:** an analysed image lives only in backend memory until you press *Save inspection*. Saving writes a row
to `data/solarguard.db` and, if you tick the box, the image + heatmap to `data/images/<id>/`. Everything stays on the computer
running the backend. Settings can delete stored images or all records.

## API

Base URL `http://127.0.0.1:8000`. Errors are always `{"error": {"code": "...", "message": "..."}}`.

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | Backend and model state. |
| GET | `/api/model-status` | Loaded state, device, supported heads/classes, Grad-CAM availability, config and checkpoint paths. |
| POST | `/api/model/reload` | Re-read config + checkpoint without restarting. |
| POST | `/api/predict` | multipart: `file` (required), `save` (bool), `store_images` (bool), `batch_id`, `batch_name`. |
| POST | `/api/predict/batch` | multipart: `files` (many), `batch_name`, `save` (default true), `store_images`. |
| POST | `/api/inspections/{id}/save` | JSON `{"store_images": true, "notes": "..."}` - saves a fresh analysis (kept in memory a short while). |
| GET | `/api/inspections` | Query: `q, tier, review_status, maintenance_status, batch_id, date_from, date_to, sort, order, limit, offset`. |
| GET | `/api/inspections/{id}` | One saved inspection. |
| PATCH | `/api/inspections/{id}` | JSON subset of `review_status, maintenance_status, planned_date (YYYY-MM-DD), notes, maintenance_notes`. |
| DELETE | `/api/inspections/{id}` | Also removes stored images. `DELETE /api/inspections?confirm=true` removes all. |
| GET | `/api/inspections/export.csv` | Same filters as the list. |
| GET | `/api/analytics` | Query: `date_from, date_to, batch_id, tier`. |
| GET | `/api/reports/{id}` | PDF (default) or `?format=json`. Saved inspections only. |

Status codes: 400 invalid/corrupt image, 413 too large, 415 wrong type, 422 invalid request body, 503 model not ready, 500 inference failure.

Example (PowerShell, `curl.exe`):

```powershell
curl.exe -F "file=@C:\data\cell_0001.png" http://127.0.0.1:8000/api/predict
```

```jsonc
{
  "id": "INS-20261024-4C0F5B", "filename": "cell_0001.png", "status": "completed", "saved": false,
  "model_name": "ResNet18 multi-task (ELPV)",
  "predicted_class": "Defective", "confidence": 0.91,
  "defect":   { "available": true, "class_name": "Defective", "confidence": 0.91,
                "probabilities": [ {"name": "Normal", "probability": 0.09}, {"name": "Defective", "probability": 0.91} ] },
  "severity": { "available": true, "class_name": "Likely defective", "confidence": 0.77, "dataset_label": "0.6667", "probabilities": [ ... ] },
  "tier": "moderate", "tier_label": "Moderate", "priority": "Medium",
  "recommendation": "Schedule a follow-up inspection and confirm the finding with a second method ...",
  "gradcam": { "available": true, "method": "gradcam", "target_layer": "layer4" },
  "images": { "original": "data:image/png;base64,...", "heatmap": "data:image/png;base64,...", "overlay": "data:image/png;base64,..." },
  "disclaimer": "This is an AI-assisted assessment ..."
}
```

Model not configured:

```jsonc
// HTTP 503
{ "error": { "code": "model_not_ready", "message": "No model configuration found. Create '...model_config.json' ..." } }
```

Defect-only model: `"severity": { "available": false, "message": "Severity prediction unavailable \u2014 model not configured" }`, `tier: "unrated"` for defective cells.

## Training the model (EL + infrared, multi-task)

`training/` and `notebooks/SolarGuard_EL_IR_MTL_Experiments.ipynb` train the shared-backbone model of the project (ELPV electroluminescence
+ Infrared Solar Modules thermal images; defect classification and severity at once), compare it with single-task baselines, evaluate the
Grad-CAM explanations quantitatively, and export the checkpoint to this website. See [`training/README.md`](training/README.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| Top bar shows **API offline** | Backend not running or wrong port. Start `uvicorn app.main:app --port 8000`. If you changed the port, set `VITE_BACKEND_URL` for `npm run dev`. |
| **Model not ready: not_configured** | Create `model/model_config.json` (copy an example). |
| **checkpoint_missing** | Put the weights at the path shown in the message or set `MODEL_CHECKPOINT_PATH` in `.env`. |
| **torch_missing** | `pip install torch torchvision` inside the activated virtual environment. |
| **load_error: checkpoint does not match architecture** | The class counts, `input_channels` or `architecture` in `model_config.json` differ from training. Fix the config, then *Reload model*. |
| "Cannot be loaded... weights_only" | Re-save `model.state_dict()`; only for your own files, `"allow_unsafe_pickle": true`. |
| Grad-CAM unavailable | `gradcam.target_layer` must name a convolutional layer (`layer4` for ResNet; `backbone.layer4` is added automatically for multi-task models). |
| Predictions look wrong | `input_size`, `mean`, `std`, `input_channels` and class **order** must equal training. |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| Port 8000 / 5173 busy | Use `--port 8001` and `VITE_BACKEND_URL=http://127.0.0.1:8001`; or stop the other program. |
| PDF has no pictures | The inspection was saved without keeping images (or images were deleted in Settings). |

## Moving to PostgreSQL later

All SQL lives in `backend/app/database/repository.py` behind `InspectionRepository`. Re-implement the same methods with
SQLAlchemy/psycopg and change one line in `backend/app/state.py`.

## Verification status

Built and checked in a sandbox with **no access to PyPI/npm** (so FastAPI, PyTorch and the frontend packages could not be installed there):

| Part | Status |
|---|---|
| Backend logic: config validation, image validation/preprocessing, tiering, SQLite persistence, filters, analytics, CSV, PDF | 32 automated tests pass. A test double stands in for the network, only inside tests. |
| API route handlers | Executed directly against a minimal FastAPI stand-in (17 routes register; save/patch/report/delete/CSV/analytics paths work). |
| `tests/test_api.py` (real HTTP) | Written, **not yet run** - skipped until FastAPI is installed. |
| PyTorch loading, real inference, Grad-CAM | **Not run** (no PyTorch available). Code follows the standard hook-based Grad-CAM; first run with your checkpoint is the real test. |
| Training package (`training/`): labels, parsers, splits, metrics (checked against scikit-learn), XAI math, reports, export config accepted by the app | 23 automated tests pass (no PyTorch needed). |
| Training loop, PyTorch data pipeline, Grad-CAM on the trained network, notebook | **Not run** (no PyTorch, no datasets in the build sandbox). Notebook statically checked (syntax, names, function signatures). Run `QUICK = True` first. |
| Frontend | All 22 TypeScript files parse; **not type-checked, built or viewed in a browser**. Run `npm install && npm run build` first and report any errors. |
