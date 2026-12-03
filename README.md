<div align="center">

<h1><img src="docs/PhytoSync_Brand_Wordmark.png" width="320" alt="PhytoSync"></h1>

<img src="docs/PhytoSync_Smart_Farming_Banner.png" width="100%" alt="PhytoSync smart farming banner">

### AI-powered crop health and farm advisory platform

[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-111827?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Model-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Service-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-64%20Passing-16a34a?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

**Detect plant diseases from leaf images, monitor farm conditions, and turn field data into actionable agricultural guidance.**

[Quick Start](#-quick-start) · [Features](#-feature-showcase) · [Architecture](#-architecture) · [Results](#-results) · [Roadmap](#-roadmap) · [API](#-api-overview)

> [!IMPORTANT]
> PhytoSync is a prototype for local development and evaluation. Predictions and precautions are advisory and may be incorrect. Always confirm plant diagnosis and treatment with a qualified agricultural specialist.

</div>

---

## Overview

PhytoSync gives farmers and agricultural teams one accessible workspace for diagnosis and operational farm guidance. The application is split into a farmer-facing Flask platform and a standalone FastAPI image/advisory service.

## Try PhytoSync

- **[Open the live dashboard](https://phytosync-au9pllsx.manus.space/dashboard)** — hosted app with the disease models ready to try.
- **[Chat with the PhytoSync AI Agent on Telegram](https://t.me/PhytoSyncbot)** — the project-connected Telegram assistant.
- **Demo dashboard account — Mariam Hassan**
  - Email: `mariam@phytosync.app`
  - Password: `demo123`
  - [Sign in and open the dashboard](https://phytosync-au9pllsx.manus.space/login)

The demo account is shared. Please do not enter personal or sensitive information.

The central principle is simple:

> **The image classifier is the source of truth for plant-pathology output.**
>
> Soil moisture, weather, and farm context may inform irrigation and sustainability advice, but they cannot change or overwrite a disease label.

---

## Why PhytoSync?

Traditional agricultural tools often separate diagnosis from day-to-day farm management. PhytoSync connects them:

> **Computer vision identifies a potential plant disease, while farm and environmental context support irrigation and operational decisions—without allowing contextual data to override the disease classifier.**

It is built to keep each layer auditable: users can review the image result, the advisory inputs, and the explanation trace instead of receiving a single opaque answer.

---

## Feature Showcase

### Core AI

| Area | Capabilities |
|:---|:---|
| **Leaf disease diagnosis** | Image upload, camera capture, quality checks, confidence, alternatives, precautions, and Grad-CAM support |
| **Crop recommendation** | NPK, pH, climate, soil type, fertilizer guidance, and water requirements |

### Farm Intelligence

| Area | Capabilities |
|:---|:---|
| **Smart irrigation** | Crop-stage and weather-aware rules with soil moisture, temperature, humidity, and forecast rain |
| **Farm tracking** | Farm records, growth timeline, observations, disease logs, alerts, and sustainability context |

### Farmer Tools

| Area | Capabilities |
|:---|:---|
| **Farmer community** | Questions, answers, best responses, likes, categories, and community points |
| **Reports** | PDF-oriented farm and diagnosis report views |
| **Assistant** | Offline agronomy guidance plus optional Groq-hosted chatbot responses |

### IoT

| Area | Capabilities |
|:---|:---|
| **ESP32-CAM capture** | Validated private-network image capture endpoint |

---

## How It Works

```text
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   1. Capture│ -> │ 2. Analyze  │ -> │  3. Advise  │ -> │  4. Track   │
│ Leaf / ESP32│    │ Quality + AI│    │ Irrigation  │    │ Alerts / Log│
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

1. **Capture** — upload a leaf image, use the browser camera, or connect a private-network ESP32-CAM.
2. **Analyze** — validate image quality and classify the leaf with the configured PyTorch artifact.
3. **Advise** — combine crop context with weather and soil rules for traceable irrigation guidance.
4. **Track** — save observations, monitor growth and disease status, and review farm history.

---

## Architecture

### System architecture

<div align="center">
  <img src="docs/PHYTOSYCN-Architecture.png" alt="PhytoSync system architecture and farmer journey" width="100%">
</div>

*Conceptual architecture and product roadmap for PhytoSync.*

The diagram presents the full product vision: image and sensor acquisition, AI analysis, transparent recommendations, farmer approval, and continuous farm tracking.

**Current implementation:** Flask platform, FastAPI advisory service, disease baseline, crop recommendation, farm operations, and private-network ESP32 capture.

**Future model direction:** EfficientNet-B4 or another field-tested backbone may replace the current EfficientNet-B0 baseline after measured validation.

---

## Key Results

<div align="center">

| 38 | 45,770 | 11,079 | 98.73% | 0.9795 | 64 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| Disease/healthy classes | Training images | Validation images | Validation accuracy | Validation macro-F1 | Passing automated tests |

</div>

These metrics describe a **public PlantVillage-style validation baseline**. They are not organizer-held-out field results and do not guarantee accuracy on real-world or in-field images.

---

## Results

### Measured model results

The included baseline provides a reproducible reference point for the disease-classification workflow:

- **38** PlantVillage-style disease and healthy labels.
- **45,770** images used for training.
- **11,079** images used for validation.
- **98.73%** validation accuracy.
- **0.9795** validation macro-F1.
- Per-class metrics and raw/normalized confusion matrices stored with the checkpoint.

These are validation-split measurements, not official field-test results. The repository deliberately keeps that distinction visible so future results can be compared honestly.

### Verified platform results

The automated suite covers the Flask platform and FastAPI advisory service, including:

| Area | Verified behavior |
|:--|:--|
| Image safety | Invalid images and non-plant images are rejected with actionable warnings |
| Advisory engine | Rain-aware irrigation decisions return bounded sustainability scores and a trace |
| Network safety | ESP32 capture rejects public IP addresses and accepts only private/loopback targets |
| Crop workflows | Crop recommendation, farm creation, tracking, and alert flows are exercised |
| Community | Topics, answers, and engagement flows are tested |
| Assistant | Offline guidance and optional hosted-chat error handling are tested |

Latest full local run: **65 tests, 64 passed, 1 failed**. The failing `test_dashboard_marks_live_weather_and_shows_humidity` received the sample-weather fallback instead of the mocked live-weather result. No weather logic was changed in this pass; whether this failure predates the earlier restructuring is unverified.

### Farmer journey

1. **Set up a farm** and record crop and field context.
2. **Capture a leaf** through upload, browser camera, or an optional ESP32-CAM.
3. **Run quality checks** before model inference.
4. **Review the diagnosis** with confidence, alternatives, and precautions.
5. **Request irrigation advice** from soil, weather, and crop-stage context.
6. **Track progress** through observations, alerts, history, and reports.

The architecture intentionally separates diagnosis from irrigation logic: advice can react to farm context without changing the image classifier's label.

---

## Technology stack

| Layer | Technology |
|:--|:--|
| Web application | Flask 3, Flask-SQLAlchemy, Jinja2 |
| Image and advisory API | FastAPI, Pydantic, Uvicorn |
| Disease classification | PyTorch, TorchVision, EfficientNet-B0 |
| Multi-leaf detection | Ultralytics YOLO-World and CLIP |
| Crop recommendation | Scikit-learn, Pandas, NumPy |
| Database | SQLite locally; SQLAlchemy-compatible databases through `DATABASE_URL` |
| Image processing | Pillow |
| Optional assistant | Groq-compatible OpenAI Python client |
| Reporting | ReportLab, xhtml2pdf, pdfkit |
| Testing | Python `unittest`, Flask test client, FastAPI TestClient |

---

## Quick Start

```powershell
git clone https://github.com/amr-kzf/PhytoSync.git
Set-Location PhytoSync
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    py -3 -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item .env.example .env
}
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5144](http://127.0.0.1:5144).

Run the Quick Start in Windows PowerShell; `Set-Location PhytoSync` moves into the cloned repository before environment setup and launch. The install step is for a fresh virtual environment; the dependency ranges in `requirements.txt` are not a lockfile. Do not rerun it in an existing environment just to set up model assets. For environment variables, local-network access, the FastAPI service, tests, and model setup, continue with the sections below.

### Leaf upload modes

The Leaf diagnosis page has two explicit upload modes:

- **Single leaf** is the default and uses the existing whole-image `/api/disease/predict` classifier and Grad-CAM result.
- **Multiple leaves** calls `/api/disease/multi_leaf` first. If more than one leaf is detected, the page shows numbered boxes, a per-leaf legend, and selectable full results. Zero or one detected leaf uses the existing whole-image diagnosis path. If the multi-leaf request itself fails, the page falls back to `/api/disease/predict`.

Browser camera capture and ESP32-CAM use their existing paths and are not changed by the upload-mode choice.

---

## Environment configuration

| Variable | Purpose |
|:--|:--|
| `SECRET_KEY` | Flask session signing key |
| `DATABASE_URL` | SQLAlchemy database URL; SQLite is the default |
| `GROQ_API_KEY` | Optional hosted chatbot API key |
| `GROQ_MODEL` | Optional Groq model name |
| `STORMGLASS_API_KEY` | Optional Stormglass API key for live weather; profile locations are geocoded with Open-Meteo |
| `MAIL_SERVER` | Optional SMTP server |
| `MAIL_PORT` | Optional SMTP port |
| `MAIL_USE_TLS` | Enable or disable SMTP TLS |
| `MAIL_USERNAME` | Optional SMTP username |
| `MAIL_PASSWORD` | Optional SMTP password |
| `PHYTOSYNC_WEIGHTS` | Optional official model checkpoint path |
| `PHYTOSYNC_CLASS_NAMES` | Optional class-name JSON path |

Generate a persistent session key with:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Add the result to `SECRET_KEY` in `.env`. The `.env` file is private and must never be committed.

Legacy environment variable names remain backward-compatible in code, while new deployments should use the current `PHYTOSYNC_*` names.

The Flask development server listens on `0.0.0.0` for local-network access. Open `http://<your-computer-local-ip>:5144` from another device on the same network, and do not expose the development server directly to the public internet.

Run the FastAPI service separately:

```powershell
.\.venv\Scripts\python.exe -m uvicorn fieldguard.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

When the optional model variables are not configured, the included public PlantVillage baseline is used if available. Run launch, diagnostic, and test commands from the repository root so relative third-party and legacy artifact paths resolve consistently.

---

## API overview

| Method | Endpoint | Purpose |
|:--|:--|:--|
| `GET` | `/api/health` | Report service and model availability |
| `POST` | `/api/predict` | Upload and classify a leaf image |
| `POST` | `/api/advisory` | Return an irrigation action and audit trace |
| `POST` | `/api/esp32/capture` | Capture an image from a private-network ESP32-CAM |
| `POST` | `/api/disease/predict` | Existing Flask whole-image disease classifier |
| `POST` | `/api/disease/multi_leaf` | Detection-first Flask upload route with per-leaf results when multiple leaves are found |

Example prediction request:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict" `
  -F "file=@C:\path\to\leaf.jpg"
```

Image uploads are limited to 8 MB and are validated as real image payloads.

```text
Leaf image
    ↓
POST /api/predict
    ↓
Quality check
    ↓
EfficientNet-B0
    ↓
Disease label + confidence + precautions
```

---

## Model and evaluation

The bundled checkpoint is a **public PlantVillage baseline**, not an official organizer or held-out field model.

The checked-in run metadata includes:

- 45,770 training images
- 11,079 validation images
- 38 disease/healthy labels
- 98.73% validation accuracy
- 0.9795 validation macro-F1
- Per-class precision, recall, and support
- Raw and normalized confusion matrices

Recorded artifacts are available in [`artifacts/public_plantvillage_baseline/`](artifacts/public_plantvillage_baseline/).

These values describe the local validation split. They do not establish field performance, calibrated confidence, or a correct treatment recommendation.

### Model artifacts and local setup

Single leaf uses the existing whole-image classifier. Multiple leaves adds YOLO-World detection and an OpenAI CLIP text encoder, then classifies each detected crop with that same classifier.

| Artifact | Purpose and loader | Required path | Source and integrity |
|:--|:--|:--|:--|
| PlantVillage classifier | Single and Multiple modes; `ArtifactPredictor` builds EfficientNet-B0 and loads a PyTorch `state_dict` with `weights_only=True`. The paired JSON contains 38 labels. | `artifacts/public_plantvillage_baseline/best_model.pt` and `artifacts/public_plantvillage_baseline/class_names.json` | Already tracked on `main` as a regular Git file (not Git LFS); no model download is needed. The checkpoint is 16,519,353 bytes. Local-reference SHA-256 for the checkpoint: `a9e54487712b87ebe43d0328afc79c2c0dd9148e6408b6322d917a60383cbe71`. |
| YOLOv8s-WorldV2 | Multiple mode; loaded by `ultralytics.YOLOWorld`, then supplied with the app's leaf prompts. | `artifacts/yolov8s-worldv2.pt` | [Ultralytics YOLO-World docs](https://docs.ultralytics.com/models/yolo-world/) link the [official v8.4.0 asset](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt). The release metadata publishes SHA-256 `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792`; the local file is 25,923,032 bytes and matches it. |
| CLIP ViT-B/32 | Multiple mode; Ultralytics' `WorldModel` builds `clip:ViT-B/32` through its CLIP text-model wrapper. | `weights/clip/ViT-B-32.pt` | The [OpenAI CLIP implementation](https://github.com/openai/CLIP) defines the [official ViT-B/32 asset URL](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt). The URL's SHA-256 is `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`; the local file is 353,976,522 bytes and matches it. |

The classifier chooses a configured `PHYTOSYNC_WEIGHTS` / `PHYTOSYNC_CLASS_NAMES` pair first (with legacy `AGRISMART_*` fallback), then the tracked PlantVillage baseline. In the inspected environment, the optional `artifacts/current/` pair is absent, so the tracked baseline is active. The classifier checkpoint is already in `origin/main`; it is not one of the ignored detector downloads. The PlantVillage training data is not included.

#### Install and download on Windows

From the project root, create the directories and install the repository dependencies in a fresh `.venv` as shown in Quick Start. The verified environment used Ultralytics 8.4.223, PyTorch 2.15.0, torchvision 0.29.2, OpenCV 5.1.0, and the Ultralytics/CLIP Git repository at commit `7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40`. `open_clip_torch` and `transformers` are not used by this detector. The `clip` package is not listed in `requirements.txt`: Ultralytics' current `text_model.py` installs `git+https://github.com/ultralytics/CLIP.git` on first use if `import clip` fails. That fallback is unpinned and requires Git/network access.

Both detector paths are excluded from Git; confirm the exclusions with the `git check-ignore` command below. The app's detector path is resolved from the module location. In the verified Ultralytics settings, `WEIGHTS_DIR` is `weights` when commands run from the project root, so CLIP uses `weights/clip/`. The YOLO loader receives the explicit `artifacts/yolov8s-worldv2.pt` path.

The code can download missing weights automatically: the verified Ultralytics 8.4.223 checkpoint loader calls `attempt_download_asset` for a missing YOLO `.pt` asset, and its release asset is `v8.4.0`; CLIP's `clip.load` downloads missing `ViT-B/32` weights to `WEIGHTS_DIR/clip` and validates the URL SHA-256. Thus first use of Multiple leaves needs internet if the files or the CLIP package are absent. A bad existing CLIP file is warned about and re-downloaded by that loader; verify and preserve any existing file before first use. A bad existing YOLO file is not checksum-repaired by that loader and can fail to load. With dependencies and both correct files already present, inference can run without downloading these model assets; a clean-clone/offline setup was not tested.

To download manually without silently replacing an existing file, use the official URLs and published hashes below. The temporary `.download` files are left in place if a download or hash check fails; inspect them before deciding whether to remove them.

```powershell
New-Item -ItemType Directory -Force artifacts, weights\clip | Out-Null

$assets = @(
    [pscustomobject]@{
        Url = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt'
        Path = (Join-Path (Get-Location) 'artifacts\yolov8s-worldv2.pt')
        Sha256 = '9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792'
    },
    [pscustomobject]@{
        Url = 'https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt'
        Path = (Join-Path (Get-Location) 'weights\clip\ViT-B-32.pt')
        Sha256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    }
)

foreach ($asset in $assets) {
    $temporaryPath = "$($asset.Path).download"
    if ((Test-Path -LiteralPath $asset.Path) -or (Test-Path -LiteralPath $temporaryPath)) {
        throw "Refusing to overwrite existing model or download: $($asset.Path)"
    }
}

foreach ($asset in $assets) {
    $temporaryPath = "$($asset.Path).download"
    Invoke-WebRequest -UseBasicParsing -Uri $asset.Url -OutFile $temporaryPath
    $actualHash = (Get-FileHash -LiteralPath $temporaryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $asset.Sha256) {
        throw "SHA-256 mismatch for $($asset.Path); temporary file was retained."
    }
    [System.IO.File]::Move($temporaryPath, $asset.Path)
}

Get-FileHash artifacts\yolov8s-worldv2.pt, weights\clip\ViT-B-32.pt -Algorithm SHA256
```

#### Check that the artifacts load

Run the app and diagnostics from the repository root. The first command checks the active classifier through its existing predictor interface. The second runs the existing multi-leaf inspector, which exercises YOLO-World, CLIP prompt encoding, and the per-crop classifier. Outputs are written under `%TEMP%`.

```powershell
if (-not (Test-Path -LiteralPath 'artifacts\public_plantvillage_baseline\best_model.pt')) {
    throw 'Tracked classifier checkpoint is missing.'
}
if (-not (Test-Path -LiteralPath 'artifacts\public_plantvillage_baseline\class_names.json')) {
    throw 'Tracked classifier class list is missing.'
}
Get-FileHash artifacts\public_plantvillage_baseline\best_model.pt -Algorithm SHA256

$imagePath = 'C:\path\to\your\leaf-image.jpg'
if (-not (Test-Path -LiteralPath $imagePath)) {
    throw 'Set $imagePath to an existing local leaf image.'
}
& .\.venv\Scripts\python.exe -c "import sys; from pathlib import Path; from utils.disease_model import get_active_predictor; predictor, mode, _ = get_active_predictor(); result = predictor.predict_bytes(Path(sys.argv[1]).read_bytes(), generate_cam=False); print(mode, result.label, result.confidence)" $imagePath
$outputDir = Join-Path $env:TEMP ("PhytoSync-model-check-" + [guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -m model.detection.inspect_flow --image $imagePath --crop tomato --multi-leaf --output-dir $outputDir
```

To check that Git will continue to ignore the two downloaded model files, run `git check-ignore -v artifacts/yolov8s-worldv2.pt weights/clip/ViT-B-32.pt`.

#### Licenses and attribution

The fine-tuned tomato field checkpoint (`artifacts/finetuned_field.pt`) is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was trained using these datasets, also provided under CC BY 4.0:

- Oni, Mangsura Kabir, and Tabia Tanzin Prama. [Tomato Leaf Image Dataset for Disease Analysis in Real-World Environment, v1](https://doi.org/10.17632/rnbsw72zb5.1). Mendeley Data, 2024. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Ramin Uddin Laskar and Bhagwan Sahay Meena. [Paired tomato leaf images and nine-channel field sensor data for disease and pest damage detection (Barak Valley, Assam, India)](https://doi.org/10.5281/zenodo.23969986). Zenodo, 2026. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [Ultralytics package license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and the [Ultralytics CLIP fork license](https://github.com/ultralytics/CLIP/blob/main/LICENSE) identify their code as AGPL-3.0. The [original YOLO-World license](https://github.com/AILab-CVC/YOLO-World/blob/master/LICENSE) is GPL-3.0; Ultralytics' model documentation says its YOLO-World weights were migrated from that repository and credits its authors. The [OpenAI CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE) is MIT for its code. These are separate from PhytoSync's [MIT license](LICENSE). The upstream pages do not establish a separate asset-only redistribution grant for every checkpoint, and this repository's classifier metadata does not document the PlantVillage dataset's license. Review upstream and dataset terms before redistributing weights or offering a public service; do not infer that the repository MIT license clears third-party code, weights, or training data.

These are local-reference SHA-256 values for the files checked in this environment, not independent signatures. The YOLO value matches GitHub's published release digest; the CLIP value matches the checksum embedded in the official model URL and verified by its loader. The classifier value is only a local reference because no upstream checkpoint checksum was identified.

<div align="center">
  <img src="docs/confusion-matrix-normalized.png" alt="Normalized confusion matrix for the public PlantVillage baseline" width="85%">
</div>

*Normalized confusion matrix from the public baseline validation run.*

### Train or evaluate a baseline

PlantVillage data is not included and must be obtained separately under its applicable terms.

```powershell
python -m model.prepare_plantvillage `
  --source-dir C:\path\to\PlantVillage\raw\color `
  --output-dir data

python -m model.train `
  --train-dir data\train `
  --val-dir data\val `
  --output-dir artifacts\my_model `
  --epochs 5

python -m model.evaluate `
  --weights artifacts\my_model\best_model.pt `
  --class-names artifacts\my_model\class_names.json `
  --data-dir data\val `
  --output-dir artifacts\my_model\evaluation
```

For single-image inference:

```powershell
python -m model.predict `
  --image C:\path\to\leaf.jpg `
  --weights artifacts\my_model\best_model.pt `
  --class-names artifacts\my_model\class_names.json
```

Do not use a held-out test set for training or model selection.

---

## Roadmap

### ML and Data

- [ ] Add official held-out evaluation data and a versioned benchmark report.
- [ ] Calibrate confidence thresholds and publish reliability diagrams.
- [ ] Expand field-domain validation with clearly licensed, geographically diverse images.

### Platform

- [ ] Add production authentication, authorization, rate limiting, audit logs, and secure secret management.
- [ ] Add multilingual farmer guidance with reviewed Arabic and English content.
- [ ] Package the services with Docker and a documented production deployment.
- [ ] Add CI for tests, linting, dependency checks, and model-artifact integrity.
- [ ] Improve accessibility, mobile capture UX, and low-connectivity workflows.

### IoT

- [ ] Connect validated sensor ingestion, device health, freshness checks, and consent-based alerts.
- [ ] Add controlled actuator safety, approval rules, and offline/fail-safe behavior.

The roadmap distinguishes engineering improvements from model claims: a feature is not treated as production-ready until it has a reproducible test and documented limitations.

---

## Project structure

```text
PhytoSync/
├── app.py                         # Flask launch entry point
├── webapp/                        # Flask config, models, routes, and seed data
│   ├── routes/                    # Auth, community, crop, disease, and chatbot blueprints
│   └── seed/                      # Demo crop and platform data
├── fieldguard/                    # Standalone FastAPI advisory/image service
│   ├── main.py
│   ├── schemas.py
│   └── services/
├── model/                         # Classifier training, prediction, evaluation, preparation
│   └── detection/                 # YOLO-World detector, pipeline, and inspect_flow CLI
├── utils/                         # Shared classifier, mail, avatar, and crop helpers
├── templates/                     # Flask/Jinja pages
├── static/                        # CSS, JavaScript, and images
├── tests/                         # Unit and integration tests
├── artifacts/
│   ├── public_plantvillage_baseline/ # Included classifier baseline and evaluation
│   └── yolov8s-worldv2.pt          # Local, ignored detector weights
├── weights/clip/ViT-B-32.pt       # Local, ignored CLIP weights
├── docs/                          # Architecture, walkthrough, and integration decisions
├── report/                        # Model reporting
├── downloaded_test_leaves/        # Local test images, ignored
├── downloaded_from_google/        # Local diagnostic images, ignored
├── scratch/                       # Local diagnostics, ignored
└── requirements.txt
```

`instance/` holds local runtime data, and `.venv/` is the project environment. The `scripts/` directory is currently empty; the detector diagnostic command lives in `model/detection/inspect_flow.py`. Local databases, `.env`, virtual environments, scratch files, downloaded images, and detector weights are excluded from Git. A legacy reference snapshot is retained in an external archive and is not part of the runnable project.

### Known limitations

- Automatic detection can still fragment some close-up leaves (including the grape close-up used during integration). Use **Single leaf** for that case; no detector tuning is claimed by this restructuring.
- A previous local server connection ended during a grape-image request. Its cause was not established. The Flask test client has returned successful responses for the multi-leaf baseline and the Cedar photo, but that does not explain the earlier exit.

---

## Data and responsible-use notes

- The public baseline may not generalize to field conditions, uncommon crops, poor lighting, or out-of-domain images.
- Image-quality checks are heuristic and do not replace human verification.
- Model confidence is not a calibrated probability of treatment success.
- Crop-protection guidance is informational and must be checked against local extension advice and product labels.
- The Flask demo is not configured as a production multi-user deployment.
- A production deployment should use strong secrets, HTTPS, secure database credentials, authorization checks, rate limiting, logging, backups, and managed hosting.

---

## License

This project is licensed under the [MIT License](LICENSE).

Third-party datasets, assets, model weights, and documentation may be subject to separate licenses or redistribution terms.
