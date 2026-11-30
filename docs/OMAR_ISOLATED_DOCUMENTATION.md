# PhytoSync — Comprehensive Engineering & Development Documentation (`omar-isolated`)

This document is a complete technical record of all architectural refactoring, diagnostic tooling, multi-leaf isolation pipelines, real-world field resilience upgrades (v2), and bug fixes implemented on top of `PhytoSync-main`.

---

## 1. Environment & Dependency Setup

- Created a local Python `3.15.2` virtual environment at `.venv/` (excluded from Git).
- Installed project dependencies from `requirements.txt` (omitting `h5py`, which fails to build on Python 3.15 due to missing system `hdf5.dll` and is only required by the legacy `.h5` converter in `ai/disease/legacy_reference.py`).
- Installed runtime vision & zero-shot detection packages: `ultralytics`, `opencv-python`, and `clip` (installed from the Ultralytics CLIP GitHub archive alongside `ftfy`, `regex`, `tqdm`, `wcwidth`, and `colorama`).
- Downloaded local model weights (all excluded from Git commits so collaborators can use their shared copies):
  - `artifacts/yolov8s-worldv2.pt` (~24.72 MB) — YOLO-World v2 zero-shot detector
  - `weights/clip/ViT-B-32.pt` (~337.58 MB) — CLIP ViT-B/32 text-image encoder
  - `artifacts/public_plantvillage_baseline/best_model.pt` (~15.75 MB) — EfficientNet-B0 PlantVillage classifier

---

## 2. Codebase Reorganization (AI / Webapp / API / Data Separation)

Reorganized the flat repository layout into clean, decoupled packages and removed the obsolete `model/`, `utils/` (including `utils/disease_model.py`), and `fieldguard/` directories:

### `ai/` — Machine Learning, Computer Vision & Advisory Logic
- **`ai/disease/`**: Relocated `predict.py`, `train.py`, `evaluate.py`, `gradcam.py`, `prepare_plantvillage.py`, `prepare_plantdoc.py`, and `legacy_reference.py` from `model/`, updating internal imports in `evaluate.py` and `predict.py`.
- **`ai/crop/`**: Relocated `prediction_model.py`, `train_crop_model.py`, and `water_requirements.py` from `utils/`, updating dataset and pickle paths to point to `data/Crop_recommendation_dataset_fixed.csv` and `artifacts/crop_app.pkl`.
- **`ai/advisory/`**: Relocated `schemas.py`, `advisory.py`, and `image_quality.py` from `fieldguard/`, updating internal imports in `advisory.py`.
- **`ai/service.py`**: Created a unified service facade exporting `get_active_predictor`, `get_predictor_status`, `predict_leaf_disease`, `predict_multi_leaf_pipeline`, `predict_crop_recommendation`, `recommend_fertilizer`, `irrigation_advice`, `precautions_for`, `sustainability_score`, `crop_water_requirements`, and `analyze_image_quality` — eliminating duplicate model-loading logic between Flask and FastAPI.

### `api/` — Standalone FastAPI Service
- Relocated `fieldguard/main.py` to `api/main.py` and updated it to delegate inference and advisory calls to `ai.service` and `ai.advisory.schemas`.

### `webapp/` — Flask Web Application
- Moved `app.py`, `config.py`, `extensions.py`, `models.py`, `localization.py`, `templates/`, and `static/` into `webapp/`.
- Organized blueprints into `webapp/routes/` (`auth.py`, `chatbot.py`, `community.py`, `crop_prediction.py`, `crop_tracking.py`, `disease_detection.py`), web-only helpers into `webapp/utils/` (`answer_validator.py`, `avtar.py`, `mailer.py`), and database seeders into `webapp/seed/` (`seed_crops.py`, `seed_demo_data.py`).
- Kept a thin root `app.py` (`from webapp.app import app, db`) so `python app.py` continues to launch on port `5144`.

### `data/` & `tests/`
- Relocated `Crop_recommendation_dataset_fixed.csv` to `data/Crop_recommendation_dataset_fixed.csv`.
- Updated imports and `@patch(...)` targets across `tests/test_advisory.py`, `tests/test_biogrow_merged.py`, `tests/test_chatbot.py`, `tests/test_full_platform.py`, and `tests/test_localization.py`.

---

## 3. Local Flow Inspector Subtool (`ai/disease/inspect_flow.py`)

Built `ai/disease/inspect_flow.py` (`python -m ai.disease.inspect_flow --image <path>`), a local, API-free diagnostic tool with two integrated inspection modes:

1. **Single-Image Deep Inspection (`inspect_image_flow`)**:
   - Captures RGB/HSV statistics, model parameter counts, 5-view TTA tensor statistics/margins/entropy, Top-10 raw logits and softmax probabilities, all 9 CNN `features[0..8]` block shapes/means/stds/sparsities, Top-8 final-block channels, Top-1 & Top-2 Grad-CAM heatmaps, and Quality Gate PASS/FAIL checks.
   - Outputs 4 diagnostic plots (`_flow_dashboard.png`, `_signal_and_logits.png`, `_cnn_layers.png`, `_internals.png`) along with `_flow.log` and `_flow_log.json`.

2. **Multi-Leaf Pipeline Inspection (`--multi-leaf`, `inspect_multi_leaf_flow`)**:
   - Runs both the single-image deep inspection and the full multi-leaf pipeline, saving `_multileaf_annotated.jpg`, `_multileaf_overview.png` (health breakdown + per-leaf confidence & thread latency), `_multileaf_crops.png` (isolated leaf gallery with detection & classification confidence), `_multileaf.log`, and `_multileaf_log.json`.

---

## 4. Multi-Leaf Detection, Deep Isolation & Threaded Pipeline (v1)

### `ai/disease/leaf_detector.py`
- **`YoloWorldLeafDetector`**: Thread-safe, lazy loader for `artifacts/yolov8s-worldv2.pt` with configurable prompts and fruit-label filtering (`FRUIT_PROMPT_LABELS = {"tomato fruit"}`).
- **Edge-Guided Watershed Fallback**: `_foliage_mask_lab_hsv`, `_edge_separated_foliage_mask` (Canny edges on LAB `L*` and `a*` channels), and `_opencv_split_leaves` (local-maxima distance transform + `cv2.watershed`) to separate individual overlapping leaves when YOLO-World returns fewer than 3 leaf boxes.
- **Deep GrabCut Studio Isolation (`isolate_leaf_on_solid_bg`)**: Uses mask-seeded `cv2.grabCut`, largest-connected-component filtering, CLAHE lightness balancing, and alpha-blended centering onto a `256×256` neutral PlantVillage-like gray studio background (`STUDIO_BG_RGB = (176, 178, 174)`).
- **Anomaly & Outlier Triage (`_score_leaf_features`, `_rank_candidates_by_anomaly`)**: Scores every candidate leaf on chlorosis, necrosis, powdery patches, texture energy, and canopy LAB outlier distance so only the Top-K most suspicious/distinctive leaves are forwarded to EfficientNet-B0.

### `ai/disease/pipeline.py`
- **`run_multi_leaf_pipeline`**: Uses `ThreadPoolExecutor` to classify isolated leaf crops concurrently, records triage statistics (`total_candidates_scanned`, `selected_for_ai`, `skipped_by_triage`), aggregates healthy/diseased/unclear counts, and renders color-coded bounding-box overlays (`_draw_annotations`).
- Exposed via `predict_multi_leaf_pipeline` in `ai/service.py`.

---

## 5. Real-World Field Resilience Upgrades (v2 — M1 to M6)

Real farm field testing exposed two critical failure modes:
1. Smooth round green tomato fruits were sometimes cropped as leaves and misclassified (e.g., `Late blight 61.8%`).
2. Heavily blighted, dried brown/curled leaves were under-detected compared to intact green leaves, and harsh sunlight/shadows shifted tissue color.

To solve these without retraining the CNN from scratch, six modular upgrades (**M1–M6**) were implemented:

| Module | File(s) | Description |
|---|---|---|
| **M1 — Geometric Fruit Guard** | `ai/disease/leaf_detector.py` | Upgraded `_is_smooth_fruit` into a 4-signal filter: **Circularity Index** (`4π·Area / Perimeter² > 0.72`), **4-orientation Gabor Vein Density** (`< 2.5` with `circularity > 0.55`), **Aspect Ratio Guard** (`< 1.15` with `circularity > 0.65`), plus the original Laplacian texture + HSV glossiness check. |
| **M2 — Dead/Crispy Foliage Detection** | `ai/disease/leaf_detector.py` | Expanded `DEFAULT_LEAF_PROMPTS` with `"dry dead plant leaf"`, `"brown curled diseased leaf"`, `"wilted necrotic foliage"`, and `"yellow chlorotic leaf"`. Added `_is_dead_foliage_valid` to rescue textured brown/necrotic leaves while rejecting flat dark soil and overexposed white patches, boosting their triage score in `_opencv_split_leaves`. |
| **M3 — Disease Severity Index (%)** | `ai/disease/leaf_detector.py`, `ai/disease/pipeline.py` | Added `compute_severity_index` using LAB thresholds (reddish-brown necrosis `a* > 138`, dark necrosis `L* < 55`, chlorosis `b* > 155` & `a* >= 120`) to quantify `severity_pct`, `severity_grade` (`Early` / `Moderate` / `Severe`), `lesion_px`, `total_leaf_px`, and `action`. Aggregated across all detected leaves into `field_severity` in `run_multi_leaf_pipeline` (`pipeline_mode: "yolo_world_threaded_v2"`). |
| **M4 — Crop Consensus Voting** | `ai/disease/pipeline.py` | Added `_apply_consensus_voting`. When ≥ 3 leaves are classified and ≥ 60% agree on the same crop prefix, leaves matching the consensus receive `consensus_crop`, while cross-crop outliers receive a `consensus_warning`. |
| **M5 — Multi-Scale Retinex Normalization** | `ai/disease/leaf_detector.py` | Added `_apply_retinex` (`sigmas=(15.0, 80.0, 250.0)`, 70% Retinex / 30% original blend) inside `isolate_leaf_on_solid_bg` before mask extraction and CLAHE balancing to suppress sun glare and deep canopy shadows. |
| **M6 — Environmental Bayesian Prior** | `ai/service.py` | Added `FieldContext` (`temperature_c`, `humidity_pct`, `rain_last_48h`, `region`, `extra_notes`), `compute_disease_prior`, and `_apply_prior_to_prediction`, integrated into `predict_leaf_disease(..., field_context=...)` to adjust class confidences based on field weather/humidity conditions. |

---

## 6. Verification & Test Results

- **Core Regression Suite (`tests/test_advisory.py`, `tests/test_biogrow_merged.py`)**: `11/11` passed.
- **V2 Field Resilience Suite (`tests/test_v2_improvements.py`)**: `17/17` passed, covering all six modules (M1–M6):
  - M1: Round green ball rejected as fruit; jagged veined leaf accepted.
  - M2: Brown necrotic textured patch accepted; flat black soil and pure white overexposure rejected.
  - M3: Healthy green leaf scores low severity; necrotic leaf scores high severity; all required keys verified.
  - M4: Cross-crop outlier flagged with `consensus_warning`; majority leaves clean; `< 3` leaves skipped safely.
  - M5: Retinex output shape/dtype and glare normalization verified.
  - M6: Humid/rainy context boosts `Tomato___Late_blight`; hot/dry context boosts `Tomato___Tomato_mosaic_virus`; empty context safe; `_apply_prior_to_prediction` sets `env_prior_applied=True`.
- **Combined Run**: `pytest tests/test_advisory.py tests/test_biogrow_merged.py tests/test_v2_improvements.py -v` → **28 passed, 0 failed**.
