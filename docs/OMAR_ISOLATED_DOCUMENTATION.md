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

## 3. Local Flow Inspector Subtool (`ai/disease/inspect_flow.py` & `flow_visualizer.py`)

Built `ai/disease/inspect_flow.py` (`python -m ai.disease.inspect_flow --image <path>`), a local, API-free diagnostic mirror with two integrated inspection modes and optional weather prior flags (`--humidity`, `--temp`, `--rain`):

1. **Single-Image Deep Inspection (`inspect_image_flow`)**:
   - Captures RGB/HSV statistics, model parameter counts, 5-view TTA tensor statistics/margins/entropy, Top-10 raw logits and softmax probabilities, all 9 CNN `features[0..8]` block shapes/means/stds/sparsities, Top-8 final-block channels, Top-1 & Top-2 Grad-CAM heatmaps, and Quality Gate PASS/FAIL checks.
   - Outputs 4 diagnostic plots (`_flow_dashboard.png`, `_signal_and_logits.png`, `_cnn_layers.png`, `_internals.png`) along with `_flow.log` and `_flow_log.json`.

2. **Multi-Leaf & Dual-View Pipeline Mirror (`--multi-leaf`, `inspect_multi_leaf_flow`)**:
   - Runs the full multi-leaf + dual-view pipeline with `collect_diagnostics=True` and generates 6 visual outputs alongside `_multileaf.log` and `_multileaf_log.json`:
     - `_multileaf_annotated.jpg` — Color-coded bounding boxes with disease confidence, M3 severity tags, and M4 outlier markers.
     - `_multileaf_overview.png` — Raw vs annotated views, leaf health counts, Solid vs Natural vs Fused confidence bars, thread latency, and telemetry KPI card.
     - `_multileaf_crops.png` — Side-by-side `[SOLID]` vs `[NATURAL]` cuts matrix (up to 9 leaves = 18 cuts) with relation-colored frames.
     - `_multileaf_pipeline_journey.png` — Gate filtering funnel, execution stage timing waterfall, and 6-phase per-leaf pixel transformation strip (`Raw -> Retinex -> LAB+HSV Mask -> GrabCut -> Solid-BG -> Natural-BG`).
     - `_multileaf_studies.png` — Anomaly triage decision scatter, dual-view fusion delta study, M4 crop consensus vote diagram, and M6 Bayesian environmental prior shift (or Top-1/Top-2 margin sharpness).
     - `_multileaf_severity_and_guards.png` — M3 LAB lesion overlays (chlorosis/necrosis/dark necrosis) + field severity gauge, M1 Circularity vs Gabor Vein Density boundary + rejected fruit gallery, and M5 Retinex luminance shift histograms.

---

## 4. Multi-Leaf Detection, Deep Isolation, Zoomed-in Guard & Dual-View Pipeline

### `ai/disease/leaf_detector.py`
- **`YoloWorldLeafDetector`**: Thread-safe, lazy loader for `artifacts/yolov8s-worldv2.pt` (`max_box_ratio=0.95`) with expanded prompts and fruit-label filtering (`FRUIT_PROMPT_LABELS = {"tomato fruit"}`).
- **Edge-Guided Watershed & Zoomed-In Guard**: `_foliage_mask_lab_hsv`, `_edge_separated_foliage_mask`, and `_opencv_split_leaves` separate dense canopies only when `candidates == 0` or a single YOLO box covers `> 70%` of the frame with `>= 3` CV leaves. A compact-component **Zoomed-in Guard** preserves 1–2 large intact leaves (`solidity >= 0.44` when large) instead of letting internal veins shred them, while still allowing sprawling canopies (`solidity < 0.44`) into Watershed.
- **Deep GrabCut Studio Isolation (`isolate_leaf_on_solid_bg`)**: Uses Retinex normalization + mask-seeded `cv2.grabCut`, largest-connected-component filtering, CLAHE lightness balancing, and centering onto `256×256` studio gray (`STUDIO_BG_RGB`). Supports `return_intermediates=True` for step-by-step visualization.
- **Dual-View 18-Cut Extraction**: Each of up to `9` leaves emits both `crop_bytes` (solid-bg) and `natural_crop_bytes` (original field crop), yielding up to `18` total cuts per image.
- **Anomaly & Outlier Triage**: Scores every candidate on chlorosis, necrosis, powdery patches, texture energy, and canopy LAB outlier distance to prioritize the top `max_leaves` for inference.

### `ai/disease/pipeline.py`
- **`_fuse_dual_view_predictions` & `run_multi_leaf_pipeline`**: Classifies both `[Solid]` and `[Natural]` cuts per leaf via `ThreadPoolExecutor`, finds the inter-view relation (`consensus_agreement`, `same_crop_disease_fusion`, `cross_crop_conflict`, `natural_only_rescue`, `solid_only_fallback`), applies `FieldContext` priors if supplied, runs M4 consensus voting, and returns full timing & severity summaries (`pipeline_mode: "yolo_world_threaded_v2_dual_view"`).
- Exposed via `predict_multi_leaf_pipeline` in `ai/service.py`.

---

## 5. Real-World Field Resilience Upgrades (v2 — M1 to M6)

Real farm field testing exposed two critical failure modes:
1. Smooth round green tomato fruits were sometimes cropped as leaves and misclassified (e.g., `Late blight 61.8%`).
2. Heavily blighted, dried brown/curled leaves were under-detected compared to intact green leaves, and harsh sunlight/shadows shifted tissue color.

To solve these without retraining the CNN from scratch, six modular upgrades (**M1–M6**) were implemented:

| Module | File(s) | Description |
|---|---|---|
| **M1 — Geometric Fruit Guard** | `ai/disease/leaf_detector.py` | `_analyze_fruit_metrics` / `_is_smooth_fruit`: 4-signal filter using **Circularity Index** (`> 0.84`), **4-orientation Gabor Vein Density** (`< 2.5` with `circularity > 0.55`), **Aspect Ratio Guard** (`< 1.15` with `circularity > 0.72` & `vein < 4.5`), and Laplacian/glossiness checks. Exposes metrics for diagnostic auditing. |
| **M2 — Dead/Crispy Foliage Detection** | `ai/disease/leaf_detector.py` | Expanded `DEFAULT_LEAF_PROMPTS` with `"dry dead plant leaf"`, `"brown curled diseased leaf"`, `"wilted necrotic foliage"`, and `"yellow chlorotic leaf"`. Added `_is_dead_foliage_valid` to rescue textured brown/necrotic leaves while rejecting flat dark soil and overexposed white patches, boosting their triage score in `_opencv_split_leaves`. |
| **M3 — Disease Severity Index (%)** | `ai/disease/leaf_detector.py`, `ai/disease/pipeline.py` | `compute_severity_masks` & `compute_severity_index` using LAB thresholds (`a* > 138`, `L* < 55`, `b* > 155 & a* >= 120`) to quantify `severity_pct`, `chlorosis_pct`, `necrosis_pct`, `severity_grade` (`Early` / `Moderate` / `Severe`), and `action`, aggregated into `field_severity`. |
| **M4 — Crop Consensus Voting** | `ai/disease/pipeline.py` | `_summarize_consensus_votes` & `_apply_consensus_voting`: when `>= 3` leaves are classified and `>= 60%` agree on a crop prefix, matching leaves get `consensus_crop` while cross-crop outliers receive a `consensus_warning`. |
| **M5 — Multi-Scale Retinex Normalization** | `ai/disease/leaf_detector.py` | `_apply_retinex` (`sigmas=(15.0, 80.0, 250.0)`, 70% Retinex / 30% original blend) inside `isolate_leaf_on_solid_bg` before mask extraction and CLAHE balancing to suppress sun glare and deep canopy shadows. |
| **M6 — Environmental Bayesian Prior** | `ai/service.py`, `ai/disease/pipeline.py`, `ai/disease/inspect_flow.py` | `FieldContext` (`temperature_c`, `humidity_pct`, `rain_last_48h`), `compute_disease_prior`, and `_apply_prior_to_prediction` wired into `predict_leaf_disease`, `run_multi_leaf_pipeline`, and `inspect_flow.py` (`--temp`, `--humidity`, `--rain`). |

---

## 6. Leaf Splitter & Quality-Gate Engineering Fixes (Algorithmic Overhaul)

Diagnostic debugging on dense field canopies, wheat blades, and close-up leaf shots uncovered 6 root-cause bottlenecks in `ai/disease/leaf_detector.py`, `ai/advisory/image_quality.py`, and `ai/disease/pipeline.py`, which were resolved cleanly without adding any new external model weights:

1. **Luminance-Only M5 Retinex (`_apply_retinex`)**: Moved Retinex from per-channel RGB min-max stretching (which shifted yellow/brown lesions toward pink) to **LAB `L*` channel only** with `1%–99%` percentile clamping, preserving lesion hue/chrominance 100%.
2. **Interior Lesion Preservation (`isolate_leaf_on_solid_bg`, `_fill_mask_holes`)**: Closed small mask cracks (`7×7`) and filled interior contours both pre- and post-GrabCut so disease lesions inside leaf boundaries are never carved out as gray studio background; expanded target framing (`pad_fraction=0.06`).
3. **Calibrated M1 Gabor & Fruit Guard (`_analyze_fruit_metrics`)**: Zero-mean, L1-normalized Gabor kernels (`psi = pi/2`) calibrated `vein_density` from broken `575–2066` down to `0–15`; added ripe red/orange fruit and shiny-green (`median_tex < 14 + glossy > 0.03`) detection while exempting elongated blades (`aspect >= 1.65`) such as wheat.
4. **Soil, Clay & Bokeh Clutter Rejection (`_is_soil_or_non_leaf_clutter`)**: Added chlorophyll (`a* < 127`) + chrominance spread + median Laplacian checks to block bare soil clumps, stakes, and flat out-of-focus background bokeh before Watershed candidates enter triage.
5. **Watershed Over-Fragmentation & Hybrid IoU Merging (`_edge_separated_foliage_mask`, `_opencv_split_leaves`, `YoloWorldLeafDetector.detect_and_crop`)**: Removed lesion-tearing `edges_a` carving, filled base masks prior to `distanceTransform`, tuned peak spacing (`min_dim // 6`) and `min_box_ratio=0.008`, added crop-aware prompt injection (`crop_filter`), and implemented **Hybrid IoU Completion** (`IoU < 0.35`, `io_min < 0.55`) when YOLO detects fewer than 3 boxes.
6. **Quality Gate Calibration (`analyze_image_quality` & `pipeline.py`)**: Extended foliage Hue tolerance for diseased yellow-brown crops and added `studio_bg_rgb` foreground normalization so studio-isolated leaf crops are evaluated over leaf pixels rather than penalized by surrounding gray padding.

---

## 7. Verification & Test Results

- **Core Regression Suite (`tests/test_advisory.py`, `tests/test_biogrow_merged.py`)**: `11/11` passed.
- **V2, Zoomed-in Guard, Dual-View, Clutter Guard & Lesion Preservation Suite (`tests/test_v2_improvements.py`)**: `25/25` passed.
- **Combined Run**: `pytest tests/test_advisory.py tests/test_biogrow_merged.py tests/test_v2_improvements.py -v` → **36 passed, 0 failed**.
