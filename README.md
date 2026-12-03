# Multimodal 3D Vision Mamba and TabPFN Pipeline for Alzheimer's Disease Staging

## Description

An end-to-end, leakage-free multimodal machine learning pipeline for three-class Alzheimer's disease staging—Cognitively Normal (**CN**), Mild Cognitive Impairment (**MCI**), and Alzheimer's Disease (**AD**)—combining 3D T1-weighted structural brain MRI (from ADNI) with clinical, cognitive, and genetic assessments (from ADNI XML metadata).

The primary architecture (`v5_unified_mamba_tabpfn`) pairs a frozen, linear-complexity **3D Vision Mamba (`MedMamba3D`)** state-space feature extractor with granular clinical staging markers and engineered cross-modal interaction terms, selects an optimal 22-feature signature via cardinality-constrained **Grey Wolf Optimization (GWO)** using subject-grouped cross-validation (`GroupKFold`), classifies scans with an in-context **TabPFN** model (with an auxiliary **LightGBM** multiclass classifier / soft-blend option) calibrated via validation temperature scaling, aggregates longitudinal visits per patient via recency-weighted soft probability pooling, and provides **TreeSHAP** and bounded **counterfactual** explanations.

> **Research Disclaimer:** This repository contains an experimental research pipeline and is **not** a clinical diagnostic system. SHAP values describe model attribution rather than biological causality, and counterfactuals represent model-based boundary perturbations rather than clinical prescriptions.

---

## Dataset Information

* **Source Cohort:** Alzheimer's Disease Neuroimaging Initiative (ADNI) 3D T1-weighted structural MRI (`.nii` / `.nii.gz`) paired with ADNI clinical XML metadata (`.xml`).
* **Diagnostic Classes:** `CN` (label `0`), `MCI` (label `1`), `AD` (label `2`).
* **Cleaned Multimodal Cohort (`data/clean_v3/mamba_multimodal_dataset.csv`):**
  * **Total Scans:** 556 deduplicated scans (1 canonical acquisition per physical session `(subject_id, date_acquired)`).
  * **Total Unique Subjects:** 256 subjects (AD: 82 subjects / 216 scans; CN: 93 subjects / 174 scans; MCI: 81 subjects / 166 scans).
  * **Subject-Disjoint Splits (~70% / 15% / 15%, zero subject overlap):**
    * **Train:** 391 scans across 179 subjects (AD: 148 / 57; CN: 124 / 65; MCI: 119 / 57)
    * **Validation:** 80 scans across 38 subjects (AD: 30 / 12; CN: 28 / 14; MCI: 22 / 12)
    * **Test (Held-Out):** 85 scans across 39 subjects (AD: 38 / 13; CN: 22 / 14; MCI: 25 / 12)
* **Note on Data Availability:** Raw ADNI MRI volumes, XML files, derived feature tables, and trained `.joblib` model checkpoints are excluded from version control via `.gitignore` in accordance with ADNI Data Use Agreement policies.

---

## Code Information

### Core Library (`src/`)

#### `src/adni_audit/`
* `src/adni_audit/__init__.py` — Package initialization for ADNI dataset auditing utilities.
* `src/adni_audit/audit.py` — Scans raw ADNI directories, parses XML metadata, groups acquisition versions, and flags missing or inconsistent records without modifying raw files.
* `src/adni_audit/adni_mapper.py` — Maps ADNI NIfTI MRI scans to corresponding XML clinical records based on ADNI directory and identifier structure.

#### `src/adni_pipeline/`
* `src/adni_pipeline/__init__.py` — Package initialization for the core multimodal Alzheimer's pipeline.
* `src/adni_pipeline/config.py` — Loads, validates, and merges TOML pipeline configurations (`configs/default.toml`).
* `src/adni_pipeline/preprocessing.py` — Performs canonical `RAS+` reorientation, $1.0\text{ mm}^3$ isotropic resampling, and non-zero foreground Z-score normalization on 3D NIfTI scans.
* `src/adni_pipeline/segmentation.py` — Provides 3D Otsu morphological brain and subcortical ROI segmentation (`OtsuMorphologicalBackend`) and mask quality metrics.
* `src/adni_pipeline/radiomics_extractor.py` — Extracts 3D shape, first-order intensity, and texture radiomics features via native SimpleITK/NumPy (with optional PyRadiomics fallback).
* `src/adni_pipeline/vision_mamba_3d.py` — Implements the frozen lightweight 3D Vision Mamba (`MedMamba3D`, `VisionMambaBlock3D`, `SelectiveSSM3D`) bidirectional state-space extractor producing 24D spatial embeddings from $96^3$ MRI volumes.
* `src/adni_pipeline/clinical_processor.py` — Cleans and encodes baseline clinical XML attributes (age, sex, APOE, MMSE, GDS, CDR, weight) and maps diagnoses to `{CN: 0, MCI: 1, AD: 2}`.
* `src/adni_pipeline/clinical_parser_enhanced.py` — Extracts granular ADNI XML dementia staging scores (CDRSB, CDR sub-domains, MMSE, FAQ, NPI-Q, GDS, APOE4 carrier/dose) and computes engineered clinical indices.
* `src/adni_pipeline/feature_preprocessing.py` — Enforces subject-disjoint split validation and fits train-only median imputation and standard scaling across modalities.
* `src/adni_pipeline/baseline_selection.py` — Implements train-only VarianceThreshold + ANOVA F-test (`SelectKBest`) baseline feature selection.
* `src/adni_pipeline/gwo_selection.py` — Implements train-only Grey Wolf Optimizer (GWO) feature selection evaluated with subject-grouped `GroupKFold` cross-validation.
* `src/adni_pipeline/hho_selection.py` — Implements train-only Harris Hawks Optimization (HHO) feature selection with subject-grouped `GroupKFold` cross-validation.
* `src/adni_pipeline/experiment_runner.py` — Trains and evaluates baseline Logistic Regression models with zero-leakage split validation and metric computation.
* `src/adni_pipeline/tabpfn_runner.py` — Trains and evaluates `TabPFNClassifier` models across modalities with probability alignment and performance logging.
* `src/adni_pipeline/calibration_uncertainty.py` — Computes Expected Calibration Error (ECE), Brier score, predictive entropy, and reliability diagrams.
* `src/adni_pipeline/performance_evaluation.py` — Computes classification metrics, confusion matrices, ROC/PR metrics, and 1,000-sample bootstrap 95% confidence intervals.
* `src/adni_pipeline/shap_explainer.py` — Generates SHAP feature attributions and global/local summary plots for trained models.
* `src/adni_pipeline/counterfactuals.py` — Computes bounded, feature-constrained counterfactual explanations for individual predictions.
* `src/adni_pipeline/mri_visualization.py` — Renders orthogonal axial, coronal, and sagittal MRI slice montages and ROI overlays as base64/PNG figures.
* `src/adni_pipeline/dashboard.py` — Compiles pipeline metrics, calibration plots, and explainability artifacts into a summary HTML research dashboard.
* `src/adni_pipeline/single_pair_pipeline.py` — Runs end-to-end live inference (preprocessing, 3D Vision Mamba extraction, clinical parsing, TabPFN prediction, and visualization) on a single NIfTI/XML pair.
* `src/adni_pipeline/demo_pipeline.py` — Runs a self-contained single-case demonstration workflow using pre-generated pipeline artifacts.
* `src/adni_pipeline/demo_end_to_end.py` — Generates a browser-viewable end-to-end HTML demonstration report for one validated ADNI acquisition.
* `src/adni_pipeline/web_server.py` — Serves the interactive Tornado clinical decision-support web interface and handles live NIfTI/XML upload inference.

### Executable Scripts (`scripts/`)

#### Data Ingestion, Auditing, Splitting & Dataset Construction
* `scripts/__init__.py` — Marks `scripts/` as an importable Python package.
* `scripts/validate_config.py` — Validates `configs/default.toml` schema and configuration invariants.
* `scripts/run_audit.py` — Audits an ADNI dataset directory to generate raw NIfTI/XML inventory manifests.
* `scripts/run_adni_mapper.py` — Maps ADNI MRI NIfTI scans to clinical XML metadata files.
* `scripts/validate_adni_manifest.py` — Validates integrity, required columns, and class consistency of the ADNI manifest.
* `scripts/audit_acquisition_groups.py` — Audits acquisition groups and multiple processing versions per scan without modifying data.
* `scripts/select_processing_versions.py` — Selects one canonical MRI processing version per acquisition group.
* `scripts/check_split_feasibility.py` — Verifies whether subject-level stratified splitting is feasible for a manifest.
* `scripts/create_subject_splits.py` — Generates deterministic, subject-disjoint train/validation/test splits and verifies zero subject leakage.
* `scripts/prepare_v2_clean_dataset.py` — Deduplicates processing versions and builds the v2 clean tabular dataset.
* `scripts/prepare_v3_dataset.py` — Ingests the 256-subject ADNI cohort, deduplicates physical sessions, and builds `v3_clean_manifest.csv` with subject-disjoint splits.

#### Preprocessing, Feature Extraction & Feature Selection
* `scripts/run_preprocessing.py` — Runs RAS+ reorientation, isotropic resampling, and Z-score normalization on selected NIfTI scans.
* `scripts/run_segmentation.py` — Generates 3D brain and subcortical ROI segmentation masks for preprocessed volumes.
* `scripts/run_radiomics_extraction.py` — Extracts 3D radiomics feature tables from MRI volumes and ROI masks.
* `scripts/extract_v3_features.py` — Runs parallel Otsu segmentation and 3D radiomics/volumetric feature extraction across the v3 manifest.
* `scripts/extract_mtl_features.py` — Extracts Medial Temporal Lobe (MTL)/hippocampal ROI features and Hippocampal-to-Ventricle Ratio (HVR) in parallel.
* `scripts/run_clinical_and_multimodal_processing.py` — Parses clinical XML features and merges them with radiomics features into aligned multimodal tables.
* `scripts/build_v3_multimodal_dataset.py` — Unifies radiomics, granular clinical XML scores, MTL features, and annualized longitudinal deltas into `multimodal_features.csv`.
* `scripts/extract_mamba_dataset.py` — Extracts frozen 3D Vision Mamba (`MedMamba3D`) 24D embeddings, merges enhanced clinical features and engineered interactions, and writes `mamba_multimodal_dataset.csv`.
* `scripts/validate_feature_tables.py` — Validates clinical, radiomics, and multimodal feature tables for consistency and zero subject leakage.
* `scripts/run_feature_preprocessing.py` — Applies train-only median imputation and standard scaling across clinical, radiomics, and multimodal tables.
* `scripts/run_gwo_selection.py` — Runs train-only GWO feature selection with subject-grouped CV (`GroupKFold`).

#### Model Training, Evaluation, Calibration & Explainability
* `scripts/check_tabpfn.py` — Verifies `tabpfn` installation, API compatibility, and local environment readiness.
* `scripts/check_explainability.py` — Verifies `shap` and explainability package availability and versions.
* `scripts/train_and_evaluate_v2.py` — Trains and evaluates baseline TabPFN models across clinical, radiomics, and multimodal feature sets.
* `scripts/train_two_stage_hierarchical_v3.py` — Trains the two-stage hierarchical (CN vs. Impaired, then MCI vs. AD) radiomics+clinical TabPFN pipeline.
* `scripts/train_two_stage_mamba_tabpfn.py` — Trains the two-stage hierarchical 3D Vision Mamba + TabPFN pipeline (`v4_mamba_tabpfn`).
* `scripts/train_unified_3class_mamba_tabpfn.py` — Trains the unified 3-class 3D Vision Mamba + TabPFN (+ LightGBM blend) pipeline (`v5_unified_mamba_tabpfn`) with temperature scaling and recency-weighted patient aggregation.
* `scripts/train_v4_mamba_tabpfn.py` — CLI wrapper redirecting to `train_unified_3class_mamba_tabpfn.py`.
* `scripts/run_performance_evaluation.py` — Evaluates saved test predictions with multi-class metrics and bootstrap 95% CIs.
* `scripts/run_calibration_uncertainty.py` — Generates uncertainty metrics and probability calibration reliability plots.
* `scripts/run_shap_explanation.py` — Computes SHAP explanations for saved TabPFN experiment artifacts.
* `scripts/run_counterfactuals.py` — Generates bounded counterfactual explanations for saved experiment predictions.
* `scripts/show_accuracy.py` — Prints summary scan-level and patient-level accuracy metrics for v4 and v5 models.
* `scripts/show_v3_results.py` — Prints detailed v3 two-stage hierarchical performance tables, CIs, and confusion matrices.
* `scripts/print_performance_matrix.py` — Prints the full scan-level and patient-level performance matrix and confusion matrices for the v5 unified model.

#### Demos, Web Application, Reporting & Manuscript Figures
* `scripts/validate_demo_input.py` — Validates a single NIfTI/XML pair prior to single-case inference.
* `scripts/auto_validate_demo.py` — Runs automated validation checks across demonstration input pairs.
* `scripts/run_live_inference.py` — Runs end-to-end live inference on a single validated ADNI NIfTI/XML pair.
* `scripts/run_demo.py` — Runs a presentation demonstration for a single ADNI acquisition.
* `scripts/run_demo_end_to_end.py` — Produces a browser-viewable end-to-end HTML demonstration for a single ADNI scan/XML pair.
* `scripts/standalone_demo.py` — Interactive CLI script prompting for NIfTI/XML paths and launching live inference.
* `scripts/render_mri_report.py` — Renders axial, coronal, and sagittal MRI slice visualizations into a standalone HTML report.
* `scripts/append_shap_to_report.py` — Embeds SHAP summary figures into live inference HTML reports.
* `scripts/append_counterfactual_to_report.py` — Embeds counterfactual explanation tables into live inference HTML reports.
* `scripts/run_dashboard.py` — Compiles the research summary HTML dashboard and metrics JSON.
* `scripts/run_web_app.py` — Launches the interactive Tornado clinical web application (`src/adni_pipeline/web_server.py`).
* `scripts/generate_all_report_graphs.py` — Generates publication-grade evaluation graphs (ROC, PR, calibration, GWO convergence, feature importance, longitudinal trajectories, scaling) in PNG/PDF.
* `scripts/generate_fixed_figure2.py` — Generates the 4-stage MRI volumetric preprocessing and $16^3$ patch tokenization figure (`mri_preprocessing_stages`).
* `scripts/generate_missing_ieee_figures.py` — Generates dual confusion matrices, methodology flowchart, and multi-subject MRI cohort comparison figures.
* `scripts/build_ieee_manuscripts.py` — Compiles and verifies the LaTeX manuscript and supplementary material PDFs via Tectonic.

---

## Usage Instructions

Activate the Python 3.11 environment before running pipeline commands:

```bash
source .venv311/bin/activate
```

1. **Validate Configuration & Environment:**
   ```bash
   python scripts/validate_config.py
   python scripts/check_tabpfn.py
   python scripts/check_explainability.py
   ```
2. **Ingest, Audit, Deduplicate, and Create Subject-Disjoint Splits:**
   ```bash
   python scripts/prepare_v3_dataset.py
   # Or step-by-step on a raw ADNI root:
   # python scripts/run_audit.py --dataset-root /path/to/ADNI
   # python scripts/create_subject_splits.py --manifest reports/data_audit/manifest.csv
   ```
3. **MRI Preprocessing, Segmentation, and Radiomics/MTL Extraction:**
   ```bash
   python scripts/extract_v3_features.py
   python scripts/extract_mtl_features.py
   python scripts/build_v3_multimodal_dataset.py
   ```
4. **3D Vision Mamba Embedding Extraction & Clinical Feature Merging:**
   ```bash
   python scripts/extract_mamba_dataset.py
   ```
5. **Train and Evaluate the Unified 3-Class Pipeline (GWO + TabPFN + Temperature Scaling + Longitudinal Consensus):**
   ```bash
   python scripts/train_unified_3class_mamba_tabpfn.py
   python scripts/print_performance_matrix.py
   ```
6. **Generate Publication Figures, Explainability Reports, and Dashboard:**
   ```bash
   python scripts/generate_all_report_graphs.py
   python scripts/run_dashboard.py
   ```
7. **Run Single-Case Live Inference or Web App (Optional):**
   ```bash
   python scripts/run_live_inference.py --nifti /path/to/scan.nii.gz --xml /path/to/clinical.xml
   python scripts/run_web_app.py
   ```

---

## Requirements

Tested on **Ubuntu 24.04.3 LTS** with **Python 3.11.15** (CPU execution environment `.venv311`).

| Package | Exact Installed Version |
| :--- | :--- |
| `numpy` | `2.4.6` |
| `pandas` | `3.0.5` |
| `nibabel` | `5.4.2` |
| `SimpleITK` | `2.5.6` |
| `torch` | `2.14.0+cpu` |
| `scikit-learn` | `1.9.1` |
| `tabpfn` | `8.5.0` |
| `lightgbm` | `4.7.0` |
| `shap` | `0.51.0` |
| `matplotlib` | `3.11.2` |
| `scipy` | `1.17.1` |
| `joblib` | `1.6.0` |
| `einops` | `0.8.2` |
| `tornado` | `6.5.10` |
| `sympy` | `1.14.0` |
| `numba` | `0.68.0` |
| `pillow` | `12.3.0` |
| `huggingface_hub` | `2.0.0` |
| `safetensors` | `0.8.0` |
| `pydantic` | `2.13.5` |
| `PyYAML` | `6.0.3` |
| `lxml` | `6.1.3` |
| `requests` | `2.34.2` |
| `tqdm` | `4.70.1` |
| `psutil` | `7.2.2` |
| `pytest` | `9.1.1` |
| `python-docx` | `1.2.0` |

> *Note:* `seaborn` is not used in this codebase (visualizations use `matplotlib`), and `pyradiomics` is an optional dependency in `src/adni_pipeline/radiomics_extractor.py` (when absent, extraction runs natively via `SimpleITK` and `numpy`).

---

## Methodology

The pipeline executes across **eight decoupled phases**:

1. **Data Ingestion & Zero-Leakage Partitioning:** Audits ADNI NIfTI/XML pairs, enforces single-canonical-scan deduplication per physical visit `(subject_id, date_acquired)`, and constructs strictly subject-disjoint stratified splits (~70% train / 15% validation / 15% test).
2. **Standardized 3D MRI Preprocessing:** Reorients raw T1-weighted volumes to canonical `RAS+`, resamples to $1.0\text{ mm}^3$ isotropic voxels, applies foreground-only non-zero Z-score normalization, and resizes/centers volumes to $96 \times 96 \times 96$.
3. **3D Vision Mamba Feature Extraction:** Tokenizes each $96^3$ volume via non-overlapping $16 \times 16 \times 16$ 3D convolutions ($L = 216$ tokens, $d_{\text{model}} = 48$) and passes tokens through frozen bidirectional Selective State-Space (`SelectiveSSM3D` / `VisionMambaBlock3D`) blocks to extract a 24D spatial embedding (`mamba_feat_00`..`23`) and parenchymal energy norm (`mamba_norm`).
4. **Clinical Feature Engineering:** Parses ADNI XML records (`CDRSB`, CDR Memory/Orientation/Judgment sub-scores, `MMSE`, `FAQ`, `APOE4` allele dose, age, sex, weight) and computes annualized longitudinal deltas and non-linear cross-modal indices (including the *MCI Retention Index*, *Cognitive Deficit Index*, and *CDRSB-to-MMSE ratio*).
5. **Grey Wolf Optimizer (GWO) Feature Selection:** Fits train-only median imputation and standard scaling, then applies cardinality-constrained Swarm GWO ($16 \le K \le 22$) evaluated strictly on training folds via 3-fold `GroupKFold(subject_id)` optimizing Macro-F1 to isolate 22 multimodal biomarkers.
6. **TabPFN + LightGBM Ensemble & Calibration:** Trains a unified 3-class `TabPFNClassifier` (`n_estimators=16`, CPU) alongside an auxiliary `LGBMClassifier` (supporting both standalone TabPFN and a `0.60 TabPFN + 0.40 LightGBM` soft blend), with validation-fold temperature scaling ($T^* = 0.895$) minimizing negative log-likelihood.
7. **Longitudinal Recency-Weighted Consensus:** Aggregates multi-visit scan probabilities for each independent test subject via exponential visit-recency weighting $w_i \propto \exp(0.25 \cdot t_i)$ to produce patient-level consensus predictions (achieving **94.87%** patient accuracy [37/39] and **83.53%** scan accuracy [71/85] on the held-out test cohort).
8. **Explainability & Clinical Decision Support:** Computes TreeSHAP feature attributions, bounded counterfactual boundary explanations, calibration diagnostics, and interactive HTML/web reports.

---

## Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@article{saw2026multimodal_mamba_tabpfn,
  title   = {Linear-Complexity 3D Vision Mamba and In-Context Bayesian TabPFN Ensemble for Longitudinal Multimodal Alzheimer's Disease Staging},
  author  = {Saw, Karan and Contributors},
  journal = {PeerJ Computer Science (Submitted)},
  year    = {2026},
  note    = {Repository: https://github.com/karansaw8194/multimodal-radiomics-tabpfn-alzheimers}
}
```

---

## License

This codebase is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file in the repository root for full terms (Copyright © 2026 Karan Kumar Saw and Contributors).

> **ADNI Data Disclaimer:** The MIT License applies **only** to the source code, scripts, and documentation in this repository. It does **not** apply to any ADNI dataset, clinical metadata, or MRI imaging data referenced or processed by this code, which remains governed separately by the [ADNI Data Use Agreement](https://adni.loni.usc.edu/data-samples/access-data/).

