# CLAUDE.md — ALC_CAP

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Analysis pipeline for a fear learning fMRI study (N=96; groups: HC vs EA).
Extracts BOLD time series, computes functional connectivity, selects the number
of brain states, characterizes brain-state dynamics (HMM: OCR, dwell time,
transition matrices, trajectory entropy), and tests for HC vs EA group
differences in state occupancy and stimulus-condition responses.

## Environment

Python >= 3.11. Install dependencies:

```bash
pip install numpy scipy scikit-learn nilearn cca-zoo matplotlib seaborn hmmlearn statsmodels
```

Run scripts in order:

```bash
python Atlas/make_roi15_atlas.py  # one-time, only if the atlas needs rebuilding
python 01_extract_timeseries.py
python 02_fc.py
python 03_cluster_selection.py
# inspect ray_turi_vs_k.png / davies_bouldin_vs_k.png, set K_STATES in 04_hmm_dynamics.py
python 04_hmm_dynamics.py
python 05_group_stats.py
```

## Analysis Pipeline

### 0. `Atlas/make_roi15_atlas.py` — Build ROI atlas
Builds a 30-ROI (15 bilateral limbic/subcortical regions) atlas from the hand-curated
Blackford Lab ROI library in `Atlas/ROIs_Updated/`. Source masks span 5 different
native grids/spaces; the script cleans each mask (largest connected component),
warps MNI152NLin6Asym masks to MNI152NLin2009cAsym via the templateflow transform
(ANTs, no fresh registration needed), resamples masks already in 2009cAsym space,
resolves overlaps (small/specific structures claim contested voxels first), and
hard-fails if any label is missing or on the wrong hemisphere.

One-time step — only re-run if the ROI set changes. Output:
`Atlas/atlas_roi15_MNI152NLin2009cAsym_2mm.nii.gz` +
`Atlas/atlas_roi15_labels.csv` (columns: `label, name, atlas, network, hemi`).
`Atlas/` is gitignored, so these outputs are not committed.

### 1. `01_extract_timeseries.py` — Time series extraction
Loads fMRIPrep-preprocessed BOLD data, applies a `NiftiLabelsMasker` with the 30-ROI atlas, scrubs motion frames (FD < 0.5, std_DVARS < 3), and concatenates all task runs per subject.

Key variables to configure: `data_dir`, `brain_mask`, `TR`, `TASK_NAME`, `TASK_RUNS`, `SPACE`.

### 2. `02_fc.py` — Functional connectivity
Loads time series, computes Pearson correlation matrices with `nilearn.connectome.ConnectivityMeasure`, flattens to upper-triangular feature vectors with `sym_matrix_to_vec`. Output shape: `(n_subjects, n_ROI_pairs)`.

### 3. `03_cluster_selection.py` — Choose number of brain states
Runs K-Means over k=2..14, scores with Ray-Turi and Davies-Bouldin indices. Inspect the saved plots and set `K_STATES` in step 4.

### 4. `04_hmm_dynamics.py` — HMM brain-state dynamics
Fits a diagonal-covariance Gaussian HMM. Sequences are fed to the HMM **per run**
(not per subject) via the `lengths` parameter so run-boundary transitions are not
modelled. After decoding, each frame is matched to its stimulus condition using
`*_events.tsv` files from the raw BIDS dataset and an HRF-shifted time window
(`HRF_MIN`–`HRF_MAX` seconds after event onset).

Computes:
- **OCR**: Overall and per-condition state occupancy rate per subject
- **Dwell time**: Mean consecutive frames per state
- **Transition matrix**: Per-subject `k×k` transition probability matrices
- **Entropy**: Normalized trajectory entropy

Key config: `K_STATES`, `BIDS_RAW_DIR` (path to raw BIDS for events files),
`TASK_NAME`, `HRF_MIN`, `HRF_MAX`.

Output `hmm_results.npz` contains: `ocr` (overall), `dwell_times`
`(n_subj × K_STATES)`, `trans_subj` `(n_subj × K × K)`, `trans_mean`,
`entropy_scalar`, `entropy_matrix`, and `ocr_cond_<TrialType>` arrays for each
condition.

### 5. `05_group_stats.py` — Group differences (HC vs EA)
Loads `hmm_results.npz`, `time_series_task_meta.npz` (for subject IDs), and
`Covars.csv`. Fits OLS per state: `y ~ Age + Group + Sex + Group:Sex`.
Tests extracted: Group (EA vs HC), Sex (Male vs Female), Group:Sex interaction.
FDR: Benjamini-Hochberg within each effect × measure family. Falls back to
uncorrected p < 0.05 in the summary if nothing survives FDR.

Entropy outlier handling: subjects with |MAD-z| > 3.5 are excluded and flagged.

Measures tested: overall OCR, dwell time, trajectory entropy (scalar),
per-condition OCR (FearCue, FearImage, NeutralCue, NeutralImage, etc.).

Key output: `group_stats_summary.txt` — human-readable report with all
significant findings plus descriptions of every output file and plot.

## Data layout

N=96 subjects across two groups: HC (Healthy Control) and EA (Early Adversity).
See `Covars.csv` for ID, Group, Sex, Age-in-months.

- fMRIPrep derivatives: `CAP_Data/derivatives/sub-ALC*/func/`
- Raw BIDS (events files): `CAP_Data/Subjects/sub-ALC*/func/*_events.tsv`
- Both datasets live under the same `CAP_Data/` root. A subset of individual
  runs lack an events file (68 of 381 run-sequences across N=96 as of the
  current data); those frames are labeled `unknown` rather than a condition.
- Subject covariates: `Covars.csv` — columns: ID (e.g. ALC2138), Group (HC/EA),
  Sex (Male/Female), Age (months).

## Data conventions

- Time series are saved as object arrays (`dtype=object`) because subjects have different numbers of surviving frames after scrubbing.
- Filenames follow BIDS: `sub-<ID>_task-<name>_run-<N>_space-<space>_desc-preproc_bold.nii.gz`.
- Subject folders are sorted by extracting the 3-digit numeric ID from the folder name, so subject order is consistent across all scripts.
