# ALC_CAP — Brain-State Dynamics in Fear Learning

Analysis pipeline for a fear learning fMRI study. Extracts BOLD time series from
fMRIPrep derivatives, computes functional connectivity (FC), characterizes
brain-state dynamics with a Hidden Markov Model (HMM), and tests for group
differences (HC vs EA) in state occupancy, dwell time, and transition structure
across stimulus conditions (FearCue, FearImage, NeutralCue, NeutralImage, etc.).

---

## Dependencies

Python >= 3.11

```bash
pip install numpy scipy scikit-learn nilearn cca-zoo matplotlib seaborn hmmlearn statsmodels nibabel
```

---

## Pipeline

Run the scripts in order. Each script prints progress to the terminal and saves
output files that the next script loads.

### Step 0 — Build the atlas (one-time, only if needed)

`Atlas/make_roi15_atlas.py` builds a 30-ROI (15 bilateral limbic/subcortical
regions) atlas from the hand-curated Blackford Lab ROI library in
`Atlas/ROIs_Updated/`. The 30 source masks arrive in 5 different native
grids/spaces (some already MNI152NLin2009cAsym, most MNI152NLin6Asym at
0.7/1/2mm); the script binarizes and cleans each mask (largest connected
component only), warps the MNI152NLin6Asym masks to MNI152NLin2009cAsym via
the templateflow transform (ANTs `antsApplyTransforms`, no fresh
`antsRegistration` needed), resamples the masks already in 2009cAsym space,
resolves voxel overlaps (small/specific structures claim contested voxels
before larger neighbors), and asserts every one of the 30 labels is present
and on the anatomically correct hemisphere before writing the output. Requires
ANTs on your system.

```bash
python Atlas/make_roi15_atlas.py
```

The atlas is already built and available as
`Atlas/atlas_roi15_MNI152NLin2009cAsym_2mm.nii.gz` (`Atlas/` itself is
gitignored, so this file is not committed — regenerate it locally if needed).
Only re-run this if you need to change the ROI set.

**Atlas ROIs (15 bilateral regions, 30 labels)**

| Label | ROI | Network |
|-------|-----|---------|
| 1–2 | BNST_{L,R} | BNST |
| 3–4 | Central_Amygdala_{L,R} | Amygdala |
| 5–6 | Basolateral_Amygdala_{L,R} | Amygdala |
| 7–8 | Hipp_ant_{L,R} | Hippocampus |
| 9–10 | Hipp_post_{L,R} | Hippocampus |
| 11–12 | Insula_dAI_{L,R} | Insula |
| 13–14 | Insula_vAI_{L,R} | Insula |
| 15–16 | Insula_PI_{L,R} | Insula |
| 17–18 | Hypothalamus_{L,R} | Hypothalamus |
| 19–20 | NAcc_{L,R} | Striatal |
| 21–22 | vmPFC_{L,R} | PFC/ACC |
| 23–24 | dACC_{L,R} | PFC/ACC |
| 25–26 | rACC_{L,R} | PFC/ACC |
| 27–28 | Thalamus_{L,R} | Thalamus |
| 29–30 | Caudate_{L,R} | Striatal |

Space: MNI152NLin2009cAsym · Resolution: 2mm isotropic · Labels and metadata
(name, source atlas, network, hemisphere) in `Atlas/atlas_roi15_labels.csv`.

---

### Step 1 — Extract time series

```bash
python 01_extract_timeseries.py
```

Loads fMRIPrep-preprocessed BOLD data, applies the 30-ROI atlas with
`NiftiLabelsMasker`, scrubs motion-corrupted frames (FD < 0.5, std_DVARS < 3),
and concatenates all task runs per subject.

**Config block at the top of the script:**

```python
data_dir   = "/media/ozgun/Bigboy/CAP-HMM/CAP_Data/derivatives"
brain_mask = "/media/ozgun/Bigboy/CAP-HMM/Atlas/atlas_roi15_MNI152NLin2009cAsym_2mm.nii.gz"
TR         = 0.8                    # scanner TR in seconds
TASK_NAME  = "unpredictablethreat"  # BIDS task label
TASK_RUNS  = ["1", "2", "3", "4"]  # run IDs to concatenate
SPACE      = "MNI152NLin2009cAsym"
```

Smoothing is `smoothing_fwhm=4` (reduced from a prior 6mm) since several ROI
pairs in the 30-region atlas sit only a few mm apart (e.g. Central vs
Basolateral Amygdala, the 3 insula subdivisions) and a wider kernel risks
blurring signal across those boundaries.

No low-pass filter is applied (`low_pass=None`). A low-pass at 0.08 Hz (the
resting-state convention) would attenuate task-evoked BOLD signal; only a
high-pass at 0.01 Hz is used to remove slow scanner drifts.

**Outputs:**
- `time_series_task.npy` — object array, one `(T_i, 30)` array per subject.
  `T_i` varies across subjects after scrubbing.
- `time_series_task_meta.npz` — per-subject, per-run frame counts and original
  TR times (seconds) for every surviving frame. Required by Step 4 for
  run-boundary handling and condition labeling.

---

### Step 2 — Functional connectivity

```bash
python 02_fc.py
```

Computes Pearson correlation matrices from the task time series and flattens each
to the upper-triangular feature vector (no diagonal).

**Output:** `fc_task.npy` — shape `(n_subjects, 435)` for 30 ROIs (30·29/2).

---

### Step 3 — Choose number of brain states

```bash
python 03_cluster_selection.py
```

Runs K-Means over `k = 2..14` and scores each solution with two cluster validity
indices on the pooled, z-scored frame matrix:

- **Ray-Turi index** — lower is better
- **Davies-Bouldin index** — lower is better

**Outputs:** `ray_turi_vs_k.png`, `davies_bouldin_vs_k.png`

Inspect both plots and pick a `k` that minimizes both indices (look for the
elbow). Set `K_STATES` in `04_hmm_dynamics.py` accordingly before continuing.

---

### Step 4 — HMM brain-state dynamics

```bash
python 04_hmm_dynamics.py
```

Fits a diagonal-covariance Gaussian HMM on the pooled z-scored time series and
computes brain-state dynamic measures. Sequences are passed to the HMM
**per run** (not per subject) so that transitions across run boundaries are not
modelled. After decoding, each frame is matched to its stimulus condition by
loading the BIDS events files and applying an HRF-shifted time window
(3–9 s after event onset).

- **OCR** (State Occupancy Rate): overall and per trial condition — proportion
  of time each subject spends in each state.
- **Dwell time**: mean consecutive frames per state per subject.
- **Transition matrix**: per-subject `k×k` transition probability matrix,
  group mean saved as a heatmap.
- **Trajectory entropy**: normalized trajectory entropy matrix (Zamora-López
  formulation) — group mean saved as a heatmap.

**Config to set:**

```python
K_STATES     = 4     # set this after inspecting Step 3 plots
BIDS_RAW_DIR = "/media/ozgun/Bigboy/CAP-HMM/CAP_Data/Subjects"  # raw BIDS root
TASK_NAME    = "unpredictablethreat"
HRF_MIN      = 3.0   # seconds — start of HRF labeling window after event onset
HRF_MAX      = 9.0   # seconds — end of HRF labeling window after event onset
```

**Outputs:**
- `Trans_task_mean.svg` — mean transition probability heatmap
- `Entropy_task_mean.svg` — mean normalized trajectory entropy heatmap
- `hmm_results.npz` — overall OCR, per-subject dwell times, per-subject
  transition matrices, mean transition matrix, entropy scalar and matrix,
  plus per-condition OCR arrays (`ocr_cond_FearImage`,
  `ocr_cond_NeutralImage`, `ocr_cond_baseline`, etc.)

---

### Step 5 — Group statistics

```bash
python 05_group_stats.py
```

Tests for group differences (HC vs EA) in brain-state dynamic measures using
`Covars.csv` (ID, Group, Sex, Age-in-months). Age and Sex are included as
covariates in all tests.

**Model (per state, per measure):** `y ~ Age + Group + Sex + Group:Sex`

- `Age`: covariate of no interest
- `Group`: HC vs EA (reference = HC); t-test → EA > HC?
- `Sex`: Female vs Male (reference = Female); t-test → Male > Female?
- `Group:Sex`: interaction — does the HC/EA difference vary by Sex?

FDR correction: Benjamini-Hochberg within each effect × measure family (e.g.
Group effect on OCR = 8 simultaneous tests for K=8 states). If no effects
survive FDR, the summary falls back to reporting uncorrected p < 0.05.

Entropy outlier handling: subjects with |MAD-z| > 3.5 on trajectory entropy
are excluded from the entropy analysis and flagged in the report.

**Outputs (all in `Results/`):**
- `group_stats_ocr.csv` — all states × all effects, overall OCR
- `group_stats_dwell.csv` — all states × all effects, dwell times
- `group_stats_entropy.csv` — all effects, trajectory entropy scalar
- `group_stats_ocr_cond.csv` — all conditions × states × effects (8 conditions
  × K states × 3 effects, e.g. 96 rows for K=4)
- `group_stats_summary.csv` — significant findings only (FDR or nominal fallback)
- `group_stats_summary.txt` — formatted report with results, output descriptions,
  and instructions for reading the plots
- `boxplots_ocr_overall.svg`, `boxplots_dwell.svg`, `boxplot_entropy.svg` —
  2×2 (HC/EA × Female/Male) boxplots; significant effects starred in panel title
- `heatmap_ocr_tstat.svg`, `heatmap_dwell_tstat.svg` —
  t-statistic heatmaps (rows = effects, cols = states)
- `heatmap_ocr_cond_Group_tstat.svg`, `heatmap_ocr_cond_Sex_tstat.svg`,
  `heatmap_ocr_cond_GroupxSex_tstat.svg` — per-condition × state t-stats

---

## File overview

```
.
├── Atlas/
│   ├── make_roi15_atlas.py                # atlas construction (ANTs + templateflow)
│   ├── ROIs_Updated/                      # source ROI masks + region metadata xlsx
│   ├── atlas_roi15_MNI152NLin2009cAsym_2mm.nii.gz  # built atlas (30 ROIs, 2mm)
│   └── atlas_roi15_labels.csv             # label, name, atlas, network, hemi
├── CAP_Data/                              # fMRIPrep derivatives (not tracked)
├── Covars.csv                             # subject covariates: ID, Group, Sex, Age (months)
│
├── 01_extract_timeseries.py               # Step 1 — time series extraction
├── 02_fc.py                               # Step 2 — functional connectivity
├── 03_cluster_selection.py               # Step 3 — pick k (Ray-Turi / DB)
├── 04_hmm_dynamics.py                    # Step 4 — HMM, OCR, dwell, entropy
├── 05_group_stats.py                     # Step 5 — HC vs EA group comparisons
│
└── Results/
    ├── time_series_task.npy              # Step 1 output
    ├── time_series_task_meta.npz         # Step 1 output (run boundaries + TR times)
    ├── fc_task.npy                       # Step 2 output
    ├── ray_turi_vs_k.png                 # Step 3 output
    ├── davies_bouldin_vs_k.png           # Step 3 output
    ├── Trans_task_mean.svg               # Step 4 output
    ├── Entropy_task_mean.svg             # Step 4 output
    ├── hmm_results.npz                   # Step 4 output
    ├── group_stats_ocr.csv               # Step 5 output
    ├── group_stats_dwell.csv             # Step 5 output
    ├── group_stats_entropy.csv           # Step 5 output
    └── boxplots_*.svg                    # Step 5 output
```

---

## Data layout

96 subjects (see `Covars.csv`; groups: HC and EA), present in both locations:

```
CAP_Data/
├── derivatives/                     ← fMRIPrep output
│   └── sub-ALC*/func/
│       ├── *_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz
│       └── *_desc-confounds_timeseries.tsv
└── Subjects/                        ← raw BIDS
    └── sub-ALC*/func/
        └── *_task-unpredictablethreat_run-*_events.tsv
```

Most subjects have events files under `CAP_Data/Subjects/sub-ALC*/func/`; a
subset of individual runs lack one (68 of 381 run-sequences across the full
N=96 sample as of the current data), and frames from those runs are labeled
`unknown` in Step 4 rather than a stimulus condition.

---

## Re-running the pipeline

After the recent changes (task-adapted bandpass filter, run-boundary fix,
per-condition labeling), re-run scripts in this order:

| Script | Must re-run? | Reason |
|--------|-------------|--------|
| `01_extract_timeseries.py` | **Yes** | `low_pass` removed; produces new `time_series_task_meta.npz` |
| `02_fc.py` | **Yes** | Consumes updated `time_series_task.npy` |
| `03_cluster_selection.py` | Optional | K choice may shift slightly; skip if already confident in `K_STATES` |
| `04_hmm_dynamics.py` | **Yes** | Requires `time_series_task_meta.npz`; per-run lengths and condition labeling are new |

---

## Data conventions

- Time series are saved as object arrays (`dtype=object`) because subjects have
  different numbers of surviving frames after scrubbing.
- Subject folders are sorted by extracting the 3-digit numeric ID from the folder
  name, so subject order is consistent across all scripts.
- Filenames follow BIDS: `sub-<ID>_task-<name>_run-<N>_space-<space>_desc-preproc_bold.nii.gz`.
