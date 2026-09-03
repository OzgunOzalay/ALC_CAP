# CLAUDE.md — ALC_CAP

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Analysis pipeline for a fear learning fMRI study in Alcohol Use Disorder
(N=96; groups: HC = Healthy Control vs EA = Early Abstinence).
Extracts BOLD time series, computes functional connectivity, selects the number
of brain states, characterizes brain-state dynamics (HMM: OCR, dwell time,
transition matrices, trajectory entropy), and tests for HC vs EA group
differences in state occupancy and stimulus-condition responses.

## Current state (2026-09-03)

Analysis sample **n=88** (96 extracted, 8 dropped for <75% frame retention, all
EA). Model `y ~ Age + mean_fd + Group + Sex + Group:Sex`. 11 of 195 tests
survive within-family BH-FDR; **0 survive global FDR**. Events coverage is
complete, so per-condition analyses are on the same n=88. `Results/` is current
and holds the **K=4** analysis of record; `Results_K6/` holds a K=6 comparison
run. Re-run order after a data change is `04` → `05` → `06`; `01`–`03` are
unaffected by K.

Of the 24 within-subject condition-effect tests, only **Task vs Baseline**
survives FDR (State 0 t=+9.69, dz=+1.03). No threat or uncertainty contrast
does, and the uncertainty ones miss even nominal p<0.05.

Unsettled, do not assume a decision has been made: whether to report K=4 as
four states or two bipolar axes (K=6 does not resolve it — it gives three
axes); how to frame the threat-vs-safety null; whether within-family FDR is the
criterion to publish on; whether contrast group-tests belong in the global FDR
family (they are currently folded in, which grew it from 123 to 195); and
whether the run-5 Surprise condition gets its own analysis. See the "Where
things stand" section of `README.md` for the fuller list.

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
python check_events.py            # QC gate: all events files present and well-formed
python 03_cluster_selection.py
# inspect cluster_selection_scores.csv + the two PNGs, set K_STATES in 04_hmm_dynamics.py
python 04_hmm_dynamics.py
python 05_group_stats.py
python 06_state_characterization.py
```

**On the choice of K.** Both indices are minimised at k=2 and rise monotonically
through k=4 before plateauing — neither supports the current `K_STATES = 4`,
which is a judgment call, not a data-driven optimum. The fitted K=4 solution is
two mirrored pairs: corr(State 0, State 3) = −0.99 and corr(State 1, State 2) =
−0.99. Effectively two bipolar axes — a global co-activation axis (State 0 ↔ 3)
and a vmPFC/rACC/hippocampus vs. dorsal-anterior-insula/dACC axis (State 1 ↔ 2).
Report it that way rather than as four independent states.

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
Loads `hmm_results.npz`, `time_series_task_meta.npz` (for subject IDs and run
lengths), the fMRIPrep confounds TSVs (for framewise displacement), and
`Covars.csv`. Fits OLS per state:
`y ~ Age + mean_fd + Group + Sex + Group:Sex`.
Tests extracted: Group (EA vs HC), Sex (Male vs Female), Group:Sex interaction,
plus the mean-FD nuisance term (reported for QC, never treated as a finding).

**Head motion is imbalanced between groups in this sample** — EA move more than
HC (mean FD 0.253 vs 0.172 mm, p < 0.001) and retain fewer frames after
scrubbing (85% vs 97%). OCR and dwell are motion-sensitive, so `mean_fd` is a
covariate in every model and subjects retaining < `MIN_FRAC_FRAMES` (0.75) of
their frames are dropped before any model is fitted. In the current data that
excludes 8 subjects, all of them EA. `group_stats_motion_sensitivity.csv` refits
every effect without the motion term on the identical subject set so the
covariate's influence is auditable.

FDR: Benjamini-Hochberg, computed two ways and reported side by side —
`q_family` (within each effect × measure family) and `q_global` (across all
tests at once). The summary leads with FDR survivors and reports nominal
p < 0.05 in a clearly-labelled secondary block that states the chance
expectation. The nuisance term is excluded from both families.

Entropy outlier handling: subjects with |MAD-z| > 3.5 are excluded and flagged.
Note the tested entropy scalar is the **un**normalised trajectory entropy
(`trajectory_entropy(P).mean()`); only the plotted matrix is normalised.

Measures tested: overall OCR, dwell time, trajectory entropy (scalar),
per-condition OCR (FearCue, FearImage, NeutralCue, NeutralImage, etc.).

**Within-subject condition contrasts** (`CONTRASTS`) are tested separately from
the per-condition OCR. Three threat-vs-safety pairs (FearCue-NeutralCue,
FearImage-NeutralImage, UnknownFear-UnknownNeutral) and two uncertainty pairs
(UnknownCue-FearCue, UnknownCue-NeutralCue). Each gets two distinct tests:
the **condition effect** (one-sample t on the paired difference, pooled over
group, no covariates — its own BH family in `group_stats_contrasts.csv`) and
the **group effect** (the standard model on the difference score, folded into
the usual q_family/q_global families, in `group_stats_contrasts_group.csv`).
Note that adding these raised the global-FDR family from 123 to 183 tests.

Task vs Baseline is also tested, rebuilt from the `state_counts_cond` frame
counts saved by `04_hmm_dynamics.py`. Pooling all task frames (frame-weighted)
gives State 0 t = +9.69; an earlier ad-hoc figure of t = +9.96 came from an
*unweighted* mean of the seven per-condition OCRs, which over-weights the rarer
conditions. The frame-weighted value is the one that matches the stated
contrast.

## Running an alternative K

`04`-`06` read `CAPHMM_K` and `CAPHMM_RESULTS` from the environment, defaulting
to `4` and `Results`. Time series (steps `01`-`02`) do not depend on K and are
always read from `CAPHMM_INPUT` (default `Results`), so an alternative K needs
only `04` onward:

```bash
CAPHMM_K=6 CAPHMM_RESULTS=Results_K6 python 04_hmm_dynamics.py
CAPHMM_RESULTS=Results_K6 python 05_group_stats.py
CAPHMM_RESULTS=Results_K6 python 06_state_characterization.py
```

**K=6 does not escape the mirror-pair problem.** Fitted at K=6 the solution is
*three* antipodal pairs (S2/S4 r = -1.00, S1/S3 r = -0.99, S0/S5 r = -0.98),
exactly analogous to K=4's two. The pairing is a property of the fit, not of
K=4, so raising K buys more axes rather than more independent states. Dwell
times also fall (2.50 vs 3.14 TRs mean), i.e. the extra states are less stable.
`Results_K6/` holds the full K=6 outputs for comparison; `Results/` remains
K=4 and is the primary analysis.

Key output: `group_stats_summary.txt` — human-readable report with all
significant findings plus descriptions of every output file and plot.

### 6. `06_state_characterization.py` — Spatial characterization of the states
Maps the HMM emission means (`hmm_means`) back onto the atlas to show what each
brain state looks like anatomically. Outputs glass-brain SVGs, per-state ROI bar
charts grouped by network, a state × network activation heatmap, a labelled
transition-matrix heatmap, and two CSVs (`state_roi_activations.csv`,
`state_top_rois.csv`). Requires `hmm_means`/`hmm_covars` in `hmm_results.npz`.

## Data layout

N=96 subjects across two groups: HC (Healthy Control) and EA (Early Abstinence,
i.e. recently abstinent Alcohol Use Disorder patients). This is an AUD study —
EA is an abstinence stage, not a childhood-adversity variable.
See `Covars.csv` for ID, Group, Sex, Age-in-months.

- fMRIPrep derivatives: `CAP_Data/derivatives/sub-ALC*/func/`
- Raw BIDS (events files): `CAP_Data/Subjects/sub-ALC*/func/*_events.tsv`
- Both datasets live under the same `CAP_Data/` root. **`events.tsv` files exist
  only in the raw BIDS tree** — fMRIPrep does not copy them into `derivatives/`,
  so an identical-looking `derivatives/*/func/` listing tells you nothing about
  whether a subject has stimulus timings.
- **Events coverage is complete** as of 2026-08-31: all 384 files (96 subjects ×
  4 runs) are present and validated. Seventeen subjects (ALC2006–ALC2037) were
  previously missing every events file — a local file-transfer error, since
  recovered from the lab server. Per-condition analyses consequently now run on
  the same n=88 as the overall measures, not n=71. Run `python check_events.py`
  after copying any new timing files; `04_hmm_dynamics.py` also prints any
  subject that still has none.
- Those 17 subjects also arrived with an orphan `run-5_events.tsv` and no run-5
  BOLD. Harmless — `TASK_RUNS` stops at 4 — but do not read it as a 5th run.
- **Run-5 exists for 30 subjects and is deliberately excluded.** 30 of 96
  subjects (ALC2131 onward) have a fifth `unpredictablethreat` run, fully
  preprocessed by fMRIPrep and with a matching events file. It is *not* a repeat
  of the main task: its 48 events are exclusively `SurpriseCue`,
  `SurpriseFear` and `SurpriseNeutral` — a separate manipulation absent from
  runs 1–4. `TASK_RUNS = ["1","2","3","4"]` in `01_extract_timeseries.py`
  therefore excludes it on purpose, keeping the design balanced across all 96
  subjects. Run-5 availability is not confounded with Group (19 EA / 11 HC,
  χ² p = 0.39). If you ever want the Surprise condition, it is a separate
  analysis, not a change to `TASK_RUNS`.
- `sub-ALC2005` likewise has an orphan `run-5_events.tsv` with no run-5 BOLD.
- Subject covariates: `Covars.csv` — columns: ID (e.g. ALC2138), Group (HC/EA),
  Sex (Male/Female), Age (months).

## Data conventions

- Time series are saved as object arrays (`dtype=object`) because subjects have different numbers of surviving frames after scrubbing.
- Filenames follow BIDS: `sub-<ID>_task-<name>_run-<N>_space-<space>_desc-preproc_bold.nii.gz`.
- Subject folders are sorted by extracting the 3-digit numeric ID from the folder name, so subject order is consistent across all scripts.
