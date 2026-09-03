# ALC_CAP — Brain-State Dynamics in Fear Learning

Analysis pipeline for a fear learning fMRI study in Alcohol Use Disorder.
Extracts BOLD time series from fMRIPrep derivatives, computes functional
connectivity (FC), characterizes brain-state dynamics with a Hidden Markov Model
(HMM), and tests for group differences in state occupancy, dwell time, and
transition structure across stimulus conditions (FearCue, FearImage, NeutralCue,
NeutralImage, etc.).

**Groups:** `HC` = Healthy Control, `EA` = Early Abstinence (recently abstinent
AUD patients). EA is an abstinence stage, not a childhood-adversity variable.

---

## Where things stand — 2026-09-03

**Analysis sample:** n = 88. 96 subjects survive time-series extraction; 8 are
dropped for retaining under 75 % of frames after motion scrubbing (all 8 are EA
— see the motion note under Step 05). Stimulus-timing coverage is complete, so
the per-condition analyses use the same n = 88 as the overall measures.

**Model:** `y ~ Age + mean_fd + Group + Sex + Group:Sex`, references HC and
Female, Benjamini-Hochberg FDR reported both within-family and globally.

**Result:** 11 of 195 tests survive within-family FDR; **none survives FDR
across all tests at once**. (The family grew from 123 when the condition
contrasts were added — survivors did not change.) EA occupy the two global
co-activation states less and the two vmPFC/insula opposition states more than
HC; all four overall-occupancy Group tests clear family FDR (q = .008–.021).
Per-condition tests clear nothing (minimum q = 0.055). Of the 24
condition-effect contrasts, only Task vs Baseline survives FDR — strongly, in
every state (State 0 t = +9.69, dz = +1.03); no threat or uncertainty contrast
does. Read `Results/group_stats_summary.txt` for the full report.

**A K = 6 comparison run lives in `Results_K6/`.** It does not resolve the
K question — see open question 1 below.

**Outputs are current.** After the last data change, scripts were re-run in the
order `04` → `05` → `06`; steps `01`–`03` were unaffected. Note `Results/` and
`Atlas/` are gitignored, so a fresh clone starts with no outputs and no atlas —
rebuild the atlas and run from Step 01.

**Open questions, not yet settled:**

1. `K_STATES = 4` is a judgment call — both cluster indices minimise at k = 2,
   and the fitted solution is two bipolar axes rather than four independent
   states (see the caveat under Step 03). Report as two axes, or refit at k = 2?
   **Raising K is not a way out:** the K = 6 run in `Results_K6/` gives *three*
   antipodal pairs (r = −1.00, −0.99, −0.98), so the pairing is a property of
   the fit rather than of K = 4. Dwell times also fall (3.14 → 2.50 TRs) and
   still nothing survives global FDR.
2. Threat content is null. Of the 24 within-subject condition-effect tests in
   `group_stats_contrasts.csv`, only **Task vs Baseline** survives BH-FDR, and
   it does so overwhelmingly (State 0 t = +9.69, dz = +1.03, q < 0.001, all
   four states). The best threat contrast is FearCue − NeutralCue in State 0 at
   p = 0.026 uncorrected, q = 0.13; the two uncertainty contrasts (UnknownCue
   vs FearCue / NeutralCue) do not reach even nominal significance in any state
   (best p = 0.061). So the network separates stimulation from rest far better
   than threat from safety. For a fear-learning study that null is the headline
   and needs a framing decision.
3. Group × Sex interactions rest on 13 EA females after exclusions — the most
   fragile numbers in the set.
4. Whether within-family FDR is the criterion to report, given nothing survives
   global correction — and whether the contrast group-tests belong in the
   global family at all. They are currently folded in, which is what grew it
   from 123 to 195 tests.
5. The Surprise condition (run 5, 30 subjects) is untouched — a separate
   analysis if wanted.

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

**Outputs:** `ray_turi_vs_k.png`, `davies_bouldin_vs_k.png`,
`cluster_selection_scores.csv` (the k-vs-index table, so the K choice is
documented against numbers rather than eyeballed off a PNG).

Inspect both plots and pick a `k` that minimizes both indices (look for the
elbow). Set `K_STATES` in `04_hmm_dynamics.py` accordingly before continuing.

> **Caveat on the current K.** In this dataset both indices are minimised at
> **k = 2** (Ray-Turi 1.81, DB 2.65) and rise monotonically through k = 4
> (Ray-Turi 3.81, DB 3.32) before plateauing — k = 4 is in fact a local
> *maximum* of Ray-Turi. `K_STATES = 4` is therefore a judgment call, not a
> data-driven optimum. The fitted solution bears this out: the four states are
> two mirrored pairs, corr(State 0, State 3) = −0.99 and
> corr(State 1, State 2) = −0.99, i.e. two bipolar axes rather than four
> independent states. Interpret and report them as such.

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
  `ocr_cond_NeutralImage`, `ocr_cond_baseline`, etc.), and
  `state_counts_cond` — raw frame counts per subject x condition x state, with
  the condition order in `count_conditions`. The OCR arrays are proportions
  *within* each condition, so they cannot be recombined into a coarser grouping
  (all task frames vs baseline, say); the counts can. A built-in assertion
  checks they reconcile against the decoded frame total.

---

### Step 5 — Group statistics

```bash
python 05_group_stats.py
```

Tests for group differences (HC vs EA) in brain-state dynamic measures using
`Covars.csv` (ID, Group, Sex, Age-in-months) and head-motion QC read from the
fMRIPrep confounds TSVs.

**Model (per state, per measure):** `y ~ Age + mean_fd + Group + Sex + Group:Sex`

- `Age`: covariate of no interest
- `mean_fd`: covariate of no interest — mean framewise displacement (mm)
- `Group`: HC vs EA (reference = HC); t-test → EA > HC?
- `Sex`: Female vs Male (reference = Female); t-test → Male > Female?
- `Group:Sex`: interaction — does the HC/EA difference vary by Sex?

**Head motion is confounded with Group in this sample.** EA subjects move more
(mean FD 0.253 vs 0.172 mm, t = −3.45, p = 0.0008) and retain fewer frames after
scrubbing (85% vs 97%, Mann-Whitney p = 0.0006); every subject retaining < 75%
of frames is EA. State occupancy and dwell time are motion-sensitive, so the
script:

1. drops subjects retaining < `MIN_FRAC_FRAMES` (0.75) of frames — 8 subjects,
   all EA, leaving n = 88;
2. carries `mean_fd` as a covariate in every model, reported as a `Motion` row
   for QC but never entered into an FDR family or the findings summary;
3. writes `group_stats_motion_sensitivity.csv`, refitting every effect *without*
   the motion term on the identical subject set, so the covariate's influence is
   auditable rather than asserted.

FDR correction: Benjamini-Hochberg, computed two ways and reported side by side
as `q_family` (within each effect × measure family — e.g. the Group effect on
OCR is K simultaneous tests) and `q_global` (across every test in the script).
The report leads with FDR survivors; nominal p < 0.05 results appear in a
clearly-labelled secondary block that states how many are expected by chance.

Entropy outlier handling: subjects with |MAD-z| > 3.5 on trajectory entropy
are excluded from the entropy analysis and flagged in the report. Note the
tested entropy scalar is the **un**normalised trajectory entropy; only the
matrix plotted in step 4 is normalised.

> **Non-independence.** For a given measure the K state occupancies sum to 1, so
> the K tests within a family are not independent — a rise in one state forces a
> fall elsewhere. Read the K states as one pattern, not K separate results.

**Outputs (all in `Results/`):**
- `group_stats_ocr.csv` — all states × all terms, overall OCR. Columns include
  `beta, t, p, q_family, q_global, n` plus the four Group × Sex cell means
- `group_stats_dwell.csv` — all states × all terms, dwell times
- `group_stats_entropy.csv` — all terms, trajectory entropy scalar
- `group_stats_ocr_cond.csv` — all conditions × states × terms (8 conditions
  × K states × 4 terms = 128 rows for K=4)
- `group_stats_qc.csv` — per-subject `n_frames_kept, n_frames_total,
  frac_retained, mean_fd`, covering excluded subjects too
- `group_stats_motion_sensitivity.csv` — every effect with and without `mean_fd`
- `group_stats_summary.csv` — findings at uncorrected p<0.05, with q alongside
- `group_stats_summary.txt` — formatted report with results, output descriptions,
  and instructions for reading the plots
- `boxplots_ocr_overall.svg`, `boxplots_dwell.svg`, `boxplot_entropy.svg` —
  2×2 (HC/EA × Female/Male) boxplots; significant effects starred in panel title
- `heatmap_ocr_tstat.svg`, `heatmap_dwell_tstat.svg` —
  t-statistic heatmaps (rows = effects, cols = states)
- `heatmap_ocr_cond_Group_tstat.svg`, `heatmap_ocr_cond_Sex_tstat.svg`,
  `heatmap_ocr_cond_GroupxSex_tstat.svg`, `heatmap_ocr_cond_Motion_tstat.svg` —
  per-condition × state t-stats

---

### Step 6 — Spatial characterization of the states

```bash
python 06_state_characterization.py
```

Maps the HMM emission means back onto the atlas so the states can be described
anatomically. Reads `hmm_means`/`hmm_covars`/`trans_mean` from
`hmm_results.npz` — re-run step 4 first if those keys are absent.

**Outputs:**
- `state_{k}_brain.svg` — glass brain (4-panel `lyrz`) per state, shared
  symmetric colour scale across states
- `state_{k}_roi_barplot.svg` — 30-ROI horizontal bars, coloured by network
- `state_network_heatmap.svg` — K states × 8 networks mean activation
- `transition_matrix.svg` — labelled K×K transition probability heatmap
- `state_roi_activations.csv` — 30 rows × (ROI meta + `State_0..State_{K-1}`)
- `state_top_rois.csv` — top and bottom 10 ROIs per state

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
├── 03_cluster_selection.py                # Step 3 — pick k (Ray-Turi / DB)
├── 04_hmm_dynamics.py                     # Step 4 — HMM, OCR, dwell, entropy
├── 05_group_stats.py                      # Step 5 — HC vs EA group comparisons
├── 06_state_characterization.py           # Step 6 — spatial maps of the states
├── check_events.py                        # QC gate — events files present and well-formed
│
└── Results/
    ├── time_series_task.npy              # Step 1 output
    ├── time_series_task_meta.npz         # Step 1 output (run boundaries + TR times)
    ├── fc_task.npy                       # Step 2 output
    ├── ray_turi_vs_k.png                 # Step 3 output
    ├── davies_bouldin_vs_k.png           # Step 3 output
    ├── cluster_selection_scores.csv      # Step 3 output
    ├── Trans_task_mean.svg               # Step 4 output
    ├── Entropy_task_mean.svg             # Step 4 output
    ├── hmm_results.npz                   # Step 4 output
    ├── group_stats_*.csv                 # Step 5 output (incl. qc, motion sensitivity)
    ├── group_stats_summary.txt           # Step 5 output — start here
    ├── boxplots_*.svg / heatmap_*.svg    # Step 5 output
    ├── state_*_brain.svg                 # Step 6 output
    ├── state_*_roi_barplot.svg           # Step 6 output
    ├── state_network_heatmap.svg         # Step 6 output
    ├── transition_matrix.svg             # Step 6 output
    └── state_roi_activations.csv         # Step 6 output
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

### `events.tsv` lives only in the raw tree

fMRIPrep does not copy stimulus timings into `derivatives/`, so every subject's
`derivatives/*/func/` listing looks identical whether or not their timings
exist. When a subject shows up as `unknown`, the answer is in
`CAP_Data/Subjects/<sub>/func/` and nowhere else.

Events coverage is currently **complete** — all 384 files (96 subjects × 4 runs)
present and validated, so per-condition analyses use the same n = 88 as the
overall measures. Seventeen subjects (ALC2006–ALC2037) were previously missing
every events file because of a local file-transfer error; the originals were
recovered from the lab server and added on 2026-08-31, which lifted the
per-condition sample from n = 71 to n = 88 without changing any overall result.

Validate before trusting new timing files:

```bash
python check_events.py && python 04_hmm_dynamics.py
```

`check_events.py` walks every run that has a preprocessed BOLD image, confirms a
matching `events.tsv` exists, and checks it against the structure every valid
file in this dataset shares — columns `onset, duration, trial_type`, 48 events,
`duration` of 1, the exact trial-type composition, strictly increasing onsets
inside the 381.6 s run, and no two events closer than 6 s (which would make the
3–9 s HRF windows overlap). It also catches the usual transfer damage: a BOM,
comma-separated output, or onsets in TRs or milliseconds instead of seconds. It
exits non-zero on any failure, so it can gate a re-run.

### Run 5 — present for 30 subjects, excluded on purpose

30 of the 96 subjects (ALC2131 onward) have a fifth `unpredictablethreat` run,
fully preprocessed and with a matching events file. It is **not** a repeat of
the main task: its 48 events are exclusively `SurpriseCue`, `SurpriseFear` and
`SurpriseNeutral`, trial types that appear nowhere in runs 1–4.
`TASK_RUNS = ["1", "2", "3", "4"]` in Step 01 therefore excludes it
deliberately, so that all 96 subjects contribute the same task conditions.
Run-5 availability is not confounded with Group (19 EA / 11 HC, χ² p = 0.39).
Analysing the Surprise condition is a separate study, not a change to
`TASK_RUNS` — adding run 5 to the current design would mix a different
manipulation into the HMM for less than a third of the sample.

(`sub-ALC2005` and the 17 recovered subjects each carry an orphan
`run-5_events.tsv` with no matching BOLD run. Nothing reads them; they are not
evidence of a 5th run for those subjects.)

---

## Re-running the pipeline

What has to be re-run depends on what you changed:

| You changed | Re-run |
|-------------|--------|
| The atlas (`Atlas/make_roi15_atlas.py`) or any Step 1 config | Everything, `01` onward |
| `K_STATES` (or `CAPHMM_K`) in `04` | `04`, `05`, `06` |
| The statistical model, QC thresholds or FDR settings in `05` | `05` only |
| Plot styling in `06` | `06` only |

Steps `01` and `02` are the expensive ones (masking 381 runs); `03` is a few
minutes; `04` through `06` run in well under a minute each. All random seeds are
fixed (`KMEANS_SEED = 42`, `HMM_SEED = 1`), so re-running `04` on unchanged
inputs reproduces the same state solution to floating-point precision — worth
verifying against the previous `hmm_results.npz` if you touch that script, since
a changed state ordering would silently invalidate every downstream label.

### Running an alternative K side by side

`04`-`06` read `CAPHMM_K` and `CAPHMM_RESULTS` from the environment (defaults
`4` and `Results`), so a different K can be run without disturbing the primary
analysis. Steps `01`-`02` do not depend on K; their outputs are read from
`CAPHMM_INPUT` (default `Results`).

```bash
CAPHMM_K=6 CAPHMM_RESULTS=Results_K6 python 04_hmm_dynamics.py
CAPHMM_RESULTS=Results_K6 python 05_group_stats.py
CAPHMM_RESULTS=Results_K6 python 06_state_characterization.py
```

Add any new results directory to `.gitignore` — no analysis outputs are
committed.

---

## Data conventions

- Time series are saved as object arrays (`dtype=object`) because subjects have
  different numbers of surviving frames after scrubbing.
- Subject folders are sorted by extracting the 3-digit numeric ID from the folder
  name, so subject order is consistent across all scripts.
- Filenames follow BIDS: `sub-<ID>_task-<name>_run-<N>_space-<space>_desc-preproc_bold.nii.gz`.
