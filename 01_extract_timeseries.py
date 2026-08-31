"""
01_extract_timeseries.py
------------------------
Extract BOLD time series from fMRIPrep derivatives using a custom atlas.
Applies scrubbing confound strategy and concatenates runs per subject.

Processing is parallelized across subjects (N_JOBS workers).

Output: time_series_task.npy      — object array, one (T_i, N_rois) array per subject
        time_series_task_meta.npz — per-subject, per-run frame counts and original TR
                                    times (seconds) for surviving frames; used by
                                    04_hmm_dynamics.py for run-boundary handling and
                                    condition labeling
"""

import os
import re
import warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── CONFIG ────────────────────────────────────────────────────────────────────
data_dir    = "/media/ozgun/Bigboy/CAP-HMM/CAP_Data/derivatives"
brain_mask  = "/media/ozgun/Bigboy/CAP-HMM/Atlas/atlas_roi15_MNI152NLin2009cAsym_2mm.nii.gz"
TR          = 0.8
TASK_NAME   = "unpredictablethreat"
# Runs 1-4 only, deliberately. 30 of the 96 subjects (ALC2131 onward) also have a
# run-5, but it is a different manipulation — its events are exclusively
# Surprise{Cue,Fear,Neutral}, which appear nowhere in runs 1-4. Including it would
# mix a separate condition into the HMM for under a third of the sample.
TASK_RUNS   = ["1", "2", "3", "4"]
SPACE       = "MNI152NLin2009cAsym"
OUTPUT      = "Results/time_series_task.npy"
META_OUTPUT = "Results/time_series_task_meta.npz"
N_JOBS      = 10
# ─────────────────────────────────────────────────────────────────────────────


def extract_number_from_filename(filename):
    match = re.search(r"(\d{3})", filename)
    return int(match.group(1)) if match else 0


def process_subject(args):
    """Process all runs for one subject. Runs in a worker process."""
    subj_folder, data_dir, brain_mask, TR, TASK_NAME, TASK_RUNS, SPACE = args

    warnings.filterwarnings("ignore", category=DeprecationWarning, module="nilearn")
    from nilearn.maskers import NiftiLabelsMasker
    from nilearn.interfaces.fmriprep import load_confounds_strategy

    # Each worker gets its own masker instance; memory_level=0 avoids
    # joblib cache collisions between parallel processes.
    masker = NiftiLabelsMasker(
        labels_img=brain_mask,
        background_label=0,
        smoothing_fwhm=4,
        standardize=False,
        standardize_confounds=True,
        detrend=False,
        low_pass=None,        # no low-pass: task-evoked BOLD extends above 0.08 Hz
        high_pass=0.01,
        t_r=TR,
        resampling_target="labels",
        memory_level=0,
        verbose=0,
        strategy="mean",
    )

    subj_path = os.path.join(data_dir, subj_folder, "func")
    if not os.path.isdir(subj_path):
        return None

    messages     = []
    ts_runs      = []
    run_lengths  = []
    tr_times     = []
    run_ids_done = []

    for run_id in TASK_RUNS:
        pattern = f"task-{TASK_NAME}_run-{run_id}_space-{SPACE}_desc-preproc_bold.nii.gz"
        matches = [f for f in os.listdir(subj_path) if pattern in f]
        if not matches:
            messages.append(f"  WARNING: {subj_folder} run-{run_id} not found, skipping run")
            continue
        fmri_img = os.path.join(subj_path, matches[0])
        confounds, sample_mask = load_confounds_strategy(
            fmri_img,
            denoise_strategy="scrubbing",
            fd_threshold=0.5,
            std_dvars_threshold=3,
            demean=True,
        )
        if sample_mask is not None and len(sample_mask) == 0:
            messages.append(
                f"  WARNING: {subj_folder} run-{run_id} — all frames scrubbed, skipping run"
            )
            continue
        ts = masker.fit_transform(fmri_img, confounds=confounds, sample_mask=sample_mask)

        # Recover original TR index for each surviving frame so that event
        # onsets (in seconds) can be matched to frames in step 4.
        tr_idx = np.arange(ts.shape[0]) if sample_mask is None else np.asarray(sample_mask)

        ts_runs.append(ts)
        run_lengths.append(ts.shape[0])
        tr_times.append(tr_idx * TR)
        run_ids_done.append(run_id)

    if not ts_runs:
        messages.append(f"  SKIP: {subj_folder} — no task runs found")
        return {"folder": subj_folder, "skipped": True, "messages": messages}

    ts_concat = np.concatenate(ts_runs, axis=0)
    messages.append(f"  {subj_folder}: {len(ts_runs)} runs, shape {ts_concat.shape}")
    return {
        "folder":      subj_folder,
        "skipped":     False,
        "ts":          ts_concat,
        "run_lengths": run_lengths,
        "tr_times":    tr_times,
        "run_ids":     run_ids_done,
        "messages":    messages,
    }


# ── Collect subject folders in deterministic order ────────────────────────────
subj_folders = [
    f for f in sorted(os.listdir(data_dir), key=extract_number_from_filename)
    if os.path.isdir(os.path.join(data_dir, f, "func"))
]
print(f"Found {len(subj_folders)} subject folders. Running with {N_JOBS} workers...\n")

# ── Parallel extraction ───────────────────────────────────────────────────────
args_list = [
    (sf, data_dir, brain_mask, TR, TASK_NAME, TASK_RUNS, SPACE)
    for sf in subj_folders
]

results_map = {}
with ProcessPoolExecutor(max_workers=N_JOBS) as executor:
    future_to_folder = {executor.submit(process_subject, a): a[0] for a in args_list}
    for future in as_completed(future_to_folder):
        result = future.result()
        if result is None:
            continue
        results_map[result["folder"]] = result
        for msg in result["messages"]:
            print(msg)

# ── Reassemble in sorted subject order ───────────────────────────────────────
time_series_list = []
subject_ids      = []
meta_run_lengths = []
meta_tr_times    = []
meta_run_ids     = []

for sf in subj_folders:
    if sf not in results_map:
        continue
    r = results_map[sf]
    if r["skipped"]:
        continue
    time_series_list.append(r["ts"])
    subject_ids.append(r["folder"])
    meta_run_lengths.append(r["run_lengths"])
    meta_tr_times.append(r["tr_times"])
    meta_run_ids.append(r["run_ids"])

# ── Save ──────────────────────────────────────────────────────────────────────
arr = np.array(time_series_list, dtype=object)
np.save(OUTPUT, arr, allow_pickle=True)
print(f"\nSaved {len(time_series_list)} subjects to {OUTPUT}")

np.savez(
    META_OUTPUT,
    subject_ids=np.array(subject_ids),
    run_lengths=np.array(meta_run_lengths, dtype=object),
    tr_times=np.array(meta_tr_times, dtype=object),
    run_ids=np.array(meta_run_ids, dtype=object),
)
print(f"Saved metadata for {len(subject_ids)} subjects to {META_OUTPUT}")
