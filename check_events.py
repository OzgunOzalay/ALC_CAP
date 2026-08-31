"""
check_events.py — validate the BIDS events files before running the pipeline.

Every run that has a preprocessed BOLD image should have a matching
*_events.tsv, and every one of those files should have the same structure.
This catches transfer damage (BOM, comma-separated, onsets in TRs or
milliseconds) and missing files here, rather than as a silently wrong
condition label three scripts later.

Run it after copying any new events files. Exit status is non-zero if
anything fails, so it can gate a re-run:

    python check_events.py && python 04_hmm_dynamics.py
"""
import os
import sys
import glob
import re

import numpy as np
import pandas as pd

# ── CONFIG — keep in step with 01_extract_timeseries.py / 04_hmm_dynamics.py ──
BIDS_RAW_DIR = "CAP_Data/Subjects"
DERIV_DIR    = "CAP_Data/derivatives"
TASK_NAME    = "unpredictablethreat"
TASK_RUNS    = ["1", "2", "3", "4"]     # run-5 is the Surprise condition, excluded
TR, N_VOL    = 0.8, 477
HRF_MIN, HRF_MAX = 3.0, 9.0             # must match 04_hmm_dynamics.py

# Structure shared by every valid file in this dataset
EXPECT_COLS  = ("onset", "duration", "trial_type")
EXPECT_N     = 48
EXPECT_TYPES = {"FearCue": 8, "FearImage": 8, "NeutralCue": 8, "NeutralImage": 8,
                "UnknownCue": 8, "UnknownFear": 4, "UnknownNeutral": 4}
# ─────────────────────────────────────────────────────────────────────────────

RUN_SEC = TR * N_VOL


def subject_ids():
    """Subjects that have preprocessed BOLD, in numeric order."""
    subs = [d for d in os.listdir(DERIV_DIR)
            if d.startswith("sub-") and os.path.isdir(os.path.join(DERIV_DIR, d, "func"))]
    return sorted(subs, key=lambda s: int(re.search(r"(\d+)", s).group(1)))


def check_one(path, tag):
    """Return a list of problem strings for a single events file."""
    out = []
    try:
        # utf-8-sig strips a BOM if the file came off a Windows machine
        df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    except Exception as exc:
        return [f"{tag}: unreadable as TSV — {exc}"]

    if tuple(df.columns) != EXPECT_COLS:
        hint = "  (comma-separated? re-export as tab-delimited)" if len(df.columns) == 1 else ""
        return [f"{tag}: columns {tuple(df.columns)}, expected {EXPECT_COLS}{hint}"]

    if len(df) != EXPECT_N:
        out.append(f"{tag}: {len(df)} events, expected {EXPECT_N}")

    if df[["onset", "duration"]].isna().any().any():
        return out + [f"{tag}: NaN in onset or duration"]

    got = df.trial_type.astype(str).value_counts().to_dict()
    if got != EXPECT_TYPES:
        extra  = sorted(set(got) - set(EXPECT_TYPES))
        absent = sorted(set(EXPECT_TYPES) - set(got))
        detail = []
        if extra:  detail.append(f"unexpected labels {extra}")
        if absent: detail.append(f"missing labels {absent}")
        if not detail: detail.append(f"counts {got}")
        out.append(f"{tag}: trial_type mismatch — " + "; ".join(detail))

    on = df.onset.to_numpy(dtype=float)
    if not np.all(np.diff(on) > 0):
        out.append(f"{tag}: onsets not strictly increasing")
    if on.min() < 0 or on.max() > RUN_SEC:
        out.append(f"{tag}: onsets span {on.min():.1f}–{on.max():.1f}s, "
                   f"outside the {RUN_SEC:.1f}s run")
    if on.max() < 40:
        out.append(f"{tag}: max onset {on.max():.1f} — onsets look like TRs, not seconds")
    if on.max() > 5000:
        out.append(f"{tag}: max onset {on.max():.1f} — onsets look like milliseconds")

    d = df.duration.to_numpy(dtype=float)
    if not np.allclose(d, 1.0):
        out.append(f"{tag}: durations {sorted(set(d))}, expected all 1")

    # Overlapping HRF windows would make a frame's condition label ambiguous
    gaps = np.diff(np.sort(on))
    n_ov = int((gaps < (HRF_MAX - HRF_MIN)).sum())
    if n_ov:
        out.append(f"{tag}: {n_ov} event pair(s) closer than {HRF_MAX - HRF_MIN:.0f}s "
                   f"— HRF windows would overlap")
    return out


subs = subject_ids()
problems, absent, checked = [], [], 0

for sub in subs:
    for run in TASK_RUNS:
        bold = glob.glob(os.path.join(
            DERIV_DIR, sub, "func",
            f"{sub}_task-{TASK_NAME}_run-{run}_space-*_desc-preproc_bold.nii.gz"))
        if not bold:
            continue                       # run not acquired / not preprocessed
        path = os.path.join(BIDS_RAW_DIR, sub, "func",
                            f"{sub}_task-{TASK_NAME}_run-{run}_events.tsv")
        tag = f"{sub} run-{run}"
        if not os.path.exists(path):
            absent.append(tag)
            continue
        checked += 1
        problems += check_one(path, tag)

print(f"{len(subs)} subjects with preprocessed BOLD · "
      f"{checked} events files checked · runs {'/'.join(TASK_RUNS)}\n")

if absent:
    by_sub = {}
    for tag in absent:
        by_sub.setdefault(tag.split()[0], []).append(tag.split()[1])
    print(f"MISSING EVENTS FILES — {len(absent)} run(s) across {len(by_sub)} subject(s):")
    for sub, runs in by_sub.items():
        print(f"  {sub}: {', '.join(runs)}")
    print("  (these frames are labelled 'unknown' and drop out of per-condition analyses)\n")

if problems:
    print(f"STRUCTURAL PROBLEMS — {len(problems)}:")
    for p in problems:
        print(f"  {p}")
    print()

if not absent and not problems:
    print("All events files present and structurally consistent.")
sys.exit(1 if (absent or problems) else 0)
