"""
04_hmm_dynamics.py
------------------
Fit a Gaussian HMM on task time series and compute brain-state dynamics:
  - State occupancy rates (OCR) — overall and per trial condition
  - Dwell times
  - Transition matrices
  - Trajectory entropy

Requires time_series_task_meta.npz from 01_extract_timeseries.py for:
  1. Per-run sequence lengths  → HMM respects run boundaries (no spurious
     inter-run transitions)
  2. Original TR times per surviving frame → frames are matched to stimulus
     events via an HRF-shifted time window (Approach B condition labeling)

Input:  time_series_task.npy, time_series_task_meta.npz
Output: hmm_results.npz, Trans_task_mean.svg, Entropy_task_mean.svg
"""

import os
import numpy as np
import scipy.linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import defaultdict
from scipy.stats import zscore
from hmmlearn import hmm

# ── CONFIG ────────────────────────────────────────────────────────────────────
# Output directory and K are overridable from the environment so an alternative
# K can be run side by side without clobbering the primary results:
#   CAPHMM_K=6 CAPHMM_RESULTS=Results_K6 python 04_hmm_dynamics.py
# Time series (steps 01-02) do not depend on K, so they are always read from
# INPUT_DIR, which stays "Results" unless overridden separately.
INPUT_DIR    = os.environ.get("CAPHMM_INPUT", "Results")
RESULTS_DIR  = os.environ.get("CAPHMM_RESULTS", "Results")
os.makedirs(RESULTS_DIR, exist_ok=True)

INPUT        = f"{INPUT_DIR}/time_series_task.npy"
META_INPUT   = f"{INPUT_DIR}/time_series_task_meta.npz"
BIDS_RAW_DIR = "/media/ozgun/Bigboy/CAP-HMM/CAP_Data/Subjects"   # raw BIDS containing *_events.tsv
TASK_NAME    = "unpredictablethreat"
K_STATES     = int(os.environ.get("CAPHMM_K", 4))   # ← from 03_cluster_selection.py plots
HMM_ITER     = 200
HMM_SEED     = 1
# HRF labeling window: a frame at time t is labeled with event E if
#   E.onset + HRF_MIN  <=  t  <=  E.onset + HRF_MAX
# Covers the expected BOLD response peak (~5 s) for 1-second stimuli.
HRF_MIN = 3.0   # seconds after event onset
HRF_MAX = 9.0   # seconds after event onset
# ─────────────────────────────────────────────────────────────────────────────


# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_zscore(ts, axis=0):
    ts_z = zscore(ts, axis=axis, ddof=1)
    return np.nan_to_num(ts_z, nan=0.0, posinf=0.0, neginf=0.0)


def label_frames_by_condition(tr_times, events_df, hrf_min, hrf_max):
    """Return a string label for each frame based on HRF-shifted event timing.

    Frames that fall outside every event window are labeled 'baseline'.
    When multiple events overlap a frame the last one in the file wins
    (events are assumed non-overlapping in this paradigm).
    """
    labels = np.full(len(tr_times), "baseline", dtype=object)
    for _, row in events_df.iterrows():
        onset = float(row["onset"])
        mask = (tr_times >= onset + hrf_min) & (tr_times <= onset + hrf_max)
        labels[mask] = str(row["trial_type"])
    return labels


def compute_subject_ocr(state_index_dict, k_clusters):
    """Compute per-subject state occupancy proportions."""
    rows = []
    for subj, val in state_index_dict.items():
        all_states = list(val) if not isinstance(val, dict) else [
            s for seq in val.values() for s in seq
        ]
        if not all_states:
            continue
        counts = np.bincount(np.asarray(all_states, dtype=int), minlength=k_clusters)
        props = counts / counts.sum()
        rows.append([subj, *props])
    cols = ["Subject"] + [f"State{i}_prop" for i in range(k_clusters)]
    return pd.DataFrame(rows, columns=cols)


def _accumulate_dwell(seq, collector):
    s = np.asarray(seq, dtype=int).tolist()
    curr, dwell = s[0], 1
    for x in s[1:]:
        if x == curr:
            dwell += 1
        else:
            collector[curr].append(dwell)
            curr, dwell = x, 1
    collector[curr].append(dwell)


def compute_dwell_times(state_index_dict, k_clusters):
    """Compute per-subject dwell times for each state."""
    result = defaultdict(lambda: defaultdict(list))
    for subj, val in state_index_dict.items():
        if isinstance(val, dict):
            for seq in val.values():
                _accumulate_dwell(seq, result[subj])
        else:
            _accumulate_dwell(val, result[subj])
    return result


def compute_transition_matrices(state_index_dict, k_clusters):
    """Compute per-subject k×k transition probability matrices.

    Accepts both flat lists and dicts of per-run lists (keyed by run id).
    When a dict is provided each run is treated independently so that the
    last frame of run N and the first frame of run N+1 are NOT counted as
    a transition (avoids spurious cross-run transitions).
    """
    matrices = {}
    for subj, val in state_index_dict.items():
        counts = np.zeros((k_clusters, k_clusters), dtype=int)
        seqs = list(val.values()) if isinstance(val, dict) else [val]
        for state_seq in seqs:
            for i in range(1, len(state_seq)):
                counts[state_seq[i - 1], state_seq[i]] += 1
        row_sums = counts.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            matrices[subj] = np.divide(counts, row_sums, where=row_sums != 0)
    return matrices


# ── Entropy functions ─────────────────────────────────────────────────────────

def as_stochastic(P, axis=1):
    P = np.clip(np.asarray(P, dtype=float), 0.0, 1.0)
    row_sums = P.sum(axis=axis, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return P / row_sums


def local_entropy(P, logbase=2):
    P = as_stochastic(P)
    log = np.log2 if logbase == 2 else np.log
    L = np.zeros_like(P)
    mask = P > 0
    L[mask] = log(P[mask])
    return -np.diag(P @ L.T).reshape(-1, 1)


def stationary_distribution(P):
    P = as_stochastic(P)
    try:
        w, vl = scipy.linalg.eig(P, left=True, right=False)
        v = np.real(vl[:, np.argmin(np.abs(w - 1))])
        mu = np.abs(v)
        mu /= mu.sum()
    except Exception:
        mu = np.ones(P.shape[0]) / P.shape[0]
        for _ in range(2000):
            mu_new = mu @ P
            if np.linalg.norm(mu_new - mu, 1) < 1e-12:
                break
            mu = mu_new
    return mu


def trajectory_entropy(P, logbase=2, ridge=1e-8):
    P = as_stochastic(P)
    n = P.shape[0]
    mu = stationary_distribution(P)
    l_ent = local_entropy(P, logbase)
    entropy_rate = float(mu @ l_ent.flatten())
    mu_safe = np.where(mu == 0, 1e-12, mu)
    H_delta = np.diag(entropy_rate / mu_safe)
    M = np.eye(n) - P + np.tile(mu, (n, 1))
    try:
        Minv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        Minv = np.linalg.inv(M + ridge * np.eye(n))
    K = Minv @ (np.tile(l_ent, (1, n)) - H_delta)
    H = K - np.tile(np.diag(K).reshape(-1, 1).T, (n, 1)) + H_delta
    return H


def normalized_trajectory_entropy(P, logbase=2):
    H = trajectory_entropy(P, logbase)
    mu = stationary_distribution(as_stochastic(P))
    H_rate = float(mu @ local_entropy(P, logbase).flatten())
    return np.zeros_like(H) if H_rate == 0 else H / H_rate


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
time_series_list = list(np.load(INPUT, allow_pickle=True))
n_subj = len(time_series_list)
N_ROIS = time_series_list[0].shape[1]
print(f"  {n_subj} subjects, {N_ROIS} ROIs")

meta = np.load(META_INPUT, allow_pickle=True)
meta_subject_ids  = meta["subject_ids"]           # (n_subj,) array of str
meta_run_lengths  = meta["run_lengths"]            # (n_subj,) object array of lists
meta_tr_times     = meta["tr_times"]               # (n_subj,) object array of lists
meta_run_ids      = meta["run_ids"]                # (n_subj,) object array of lists
print(f"  Metadata loaded for {len(meta_subject_ids)} subjects")

# ── Build HMM training matrix (per-run sequences) ─────────────────────────────
# Using per-run lengths instead of per-subject lengths so the HMM does not
# model transitions across run boundaries.
print("\nPreparing HMM training data (per-run sequences)...")
X_list         = []
lengths        = []    # one entry per run
subj_run_meta  = []    # (subj_idx, subj_id, run_id, tr_times_run) per run sequence

for s, ts in enumerate(time_series_list):
    ts = np.asarray(ts, dtype=float)
    if ts.ndim != 2 or ts.shape[1] != N_ROIS:
        raise ValueError(f"Subject {s} shape={ts.shape}, expected (*, {N_ROIS})")
    ts_z = safe_zscore(ts, axis=0)

    subj_run_lengths = list(meta_run_lengths[s])
    subj_tr_times    = list(meta_tr_times[s])
    subj_run_ids     = list(meta_run_ids[s])

    offset = 0
    for rl, tt, rid in zip(subj_run_lengths, subj_tr_times, subj_run_ids):
        ts_run = ts_z[offset: offset + rl]
        offset += rl
        if ts_run.shape[0] == 0:
            continue
        X_list.append(ts_run)
        lengths.append(ts_run.shape[0])
        subj_run_meta.append((s, meta_subject_ids[s], rid, np.asarray(tt, dtype=float)))

if not X_list:
    raise RuntimeError("No valid sequences found.")

X = np.vstack(X_list)
print(f"  HMM input: {X.shape[0]} total frames across {len(lengths)} run-sequences")

# ── Train HMM ─────────────────────────────────────────────────────────────────
print(f"\nFitting HMM (k={K_STATES}, n_iter={HMM_ITER})...")
model = hmm.GaussianHMM(
    n_components=K_STATES,
    covariance_type="diag",
    n_iter=HMM_ITER,
    random_state=HMM_SEED,
    verbose=True,
).fit(X, lengths)

state_seq = model.predict(X, lengths)

# ── Decode and label every frame ──────────────────────────────────────────────
# Simultaneously:
#   • Aggregate per-subject state sequences (for OCR / dwell / transitions)
#   • Annotate each frame with its stimulus condition (for per-condition OCR)
print("\nDecoding state sequences and labeling conditions...")
state_index_dict_task = defaultdict(dict)   # {subj_idx: {run_id: [states]}}
frame_subj_idx    = []   # integer subject index for every frame
frame_conditions  = []   # condition string for every frame
n_events_missing  = 0
runs_missing_events = defaultdict(list)   # {subj_id: [run_ids without events.tsv]}

offset = 0
for seq_meta, seq_len in zip(subj_run_meta, lengths):
    s, subj_id, run_id, tr_times_run = seq_meta
    run_states = state_seq[offset: offset + seq_len]

    # Store per-run so that dwell-time and transition computations
    # never count a cross-run boundary as a real transition.
    state_index_dict_task[s][run_id] = run_states.tolist()
    frame_subj_idx.extend([s] * seq_len)

    events_file = os.path.join(
        BIDS_RAW_DIR, subj_id, "func",
        f"{subj_id}_task-{TASK_NAME}_run-{run_id}_events.tsv",
    )
    if os.path.exists(events_file):
        events_df = pd.read_csv(events_file, sep="\t")
        cond_labels = label_frames_by_condition(tr_times_run, events_df, HRF_MIN, HRF_MAX)
    else:
        cond_labels = np.full(seq_len, "unknown", dtype=object)
        n_events_missing += 1
        runs_missing_events[str(subj_id)].append(run_id)

    frame_conditions.extend(cond_labels.tolist())
    offset += seq_len

frame_subj_idx   = np.array(frame_subj_idx, dtype=int)
frame_conditions = np.array(frame_conditions, dtype=object)

if n_events_missing > 0:
    print(f"  NOTE: {n_events_missing} run(s) had no events file — labeled as 'unknown'")
    # Subjects missing *every* run's events file contribute nothing to the
    # per-condition OCR arrays, so name them explicitly rather than just counting runs.
    n_runs_per_subj = {str(sid): len(list(rl))
                       for sid, rl in zip(meta_subject_ids, meta_run_ids)}
    fully_missing = sorted(sid for sid, runs in runs_missing_events.items()
                           if len(runs) == n_runs_per_subj[sid])
    partly_missing = sorted(sid for sid, runs in runs_missing_events.items()
                            if len(runs) < n_runs_per_subj[sid])
    print(f"  NOTE: {len(fully_missing)} subject(s) have NO events file for any run and "
          f"are absent from every per-condition OCR array:")
    for sid in fully_missing:
        print(f"          {sid}")
    if partly_missing:
        print(f"  NOTE: {len(partly_missing)} subject(s) missing events for some runs only:")
        for sid in partly_missing:
            print(f"          {sid}  runs {runs_missing_events[sid]}")
print(f"  Decoded {n_subj} subjects.")
print(f"  Example subject 0: "
      f"{sum(len(v) for v in state_index_dict_task[0].values())} frames across "
      f"{len(state_index_dict_task[0])} run(s)")

# ── Overall OCR ───────────────────────────────────────────────────────────────
print("\n=== Overall State Occupancy Rates ===")
df_task    = compute_subject_ocr(state_index_dict_task, k_clusters=K_STATES)
task_array = df_task.iloc[:, 1:].to_numpy()
for i in range(task_array.shape[1]):
    print(f"  State {i}: {task_array[:, i].mean():.3f} ± {task_array[:, i].std():.3f}")

# ── Per-condition OCR ─────────────────────────────────────────────────────────
print("\n=== Per-condition State Occupancy Rates ===")
known_conditions = sorted({c for c in frame_conditions if c not in ("baseline", "unknown")})
all_conditions   = known_conditions + ["baseline"]

# Raw frame counts per subject × condition × state. The per-condition OCR
# arrays are proportions *within* each condition, so they cannot be recombined
# into a coarser grouping (e.g. all task frames vs baseline) without the counts
# that produced them — hence saving the counts alongside.
count_conditions = all_conditions + ["unknown"]
state_counts_cond = np.zeros((n_subj, len(count_conditions), K_STATES), dtype=np.int64)

condition_ocr = {}
for cond in all_conditions:
    ocr_arr = np.full((n_subj, K_STATES), np.nan)
    for subj_idx in range(n_subj):
        mask = (frame_subj_idx == subj_idx) & (frame_conditions == cond)
        if mask.sum() == 0:
            continue
        counts = np.bincount(state_seq[mask], minlength=K_STATES)
        ocr_arr[subj_idx] = counts / counts.sum()
        state_counts_cond[subj_idx, count_conditions.index(cond)] = counts
    condition_ocr[cond] = ocr_arr
    valid = ~np.all(np.isnan(ocr_arr), axis=1)
    if valid.sum() == 0:
        continue
    print(f"\n  {cond} (n={valid.sum()} subjects with data):")
    for i in range(K_STATES):
        vals = ocr_arr[valid, i]
        print(f"    State {i}: {vals.mean():.3f} ± {vals.std():.3f}")

# "unknown" frames belong to runs with no events file. They are excluded from
# every condition above, so count them separately to keep the rows reconcilable
# against each subject's total frame count.
for subj_idx in range(n_subj):
    mask = (frame_subj_idx == subj_idx) & (frame_conditions == "unknown")
    if mask.sum():
        state_counts_cond[subj_idx, count_conditions.index("unknown")] = \
            np.bincount(state_seq[mask], minlength=K_STATES)

_tot = state_counts_cond.sum(axis=(1, 2))
_task_idx = [count_conditions.index(c) for c in known_conditions]
_base_idx = count_conditions.index("baseline")
print(f"\n  Frame counts saved: {len(count_conditions)} conditions × {K_STATES} states")
print(f"    total labelled frames = {_tot.sum():,}  "
      f"(task {state_counts_cond[:, _task_idx].sum():,}, "
      f"baseline {state_counts_cond[:, _base_idx].sum():,}, "
      f"unknown {state_counts_cond[:, count_conditions.index('unknown')].sum():,})")
assert _tot.sum() == len(state_seq), (
    f"frame counts ({_tot.sum()}) do not reconcile with decoded frames "
    f"({len(state_seq)})")

# ── Dwell times ───────────────────────────────────────────────────────────────
print("\n=== Dwell Times ===")
dwell_task = compute_dwell_times(state_index_dict_task, K_STATES)
# A state a subject never entered has no dwell time — NaN, not 0. Coding it as
# 0 would read as "entered, for zero TRs" and drag the group mean down.
dwell_array = np.array([
    [np.mean(dwell_task[s][st]) if dwell_task[s].get(st) else np.nan
     for st in range(K_STATES)]
    for s in range(n_subj)
])   # shape: (n_subj, K_STATES), units: TRs
for st in range(K_STATES):
    vals = dwell_array[:, st]
    n_never = int(np.isnan(vals).sum())
    never = f"  ({n_never} subj never entered)" if n_never else ""
    print(f"  State {st}: {np.nanmean(vals):.2f} ± {np.nanstd(vals, ddof=1):.2f} TRs{never}")

# ── Transition matrices ───────────────────────────────────────────────────────
print("\n=== Transition Matrices ===")
trans_task   = compute_transition_matrices(state_index_dict_task, K_STATES)
subject_ids  = sorted(trans_task.keys())
trans_array  = np.stack([trans_task[s] for s in subject_ids], axis=0)
mean_trans   = trans_array.mean(axis=0)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(mean_trans, annot=True, fmt=".2f",
            cmap=sns.color_palette("Blues", as_cmap=True),
            ax=ax, linewidths=0.5, linecolor="gray")
ax.set_title("Mean Task Transition Matrix")
ax.set_xlabel("To State")
ax.set_ylabel("From State")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/Trans_task_mean.svg", format="svg", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved {RESULTS_DIR}/Trans_task_mean.svg")

# ── Trajectory entropy ────────────────────────────────────────────────────────
print("\n=== Trajectory Entropy ===")
P_task       = np.stack([as_stochastic(trans_task[s]) for s in subject_ids], axis=0)
N, k, _      = P_task.shape

task_scalar  = np.array([trajectory_entropy(P_task[i]).mean() for i in range(N)])
print(f"  Mean trajectory entropy: {task_scalar.mean():.3f} ± {task_scalar.std():.3f}")

task_H       = np.stack([normalized_trajectory_entropy(P_task[i]) for i in range(N)], axis=0)
mean_H       = task_H.mean(axis=0)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(mean_H, annot=True, fmt=".2f",
            cmap=sns.diverging_palette(220, 20, as_cmap=True),
            center=0, ax=ax, linewidths=0.5, linecolor="gray")
ax.set_title("Mean Normalized Trajectory Entropy (Task)")
ax.set_xlabel("To State")
ax.set_ylabel("From State")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/Entropy_task_mean.svg", format="svg", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved {RESULTS_DIR}/Entropy_task_mean.svg")

# ── Save results ──────────────────────────────────────────────────────────────
np.savez(
    f"{RESULTS_DIR}/hmm_results.npz",
    ocr=task_array,
    dwell_times=dwell_array,
    trans_subj=trans_array,
    trans_mean=mean_trans,
    entropy_scalar=task_scalar,
    entropy_matrix=mean_H,
    hmm_means=model.means_,
    hmm_covars=model.covars_,
    state_counts_cond=state_counts_cond,
    count_conditions=np.array(count_conditions, dtype=object),
    **{f"ocr_cond_{cond}": arr for cond, arr in condition_ocr.items()},
)
print("\nSaved hmm_results.npz")
print(f"  Per-condition OCR keys: {['ocr_cond_' + c for c in all_conditions]}")
print(f"  state_counts_cond: {state_counts_cond.shape} "
      f"(subject × condition × state), condition order in count_conditions")
