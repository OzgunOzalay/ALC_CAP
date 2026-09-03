"""
05_group_stats.py
-----------------
Group comparisons in HMM brain-state dynamic measures.

Model (per state, per measure):
    y ~ Age + mean_fd + Group + Sex + Group:Sex

  - Age:       covariate of no interest (continuous, months)
  - mean_fd:   covariate of no interest — mean framewise displacement (mm).
               Head motion is strongly imbalanced between groups in this sample
               (EA move more than HC) and OCR/dwell are motion-sensitive, so the
               group terms are uninterpretable without it.
  - Group:     HC vs EA (reference = HC)
  - Sex:       Female vs Male (reference = Female)
  - Group:Sex: interaction — does the HC/EA difference vary by Sex?

t-tests extracted for Group, Sex, Group:Sex and (for QC) mean_fd.

Multiple comparisons: Benjamini-Hochberg FDR, computed two ways and reported
side by side —
  q_family: within each Effect × Measure family (e.g. the Group effect on
            overall OCR = K simultaneous tests)
  q_global: across every test in the script at once
The nuisance covariate (mean_fd) is reported but not entered into either family.

Quality control exclusions, applied before any model is fitted:
  - Subjects retaining < MIN_FRAC_FRAMES of their frames after scrubbing.
  - Entropy only: subjects with |MAD-z| > OUTLIER_Z on trajectory entropy
    (numerical blowup in near-singular transition matrices).

Inputs:
  Results/hmm_results.npz           (from 04_hmm_dynamics.py)
  Results/time_series_task_meta.npz (subject IDs + run lengths, from 01)
  CAP_Data/derivatives/**/*_desc-confounds_timeseries.tsv  (framewise displacement)
  Covars.csv                         (ID, Group, Sex, Age)

Outputs (all in Results/):
  group_stats_ocr.csv               all states × all effects, overall OCR
  group_stats_dwell.csv             all states × all effects, dwell times
  group_stats_entropy.csv           all effects, trajectory entropy
  group_stats_ocr_cond.csv          all conditions × states × effects
  group_stats_summary.csv           FDR-surviving and nominally significant findings
  group_stats_summary.txt           formatted report + output descriptions
  group_stats_motion_sensitivity.csv  same model with and without mean_fd
  group_stats_qc.csv                per-subject motion / frame-retention QC
  boxplots_ocr_overall.svg          Group × Sex boxes per state
  boxplots_dwell.svg
  boxplot_entropy.svg
  heatmap_ocr_tstat.svg             t-statistics: rows=effects, cols=states
  heatmap_dwell_tstat.svg
  heatmap_ocr_cond_Group_tstat.svg       per-condition × state, Group effect
  heatmap_ocr_cond_Sex_tstat.svg         per-condition × state, Sex effect
  heatmap_ocr_cond_GroupxSex_tstat.svg   per-condition × state, interaction
  group_stats_contrasts.csv         within-subject condition contrasts
  group_stats_contrasts_group.csv   group differences in those contrasts
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── CONFIG ────────────────────────────────────────────────────────────────────
# Overridable so an alternative K can be analysed into its own folder:
#   CAPHMM_RESULTS=Results_K6 python 05_group_stats.py
INPUT_DIR   = os.environ.get("CAPHMM_INPUT", "Results")
RESULTS_DIR = os.environ.get("CAPHMM_RESULTS", "Results")
os.makedirs(RESULTS_DIR, exist_ok=True)

HMM_FILE    = f"{RESULTS_DIR}/hmm_results.npz"
META_FILE   = f"{INPUT_DIR}/time_series_task_meta.npz"   # K-independent (step 01)
COVARS_FILE = "Covars.csv"
DERIV_DIR   = "CAP_Data/derivatives"          # for *_desc-confounds_timeseries.tsv
TASK_NAME   = "unpredictablethreat"
ALPHA       = 0.05          # uncorrected p threshold (secondary reporting)
FDR_ALPHA   = 0.05          # Benjamini-Hochberg q threshold (primary)
OUTLIER_Z   = 3.5           # MAD-z cutoff for entropy outlier exclusion
MIN_FRAC_FRAMES = 0.75      # exclude subjects retaining < this fraction of frames
CONDITIONS  = [
    "FearCue", "FearImage",
    "NeutralCue", "NeutralImage",
    "UnknownCue", "UnknownFear", "UnknownNeutral",
    "baseline",
]

# Within-subject condition contrasts, as (A, B) -> occupancy in A minus in B.
# Two families:
#   threat vs safety  — matched trial types, differing only in threat content
#   uncertainty       — the unpredictable cue against each predictable cue
# Both are paired differences, so every subject acts as their own control and
# Age/Sex/Group drop out of the condition effect itself.
CONTRASTS = [
    ("FearCue",     "NeutralCue",     "threat"),
    ("FearImage",   "NeutralImage",   "threat"),
    ("UnknownFear", "UnknownNeutral", "threat"),
    ("UnknownCue",  "FearCue",        "uncertainty"),
    ("UnknownCue",  "NeutralCue",     "uncertainty"),
]
# ─────────────────────────────────────────────────────────────────────────────

# statsmodels parameter names (treatment coding, HC and Female as references)
_PARAM = {
    "Group":     "C(Group, Treatment('HC'))[T.EA]",
    "Sex":       "C(Sex, Treatment('Female'))[T.Male]",
    "Group:Sex": "C(Group, Treatment('HC'))[T.EA]:C(Sex, Treatment('Female'))[T.Male]",
    "Motion":    "mean_fd",
}
# Effects of interest — Motion is a nuisance covariate, reported but never
# entered into an FDR family or the significant-findings summary.
_EFFECTS   = ["Group", "Sex", "Group:Sex"]
_NUISANCE  = ["Motion"]

_FORMULA_BASE = (
    "y ~ Age"
    " + C(Group, Treatment('HC'))"
    " + C(Sex, Treatment('Female'))"
    " + C(Group, Treatment('HC')):C(Sex, Treatment('Female'))"
)
_FORMULA = _FORMULA_BASE + " + mean_fd"


# ── Quality control ───────────────────────────────────────────────────────────

def load_motion_qc(meta):
    """Per-subject head-motion and frame-retention QC from fMRIPrep confounds.

    Returns a DataFrame: ID, n_frames_kept, n_frames_total, frac_retained, mean_fd.

    frac_retained is computed against the actual number of volumes in each run's
    confounds file, so it is exact rather than assuming a fixed run length.
    """
    rows = []
    for sid, run_ids, run_lengths in zip(meta["subject_ids"],
                                         meta["run_ids"],
                                         meta["run_lengths"]):
        sid = str(sid)
        fd_all, n_total = [], 0
        for run_id in list(run_ids):
            path = os.path.join(
                DERIV_DIR, sid, "func",
                f"{sid}_task-{TASK_NAME}_run-{run_id}_desc-confounds_timeseries.tsv",
            )
            if not os.path.exists(path):
                print(f"  WARNING: no confounds file for {sid} run-{run_id}")
                continue
            conf = pd.read_csv(path, sep="\t", usecols=["framewise_displacement"])
            fd_all.append(conf["framewise_displacement"].to_numpy(dtype=float))
            n_total += len(conf)

        kept = int(np.sum(list(run_lengths)))
        fd = np.concatenate(fd_all) if fd_all else np.array([np.nan])
        rows.append({
            "ID":             sid.replace("sub-", ""),
            "n_frames_kept":  kept,
            "n_frames_total": n_total,
            "frac_retained":  kept / n_total if n_total else np.nan,
            "mean_fd":        float(np.nanmean(fd)),
        })
    return pd.DataFrame(rows)


def mad_zscore(x):
    """Robust Z-score: (x - median) / (1.4826 * MAD)."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return (x - med) / (1.4826 * mad + 1e-12)


# ── Statistical helpers ───────────────────────────────────────────────────────

def run_glm_per_state(arr_raw, df_subj, formula=_FORMULA):
    """
    Fit OLS per state, extract t/p/beta for every term in _PARAM.
    NaN subjects dropped per state independently.

    Returns {effect: DataFrame(State, beta, t, p, n)}.
    """
    K = arr_raw.shape[1]
    records = {e: [] for e in _PARAM}

    for st in range(K):
        y     = arr_raw[:, st]
        valid = ~np.isnan(y)
        df_v  = df_subj[valid].copy()
        if valid.sum() < 10 or df_v["Group"].nunique() < 2 or df_v["Sex"].nunique() < 2:
            for e in _PARAM:
                records[e].append(dict(State=st, beta=np.nan, t=np.nan,
                                       p=np.nan, n=int(valid.sum())))
            continue
        df_v["y"] = y[valid]
        try:
            fit = smf.ols(formula, data=df_v).fit()
            for e, param in _PARAM.items():
                if param in fit.tvalues.index:
                    records[e].append(dict(
                        State=st,
                        beta=fit.params[param],
                        t=fit.tvalues[param],
                        p=fit.pvalues[param],
                        n=int(fit.nobs),
                    ))
                else:
                    records[e].append(dict(State=st, beta=np.nan, t=np.nan,
                                           p=np.nan, n=int(fit.nobs)))
        except Exception as exc:
            print(f"    OLS failed state {st}: {exc}")
            for e in _PARAM:
                records[e].append(dict(State=st, beta=np.nan, t=np.nan,
                                       p=np.nan, n=int(valid.sum())))

    return {e: pd.DataFrame(recs) for e, recs in records.items()}


def cell_means(arr_raw, df_subj, st):
    """Raw (non-residualized) 2×2 cell means for one state."""
    y = arr_raw[:, st]
    out = {}
    for g in ["HC", "EA"]:
        for s in ["Female", "Male"]:
            mask = (df_subj["Group"] == g) & (df_subj["Sex"] == s) & ~np.isnan(y)
            out[f"mean_{g}_{s}"] = float(y[mask].mean()) if mask.sum() > 0 else np.nan
    return out


def to_long(glm_results, arr_raw, df_subj, state_labels, measure, condition=""):
    """Flatten one measure's GLM results into long-format rows for the master table."""
    rows = []
    for eff, df_e in glm_results.items():
        for _, row in df_e.iterrows():
            st = int(row["State"])
            rows.append({
                "Measure": measure, "Condition": condition, "Effect": eff,
                "State": state_labels[st], "state_idx": st,
                "beta": row.beta, "t": row.t, "p": row.p, "n": row.n,
                **cell_means(arr_raw, df_subj, st),
            })
    return rows


def contrast_condition_effect(diff, state_labels, a, b, family):
    """One-sample test that the paired difference A-B is non-zero.

    This is the condition effect itself — does occupancy shift between the two
    conditions, pooling over Group and Sex. Because it is a within-subject
    difference, no covariates enter: each subject is their own control.
    Group differences in the same contrast are tested separately, by the usual
    OLS on the difference score.
    """
    rows = []
    for st in range(diff.shape[1]):
        d  = diff[:, st]
        ok = ~np.isnan(d)
        if ok.sum() < 10:
            rows.append(dict(Contrast=f"{a} - {b}", Family=family,
                             State=state_labels[st], state_idx=st,
                             mean_diff_pp=np.nan, t=np.nan, p=np.nan,
                             cohen_dz=np.nan, n=int(ok.sum())))
            continue
        d = d[ok]
        t, pval = stats.ttest_1samp(d, 0.0)
        rows.append(dict(
            Contrast=f"{a} - {b}", Family=family,
            State=state_labels[st], state_idx=st,
            mean_diff_pp=float(d.mean() * 100),   # occupancy is a proportion
            t=float(t), p=float(pval),
            cohen_dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan,
            n=int(ok.sum())))
    return rows


def add_fdr(df):
    """Add q_family (within Effect × Measure) and q_global columns to the master table.

    Nuisance terms get NaN — they are covariates of no interest, not hypotheses.
    """
    df["q_family"] = np.nan
    df["q_global"] = np.nan

    is_eff = df["Effect"].isin(_EFFECTS) & df["p"].notna()

    for _, idx in df[is_eff].groupby(["Effect", "Measure"]).groups.items():
        p = df.loc[idx, "p"].to_numpy()
        df.loc[idx, "q_family"] = multipletests(p, alpha=FDR_ALPHA,
                                                method="fdr_bh")[1]

    idx_all = df.index[is_eff]
    df.loc[idx_all, "q_global"] = multipletests(
        df.loc[idx_all, "p"].to_numpy(), alpha=FDR_ALPHA, method="fdr_bh")[1]
    return df


_CSV_COLS = ["Effect", "State", "beta", "t", "p", "q_family", "q_global", "n",
             "mean_HC_Female", "mean_HC_Male", "mean_EA_Female", "mean_EA_Male"]


# ── Plotting helpers ──────────────────────────────────────────────────────────

_COLORS = {
    ("HC", "Female"): "#9ECAE1",
    ("HC", "Male"):   "#2166AC",
    ("EA", "Female"): "#FCBBA1",
    ("EA", "Male"):   "#CB181D",
}
_BOX_ORDER   = ["HC\nFemale", "HC\nMale", "EA\nFemale", "EA\nMale"]
_BOX_PALETTE = {f"{g}\n{s}": _COLORS[(g, s)] for g, s in _COLORS}


def _stars(p, q=None):
    """Stars from uncorrected p; a dagger marks survival of within-family FDR."""
    if pd.isna(p):
        return ""
    s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    if s and q is not None and not pd.isna(q) and q < FDR_ALPHA:
        s += "†"
    return s


def boxplot_2x2_states(arr_raw, df_subj, state_labels, ylabel, title, outpath,
                       glm_results, qmap=None):
    """2×2 (Group × Sex) boxplot per state. Significant effects annotated in panel title."""
    K      = len(state_labels)
    n_cols = min(K, 4)
    n_rows = (K + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.4 * n_cols, 4.2 * n_rows),
                             squeeze=False)
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i >= K:
            ax.set_visible(False)
            continue
        y    = arr_raw[:, i]
        rows = []
        for g in ["HC", "EA"]:
            for s in ["Female", "Male"]:
                mask = (df_subj["Group"] == g) & (df_subj["Sex"] == s) & ~np.isnan(y)
                for v in y[mask]:
                    rows.append({"label": f"{g}\n{s}", "value": v})
        sns.boxplot(data=pd.DataFrame(rows), x="label", y="value",
                    order=_BOX_ORDER, palette=_BOX_PALETTE,
                    ax=ax, width=0.55, linewidth=1.0,
                    flierprops=dict(marker="o", markersize=2, alpha=0.4))
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel if i % n_cols == 0 else "")

        sig_parts = []
        for eff in _EFFECTS:
            p = glm_results[eff].loc[glm_results[eff]["State"] == i, "p"].iloc[0]
            q = qmap.get((eff, i)) if qmap else None
            s = _stars(p, q)
            if s:
                sig_parts.append(f"{eff}{s}")
        subtitle = f"\n{', '.join(sig_parts)}" if sig_parts else ""
        ax.set_title(f"{state_labels[i]}{subtitle}", fontsize=8.5)

    fig.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(outpath, format="svg", bbox_inches="tight")
    plt.close()
    print(f"  Saved {outpath}")


def tstat_heatmap(t_mat, row_labels, col_labels, title, outpath):
    """Diverging heatmap of t-statistics (signed: positive = EA>HC or Male>Female)."""
    fig, ax = plt.subplots(figsize=(max(6, len(col_labels) * 1.15),
                                    max(2.5, len(row_labels) * 0.95)))
    lim = max(np.nanmax(np.abs(t_mat)), 0.01)
    sns.heatmap(t_mat, annot=True, fmt=".2f",
                cmap=sns.diverging_palette(220, 20, as_cmap=True),
                center=0, vmin=-lim, vmax=lim,
                xticklabels=col_labels, yticklabels=row_labels,
                linewidths=0.5, linecolor="gray", ax=ax)
    ax.set_xlabel("Brain State")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(outpath, format="svg", bbox_inches="tight")
    plt.close()
    print(f"  Saved {outpath}")


# ── Load and match data ───────────────────────────────────────────────────────
print("Loading data...")
r      = np.load(HMM_FILE, allow_pickle=True)
meta   = np.load(META_FILE, allow_pickle=True)
covars = pd.read_csv(COVARS_FILE)
covars.columns = covars.columns.str.strip()
covars["ID"]   = covars["ID"].astype(str).str.strip()

K            = r["ocr"].shape[1]
state_labels = [f"State {i}" for i in range(K)]

meta_ids = [sid.replace("sub-", "") for sid in meta["subject_ids"]]
df = pd.DataFrame({"pipeline_idx": range(len(meta_ids)), "ID": meta_ids})
df = df.merge(covars[["ID", "Group", "Sex", "Age"]], on="ID", how="left")

# ── Motion / frame-retention QC ───────────────────────────────────────────────
print("\nComputing head-motion QC from fMRIPrep confounds...")
qc = load_motion_qc(meta)
qc.to_csv(f"{RESULTS_DIR}/group_stats_qc.csv", index=False)
print(f"  Saved {RESULTS_DIR}/group_stats_qc.csv")
df = df.merge(qc, on="ID", how="left")

n_missing = df["Group"].isna().sum()
if n_missing > 0:
    print(f"  WARNING: {n_missing} subject(s) missing from Covars.csv — excluded: "
          f"{df.loc[df.Group.isna(), 'ID'].tolist()}")
df = df[df["Group"].notna()].reset_index(drop=True)
df["Sex"]   = df["Sex"].str.strip()
df["Group"] = df["Group"].str.strip()

# Motion imbalance across groups, before exclusions — the reason mean_fd is in the model.
fd_hc = df.loc[df.Group == "HC", "mean_fd"]
fd_ea = df.loc[df.Group == "EA", "mean_fd"]
print(f"  mean FD:  HC={fd_hc.mean():.3f} mm   EA={fd_ea.mean():.3f} mm")
print(f"  frames retained:  HC={df.loc[df.Group=='HC','frac_retained'].mean()*100:.1f}%"
      f"   EA={df.loc[df.Group=='EA','frac_retained'].mean()*100:.1f}%")

low = df["frac_retained"] < MIN_FRAC_FRAMES
qc_exclusions = [
    f"{row.ID} ({row.Group}/{row.Sex}, {row.frac_retained*100:.1f}% frames kept, "
    f"mean FD={row.mean_fd:.3f} mm)"
    for row in df[low].sort_values("frac_retained").itertuples()
]
if low.any():
    print(f"\n  Excluding {int(low.sum())} subject(s) retaining <{MIN_FRAC_FRAMES:.0%} "
          f"of frames after scrubbing:")
    for note in qc_exclusions:
        print(f"    {note}")

df_subj  = df[~low].reset_index(drop=True)
pipe_idx = df_subj["pipeline_idx"].values

n_hc = (df_subj["Group"] == "HC").sum()
n_ea = (df_subj["Group"] == "EA").sum()
n_m  = (df_subj["Sex"] == "Male").sum()
n_f  = (df_subj["Sex"] == "Female").sum()
print(f"\n  Analysis sample: {len(df_subj)} subjects:  "
      f"HC={n_hc}  EA={n_ea}  |  Male={n_m}  Female={n_f}")
print(f"  Model: y ~ Age + mean_fd + Group + Sex + Group:Sex  (ref: HC, Female)\n")

master_rows  = []   # long-format results for every measure
glm_store    = {}   # {measure: (glm_results, arr_raw)} for plotting after FDR
sens_rows    = []   # motion sensitivity: same model with and without mean_fd


def sensitivity(arr_raw, measure, state_labels):
    """Refit without mean_fd on the identical subject set, for auditability."""
    g_no = run_glm_per_state(arr_raw, df_subj, formula=_FORMULA_BASE)
    g_yes = glm_store[measure][0]
    for eff in _EFFECTS:
        for st in range(arr_raw.shape[1]):
            a = g_no[eff].iloc[st]
            b = g_yes[eff].iloc[st]
            sens_rows.append({
                "Measure": measure, "Effect": eff, "State": state_labels[st],
                "t_without_motion": a.t, "p_without_motion": a.p,
                "t_with_motion":    b.t, "p_with_motion":    b.p,
            })


# ── Overall OCR ───────────────────────────────────────────────────────────────
print("=== Overall OCR ===")
ocr_raw = r["ocr"][pipe_idx]
ocr_glm = run_glm_per_state(ocr_raw, df_subj)
glm_store["OCR_overall"] = (ocr_glm, ocr_raw)
master_rows += to_long(ocr_glm, ocr_raw, df_subj, state_labels, "OCR_overall")
sensitivity(ocr_raw, "OCR_overall", state_labels)

# ── Dwell times ───────────────────────────────────────────────────────────────
print("=== Dwell Times ===")
dwell_raw = r["dwell_times"][pipe_idx]
dwell_glm = run_glm_per_state(dwell_raw, df_subj)
glm_store["Dwell"] = (dwell_glm, dwell_raw)
master_rows += to_long(dwell_glm, dwell_raw, df_subj, state_labels, "Dwell")
sensitivity(dwell_raw, "Dwell", state_labels)

# ── Trajectory entropy ────────────────────────────────────────────────────────
print("=== Trajectory Entropy ===")
ent_raw  = r["entropy_scalar"][pipe_idx].copy().astype(float)
ent_madz = mad_zscore(ent_raw)
ent_outliers = np.where(np.abs(ent_madz) > OUTLIER_Z)[0]
entropy_exclusions = []
for idx in ent_outliers:
    sid = df_subj.loc[idx, "ID"]
    entropy_exclusions.append(
        f"{sid} (MAD-z={ent_madz[idx]:.1f}, value={ent_raw[idx]:.2e})")
    print(f"  Entropy outlier excluded: {sid}  "
          f"value={ent_raw[idx]:.3e}  MAD-z={ent_madz[idx]:.1f}")
ent_raw[ent_outliers] = np.nan

ent_arr = ent_raw.reshape(-1, 1)
ent_glm = run_glm_per_state(ent_arr, df_subj)
glm_store["Entropy"] = (ent_glm, ent_arr)
master_rows += to_long(ent_glm, ent_arr, df_subj, ["Entropy"], "Entropy")
sensitivity(ent_arr, "Entropy", ["Entropy"])

# ── Per-condition OCR ─────────────────────────────────────────────────────────
print("=== Per-condition OCR ===")
for cond in CONDITIONS:
    key = f"ocr_cond_{cond}"
    if key not in r:
        print(f"  SKIP: {key} not in hmm_results.npz")
        continue
    arr_c = r[key][pipe_idx]
    glm_c = run_glm_per_state(arr_c, df_subj)
    glm_store[f"OCR_{cond}"] = (glm_c, arr_c)
    master_rows += to_long(glm_c, arr_c, df_subj, state_labels,
                           f"OCR_{cond}", condition=cond)

# ── Within-subject condition contrasts ────────────────────────────────────────
# Two questions per contrast, kept separate because they are different
# hypotheses on the same difference score:
#   1. condition effect  — is A-B non-zero at all? (one-sample t, no covariates)
#   2. group effect      — does A-B differ HC vs EA? (the usual OLS)
print("\n=== Within-subject condition contrasts ===")
contrast_rows = []

# Task vs baseline. Occupancy across ALL task frames cannot be recovered from
# the per-condition OCR arrays (each is a proportion within its own condition),
# so it is rebuilt from the raw frame counts saved by 04_hmm_dynamics.py.
if "state_counts_cond" in r:
    cnames = [str(x) for x in r["count_conditions"]]
    task_i = [i for i, c in enumerate(cnames) if c not in ("baseline", "unknown")]
    base_i = cnames.index("baseline")
    C = r["state_counts_cond"][pipe_idx]

    def _ocr(counts):
        tot = counts.sum(axis=1, keepdims=True)
        return np.divide(counts, tot, out=np.full(counts.shape, np.nan, float),
                         where=tot > 0)

    diff_tb = _ocr(C[:, task_i].sum(axis=1)) - _ocr(C[:, base_i])
    contrast_rows += contrast_condition_effect(
        diff_tb, state_labels, "Task", "Baseline", "task")
    glm_tb = run_glm_per_state(diff_tb, df_subj)
    glm_store["Contrast_Task-Baseline"] = (glm_tb, diff_tb)
    master_rows += to_long(glm_tb, diff_tb, df_subj, state_labels,
                           "Contrast_Task-Baseline", condition="Task - Baseline")
    print(f"  Task - Baseline  (task, n={int((~np.isnan(diff_tb)).all(axis=1).sum())})")
else:
    print("  SKIP: Task - Baseline (no state_counts_cond; re-run 04_hmm_dynamics.py)")

for a, b, family in CONTRASTS:
    ka, kb = f"ocr_cond_{a}", f"ocr_cond_{b}"
    if ka not in r or kb not in r:
        print(f"  SKIP: {a} - {b} (missing per-condition OCR)")
        continue
    diff = r[ka][pipe_idx] - r[kb][pipe_idx]

    contrast_rows += contrast_condition_effect(diff, state_labels, a, b, family)

    glm_d = run_glm_per_state(diff, df_subj)
    glm_store[f"Contrast_{a}-{b}"] = (glm_d, diff)
    master_rows += to_long(glm_d, diff, df_subj, state_labels,
                           f"Contrast_{a}-{b}", condition=f"{a} - {b}")
    n_ok = int((~np.isnan(diff)).all(axis=1).sum())
    print(f"  {a} - {b}  ({family}, n={n_ok})")

# The condition effect is its own hypothesis family — separate from the
# Group/Sex families in `master`, so it gets its own BH correction.
contrast_tbl = pd.DataFrame(contrast_rows)
if len(contrast_tbl):
    ok = contrast_tbl["p"].notna()
    contrast_tbl["q_contrast"] = np.nan
    contrast_tbl.loc[ok, "q_contrast"] = multipletests(
        contrast_tbl.loc[ok, "p"], alpha=FDR_ALPHA, method="fdr_bh")[1]
    n_c_nom = int((contrast_tbl["p"] < ALPHA).sum())
    n_c_fdr = int((contrast_tbl["q_contrast"] < FDR_ALPHA).sum())
    print(f"  {int(ok.sum())} condition-effect tests: "
          f"{n_c_nom} nominal p<{ALPHA}, {n_c_fdr} survive BH-FDR")
else:
    n_c_nom = n_c_fdr = 0

# ── FDR ───────────────────────────────────────────────────────────────────────
print("\n=== Multiple-comparison correction ===")
master = add_fdr(pd.DataFrame(master_rows))

n_tests = int(master["Effect"].isin(_EFFECTS).sum())
n_nom   = int((master["p"] < ALPHA).sum())
n_fam   = int((master["q_family"] < FDR_ALPHA).sum())
n_glob  = int((master["q_global"] < FDR_ALPHA).sum())
print(f"  {n_tests} hypothesis tests (Group / Sex / Group:Sex)")
print(f"  nominal p<{ALPHA}: {n_nom}   (expected by chance: {ALPHA * n_tests:.1f})")
print(f"  survive within-family BH-FDR (q<{FDR_ALPHA}): {n_fam}")
print(f"  survive global BH-FDR (q<{FDR_ALPHA}):        {n_glob}")

# Lookup for boxplot annotation: (measure, effect, state_idx) -> q_family
_q = {(row.Measure, row.Effect, row.state_idx): row.q_family
      for row in master.itertuples()}


def qmap_for(measure):
    return {(e, s): _q.get((measure, e, s)) for e in _EFFECTS for s in range(K)}


# ── Per-measure CSVs, boxplots and heatmaps ───────────────────────────────────
print("\n=== Writing per-measure outputs ===")

for measure, path in [("OCR_overall", "group_stats_ocr.csv"),
                      ("Dwell",       "group_stats_dwell.csv"),
                      ("Entropy",     "group_stats_entropy.csv")]:
    master[master.Measure == measure][_CSV_COLS].to_csv(
        f"{RESULTS_DIR}/{path}", index=False)
    print(f"  Saved {RESULTS_DIR}/{path}")

cond_tbl = master[master.Measure.str.startswith("OCR_")
                  & (master.Measure != "OCR_overall")]
cond_tbl[["Condition"] + _CSV_COLS].to_csv(
    f"{RESULTS_DIR}/group_stats_ocr_cond.csv", index=False)
print(f"  Saved {RESULTS_DIR}/group_stats_ocr_cond.csv  ({len(cond_tbl)} rows)")

if len(contrast_tbl):
    contrast_tbl.drop(columns=["state_idx"]).to_csv(
        f"{RESULTS_DIR}/group_stats_contrasts.csv", index=False)
    print(f"  Saved {RESULTS_DIR}/group_stats_contrasts.csv  "
          f"({len(contrast_tbl)} rows)")

    ctr_grp = master[master.Measure.str.startswith("Contrast_")]
    ctr_grp[["Measure", "Condition"] + _CSV_COLS].to_csv(
        f"{RESULTS_DIR}/group_stats_contrasts_group.csv", index=False)
    print(f"  Saved {RESULTS_DIR}/group_stats_contrasts_group.csv  "
          f"({len(ctr_grp)} rows)")

pd.DataFrame(sens_rows).to_csv(
    f"{RESULTS_DIR}/group_stats_motion_sensitivity.csv", index=False)
print(f"  Saved {RESULTS_DIR}/group_stats_motion_sensitivity.csv")

boxplot_2x2_states(ocr_raw, df_subj, state_labels, "OCR",
                   "Overall State Occupancy Rate",
                   f"{RESULTS_DIR}/boxplots_ocr_overall.svg", ocr_glm,
                   qmap_for("OCR_overall"))
tstat_heatmap(
    np.array([ocr_glm[e]["t"].values for e in _PARAM]),
    list(_PARAM.keys()), state_labels,
    "Overall OCR — t-statistics\n(positive = EA > HC  /  Male > Female)",
    f"{RESULTS_DIR}/heatmap_ocr_tstat.svg",
)

boxplot_2x2_states(dwell_raw, df_subj, state_labels, "Mean dwell (TRs)",
                   "State Dwell Time",
                   f"{RESULTS_DIR}/boxplots_dwell.svg", dwell_glm,
                   qmap_for("Dwell"))
tstat_heatmap(
    np.array([dwell_glm[e]["t"].values for e in _PARAM]),
    list(_PARAM.keys()), state_labels,
    "Dwell Time — t-statistics\n(positive = EA > HC  /  Male > Female)",
    f"{RESULTS_DIR}/heatmap_dwell_tstat.svg",
)

# Entropy 2×2 boxplot (single panel)
fig_e, ax_e = plt.subplots(figsize=(4.5, 4))
y_e = ent_arr[:, 0]
rows_e = []
for g in ["HC", "EA"]:
    for s in ["Female", "Male"]:
        mask = (df_subj["Group"] == g) & (df_subj["Sex"] == s) & ~np.isnan(y_e)
        for v in y_e[mask]:
            rows_e.append({"label": f"{g}\n{s}", "value": v})
sns.boxplot(data=pd.DataFrame(rows_e), x="label", y="value",
            order=_BOX_ORDER, palette=_BOX_PALETTE,
            ax=ax_e, width=0.55, linewidth=1.0,
            flierprops=dict(marker="o", markersize=3, alpha=0.5))
sig_ent = [f"{e}{_stars(ent_glm[e]['p'].iloc[0], _q.get(('Entropy', e, 0)))}"
           for e in _EFFECTS if _stars(ent_glm[e]["p"].iloc[0])]
subtitle  = f"\n{', '.join(sig_ent)}" if sig_ent else ""
excl_note = f"\n(n={len(ent_outliers)} outlier(s) excluded)" if ent_outliers.size else ""
ax_e.set_title(f"Trajectory Entropy{subtitle}{excl_note}", fontsize=10)
ax_e.set_xlabel("")
ax_e.set_ylabel("Trajectory entropy")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/boxplot_entropy.svg", format="svg", bbox_inches="tight")
plt.close()
print(f"  Saved {RESULTS_DIR}/boxplot_entropy.svg")

# Per-condition t-stat heatmaps
for e in _PARAM:
    t_mat = np.full((len(CONDITIONS), K), np.nan)
    for ci, cond in enumerate(CONDITIONS):
        sub = master[(master.Measure == f"OCR_{cond}") & (master.Effect == e)]
        for row in sub.itertuples():
            t_mat[ci, row.state_idx] = row.t
    safe = e.replace(":", "x").replace(" ", "")
    tstat_heatmap(
        t_mat, CONDITIONS, state_labels,
        f"Per-condition OCR — {e} t-statistics\n"
        f"(positive = EA > HC  /  Male > Female)",
        f"{RESULTS_DIR}/heatmap_ocr_cond_{safe}_tstat.svg",
    )

# ── Summary files ─────────────────────────────────────────────────────────────
print("\n=== Summary ===")

sig = master[master["Effect"].isin(_EFFECTS) & (master["p"] < ALPHA)].copy()
sig = sig.sort_values("p")
sig[["Measure", "Condition"] + _CSV_COLS].to_csv(
    f"{RESULTS_DIR}/group_stats_summary.csv", index=False)

fdr_hits = sig[sig["q_family"] < FDR_ALPHA]


def _fmt(row):
    q = f"q_fam={row.q_family:.4f}" if not pd.isna(row.q_family) else "q_fam=  n/a"
    return (f"    {row.Measure:<18} {row.State:<9} "
            f"β={row.beta:+.4f}  t={row.t:+.3f}  p={row.p:.4f}  {q}  "
            f"|  HC_F={row.mean_HC_Female:.3f}  HC_M={row.mean_HC_Male:.3f}  "
            f"EA_F={row.mean_EA_Female:.3f}  EA_M={row.mean_EA_Male:.3f}")


W = 72
lines = [
    "=" * W,
    "GROUP STATISTICS SUMMARY",
    f"  N={len(df_subj)}  |  HC={n_hc}  EA={n_ea}  |  Male={n_m}  Female={n_f}",
    "  Model: y ~ Age + mean_fd + Group + Sex + Group:Sex",
    "  References: HC, Female",
    f"  {n_tests} hypothesis tests  |  BH-FDR q<{FDR_ALPHA} (primary), "
    f"uncorrected p<{ALPHA} (secondary)",
    "=" * W,
    "",
    "── PRIMARY: survives Benjamini-Hochberg FDR " + "─" * (W - 44),
    f"  Within Effect × Measure family:  {n_fam} of {n_tests} tests",
    f"  Across all tests at once:        {n_glob} of {n_tests} tests",
    "",
]

if len(fdr_hits) == 0:
    lines.append("  No effect survives within-family FDR correction.")
else:
    for eff in _EFFECTS:
        rows = fdr_hits[fdr_hits.Effect == eff]
        if len(rows) == 0:
            continue
        lines.append(f"  {eff}:")
        lines += [_fmt(row) for row in rows.itertuples()]

if len(contrast_tbl):
    lines += [
        "",
        "── CONDITION CONTRASTS (within-subject, pooled over group) " + "─" * (W - 59),
        f"  {int(contrast_tbl['p'].notna().sum())} tests  |  "
        f"{n_c_nom} nominal p<{ALPHA}  |  {n_c_fdr} survive BH-FDR q<{FDR_ALPHA}",
        "  Paired difference in occupancy; positive = more occupancy in the",
        "  first-named condition. Effect sizes are Cohen's dz.",
        "",
    ]
    for fam in ["task", "threat", "uncertainty"]:
        rows_f = contrast_tbl[(contrast_tbl.Family == fam)].sort_values("p")
        if not len(rows_f):
            continue
        lines.append(f"  {fam}:")
        for row in rows_f.head(4).itertuples():
            q = ("q=  n/a" if pd.isna(row.q_contrast)
                 else f"q={row.q_contrast:.3f}")
            lines.append(
                f"    {row.Contrast:<32} {row.State:<9} "
                f"Δ={row.mean_diff_pp:+.2f}pp  t={row.t:+.3f}  "
                f"p={row.p:.4f}  {q}  dz={row.cohen_dz:+.2f}")
        lines.append("")

lines += [
    "",
    "── SECONDARY: nominally significant, uncorrected " + "─" * (W - 49),
    f"  {n_nom} of {n_tests} tests reach p<{ALPHA}; "
    f"{ALPHA * n_tests:.1f} are expected by chance alone.",
    "  Treat anything below that is not also marked q_fam<0.05 as exploratory.",
    "",
]

if len(sig) == 0:
    lines.append("  None.")
else:
    for eff in _EFFECTS:
        rows = sig[sig.Effect == eff]
        if len(rows) == 0:
            continue
        lines.append(f"  {eff}:")
        lines += [_fmt(row) for row in rows.itertuples()]

# QC exclusions
lines += ["", "── Quality-control exclusions " + "─" * (W - 30)]
if qc_exclusions:
    lines.append(f"  Frame retention < {MIN_FRAC_FRAMES:.0%} "
                 f"({len(qc_exclusions)} subject(s), excluded from all analyses):")
    lines += [f"    {note}" for note in qc_exclusions]
else:
    lines.append(f"  Frame retention < {MIN_FRAC_FRAMES:.0%}: none.")
if entropy_exclusions:
    lines.append(f"  Entropy MAD-z > {OUTLIER_Z} "
                 f"({len(entropy_exclusions)} subject(s), entropy analysis only):")
    lines += [f"    {note}" for note in entropy_exclusions]

lines += [
    "",
    "── Head motion " + "─" * (W - 15),
    f"  Mean FD before exclusions:  HC={fd_hc.mean():.3f} mm   EA={fd_ea.mean():.3f} mm",
    f"  Mean FD in analysis sample: "
    f"HC={df_subj.loc[df_subj.Group=='HC','mean_fd'].mean():.3f} mm   "
    f"EA={df_subj.loc[df_subj.Group=='EA','mean_fd'].mean():.3f} mm",
    "  Motion is imbalanced between groups, so mean FD is a covariate in every",
    "  model. group_stats_motion_sensitivity.csv reports each effect with and",
    "  without that term on the identical subject set.",
]

# Output file descriptions
lines += [
    "",
    "=" * W,
    "OUTPUT FILES  (all in Results/)",
    "=" * W,
    "",
    "  STATISTICS CSVs",
    "  ─────────────────────────────────────────────────────────────────",
    "  group_stats_ocr.csv",
    "    All states × all effects for overall state occupancy rate.",
    "    Columns: Effect, State, beta, t, p, q_family, q_global, n,",
    "             mean_HC_Female, mean_HC_Male, mean_EA_Female, mean_EA_Male",
    "    Effect 'Motion' is the mean-FD nuisance term: it is reported for QC",
    "    but excluded from both FDR families (q columns are blank for it).",
    "",
    "  group_stats_dwell.csv",
    "    Same structure as above, for mean dwell time (TRs).",
    "",
    "  group_stats_entropy.csv",
    "    Same structure (one row per effect; State column = 'Entropy').",
    f"    Outlier exclusions: {entropy_exclusions if entropy_exclusions else 'none'}",
    "",
    "  group_stats_contrasts.csv",
    "    Within-subject condition contrasts, pooled over group: the paired",
    "    difference in occupancy between two conditions, one-sample t-test.",
    "    Columns: Contrast, Family, State, mean_diff_pp, t, p, q_contrast,",
    "    cohen_dz, n. q_contrast is BH-FDR across this table only — it is a",
    "    different hypothesis family from the Group/Sex tests and is NOT",
    "    pooled with them.",
    "    Positive mean_diff_pp = more occupancy in the first-named condition.",
    "",
    "  group_stats_contrasts_group.csv",
    "    The same difference scores put through the standard model, i.e. does",
    "    the contrast differ between HC and EA. Same columns as the other",
    "    group tables; these rows ARE part of the q_family / q_global families.",
    "",
    "  group_stats_ocr_cond.csv",
    "    Per-condition OCR results. Extra column: Condition.",
    f"    {len(CONDITIONS)} conditions × {K} states × {len(_PARAM)} terms = "
    f"{len(CONDITIONS) * K * len(_PARAM)} rows.",
    "    NaN in t/p/q indicates insufficient data in that state/condition.",
    "    NOTE: subjects whose runs have no events.tsv contribute no frames to any",
    "    condition, so n is smaller here than for the overall measures.",
    "",
    "  group_stats_motion_sensitivity.csv",
    "    Every effect fitted twice on the identical subject set — with and",
    "    without the mean-FD covariate. Columns: t/p_without_motion,",
    "    t/p_with_motion. Large shifts mean the effect was motion-driven.",
    "",
    "  group_stats_qc.csv",
    "    Per-subject QC: n_frames_kept, n_frames_total, frac_retained, mean_fd.",
    "    Covers all subjects, including those excluded from the models.",
    "",
    "  group_stats_summary.csv",
    f"    Findings at uncorrected p<{ALPHA}, with q_family/q_global alongside.",
    "    Same columns as above plus Measure and Condition.",
    "",
    "  group_stats_summary.txt  (this file)",
    "",
    "  BOXPLOTS",
    "  ─────────────────────────────────────────────────────────────────",
    "  boxplots_ocr_overall.svg  /  boxplots_dwell.svg  /  boxplot_entropy.svg",
    f"    Layout: one panel per brain state ({(K + min(K,4) - 1)//min(K,4)} row(s) "
    f"× {min(K, 4)} col(s) for K={K}).",
    "    Four boxes per panel: HC-Female, HC-Male, EA-Female, EA-Male.",
    "    Color: light blue = HC Female, dark blue = HC Male,",
    "           light red  = EA Female, dark red  = EA Male.",
    "    Panel title stars use uncorrected p: * p<0.05, ** p<0.01, *** p<0.001.",
    "    A dagger (†) marks effects that also survive within-family FDR.",
    "    Boxes show raw (non-residualized) data; tests control for Age and mean FD.",
    "",
    "  HEATMAPS",
    "  ─────────────────────────────────────────────────────────────────",
    "  heatmap_ocr_tstat.svg  /  heatmap_dwell_tstat.svg",
    "    Rows = model terms (Group, Sex, Group:Sex, Motion), columns = states.",
    "    Color = t-statistic: red = positive (EA>HC or Male>Female),",
    "                         blue = negative (HC>EA or Female>Male).",
    "    The Motion row shows how strongly head motion still predicts each",
    "    measure after exclusions — read it as QC, not as a finding.",
    "",
    "  heatmap_ocr_cond_Group_tstat.svg",
    "  heatmap_ocr_cond_Sex_tstat.svg",
    "  heatmap_ocr_cond_GroupxSex_tstat.svg",
    "  heatmap_ocr_cond_Motion_tstat.svg",
    "    Rows = stimulus conditions, columns = brain states.",
    "    One heatmap per term. Same color convention as above.",
    "    Use these to identify which condition × state combinations drive",
    "    the overall effects seen in heatmap_ocr_tstat.svg.",
    "",
    "  HOW TO READ THE MODEL RESULTS",
    "  ─────────────────────────────────────────────────────────────────",
    "  β (beta):  OLS regression coefficient.",
    "             Group: positive = EA spends more time in that state than HC",
    "                    (at the reference Sex = Female, controlling for Age",
    "                    and mean FD).",
    "             Sex:   positive = Males spend more time than Females",
    "                    (at the reference Group = HC).",
    "             Group:Sex: positive = the EA>HC difference is larger in Males.",
    "  t:         t-statistic (signed). Larger |t| = stronger effect.",
    "  p:         Uncorrected two-sided p-value.",
    "  q_family:  BH-FDR within this Effect × Measure family. PRIMARY criterion.",
    "  q_global:  BH-FDR across every test in this script.",
    "  n:         Subjects contributing to that model fit.",
    "",
    "  CAVEAT: for a given measure the K state occupancies sum to 1, so the K",
    "  tests in each family are not independent — a rise in one state forces a",
    "  fall elsewhere. Read the K states as one pattern, not K separate results.",
    "=" * W,
]

report = "\n".join(lines)
print(report)
with open(f"{RESULTS_DIR}/group_stats_summary.txt", "w") as fh:
    fh.write(report + "\n")

print(f"\n  Saved {RESULTS_DIR}/group_stats_summary.csv")
print(f"  Saved {RESULTS_DIR}/group_stats_summary.txt")
print("\nDone.")
