"""
05_group_stats.py
-----------------
Group comparisons in HMM brain-state dynamic measures.

Model (per state, per measure):
    y ~ Age + Group + Sex + Group:Sex

  - Age:       covariate of no interest (continuous, months)
  - Group:     HC vs EA (reference = HC)
  - Sex:       Female vs Male (reference = Female)
  - Group:Sex: interaction — does the HC/EA difference vary by Sex?

t-tests extracted for Group, Sex, and Group:Sex. FDR correction (Benjamini-
Hochberg) within each effect × measure family. If nothing survives FDR, the
summary falls back to reporting uncorrected p < 0.05 findings.

Entropy pre-processing: subjects with |MAD-z| > 3.5 are excluded from the
entropy analysis and flagged in the report (numerical blowup in near-singular
transition matrices).

Inputs:
  Results/hmm_results.npz           (from 04_hmm_dynamics.py)
  Results/time_series_task_meta.npz (subject IDs, from 01_extract_timeseries.py)
  Covars.csv                         (ID, Group, Sex, Age)

Outputs (all in Results/):
  group_stats_ocr.csv               all states × all effects, overall OCR
  group_stats_dwell.csv             all states × all effects, dwell times
  group_stats_entropy.csv           all effects, trajectory entropy
  group_stats_ocr_cond.csv          all conditions × states × effects
  group_stats_summary.csv           significant (or nominally sig) findings
  group_stats_summary.txt           formatted report + output descriptions
  boxplots_ocr_overall.svg          2×2 (Group × Sex) per state
  boxplots_dwell.svg                2×2 per state
  boxplot_entropy.svg               2×2 single panel
  heatmap_ocr_tstat.svg             t-statistics: rows=effects, cols=states
  heatmap_dwell_tstat.svg
  heatmap_ocr_cond_Group_tstat.svg       per-condition × state, Group effect
  heatmap_ocr_cond_Sex_tstat.svg         per-condition × state, Sex effect
  heatmap_ocr_cond_GroupxSex_tstat.svg   per-condition × state, interaction
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── CONFIG ────────────────────────────────────────────────────────────────────
HMM_FILE    = "Results/hmm_results.npz"
META_FILE   = "Results/time_series_task_meta.npz"
COVARS_FILE = "Covars.csv"
RESULTS_DIR = "Results"
ALPHA       = 0.05          # FDR threshold
NOMINAL     = 0.05          # uncorrected fallback threshold
OUTLIER_Z   = 3.5           # MAD-z cutoff for entropy outlier exclusion
CONDITIONS  = [
    "FearCue", "FearImage",
    "NeutralCue", "NeutralImage",
    "UnknownCue", "UnknownFear", "UnknownNeutral",
    "baseline",
]
# ─────────────────────────────────────────────────────────────────────────────

# statsmodels parameter names (treatment coding, HC and Female as references)
_PARAM = {
    "Group":     "C(Group, Treatment('HC'))[T.EA]",
    "Sex":       "C(Sex, Treatment('Female'))[T.Male]",
    "Group:Sex": "C(Group, Treatment('HC'))[T.EA]:C(Sex, Treatment('Female'))[T.Male]",
}
_FORMULA = (
    "y ~ Age"
    " + C(Group, Treatment('HC'))"
    " + C(Sex, Treatment('Female'))"
    " + C(Group, Treatment('HC')):C(Sex, Treatment('Female'))"
)


# ── Statistical helpers ───────────────────────────────────────────────────────

def fdr_bh(pvals):
    _, q, _, _ = multipletests(pvals, method="fdr_bh")
    return q


def mad_zscore(x):
    """Robust Z-score: (x - median) / (1.4826 * MAD)."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return (x - med) / (1.4826 * mad + 1e-12)


def run_glm_per_state(arr_raw, df_subj):
    """
    Fit OLS per state, extract t/p/beta for Group, Sex, Group:Sex.
    NaN subjects dropped per state independently.
    FDR corrected within each effect across states.

    Returns {effect: DataFrame(State, beta, t, p, q_fdr)}.
    """
    K = arr_raw.shape[1]
    records = {e: [] for e in _PARAM}

    for st in range(K):
        y     = arr_raw[:, st]
        valid = ~np.isnan(y)
        df_v  = df_subj[valid].copy()
        if valid.sum() < 10 or df_v["Group"].nunique() < 2 or df_v["Sex"].nunique() < 2:
            for e in _PARAM:
                records[e].append(dict(State=st, beta=np.nan, t=np.nan, p=np.nan))
            continue
        df_v["y"] = y[valid]
        try:
            fit = smf.ols(_FORMULA, data=df_v).fit()
            for e, param in _PARAM.items():
                if param in fit.tvalues.index:
                    records[e].append(dict(
                        State=st,
                        beta=fit.params[param],
                        t=fit.tvalues[param],
                        p=fit.pvalues[param],
                    ))
                else:
                    records[e].append(dict(State=st, beta=np.nan, t=np.nan, p=np.nan))
        except Exception as exc:
            print(f"    OLS failed state {st}: {exc}")
            for e in _PARAM:
                records[e].append(dict(State=st, beta=np.nan, t=np.nan, p=np.nan))

    out = {}
    for e, recs in records.items():
        df_e = pd.DataFrame(recs)
        valid_p = df_e["p"].notna()
        df_e["q_fdr"] = np.nan
        if valid_p.sum() > 0:
            df_e.loc[valid_p, "q_fdr"] = fdr_bh(df_e.loc[valid_p, "p"].values)
        out[e] = df_e
    return out


def cell_means(arr_raw, df_subj, st):
    """Raw (non-residualized) 2×2 cell means for one state."""
    y = arr_raw[:, st]
    out = {}
    for g in ["HC", "EA"]:
        for s in ["Female", "Male"]:
            mask = (df_subj["Group"] == g) & (df_subj["Sex"] == s) & ~np.isnan(y)
            out[f"mean_{g}_{s}"] = float(y[mask].mean()) if mask.sum() > 0 else np.nan
    return out


def save_glm_csv(glm_results, arr_raw, df_subj, state_labels, filepath):
    """All states × all effects to CSV (not just significant)."""
    rows = []
    for eff, df_e in glm_results.items():
        for _, row in df_e.iterrows():
            st = int(row["State"])
            cm = cell_means(arr_raw, df_subj, st)
            rows.append({"Effect": eff, "State": state_labels[st],
                         "beta": row.beta, "t": row.t,
                         "p": row.p, "q_fdr": row.q_fdr, **cm})
    pd.DataFrame(rows).to_csv(filepath, index=False)
    print(f"  Saved {filepath}")


def collect_results(glm_results, arr_raw, df_subj, state_labels, measure):
    """
    Print per-effect results and return (fdr_rows, nominal_rows) for summary.
    fdr_rows: q_fdr < ALPHA
    nominal_rows: p < NOMINAL but q_fdr >= ALPHA (or q_fdr is NaN)
    """
    fdr_rows = []
    nom_rows = []

    for eff, df_e in glm_results.items():
        n_valid = df_e["q_fdr"].notna().sum()
        sig_fdr = df_e[df_e["q_fdr"].notna() & (df_e["q_fdr"] < ALPHA)]
        sig_nom = df_e[
            df_e["p"].notna() & (df_e["p"] < NOMINAL) &
            ~(df_e["q_fdr"].notna() & (df_e["q_fdr"] < ALPHA))
        ]
        print(f"  {measure} — {eff}: "
              f"{len(sig_fdr)}/{n_valid} FDR-significant, "
              f"{len(sig_nom)} nominally significant (p<{NOMINAL})")

        for target_list, sig_df in [(fdr_rows, sig_fdr), (nom_rows, sig_nom)]:
            for _, row in sig_df.iterrows():
                st = int(row["State"])
                cm = cell_means(arr_raw, df_subj, st)
                print(f"    {'[FDR]' if target_list is fdr_rows else '[nom]'} "
                      f"{state_labels[st]}: "
                      f"β={row.beta:+.4f}  t={row.t:+.3f}  "
                      f"p={row.p:.4f}  q={row.q_fdr:.4f}  |  "
                      f"HC_F={cm['mean_HC_Female']:.3f}  HC_M={cm['mean_HC_Male']:.3f}  "
                      f"EA_F={cm['mean_EA_Female']:.3f}  EA_M={cm['mean_EA_Male']:.3f}")
                target_list.append({
                    "Measure": measure, "Effect": eff,
                    "State": state_labels[st],
                    "beta": row.beta, "t": row.t,
                    "p": row.p, "q_fdr": row.q_fdr,
                    **cm,
                })

    return fdr_rows, nom_rows


# ── Plotting helpers ──────────────────────────────────────────────────────────

_COLORS = {
    ("HC", "Female"): "#9ECAE1",
    ("HC", "Male"):   "#2166AC",
    ("EA", "Female"): "#FCBBA1",
    ("EA", "Male"):   "#CB181D",
}
_BOX_ORDER   = ["HC\nFemale", "HC\nMale", "EA\nFemale", "EA\nMale"]
_BOX_PALETTE = {f"{g}\n{s}": _COLORS[(g, s)] for g, s in _COLORS}


def _stars(q):
    if pd.isna(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def boxplot_2x2_states(arr_raw, df_subj, state_labels, ylabel, title, outpath, glm_results):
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
        for eff in ["Group", "Sex", "Group:Sex"]:
            q = glm_results[eff].loc[glm_results[eff]["State"] == i, "q_fdr"].iloc[0]
            s = _stars(q)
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

n_missing = df["Group"].isna().sum()
if n_missing > 0:
    print(f"  WARNING: {n_missing} subject(s) missing from Covars.csv — excluded: "
          f"{df.loc[df.Group.isna(), 'ID'].tolist()}")

df       = df[df["Group"].notna()].reset_index(drop=True)
pipe_idx = df["pipeline_idx"].values
df["Sex"]   = df["Sex"].str.strip()
df["Group"] = df["Group"].str.strip()
df_subj     = df.reset_index(drop=True)

n_hc = (df_subj["Group"] == "HC").sum()
n_ea = (df_subj["Group"] == "EA").sum()
n_m  = (df_subj["Sex"] == "Male").sum()
n_f  = (df_subj["Sex"] == "Female").sum()
print(f"  {len(df_subj)} subjects:  HC={n_hc}  EA={n_ea}  |  Male={n_m}  Female={n_f}")
print(f"  Model: y ~ Age + Group + Sex + Group:Sex  (ref: HC, Female)\n")

all_fdr_rows = []   # FDR-significant across all measures
all_nom_rows = []   # nominally significant (fallback)

# ── Overall OCR ───────────────────────────────────────────────────────────────
print("=== Overall OCR ===")
ocr_raw = r["ocr"][pipe_idx]
ocr_glm = run_glm_per_state(ocr_raw, df_subj)
fdr, nom = collect_results(ocr_glm, ocr_raw, df_subj, state_labels, "OCR_overall")
all_fdr_rows += fdr
all_nom_rows += nom
save_glm_csv(ocr_glm, ocr_raw, df_subj, state_labels,
             f"{RESULTS_DIR}/group_stats_ocr.csv")
boxplot_2x2_states(ocr_raw, df_subj, state_labels, "OCR",
                   "Overall State Occupancy Rate",
                   f"{RESULTS_DIR}/boxplots_ocr_overall.svg", ocr_glm)
tstat_heatmap(
    np.array([ocr_glm[e]["t"].values for e in _PARAM]),
    list(_PARAM.keys()), state_labels,
    "Overall OCR — t-statistics\n(positive = EA > HC  /  Male > Female)",
    f"{RESULTS_DIR}/heatmap_ocr_tstat.svg",
)

# ── Dwell times ───────────────────────────────────────────────────────────────
print("\n=== Dwell Times ===")
dwell_raw = r["dwell_times"][pipe_idx]
dwell_glm = run_glm_per_state(dwell_raw, df_subj)
fdr, nom = collect_results(dwell_glm, dwell_raw, df_subj, state_labels, "Dwell")
all_fdr_rows += fdr
all_nom_rows += nom
save_glm_csv(dwell_glm, dwell_raw, df_subj, state_labels,
             f"{RESULTS_DIR}/group_stats_dwell.csv")
boxplot_2x2_states(dwell_raw, df_subj, state_labels, "Mean dwell (TRs)",
                   "State Dwell Time",
                   f"{RESULTS_DIR}/boxplots_dwell.svg", dwell_glm)
tstat_heatmap(
    np.array([dwell_glm[e]["t"].values for e in _PARAM]),
    list(_PARAM.keys()), state_labels,
    "Dwell Time — t-statistics\n(positive = EA > HC  /  Male > Female)",
    f"{RESULTS_DIR}/heatmap_dwell_tstat.svg",
)

# ── Trajectory entropy ────────────────────────────────────────────────────────
print("\n=== Trajectory Entropy ===")
ent_raw  = r["entropy_scalar"][pipe_idx].copy().astype(float)
ent_madz = mad_zscore(ent_raw)
ent_outliers = np.where(np.abs(ent_madz) > OUTLIER_Z)[0]
entropy_exclusions = []
if len(ent_outliers) > 0:
    for idx in ent_outliers:
        sid = df_subj.loc[idx, "ID"]
        entropy_exclusions.append(f"{sid} (MAD-z={ent_madz[idx]:.1f}, value={ent_raw[idx]:.2e})")
        print(f"  Entropy outlier excluded: {sid}  "
              f"value={ent_raw[idx]:.3e}  MAD-z={ent_madz[idx]:.1f}")
    ent_raw[ent_outliers] = np.nan

ent_arr = ent_raw.reshape(-1, 1)
ent_glm = run_glm_per_state(ent_arr, df_subj)
fdr, nom = collect_results(ent_glm, ent_arr, df_subj, ["Entropy"], "Entropy")
all_fdr_rows += fdr
all_nom_rows += nom
save_glm_csv(ent_glm, ent_arr, df_subj, ["Entropy"],
             f"{RESULTS_DIR}/group_stats_entropy.csv")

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
sig_ent = [f"{e}{_stars(ent_glm[e]['q_fdr'].iloc[0])}"
           for e in _PARAM if _stars(ent_glm[e]["q_fdr"].iloc[0])]
subtitle  = f"\n{', '.join(sig_ent)}" if sig_ent else ""
excl_note = f"\n(n={len(ent_outliers)} outlier(s) excluded)" if ent_outliers.size else ""
ax_e.set_title(f"Trajectory Entropy{subtitle}{excl_note}", fontsize=10)
ax_e.set_xlabel("")
ax_e.set_ylabel("Trajectory entropy")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/boxplot_entropy.svg", format="svg", bbox_inches="tight")
plt.close()
print(f"  Saved {RESULTS_DIR}/boxplot_entropy.svg")

# ── Per-condition OCR ─────────────────────────────────────────────────────────
print("\n=== Per-condition OCR ===")
cond_rows_all = []   # all results → full CSV
t_cond = {e: np.full((len(CONDITIONS), K), np.nan) for e in _PARAM}

for ci, cond in enumerate(CONDITIONS):
    key = f"ocr_cond_{cond}"
    if key not in r:
        print(f"  SKIP: {key} not in hmm_results.npz")
        continue
    arr_c = r[key][pipe_idx]
    glm_c = run_glm_per_state(arr_c, df_subj)
    for e in _PARAM:
        t_cond[e][ci] = glm_c[e]["t"].values

    fdr_c, nom_c = collect_results(glm_c, arr_c, df_subj, state_labels, f"OCR_{cond}")
    all_fdr_rows += fdr_c
    all_nom_rows += nom_c

    for eff, df_e in glm_c.items():
        for _, row in df_e.iterrows():
            st = int(row["State"])
            cm = cell_means(arr_c, df_subj, st)
            cond_rows_all.append({
                "Condition": cond, "Effect": eff,
                "State": state_labels[st],
                "beta": row.beta, "t": row.t,
                "p": row.p, "q_fdr": row.q_fdr,
                **cm,
            })

pd.DataFrame(cond_rows_all).to_csv(
    f"{RESULTS_DIR}/group_stats_ocr_cond.csv", index=False)
print(f"  Saved {RESULTS_DIR}/group_stats_ocr_cond.csv  "
      f"({len(cond_rows_all)} rows)")

for e in _PARAM:
    safe = e.replace(":", "x").replace(" ", "")
    tstat_heatmap(
        t_cond[e], CONDITIONS, state_labels,
        f"Per-condition OCR — {e} t-statistics\n"
        f"(positive = EA > HC  /  Male > Female)",
        f"{RESULTS_DIR}/heatmap_ocr_cond_{safe}_tstat.svg",
    )

# ── Summary files ─────────────────────────────────────────────────────────────
print("\n=== Summary ===")

# Decide whether to report FDR or fall back to nominal
using_fdr     = len(all_fdr_rows) > 0
summary_rows  = all_fdr_rows if using_fdr else all_nom_rows
threshold_str = f"FDR q < {ALPHA}" if using_fdr else f"uncorrected p < {NOMINAL} (no FDR results)"

summary_df = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame()
summary_df.to_csv(f"{RESULTS_DIR}/group_stats_summary.csv", index=False)

# ── Build text report ─────────────────────────────────────────────────────────
W = 72
lines = [
    "=" * W,
    "GROUP STATISTICS SUMMARY",
    f"  N={len(df_subj)}  |  HC={n_hc}  EA={n_ea}  |  Male={n_m}  Female={n_f}",
    f"  Model: y ~ Age + Group + Sex + Group:Sex",
    f"  References: HC, Female  |  FDR: Benjamini-Hochberg  |  α={ALPHA}",
    "=" * W,
]

if not using_fdr:
    lines.append(
        f"\nNOTE: No effects survived FDR correction (q < {ALPHA}).\n"
        f"      Showing uncorrected p < {NOMINAL} results below.\n"
    )

if not summary_rows:
    lines.append("No significant effects found (neither FDR nor uncorrected p<0.05).")
else:
    by_measure = {}
    for row in summary_rows:
        by_measure.setdefault(row["Measure"], {}).setdefault(row["Effect"], []).append(row)

    for measure, eff_dict in by_measure.items():
        lines.append(f"\n── {measure} " + "─" * max(1, W - 4 - len(measure)))
        for eff, rows in eff_dict.items():
            lines.append(f"  {eff}:")
            for row in rows:
                lines.append(
                    f"    {row['State']:<12}  "
                    f"β={row['beta']:+.4f}  t={row['t']:+.3f}  "
                    f"p={row['p']:.4f}  q={row['q_fdr']:.4f}  "
                    f"|  HC_F={row['mean_HC_Female']:.3f}  HC_M={row['mean_HC_Male']:.3f}  "
                    f"EA_F={row['mean_EA_Female']:.3f}  EA_M={row['mean_EA_Male']:.3f}"
                )

# Entropy exclusion note
if entropy_exclusions:
    lines += [
        "",
        "── Entropy outlier exclusions " + "─" * (W - 30),
    ]
    for note in entropy_exclusions:
        lines.append(f"  {note}")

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
    "    Columns: Effect, State, beta, t, p, q_fdr,",
    "             mean_HC_Female, mean_HC_Male, mean_EA_Female, mean_EA_Male",
    "",
    "  group_stats_dwell.csv",
    "    Same structure as above, for mean dwell time (TRs).",
    "",
    "  group_stats_entropy.csv",
    "    Same structure (one row per effect; State column = 'Entropy').",
    f"    Outlier exclusions: {entropy_exclusions if entropy_exclusions else 'none'}",
    "",
    "  group_stats_ocr_cond.csv",
    "    Per-condition OCR results. Extra column: Condition.",
    "    8 conditions × 8 states × 3 effects = 192 rows.",
    "    NaN in p/t/q indicates insufficient data in that state/condition.",
    "",
    "  group_stats_summary.csv",
    f"    Significant findings only ({threshold_str}).",
    "    Same columns as above plus Measure.",
    "",
    "  group_stats_summary.txt  (this file)",
    "",
    "  BOXPLOTS",
    "  ─────────────────────────────────────────────────────────────────",
    "  boxplots_ocr_overall.svg  /  boxplots_dwell.svg  /  boxplot_entropy.svg",
    "    Layout: one panel per brain state (2 rows × 4 cols for K=8).",
    "    Four boxes per panel: HC-Female, HC-Male, EA-Female, EA-Male.",
    "    Color: light blue = HC Female, dark blue = HC Male,",
    "           light red  = EA Female, dark red  = EA Male.",
    "    Panel title shows FDR-significant effects: * q<0.05, ** q<0.01, *** q<0.001.",
    "    Boxes show raw (non-residualized) data; tests control for Age.",
    "",
    "  HEATMAPS",
    "  ─────────────────────────────────────────────────────────────────",
    "  heatmap_ocr_tstat.svg  /  heatmap_dwell_tstat.svg",
    "    Rows = effects (Group, Sex, Group:Sex), columns = brain states.",
    "    Color = t-statistic: red = positive (EA>HC or Male>Female),",
    "                         blue = negative (HC>EA or Female>Male).",
    "    Numbers in cells are the raw t-values.",
    "",
    "  heatmap_ocr_cond_Group_tstat.svg",
    "  heatmap_ocr_cond_Sex_tstat.svg",
    "  heatmap_ocr_cond_GroupxSex_tstat.svg",
    "    Rows = stimulus conditions, columns = brain states.",
    "    One heatmap per effect. Same color convention as above.",
    "    Use these to identify which condition × state combinations drive",
    "    the overall effects seen in heatmap_ocr_tstat.svg.",
    "",
    "  HOW TO READ THE MODEL RESULTS",
    "  ─────────────────────────────────────────────────────────────────",
    "  β (beta):  OLS regression coefficient.",
    "             Group: positive = EA spends more time in that state than HC",
    "                    (at the reference Sex = Female, controlling for Age).",
    "             Sex:   positive = Males spend more time than Females",
    "                    (at the reference Group = HC, controlling for Age).",
    "             Group:Sex: positive = the EA>HC difference is larger in Males.",
    "  t:         t-statistic (signed). Larger |t| = stronger effect.",
    "  p:         Uncorrected two-sided p-value.",
    "  q_fdr:     FDR-corrected p-value (Benjamini-Hochberg).",
    "             Corrected within each effect × measure family",
    "             (e.g., Group effect on OCR = 8 simultaneous tests).",
    "  */*/***: Significance stars based on q_fdr in boxplot titles.",
    "=" * W,
]

report = "\n".join(lines)
print(report)
with open(f"{RESULTS_DIR}/group_stats_summary.txt", "w") as fh:
    fh.write(report + "\n")

print(f"\n  Saved {RESULTS_DIR}/group_stats_summary.csv")
print(f"  Saved {RESULTS_DIR}/group_stats_summary.txt")
print("\nDone.")
