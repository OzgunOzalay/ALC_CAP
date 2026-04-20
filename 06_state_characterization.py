"""
06_state_characterization.py
-----------------------------
Spatially characterize the K HMM brain states on the MNI brain.

Inputs:
  Results/hmm_results.npz      (must contain hmm_means, hmm_covars — re-run 04 first)
  Atlas/atlas_schaefer200_tian32_bnst_MNI152NLin2009cAsym_2mm.nii.gz
  Atlas/atlas_schaefer200_tian32_bnst_labels.csv

Outputs (all in Results/):
  state_{k}_brain.svg            glass brain (lyrz 4-panel) per state
  state_{k}_roi_barplot.svg      234-ROI horizontal bar chart, network-colored
  state_network_heatmap.svg      K states × N networks mean activation heatmap
  transition_matrix.svg          labeled K×K transition probability heatmap
  state_roi_activations.csv      234 rows × (ROI meta + State_0..State_K cols)
  state_top_rois.csv             top/bottom 10 ROIs per state (K × 2 × 10 rows)
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from nilearn import image, plotting, datasets

# ── CONFIG ────────────────────────────────────────────────────────────────────
ATLAS_NII  = "Atlas/atlas_schaefer200_tian32_bnst_MNI152NLin2009cAsym_2mm.nii.gz"
LABELS_CSV = "Atlas/atlas_schaefer200_tian32_bnst_labels.csv"
HMM_FILE   = "Results/hmm_results.npz"
RESULTS    = "Results"

NETWORK_ORDER = [
    "Vis", "SomMot", "DorsAttn", "SalVentAttn",
    "Cont", "Default", "Limbic", "Striatum", "Thalamus",
]
NETWORK_COLORS = {
    "Vis":          "#e377c2",
    "SomMot":       "#1f77b4",
    "DorsAttn":     "#2ca02c",
    "SalVentAttn":  "#d62728",
    "Cont":         "#9467bd",
    "Default":      "#8c564b",
    "Limbic":       "#ff7f0e",
    "Striatum":     "#17becf",
    "Thalamus":     "#bcbd22",
    "Unknown":      "#7f7f7f",
}
# ─────────────────────────────────────────────────────────────────────────────


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading HMM results...")
hmm = np.load(HMM_FILE, allow_pickle=True)
for key in ("hmm_means", "hmm_covars", "trans_mean"):
    if key not in hmm:
        raise KeyError(f"'{key}' not found in {HMM_FILE}. Re-run 04_hmm_dynamics.py first.")

hmm_means  = hmm["hmm_means"]   # (K, N_ROIs)
hmm_covars = hmm["hmm_covars"]  # (K, N_ROIs)
trans_mean = hmm["trans_mean"]  # (K, K)
K          = hmm_means.shape[0]
N_ROIS     = hmm_means.shape[1]
print(f"  K={K} states, {N_ROIS} ROIs")

print("Loading atlas...")
atlas_img  = nib.load(ATLAS_NII)
atlas_data = np.asarray(atlas_img.dataobj, dtype=np.int32)

print("Loading ROI labels...")
df_raw    = pd.read_csv(LABELS_CSV)
df_labels = (df_raw
             .drop_duplicates(subset="label", keep="last")
             .set_index("label")
             .sort_index())
# Build per-ROI metadata aligned to 0-based column index (label = roi_idx + 1)
roi_meta     = [df_labels.loc[i + 1] for i in range(N_ROIS)]
roi_names    = [str(r["name"])    for r in roi_meta]
roi_networks = [str(r["network"]) for r in roi_meta]
roi_hemis    = [str(r["hemi"])    for r in roi_meta]
print(f"  {len(roi_names)} ROIs loaded")

state_labels = [f"State {k}" for k in range(K)]


# ── Helper ────────────────────────────────────────────────────────────────────
def make_state_nifti(k):
    """Create a 3-D NIfTI where each ROI's voxels get the emission mean value."""
    state_data = np.zeros(atlas_data.shape, dtype=np.float32)
    for roi_idx in range(N_ROIS):
        mask = atlas_data == (roi_idx + 1)  # labels are 1-indexed
        state_data[mask] = hmm_means[k, roi_idx]
    return image.new_img_like(atlas_img, state_data)


# ── 1. Brain maps (glass brain SVG) ──────────────────────────────────────────
print("\n--- Brain maps ---")
vmax = float(np.abs(hmm_means).max())  # global symmetric scale

for k in range(K):
    stat_img = make_state_nifti(k)
    out_path = os.path.join(RESULTS, f"state_{k}_brain.svg")
    display = plotting.plot_glass_brain(
        stat_img,
        display_mode="lyrz",
        colorbar=True,
        cmap="RdBu_r",
        vmax=vmax,
        vmin=-vmax,
        plot_abs=False,
        title=f"State {k} — mean BOLD activation (z-score)",
    )
    display.savefig(out_path)
    display.close()
    print(f"  Saved {out_path}")


# ── 2. Network activation heatmap ─────────────────────────────────────────────
print("\n--- Network heatmap ---")
# Discover which networks are actually present in the labels
present_nets = [n for n in NETWORK_ORDER if n in roi_networks]

net_means = np.zeros((K, len(present_nets)), dtype=float)
for ni, net in enumerate(present_nets):
    roi_mask = np.array([r == net for r in roi_networks])
    net_means[:, ni] = hmm_means[:, roi_mask].mean(axis=1)

net_df = pd.DataFrame(net_means, index=state_labels, columns=present_nets)

fig, ax = plt.subplots(figsize=(max(10, len(present_nets) * 1.3), K * 0.9 + 2))
lim = float(np.abs(net_means).max())
sns.heatmap(
    net_df,
    cmap="RdBu_r",
    center=0,
    vmin=-lim, vmax=lim,
    annot=True, fmt=".2f",
    linewidths=0.5, linecolor="gray",
    ax=ax,
    cbar_kws={"label": "Mean z-score"},
)
ax.set_title("Mean BOLD activation per state × network\n"
             "(positive = above average, negative = below average)")
ax.set_xlabel("Network")
ax.set_ylabel("HMM State")
plt.tight_layout()
out_path = os.path.join(RESULTS, "state_network_heatmap.svg")
plt.savefig(out_path, format="svg", bbox_inches="tight")
plt.close()
print(f"  Saved {out_path}")


# ── 3. Per-state ROI bar charts ───────────────────────────────────────────────
print("\n--- Per-state ROI bar charts ---")
net_rank = {net: i for i, net in enumerate(NETWORK_ORDER)}

for k in range(K):
    vals = hmm_means[k]
    df_bar = pd.DataFrame({
        "roi":     roi_names,
        "network": roi_networks,
        "hemi":    roi_hemis,
        "mean":    vals,
    })
    df_bar["net_rank"] = df_bar["network"].map(lambda n: net_rank.get(n, 99))
    df_bar = df_bar.sort_values(
        ["net_rank", "mean"], ascending=[True, False]
    ).reset_index(drop=True)

    colors = [NETWORK_COLORS.get(n, "#7f7f7f") for n in df_bar["network"]]

    fig, ax = plt.subplots(figsize=(8, max(12, N_ROIS * 0.09)))
    ax.barh(
        y=range(len(df_bar)),
        width=df_bar["mean"],
        color=colors,
        edgecolor="none",
        height=0.8,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(df_bar)))
    ax.set_yticklabels(df_bar["roi"], fontsize=5)
    ax.set_xlabel("Mean z-score activation")
    ax.set_title(f"State {k} — ROI activations (grouped by network)")
    ax.invert_yaxis()

    patches = [
        mpatches.Patch(color=NETWORK_COLORS.get(n, "#7f7f7f"), label=n)
        for n in NETWORK_ORDER if n in df_bar["network"].values
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=7, ncol=2)

    plt.tight_layout()
    out_path = os.path.join(RESULTS, f"state_{k}_roi_barplot.svg")
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path}")


# ── 4. ROI activation table (CSV) ─────────────────────────────────────────────
print("\n--- ROI activation CSV ---")
df_csv = pd.DataFrame({
    "ROI_label": list(range(1, N_ROIS + 1)),
    "ROI_name":  roi_names,
    "network":   roi_networks,
    "hemi":      roi_hemis,
})
for k in range(K):
    df_csv[f"State_{k}"] = hmm_means[k]

out_path = os.path.join(RESULTS, "state_roi_activations.csv")
df_csv.to_csv(out_path, index=False)
print(f"  Saved {out_path}  ({len(df_csv)} rows)")


# ── 5. Transition matrix plot ─────────────────────────────────────────────────
print("\n--- Transition matrix ---")
fig, ax = plt.subplots(figsize=(K + 2, K + 1))
sns.heatmap(
    trans_mean,
    annot=True, fmt=".2f",
    cmap=sns.color_palette("Blues", as_cmap=True),
    vmin=0, vmax=1,
    linewidths=0.5, linecolor="gray",
    ax=ax,
    cbar_kws={"label": "Transition probability"},
    xticklabels=state_labels,
    yticklabels=state_labels,
)
ax.set_title("Mean transition matrix (group average)")
ax.set_xlabel("To State")
ax.set_ylabel("From State")
plt.tight_layout()
out_path = os.path.join(RESULTS, "transition_matrix.svg")
plt.savefig(out_path, format="svg", bbox_inches="tight")
plt.close()
print(f"  Saved {out_path}")


# ── 6. Top ROIs per state (CSV) ───────────────────────────────────────────────
print("\n--- Top ROIs CSV ---")
rows = []
for k in range(K):
    vals = hmm_means[k]
    ranked = np.argsort(vals)
    top_neg = ranked[:10]
    top_pos = ranked[-10:][::-1]
    for direction, indices in [("top_positive", top_pos), ("top_negative", top_neg)]:
        for rank_i, roi_idx in enumerate(indices):
            rows.append({
                "state":           k,
                "direction":       direction,
                "rank":            rank_i + 1,
                "ROI_label":       roi_idx + 1,
                "ROI_name":        roi_names[roi_idx],
                "network":         roi_networks[roi_idx],
                "hemi":            roi_hemis[roi_idx],
                "mean_activation": float(vals[roi_idx]),
            })

df_top = pd.DataFrame(rows)
out_path = os.path.join(RESULTS, "state_top_rois.csv")
df_top.to_csv(out_path, index=False)
print(f"  Saved {out_path}  ({len(df_top)} rows)")

print("\nDone.")
