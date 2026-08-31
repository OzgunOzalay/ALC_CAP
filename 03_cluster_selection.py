"""
03_cluster_selection.py
-----------------------
Determine optimal number of CAP brain states (k) using two indices:
  - Ray-Turi index  (lower = better)
  - Davies-Bouldin index (lower = better)

Run this script first, inspect the saved plots, then set k_states
in 04_hmm_dynamics.py accordingly.

Input:  time_series_task.npy
Output: ray_turi_vs_k.png, davies_bouldin_vs_k.png,
        cluster_selection_scores.csv  (k vs both indices, so the K choice made in
                                       step 4 can be justified against numbers)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_X_y
from itertools import combinations

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT          = "Results/time_series_task.npy"
ZSCORE_MODE    = "time"   # "time" or "frame"
K_RANGE        = range(2, 15)
KMEANS_N_INIT  = 20
KMEANS_SEED    = 42
# ─────────────────────────────────────────────────────────────────────────────


def safe_zscore(ts, axis=0):
    ts_z = zscore(ts, axis=axis, ddof=1)
    return np.nan_to_num(ts_z, nan=0.0, posinf=0.0, neginf=0.0)


def ray_turi(X, labels):
    X, labels = check_X_y(X, labels)
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    n_samples = X.shape[0]
    n_labels = len(le.classes_)
    if n_labels < 2:
        raise ValueError("Need at least 2 labels.")
    intra_disp = 0.0
    cluster_means = []
    for k in range(n_labels):
        cluster_k = X[labels == k]
        mean_k = cluster_k.mean(axis=0)
        intra_disp += ((cluster_k - mean_k) ** 2).sum()
        cluster_means.append(mean_k)
    min_dist = min(
        max(1e-10, ((mi - mj) ** 2).sum())
        for mi, mj in combinations(cluster_means, 2)
    )
    return intra_disp / (min_dist * n_samples)


# ── Load and stack frames ─────────────────────────────────────────────────────
time_series_list = list(np.load(INPUT, allow_pickle=True))
N_ROIS = time_series_list[0].shape[1]
print(f"Loaded {len(time_series_list)} subjects, {N_ROIS} ROIs")

X_list = []
for ts in time_series_list:
    if ts.shape[0] == 0:
        continue
    ts = np.asarray(ts, dtype=float)
    ts = safe_zscore(ts, axis=0 if ZSCORE_MODE == "time" else 1)
    X_list.append(ts)

X_cap = np.vstack(X_list)
print(f"Stacked frame matrix: {X_cap.shape}")

# ── Ray-Turi ──────────────────────────────────────────────────────────────────
print("\nComputing Ray-Turi index...")
rt_scores = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_SEED)
    labels = km.fit_predict(X_cap)
    score = ray_turi(X_cap, labels)
    rt_scores.append(score)
    print(f"  k={k}, Ray-Turi={score:.6f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(K_RANGE), rt_scores, marker="o")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Ray-Turi Index (lower is better)")
ax.set_title("Ray-Turi vs. k")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xticks(list(K_RANGE))
plt.tight_layout()
plt.savefig("Results/ray_turi_vs_k.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Results/ray_turi_vs_k.png")

# ── Davies-Bouldin ────────────────────────────────────────────────────────────
print("\nComputing Davies-Bouldin index...")
db_scores = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_SEED)
    labels = km.fit_predict(X_cap)
    score = davies_bouldin_score(X_cap, labels)
    db_scores.append(score)
    print(f"  k={k}, DB={score:.6f}")

best_k = list(K_RANGE)[int(np.argmin(db_scores))]
print(f"\nBest k by Davies-Bouldin: {best_k}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(K_RANGE), db_scores, marker="o", linewidth=1.8)
ax.scatter([best_k], [db_scores[best_k - K_RANGE.start]], s=80, zorder=3)
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Davies-Bouldin Index (lower is better)")
ax.set_title("Davies-Bouldin vs. k")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xticks(list(K_RANGE))
plt.tight_layout()
plt.savefig("Results/davies_bouldin_vs_k.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved Results/davies_bouldin_vs_k.png")

# ── Score table ───────────────────────────────────────────────────────────────
scores = pd.DataFrame({
    "k":               list(K_RANGE),
    "ray_turi":        rt_scores,
    "davies_bouldin":  db_scores,
})
scores.to_csv("Results/cluster_selection_scores.csv", index=False)
print("Saved Results/cluster_selection_scores.csv")
print(scores.to_string(index=False))
print(f"\nMinimum Ray-Turi at k={scores.loc[scores.ray_turi.idxmin(), 'k']}, "
      f"minimum Davies-Bouldin at k={scores.loc[scores.davies_bouldin.idxmin(), 'k']}")
