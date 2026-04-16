"""
02_fc.py
--------
Compute functional connectivity (FC) matrices from task time series.
Pearson correlation per subject, flattened to upper-triangular vectors.

Input:  time_series_task.npy
Output: fc_task.npy  — shape (n_subjects, n_ROI_pairs)
"""

import numpy as np
from nilearn.connectome import ConnectivityMeasure, sym_matrix_to_vec

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT  = "Results/time_series_task.npy"
OUTPUT = "Results/fc_task.npy"
# ─────────────────────────────────────────────────────────────────────────────

time_series_list = list(np.load(INPUT, allow_pickle=True))
print(f"Loaded {len(time_series_list)} subjects from {INPUT}")

correlation_measure = ConnectivityMeasure(kind="correlation")
correlation_matrices = correlation_measure.fit_transform(time_series_list)
print(f"Correlation matrices shape: {correlation_matrices.shape}")

fc = sym_matrix_to_vec(correlation_matrices, discard_diagonal=True)
print(f"FC feature vectors shape: {fc.shape}")

np.save(OUTPUT, fc)
print(f"Saved to {OUTPUT}")
