#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified UMAP optimization script
--------------------------------
This script merges and extends the functionality of the two originals by letting you:
  1) Sweep preprocessing (scaler, optional DR) × metric (incl. probability metrics via precomputed distances)
  2) For each (scaler, DR, metric) triplet, sweep UMAP hyperparameters (n_neighbors × min_dist × spread)

It caches/reuses prepared data and distance matrices, saves trained reducers and embeddings,
AND exports per-triplet figure grids (n_neighbors x min_dist) for each spread.

Edit the CONFIG section to match your data and desired grids.
"""

# ============================================================
# Imports
# ============================================================
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product
from glob import glob
from tqdm import tqdm
from os import path, makedirs
from joblib import dump, load

import umap
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA, NMF
from scipy.spatial.distance import pdist, squareform


# ============================================================
# CONFIG — Edit these
# ============================================================
root_folder = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training"
training_folders = ["Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/30_topics_100nm/30-components_threshold=100*"]
dest_folder = (
    "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/compare_multiple_training_w_umap/"
    "umap_optimization/optimization_2025_30_10"
)

# Preprocessing options
scalers = {
    "none": lambda x: x,
    "zscore": lambda x: StandardScaler().fit_transform(x),
    "minmax": lambda x: MinMaxScaler().fit_transform(x),
}
# Dimensionality reduction selector and components (applied AFTER scaling)
dim_reduction_methods = ["none"]  # add "NMF" or "PCA" if you want (see note below)
dim_reduction_components = 60

# Metric list. For probability metrics, distances are precomputed correctly.
metrics = ["cosine", "jensenshannon"]  # extend to ["cosine", "correlation", "hellinger", "jensenshannon"]

# UMAP hyperparameter grids
n_neighbors_grid = [50, 60, 70, 80]
min_dist_grid = [0.5, 0.6, 0.7]
spread_grid = [0.8, 1, 1.2]  # keep as a list; multiple values will produce multiple figures per triplet

# Reproducibility
random_seed = 50

# Plot aesthetics
point_size = 10
point_alpha = 0.6
point_color = "#216eff"


# ============================================================
# I/O setup
# ============================================================
umap_model_dir = path.join(root_folder, dest_folder, "trained_reducer")
embeddings_dir = path.join(root_folder, dest_folder, "fitted_embeddings")
fig_dir = path.join(root_folder, dest_folder, "figures")
for d in (umap_model_dir, embeddings_dir, fig_dir):
    makedirs(d, exist_ok=True)


# ============================================================
# Load data
# ============================================================
all_components = []
for training in training_folders:
    files = glob(path.join(root_folder, training, "*components*.npy"))
    for file in tqdm(files, desc=f"Loading components for {training}"):
        components = np.load(file)
        all_components.append(components)

if len(all_components) == 0:
    print("No component files found. Check your root_folder/training_folders/glob pattern.")
    sys.exit(1)

X_raw = np.concatenate(all_components, axis=0)
print(f"Data shape: {X_raw.shape}")


# ============================================================
# Helpers
# ============================================================
def apply_scaling(name: str, X: np.ndarray) -> np.ndarray:
    return scalers[name](X)


def apply_dim_reduction(method: str, X: np.ndarray, n_components: int, seed: int) -> np.ndarray:
    if method == "none":
        return X
    if method == "PCA":
        n_comp = min(n_components, max(1, X.shape[1] - 1))
        model = PCA(n_components=n_comp, random_state=seed)
        return model.fit_transform(X)
    if method == "NMF":
        # NOTE: ensure non-negativity before NMF
        Xp = np.clip(X, 1e-12, None)
        model = NMF(
            n_components=min(n_components, max(1, X.shape[1] - 1)),
            init="nndsvda",
            solver="mu",
            beta_loss="kullback-leibler",
            max_iter=2000,
            random_state=seed,
        )
        return model.fit_transform(Xp)
    raise ValueError(f"Unknown dim reduction method: {method}")


def needs_probability_metric(metric: str) -> bool:
    return metric in {"hellinger", "jensenshannon"}


def compute_precomputed_distance(metric: str, X: np.ndarray) -> np.ndarray:
    """Return a square distance matrix for probability metrics.
    - For 'jensenshannon': Jensen-Shannon distance on row-wise normalized X
    - For 'hellinger': Hellinger distance via Euclidean on sqrt(probs)/sqrt(2)
    """
    Xp = np.clip(X, 1e-12, None)
    Xp = Xp / Xp.sum(axis=1, keepdims=True)
    if metric == "jensenshannon":
        return squareform(pdist(Xp, metric="jensenshannon"))
    elif metric == "hellinger":
        Xs = np.sqrt(Xp)
        return squareform(pdist(Xs, metric="euclidean")) / np.sqrt(2)
    else:
        raise ValueError("Unsupported probability metric for precomputed distance")


def model_and_embed_filenames(metric: str, scaler: str, dr: str, n_comp: int, nn: int, md: float, sp: float, seed: int):
    model_filename = (
        f"UMAP_{metric}_scaler-{scaler}_dimreduc-{dr}_nc-{n_comp}_nn-{nn}_md-{md}_spread-{sp}_seed-{seed}.joblib"
    )
    emb_filename = (
        f"Embedding_{metric}_scaler-{scaler}_dimreduc-{dr}_nc-{n_comp}_nn-{nn}_md-{md}_spread-{sp}_seed-{seed}.csv"
    )
    return model_filename, emb_filename


# ============================================================
# Main loops
# ============================================================
# Cache dicts to avoid recomputation across UMAP sweeps
prepared_cache = {}  # key: (scaler, dr) -> X_prepared
precomputed_cache = {}  # key: (scaler, dr, metric) -> dist_matrix

# Iterate over preprocessing and metrics
for scaler_name, dr_method, metric in product(scalers.keys(), dim_reduction_methods, metrics):
    print(f"\n=== Combo: scaler={scaler_name} | DR={dr_method} | metric={metric} ===")

    # Skip incompatible combos for probability metrics (match original safety behavior)
    if needs_probability_metric(metric) and (scaler_name == "zscore" or dr_method == "PCA"):
        print(f"⏩ Skipping: {metric} with scaler={scaler_name} or DR={dr_method} (incompatible)")
        continue

    # Prepare data once per (scaler, dr)
    key_prep = (scaler_name, dr_method)
    if key_prep not in prepared_cache:
        X_prep = apply_scaling(scaler_name, X_raw.copy())
        X_prep = apply_dim_reduction(dr_method, X_prep, dim_reduction_components, random_seed)
        prepared_cache[key_prep] = X_prep
    else:
        X_prep = prepared_cache[key_prep]

    # Build precomputed distance matrix if needed
    if needs_probability_metric(metric):
        key_dist = (scaler_name, dr_method, metric)
        if key_dist not in precomputed_cache:
            dist_matrix = compute_precomputed_distance(metric, X_prep)
            precomputed_cache[key_dist] = dist_matrix
        else:
            dist_matrix = precomputed_cache[key_dist]
    else:
        dist_matrix = None

    # For each spread, create a figure grid over (n_neighbors x min_dist)
    for spread in spread_grid:
        n_rows = len(n_neighbors_grid)
        n_cols = len(min_dist_grid)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes[np.newaxis, :]
        elif n_cols == 1:
            axes = axes[:, np.newaxis]

        # Sweep UMAP hyperparameters
        for i, (nn, md) in enumerate(product(n_neighbors_grid, min_dist_grid)):
            r = i // n_cols
            c = i % n_cols
            ax = axes[r, c]

            model_filename, emb_filename = model_and_embed_filenames(
                metric, scaler_name, dr_method, dim_reduction_components, nn, md, spread, random_seed
            )
            model_filepath = path.join(umap_model_dir, model_filename)
            embedding_filepath = path.join(embeddings_dir, emb_filename)

            try:
                if path.exists(model_filepath) and path.exists(embedding_filepath):
                    reducer = load(model_filepath)
                    df = pd.read_csv(embedding_filepath)
                else:
                    if dist_matrix is not None:
                        reducer = umap.UMAP(
                            n_neighbors=nn,
                            min_dist=md,
                            spread=spread,
                            metric="precomputed",
                            random_state=random_seed,
                        )
                        embedding = reducer.fit_transform(dist_matrix)
                    else:
                        reducer = umap.UMAP(
                            n_neighbors=nn,
                            min_dist=md,
                            spread=spread,
                            metric=metric,
                            random_state=random_seed,
                        )
                        embedding = reducer.fit_transform(X_prep)

                    df = pd.DataFrame(embedding, columns=["UMAP_1", "UMAP_2"])
                    dump(reducer, model_filepath)
                    df.to_csv(embedding_filepath, index=False)

                sns.scatterplot(data=df, x="UMAP_1", y="UMAP_2", s=point_size, alpha=point_alpha, ax=ax, color=point_color)
                ax.set_title(f"{metric} | {scaler_name} | DR={dr_method}\n nn={nn} | md={md} | spread={spread}", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])

            except Exception as e:
                print(f"⚠️ Failed for metric={metric}, scaler={scaler_name}, DR={dr_method}, nn={nn}, md={md}, spread={spread}: {e}")
                ax.set_visible(False)

        plt.tight_layout()
        fig_name = (
            f"UMAP_grid_metric-{metric}_scaler-{scaler_name}_DR-{dr_method}_nc-{dim_reduction_components}_"
            f"sp-{spread}_seed-{random_seed}.png"
        )
        plt.savefig(path.join(fig_dir, fig_name), dpi=300)
        plt.close(fig)
        print(f"Saved figure: {fig_name}")

# Notes:
# - To include NMF in dim_reduction_methods, add "NMF". For z-score scaling NMF is not valid (negatives).
# - Probability metrics (jensenshannon, hellinger) skip z-score and PCA by design and use precomputed distances.
# - Filenames encode all relevant parameters to keep artifacts unambiguous.

