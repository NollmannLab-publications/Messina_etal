#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to compute the UMAPs on the raw data used for the paper.
Typical launch for Pancreas data:
Compute_UMAP_embeddings.py --root /mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo --min_dist 0.2 --metric cosine --n_neighbors 50 --n_umap_components 2 --random_seed 50
Compute_UMAP_embeddings.py --root /media/jb/Seagate Expansion Drive/Data_olivier/ins2HR_ND_mouse_pancreas --min_dist 0.2 --metric cosine --n_neighbors 50 --n_umap_components 2 --random_seed 50
"""

from joblib import dump, load
from os import path, makedirs
from matplotlib import use
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binned_statistic_2d
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
from simulations.topic_decomposition.Analysis_revision_Messina_et_al.Triangular_plot_topic import plot_pyramid_topic
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import hdbscan
import argparse
import yaml
import umap
import json
use('Agg')


def plot_umap(saving_path, n_topics, umap_coordinates, umap_coordinates_pure):
    """ Plot the umap to represent the topic decomposition & the pure topics

    @param saving_path: (str) path indicating where to save the figure
    @param n_topics: (int) number of topics used for the decomposition
    @param umap_coordinates: (dataframe) embedding of the decomposition
    @param umap_coordinates_pure: (dataframe) embedding of the pure topics
    @return:
    """
    palette = sns.color_palette("tab20", n_colors=n_topics) if n_topics <= 20 else (
        sns.color_palette("hls", n_colors=n_topics))

    fig = plt.figure(figsize=(10, 8))
    sns.scatterplot(
        data=umap_coordinates,
        x="UMAP_1", y="UMAP_2",
        palette=palette,
        s=50,
        alpha=0.7,
        edgecolor='none',
        legend=False
    )

    if umap_coordinates_pure is not None:
        sns.scatterplot(
            data=umap_coordinates_pure,
            x="UMAP_1", y="UMAP_2",
            hue="best_topic_idx",
            palette=palette,
            s=250,
            marker="*",
            alpha=0.7,
            edgecolor='black',
            legend=False
        )

        for _, row in umap_coordinates_pure.iterrows():
            plt.text(
                row["UMAP_1"] + 0.2,  # slight x offset so text doesn't overlap star
                row["UMAP_2"],
                str(int(row["best_topic_idx"])),
                fontsize=9,
                weight='bold',
                ha='left',
                va='center'
            )

    plt.title("UMAP of LDA Topics")
    plt.legend(title="Top Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(saving_path)


def plot_umap_by_cluster(saving_path, umap_df, hue_col="cluster"):
    # put noise points (-1) in grey + consistent palette for clusters
    df = umap_df.copy()
    df[hue_col] = df[hue_col].astype(int)

    # separate noise for nicer plotting (optional but usually clearer)
    noise = df[df[hue_col] == -1]
    clust = df[df[hue_col] != -1]

    fig = plt.figure(figsize=(10, 8))

    if len(noise) > 0:
        sns.scatterplot(
            data=noise, x="UMAP_1", y="UMAP_2",
            color="lightgrey", s=25, alpha=0.4, edgecolor="none",
            label="noise"
        )

    if len(clust) > 0:
        n_clusters = clust[hue_col].nunique()
        palette = sns.color_palette("tab20", n_colors=min(20, n_clusters)) if n_clusters <= 20 \
                  else sns.color_palette("hls", n_colors=n_clusters)

        sns.scatterplot(
            data=clust, x="UMAP_1", y="UMAP_2",
            hue=hue_col, palette=palette,
            s=35, alpha=0.7, edgecolor="none"
        )

    plt.title("UMAP colored by HDBSCAN cluster")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.)
    plt.tight_layout()
    plt.savefig(saving_path)
    plt.close(fig)


def compute_umap_histogram(umap_df, bins=30, xy_range=None):
    """
    Returns:
        density: 2D normalized histogram (sum = 1)
        xcenters, ycenters: bin centers (useful for plotting or clustering)
        xedges, yedges: bin edges
    """

    x = umap_df["UMAP_1"].values
    y = umap_df["UMAP_2"].values

    if xy_range is None:
        xy_range = ((x.min(), x.max()), (y.min(), y.max()))

    H, xedges, yedges = np.histogram2d(
        x, y,
        bins=bins,
        range=xy_range
    )

    density = H / H.sum()

    # Compute bin centers
    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
    ycenters = 0.5 * (yedges[:-1] + yedges[1:])

    return density, xcenters, ycenters, xedges, yedges


def plot_hist_density(saving_path, density, cmap="viridis"):
    """
    Plot 2D histogram density as heatmap.
    """

    fig = plt.figure(figsize=(8, 6))

    # seaborn expects matrix with origin at top-left
    # so we transpose and flip vertically
    sns.heatmap(
        np.flipud(density.T),
        cmap=cmap,
        cbar_kws={"label": "Probability per bin"}
    )

    plt.title("UMAP 2D Histogram Density")
    plt.xlabel("UMAP_1 bins")
    plt.ylabel("UMAP_2 bins")

    plt.tight_layout()
    plt.savefig(saving_path)
    plt.close(fig)


def plot_umap_density(saving_path, umap_df, gridsize=100, levels=100, cmap="viridis"):
    """
    Plot smooth UMAP density using seaborn KDE.

    umap_df: DataFrame with columns ["UMAP_1", "UMAP_2"]
    """

    fig = plt.figure(figsize=(8, 6))

    sns.kdeplot(
        data=umap_df,
        x="UMAP_1",
        y="UMAP_2",
        fill=False,
        cmap=cmap,
        levels=levels,
        thresh=0,
        bw_adjust=1,      # increase (>1) for smoother, decrease (<1) for sharper
        gridsize=gridsize,
        square=True,
    )

    plt.xlabel("UMAP_1")
    plt.ylabel("UMAP_2")
    plt.title("UMAP density")
    plt.tight_layout()
    plt.savefig(saving_path)
    plt.close()


def plot_umap_density_vs_clusters(
    saving_path,
    umap_df,
    cluster_col="cluster",
    xy_range=None,
    gridsize=60,
    mincnt=1,
    cmap_density="viridis",
    alpha_density=1.0,
    alpha_points=0.75,
    show_centroids=True,
    centroid_size=140,
):
    df = umap_df.copy()
    x = df["UMAP_1"].to_numpy()
    y = df["UMAP_2"].to_numpy()
    cl = df[cluster_col].astype(int).to_numpy()

    if xy_range is None:
        xy_range = ((x.min(), x.max()), (y.min(), y.max()))
    (xmin, xmax), (ymin, ymax) = xy_range

    # ---- FIX: make a 3rd column only for the colorbar so both axes are same size ----
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.15)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharex=ax0, sharey=ax0)
    cax = fig.add_subplot(gs[0, 2])  # colorbar axis

    # ---------- Left: density only ----------
    hb0 = ax0.hexbin(
        x, y,
        gridsize=gridsize,
        extent=(xmin, xmax, ymin, ymax),
        mincnt=mincnt,
        cmap=cmap_density,
        linewidths=0,
        alpha=alpha_density
    )
    ax0.set_title("UMAP local density")
    ax0.set_xlabel("UMAP_1")
    ax0.set_ylabel("UMAP_2")
    ax0.set_aspect("auto")

    cb = fig.colorbar(hb0, cax=cax)
    cb.set_label("counts per hex")

    # ---------- Right: density background + clusters ----------
    ax1.hexbin(
        x, y,
        gridsize=gridsize,
        extent=(xmin, xmax, ymin, ymax),
        mincnt=mincnt,
        cmap=cmap_density,
        linewidths=0,
        alpha=0.25
    )

    noise_mask = (cl == -1)
    if np.any(noise_mask):
        ax1.scatter(x[noise_mask], y[noise_mask], s=10, c="lightgrey",
                    alpha=0.4, edgecolors="none")

    clust_mask = ~noise_mask
    if np.any(clust_mask):
        clusters = np.unique(cl[clust_mask])
        cmap = plt.cm.get_cmap("tab20", max(len(clusters), 1))
        id_to_k = {cid: k for k, cid in enumerate(clusters)}
        colors = [cmap(id_to_k[cid]) for cid in cl[clust_mask]]

        ax1.scatter(x[clust_mask], y[clust_mask], s=12, c=colors,
                    alpha=alpha_points, edgecolors="none")

        if show_centroids:
            for cid in clusters:
                m = (cl == cid)
                cx, cy = x[m].mean(), y[m].mean()
                ax1.scatter(
                    cx, cy,
                    s=centroid_size,
                    marker="s",  # square centroid marker
                    c=[cmap(id_to_k[cid])],
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5
                )
                ax1.text(cx, cy, str(int(cid)), fontsize=9, weight="bold",
                         ha="center", va="center", zorder=6)

    ax1.set_title("UMAP clusters (on density background)")
    ax1.set_xlabel("UMAP_1")
    ax1.set_aspect("auto")

    # shared limits
    ax0.set_xlim(xmin, xmax)
    ax0.set_ylim(ymin, ymax)

    plt.savefig(saving_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def gaussian_smooth_2d(H, sigma=1.0):
    """Simple separable Gaussian smoothing without scipy."""
    if sigma is None or sigma <= 0:
        return H
    # kernel radius ~ 3*sigma
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()

    # convolve along axis 0 then axis 1
    H0 = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, H)
    H1 = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, H0)
    return H1


def plot_density_with_cluster_contours(
    saving_path,
    umap_df,
    cluster_col="cluster",
    bins=250,
    xy_range=None,
    min_cluster_points=50,
    smooth_sigma=1.2,
    contour_quantile=0.85,   # contour at this quantile of nonzero cluster density
    contour_lw=2.5,
    show_labels=True,
    label_fontsize=9
):
    df = umap_df.copy()
    x = df["UMAP_1"].to_numpy()
    y = df["UMAP_2"].to_numpy()
    cl = df[cluster_col].astype(int).to_numpy()

    if xy_range is None:
        xy_range = ((x.min(), x.max()), (y.min(), y.max()))
    (xmin, xmax), (ymin, ymax) = xy_range

    # Common grid (same bins for everything)
    xedges = np.linspace(xmin, xmax, bins + 1)
    yedges = np.linspace(ymin, ymax, bins + 1)

    # Global density
    Hglob, _, _ = np.histogram2d(x, y, bins=[xedges, yedges])
    Hglob = gaussian_smooth_2d(Hglob, sigma=smooth_sigma)

    # For contouring we want X/Y grid centers
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    Xc, Yc = np.meshgrid(xc, yc, indexing="ij")

    fig, ax = plt.subplots(figsize=(7.2, 6.2))

    # Plot global density as background
    im = ax.imshow(
        Hglob.T,  # transpose because histogram2d returns [xbin,ybin]
        origin="lower",
        extent=(xmin, xmax, ymin, ymax),
        aspect="auto",
        interpolation="nearest",
        cmap="Greys"
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("local density (counts / bin)")

    # Cluster contours
    clusters = np.unique(cl)
    clusters = clusters[clusters >= 0]  # ignore noise = -1

    # Use a discrete colormap for contours
    cmap = plt.cm.get_cmap("nipy_spectral", len(clusters))
    colors = [cmap(i) for i in range(len(clusters))]

    for k, cid in enumerate(clusters):
        mask = (cl == cid)
        if mask.sum() < min_cluster_points:
            continue

        Hc, _, _ = np.histogram2d(x[mask], y[mask], bins=[xedges, yedges])
        Hc = gaussian_smooth_2d(Hc, sigma=smooth_sigma)

        nz = Hc[Hc > 0]
        if nz.size == 0:
            continue

        level = np.quantile(nz, contour_quantile)
        # if level is 0 due to sparsity, fall back to a small fraction of max
        if level <= 0:
            level = 0.2 * Hc.max()

        ax.contour(
            Xc, Yc, Hc,
            levels=[level],
            linewidths=contour_lw,
            colors=[cmap(k)]
        )

        if show_labels:
            # label at centroid in continuous space
            cx = x[mask].mean()
            cy = y[mask].mean()
            ax.text(cx, cy, str(int(cid)), fontsize=label_fontsize,
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.6, linewidth=0))

    ax.set_xlabel("UMAP_1")
    ax.set_ylabel("UMAP_2")
    ax.set_title("UMAP density with HDBSCAN cluster contours")

    plt.tight_layout()
    plt.savefig(saving_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == '__main__':

    # # -----------------------------
    # # Parse command-line arguments
    # # -----------------------------
    # parser = argparse.ArgumentParser(description="Umap script")
    # parser.add_argument("--root", required=True, type=str, help="Root folder containing the data and where to save "
    #                                                   "the results")
    # parser.add_argument("--min_dist", required=True, type=float, help="UMAP parameter min-dist")
    # parser.add_argument("--metric", required=True, type=str, help="UMAP parameter indicating the metric to use")
    # parser.add_argument("--n_neighbors", required=True, type=int, help="UMAP parameter indicating the number of "
    #                                                          "neighbours")
    # parser.add_argument("--n_umap_components", required=False, type=int, help="UMAP parameter indicating the number "
    #                                                                 "of components to use for the UMAP")
    # parser.add_argument("--random_seed", required=False, type=int, help="UMAP parameter indicating the random seed")
    # args = parser.parse_args()

    # -----------------------------
    # Load user-provided parameters
    # -----------------------------
    # root_folder = args.root
    # min_dist = args.min_dist
    # metric = args.metric
    # n_neighbors = args.n_neighbors
    # n_umap_components = args.n_umap_components
    # random_seed = args.random_seed

    root_folder = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/"
    min_dist = 0.3
    metric = "cosine"
    n_neighbors = 50
    n_umap_components = 2
    random_seed = 25

    # parameters for the 2D histogram
    gridsize = 25

    data_folder = "Additional_analysis/reference_data_for_comparison_pdx1"
    umap_folder = "Additional_analysis/umap_trainings_raw"
    embedding_dest_folder ="Additional_analysis/embeddings_raw_data_for_paper"

    if not path.exists(path.join(root_folder, umap_folder)):
        makedirs(path.join(root_folder, umap_folder), exist_ok=True)
    if not path.exists(path.join(root_folder, embedding_dest_folder)):
        makedirs(path.join(root_folder, embedding_dest_folder), exist_ok=True)

    # ------------------------------------------------
    # load the umap model or train it if not available
    # ------------------------------------------------
    umap_model_filename = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.joblib"
    umap_filepath = path.join(root_folder, umap_folder, umap_model_filename)

    if not path.exists(umap_filepath):
        reducer = umap.UMAP(min_dist=min_dist,  # default 0.1
                            metric=metric,  # manhattan euclidean hamming  minkowski
                            n_neighbors=n_neighbors,
                            n_components=n_umap_components,
                            random_state=random_seed)

        data_file = glob(path.join(root_folder, data_folder, "contact*Pancreas_ND*50p.npy"))
        data_list = []
        for file in data_file:
            subset = np.load(file)
            data_list.append(subset)
        data = np.concatenate(data_list, axis=0)

        # data_exo = np.load(path.join(root_folder, data_folder, "decomposition_Pancreas_ND_exocrine_50p.npy"))
        # data_endo = np.load(path.join(root_folder, data_folder, "decomposition_Pancreas_ND_endocrine_50p.npy"))
        # data = np.concatenate((data_exo, data_endo), axis=0)
        data = np.round(data, 8).astype(data.dtype)
        reducer.fit(data)
        dump(reducer, umap_filepath)
    else:
        reducer = load(umap_filepath)

    # load the labels and the components
    with open(path.join(root_folder, data_folder, "labels.yml"), "r") as configuration_file:
        unique_labels = yaml.load(configuration_file, Loader=yaml.FullLoader)

    # define the saving folders
    embedding_saving_folder = path.join(root_folder, embedding_dest_folder,
                                        f"embeddings_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}")
    makedirs(embedding_saving_folder, exist_ok=True)

    graph_saving_folder = path.join(embedding_saving_folder, "embedding_plots")
    makedirs(graph_saving_folder, exist_ok=True)

    cluster_saving_folder = path.join(embedding_saving_folder, "cluster_plots")
    makedirs(cluster_saving_folder, exist_ok=True)

    # --------------------------------------------
    # compute the global limits for the histogram
    # --------------------------------------------
    all_embeddings = []
    shared_range_path = path.join(embedding_saving_folder, "shared_range_density.npy")
    if not path.exists(shared_range_path):

        # for each label, compute the embedding
        for label in unique_labels:
            embedding_path = path.join(embedding_saving_folder, f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_"
                                                                f"{n_umap_components}_{random_seed}.csv")
            if not path.exists(embedding_path):
                contacts = np.load(path.join(root_folder, data_folder, f"contact_{label}_50p.npy"))
                emb = reducer.transform(contacts)
                emb_df = pd.DataFrame(emb, columns=["UMAP_1", "UMAP_2"])
                emb_df.to_csv(embedding_path)
            else:
                emb_df = pd.read_csv(embedding_path)

            all_embeddings.append(emb_df)

        # pool the embeddings and compute the global limits for the graph
        pooled = pd.concat(all_embeddings)
        shared_range = (
            (pooled["UMAP_1"].min(), pooled["UMAP_1"].max()),
            (pooled["UMAP_2"].min(), pooled["UMAP_2"].max()),
        )
        np.save(shared_range_path, shared_range)

    else:
        shared_range = np.load(shared_range_path)

    # ------------------------------------------
    # perform clusterization for the Pancreas ND
    # ------------------------------------------
    labels = ["Pancreas_ND_exocrine", "Pancreas_ND_endocrine"]
    contacts = []
    embeddings = []
    for label in labels:
        contacts.append(np.load(path.join(root_folder, data_folder, f"contact_{label}_50p.npy")))
        embedding_path = path.join(embedding_saving_folder, f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_"
                                                            f"{n_umap_components}_{random_seed}.csv")
        embeddings.append(pd.read_csv(embedding_path))

    contacts = np.concatenate(contacts, axis=0)
    emb_df = pd.concat(embeddings)
    X = emb_df[["UMAP_1", "UMAP_2"]].to_numpy()

    min_cluster_size = int(len(emb_df)/100)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        cluster_selection_method="eom"
    )
    cluster_labels = clusterer.fit_predict(X)
    n_clusters = len(np.unique(cluster_labels))
    emb_df["cluster"] = cluster_labels
    # emb_df.to_csv(embedding_path, index=False)

    saving_path_cluster_graph = path.join(cluster_saving_folder,
                                          f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
                                          f"{random_seed}_cluster.png")
    saving_path_cluster_graph = path.join(cluster_saving_folder,
                                          f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
                                          f"{random_seed}_cluster.svg")
    plot_umap_by_cluster(saving_path_cluster_graph, emb_df, hue_col="cluster")

    # test 1 - plot in two separate graphs the density plot (left) and a scatter plot with an overlay of the clusters (right)
    saving_path_two_panel = path.join(
        cluster_saving_folder,
        f"embedding_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_density_vs_clusters.png"
    )
    plot_umap_density_vs_clusters(
        saving_path_two_panel,
        emb_df,
        cluster_col="cluster",
        xy_range=shared_range,  # important for consistent axes
        gridsize=55,
        cmap_density="YlOrBr",
        show_centroids=True
    )

    # test 2 - plot on the same graph A 2D histogram for the density and the contour of each cluster
    saving_path_one_panel = path.join(
        cluster_saving_folder,
        f"embedding_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_density_clusters_contour.svg"
    )
    plot_density_with_cluster_contours(
        saving_path=saving_path_one_panel,
        umap_df=emb_df,
        cluster_col="cluster",
        xy_range=shared_range,
        bins=300,
        smooth_sigma=1.2,
        contour_quantile=0.55,
        min_cluster_points=80
    )

    # ----------------------------------------------------------
    # compute for each cluster the average contact frequency map
    # ----------------------------------------------------------
    library = pd.read_csv(path.join("/home/jb/Desktop/Test_traces/2025_FOF_format/data", "barcode_list",
                                    "Pdx1LR_ND_mouse_pancreas_exocrine"))
    library["barcode_id"] += 1
    with open(
            "/home/jb/Repositories/lab_scripts/simulations/topic_decomposition/Analysis_revision_Messina_et_al/locus_pdx1_LR.json",
            'r') as f:
        locus_dict = json.load(f)
    font_dict = {'title': 20,
                 'legend': 17,
                 'tick_label': 15}
    line_separation = 0.04

    triangular_plot_path = path.join(cluster_saving_folder, f"Triangular_plots")
    makedirs(triangular_plot_path, exist_ok=True)

    avg_by_cluster = np.zeros((n_clusters-1, contacts.shape[1]))
    for n_cluster in np.unique(cluster_labels):
        if n_cluster == -1:
            continue
        avg_contacts = contacts[emb_df['cluster'] == n_cluster].mean(axis=0)
        avg_by_cluster[n_cluster, :] = avg_contacts

        fig = plt.figure(figsize=(6, 5))
        sns.heatmap(
            squareform(avg_contacts),
            cmap="RdBu_r",
            square=True,
            cbar_kws={"label": "Average contact frequency"}
        )
        plt.title(f"Average contact map – Cluster {n_cluster}")
        plt.xlabel("Locus")
        plt.ylabel("Locus")
        plt.tight_layout()

        saving_path_cluster_graph = path.join(cluster_saving_folder, f"Contact_frequency_map_{label}_cluster_{n_cluster}"
                                                                     f"_seed_{random_seed}.svg")
        plt.savefig(saving_path_cluster_graph)
        plt.close(fig)

        # plot the triangular topics
        filename = path.join(triangular_plot_path, f"Mean_topic_cluster_{n_cluster}.png")
        plot_pyramid_topic(n_cluster, squareform(avg_contacts), 0, library, locus_dict, filename,
                           font_dict,
                           line_separation)


    # ---------------------------
    # iterate over all the labels
    # ---------------------------
    for label in unique_labels:

        print(f"Analyzing data from {label}")

        # load the UMAP embedding
        embedding_path = path.join(embedding_saving_folder, f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_"
                                                            f"{n_umap_components}_{random_seed}.csv")
        emb_df = pd.read_csv(embedding_path)

        # compute the density map for the UMAP
        saving_path_density_graph = path.join(graph_saving_folder,
                                              f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
                                              f"{random_seed}_density.png")
        emb_density, xcenters, ycenters, xedges, yedges = compute_umap_histogram(emb_df, bins=30, xy_range=shared_range)
        plot_umap_density(saving_path_density_graph, emb_df, gridsize=100, levels=25, cmap="YlOrBr")
        # plot_hist_density(saving_path_density_graph, emb_density)

        # save embeddings and plots
        saving_path_graph = path.join(graph_saving_folder,
                                      f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
                                      f"{random_seed}.png")
        plot_umap(saving_path_graph, 1, emb_df, None)



