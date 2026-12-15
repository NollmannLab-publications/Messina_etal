#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to compare the decomposition for two distinct conditions (e.g. exocrine and beta cells for ND or
HFD)
modified 2025_09_09 : the data are now formatted and filtered in a dedicated script (Format_data_for_comparison.py)
based on the decomposition selected for the paper. The UMAP embeddings are also computed in a dedicated script
(Compute_UMAP_embeddings.py). The previous version of the code is still saved commented at the end of the script.
"""

from os import path, mkdir, makedirs
from matplotlib import use
from tqdm import tqdm
from scipy.spatial.distance import squareform
from scipy.stats import binned_statistic_2d
from scipy.ndimage import label
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
from simulations.topic_decomposition.Analysis_revision_Messina_et_al.Triangular_plot_topic import plot_pyramid_topic
import matplotlib.pyplot as plt
import argparse
import numpy as np
import seaborn as sns
import pandas as pd
import sys
import json
import math
import yaml
use('Agg')


def parse_arguments():
    """
    Parse arguments associated to the script
    @return: arguments
    """
    parser = argparse.ArgumentParser(description="Run analysis for Sahar's data")

    # Add arguments based on your provided list
    parser.add_argument("--param", type=str, required=True, help="Path to the parameter file")
    parser.add_argument("--overwrite", type=str, required=False, default=False, help="Path to the parameter file")

    # Parse arguments
    return parser.parse_args()


def parse_decomposition_string(s):
    """ convert csv data from string to numpy array
    @param s: (str) string array
    @return: (numpy array)
    """
    if isinstance(s, str):
        cleaned = s.replace('\n', ' ').replace('[', '').replace(']', '')
        return np.fromstring(cleaned, sep=' ')
    else:
        return s


# def sort_topics_by_representativity(n_topics, LDA_decomposition, min_weight=0.2):
#     """ Using the topic decomposition, sort the topic by their representativity.
#
#     @param min_weight: (float) minimum weight threshold above which the topic is considered relevant
#     @param n_topics: (int) number of topics output by the LDA analysis
#     @param LDA_decomposition: (np.array) topic decomposition for each cell - indicates the weight associated to each
#     topic for the decomposition
#     @return: topic_frequency (np.array) : frequency of finding each topic within the data (after sorting)
#              topic_idx (np.array) : indices used to sort the topics by representativity
#     """
#     topic_representation = [len(LDA_decomposition[LDA_decomposition[:, n] > min_weight, n])
#                             for n in range(n_topics)]
#     topic_representation = np.array(topic_representation)
#     topic_idx = np.argsort(topic_representation)[::-1]
#     topic_frequency = topic_representation / LDA_decomposition.shape[0]
#
#     return topic_frequency, topic_idx
#
#
# def plot_topics(topics, n_topics, rep, colormap="coolwarm", saving_filename=None):
#     """ Based on the topics computed by LDA, reformat them as 2D maps and display all of them as an array of subplots
#
#     @param rep: (numpy array) list the representativity for all topics
#     @param n_topics: (int) number of topics used for the decomposition
#     @param saving_filename: (str) indicate the complete path where to save the plot. If None, the plot is simply
#     displayed.
#     @param colormap: (str) indicate the colormap to be used for display
#     @param topics: (numpy array) 2D array containing all the topics output by the LDA
#     """
#     plot_array = np.ceil(np.sqrt(n_topics)).astype('int')
#     fig, axs = plt.subplots(plot_array, plot_array, figsize=(15, 10))
#
#     if n_topics == 1:
#         axs = [axs]
#
#     for n_plot in tqdm(range(n_topics), desc="plotting topics..."):
#         if n_topics > 1:
#             idx = np.unravel_index(n_plot, (plot_array, plot_array))
#         else:
#             idx = 0
#
#         if topics.ndim == 2:
#             topic = squareform(topics[n_plot, :])
#         else:
#             topic = topics[n_plot, :]
#         topic = np.nan_to_num(topic, nan=0)
#
#         sns.heatmap(topic, cmap=colormap, ax=axs[idx])
#         axs[idx].get_xaxis().set_visible(False)
#         axs[idx].get_yaxis().set_visible(True)
#         axs[idx].set_aspect('equal')
#         if rep is not None:
#             axs[idx].set_title(f'{n_plot}: {np.around(rep[n_plot] * 100, decimals=1)}%')
#         else:
#             axs[idx].set_title(f'{n_plot}')
#
#     while n_plot < plot_array * plot_array - 1:
#         n_plot += 1
#         idx = np.unravel_index(n_plot, (plot_array, plot_array))
#         fig.delaxes(axs[idx[0]][idx[1]])
#
#     if saving_filename is not None:
#         plt.savefig(saving_filename, dpi=200, bbox_inches='tight')
#         plt.close(fig)
#     else:
#         plt.show()


def plot_clustered_umap(df, cluster_column, selected_cell_type, saving_path):
    """
    Plot the full UMAP in grey, overlaying colored clusters for a specific cell type,
    and label each cluster with its ID.

    @param df: (DataFrame) the full UMAP dataframe
    @param cluster_column: (str) name of the column with cluster labels (e.g. "Cluster_id_beta")
    @param selected_cell_type: (str) cell type name, used for title and saving
    @param saving_path: (str) full path to save the figure
    """
    plt.figure(figsize=(8, 6))

    # Plot background in light grey
    sns.scatterplot(
        data=df,
        x="UMAP_1", y="UMAP_2",
        color="lightgrey",
        alpha=0.4,
        s=5,
        edgecolor=None
    )

    # Filter and plot clusters
    df_clusters = df[df[cluster_column] > 0].copy()
    n_clusters = df_clusters[cluster_column].nunique()

    # Color palette
    palette = sns.color_palette("tab20", n_colors=n_clusters) if n_clusters <= 20 else sns.color_palette("husl", n_colors=n_clusters)

    sns.scatterplot(
        data=df_clusters.loc[df_clusters["Cell_type"] == selected_cell_type],
        x="UMAP_1", y="UMAP_2",
        hue=cluster_column,
        palette=palette,
        s=5,
        alpha=0.8,
        legend=False
    )

    # Add cluster number labels at centroids
    centroids = df_clusters.groupby(cluster_column)[["UMAP_1", "UMAP_2"]].mean().reset_index()
    for _, row in centroids.iterrows():
        plt.text(
            row["UMAP_1"], row["UMAP_2"],
            str(int(row[cluster_column])),
            fontsize=9,
            weight='bold',
            color='black',
            ha='center',
            va='center',
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3', alpha=0.6)
        )

    plt.title(f"{selected_cell_type.capitalize()}-specific Clusters on UMAP")
    plt.gca().set_aspect("equal", "box")
    plt.tight_layout()
    plt.savefig(saving_path, dpi=150)
    plt.close()


def plot_umaps(saving_path, n_topics, umap_coordinates, umap_coordinates_pure):
    """ Plot the umaps to represent the topic decomposition & the pure topics for each cell-type

    @param saving_path: (str) path indicating where to save the figure
    @param n_topics: (int) number of topics used for the decomposition
    @param umap_coordinates: (dataframe) embedding of the decomposition
    @param umap_coordinates_pure: (dataframe) embedding of the pure topics
    @return:
    """
    palette = sns.color_palette("tab20", n_colors=n_topics) if n_topics <= 20 else (
        sns.color_palette("hls", n_colors=n_topics))

    cell_types = umap_coordinates['Cell_type'].drop_duplicates()
    fig, axs = plt.subplots(1, 2, figsize=(10, 8))
    for cell_type, ax in zip(cell_types, axs):

        selected_data = umap_coordinates.loc[umap_coordinates["Cell_type"] == cell_type]
        n_data = len(selected_data)

        sns.scatterplot(
            data=selected_data,
            x="UMAP_1", y="UMAP_2",
            hue="best_topic_idx",
            palette=palette,
            s=10,
            alpha=0.7,
            edgecolor='none',
            legend=False,
            ax=ax
        )

        if umap_coordinates_pure is not None:
            sns.scatterplot(
                data=umap_coordinates_pure,
                x="UMAP_1", y="UMAP_2",
                hue="best_topic_idx",
                palette=palette,
                s=100,
                marker="*",
                alpha=0.7,
                edgecolor='black',
                legend=False,
                ax=ax
            )

            for _, row in umap_coordinates_pure.iterrows():
                ax.text(
                    row["UMAP_1"] + 0.2,  # slight x offset so text doesn't overlap star
                    row["UMAP_2"],
                    str(int(row["best_topic_idx"])),
                    fontsize=8,
                    weight='bold',
                    ha='left',
                    va='center'
                )

        ax.set_aspect('equal', 'box')
        ax.set_title(f"UMAP {cell_type} - {n_data} selected maps")

#    plt.legend(title="Top Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(saving_path, dpi=200)


def cluster_density(df, type_case, all_types):
    """ Using the density ratio map, select the cell type and cluster the bins together

    @param df: (pd dataframe) contains the UMAP coordinates for each cell type and the associated value for the ratio &
    position in the 2D mesh used for the histogram
    @param type_case: (str) indicate the cell type selected
    @param all_types: (list) indicate all the cell types compared for this analysis
    @return: (pd dataframe) same than input after adding for each point to which cluster it was assigned
    """
    # select the data that are predominant based on the cell type - since the density map is built using the ratio of
    # the 2D histograms of type 1 over type 2,
    if type_case == all_types[0]:
        df_subset = df.loc[df["mean_log_ratio"] > 0]
    else:
        df_subset = df.loc[df["mean_log_ratio"] < 0]

    # redefine the mesh used for the 2D histogram
    x_coords = np.sort(df["mesh_X"].unique())
    y_coords = np.sort(df["mesh_Y"].unique())
    grid = np.zeros((len(x_coords), len(y_coords)), dtype=int)
    mean_ratio = np.zeros((len(x_coords), len(y_coords)), dtype=float)
    for _, row in df_subset.iterrows():
        grid[row["mesh_X"], row["mesh_Y"]] = 1
        mean_ratio[row["mesh_X"], row["mesh_Y"]] = np.absolute(row["mean_log_ratio"])

    structure = np.array([[0, 1, 0],
                          [1, 1, 1],
                          [0, 1, 0]])
    labeled_grid, num_clusters = label(grid, structure=structure)

    # remove isolated clusters
    for n in range(1, num_clusters):
        if np.sum(labeled_grid == n) <= 1:
            labeled_grid[labeled_grid == n] = 0

    # save the results in the dataframe and reorganize the clusters based on the number of data points they contain
    initial_labels = labeled_grid[df["mesh_X"], df["mesh_Y"]]
    df[f"Cluster_id_{type_case}"] = initial_labels
    counts = df[df[f"Cluster_id_{type_case}"] > 0][f"Cluster_id_{type_case}"].value_counts()
    sorted_labels = {old: new for new, old in enumerate(counts.index, start=1)}
    df[f"Cluster_id_{type_case}"] = df[f"Cluster_id_{type_case}"].map(sorted_labels).fillna(0).astype(int)

    return df


def multi_shift_umap_density(saving_path, umap_coordinates, cell_types, grid_size=15, fine_grid_size=30,
                             ratio_threshold=0.15,
                             n_bootstraps=50,
                             shifts=[(0, 0)]):
    """
    Compare two UMAP projections using multiple shifted grids.
    Interpolates log-ratio maps onto a common fine grid and averages them.
    @param: saving_path (str): indicate the path where to save the figure
    @param: umap_coordinates (pd dataframe): all the umap coordinates data for each cell type
    @param: cell_types (list): indicate the two different cell types used for the analysis
    @param: grid_size (int): indicate the binning of the mesh
    @param: fine_grid_size (int): indicate the binning for the interpolated mesh
    @param: ratio_threshold (float): indicate the minimum ratio below which the bins are not taken into account
    @param: n_bootstraps (int): indicate the number of bootstrapping that will be run
    @return: log_ratios and the coordinates of the bins (x, y)
    """
    # define the main parameters of the grid for the 2D mesh: the x/y limits and the bin size (dx/dy) based on the
    # parameter grid size
    umap1_all = umap_coordinates[umap_coordinates["Cell_type"] == cell_types[0]]
    umap2_all = umap_coordinates[umap_coordinates["Cell_type"] == cell_types[1]]

    x_all = np.concatenate([umap1_all["UMAP_1"].values, umap2_all["UMAP_1"].values])
    y_all = np.concatenate([umap1_all["UMAP_2"].values, umap2_all["UMAP_2"].values])
    xmin, xmax = np.min(x_all), np.max(x_all)
    ymin, ymax = np.min(y_all), np.max(y_all)

    dx = (xmax - xmin) / grid_size
    dy = (ymax - ymin) / grid_size

    mean_maps = []
    std_maps = []
    filtered_mean_maps = []

    # In order to have a better resolution on the grid, different shifts are applied to the mesh (based on the values
    # indicated in the parameter shift). This method lead to better results than simply increasing the grid_size value
    # since it allows to keep a large number of data for each bin.
    for shift_x, shift_y in shifts:
        x_edges = np.linspace(xmin + shift_x * dx, xmax + shift_x * dx, grid_size + 1)
        y_edges = np.linspace(ymin + shift_y * dy, ymax + shift_y * dy, grid_size + 1)

        # perform bootstrapping and statistical test to determine whether the difference of densities between the two
        # cell types are significant (meaning whether the log_ratio is significantly different from 0)
        log_ratios = histogram_bootstrapping(n_bootstraps, umap1_all, umap2_all, x_edges, y_edges)
        mean_log_ratio = np.mean(log_ratios, axis=0)
        std_log_ratio = np.std(log_ratios, axis=0)
        mean_log_ratio[(std_log_ratio > 1) | (mean_log_ratio > 1)] = 0

        # Mask unreliable values
        # # mean_log_ratio[(np.abs(mean_log_ratio) < std_log_ratio) | (np.abs(mean_log_ratio) < min_ratio)] = 0
        # mean_log_ratio[(np.abs(mean_log_ratio) < std_log_ratio)] = 0
        # mean_log_ratio[(std_log_ratio > 1) | (mean_log_ratio > 1)] = 0
        filtered_mean_log_ratio = np.mean(log_ratios, axis=0)
        prob_pos = (log_ratios > min_ratio).mean(axis=0)
        prob_neg = (log_ratios < - min_ratio).mean(axis=0)
        filtered_mean_log_ratio[(prob_pos < 0.95) & (prob_neg < 0.95)] = 0
        filtered_mean_log_ratio[(std_log_ratio > 1) | (mean_log_ratio > 1)] = 0

        # Convert to bin center coordinates
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        xx, yy = np.meshgrid(x_centers, y_centers, indexing='ij')

        # Flatten for interpolation
        coords = np.vstack([xx.ravel(), yy.ravel()]).T
        mean_maps.append((coords, mean_log_ratio.ravel()))
        std_maps.append((coords, std_log_ratio.ravel()))
        filtered_mean_maps.append((coords, filtered_mean_log_ratio.ravel()))

    # Define common fine grid
    x_fine = np.linspace(xmin, xmax, fine_grid_size)
    y_fine = np.linspace(ymin, ymax, fine_grid_size)
    xx_fine, yy_fine = np.meshgrid(x_fine, y_fine, indexing='ij')
    fine_coords = np.vstack([xx_fine.ravel(), yy_fine.ravel()]).T

    # Interpolate and stack
    mean_combined = histogram_interpolation(mean_maps, fine_coords, fine_grid_size)
    std_combined = histogram_interpolation(std_maps, fine_coords, fine_grid_size)
    # filtered_mean_combined = histogram_interpolation(filtered_mean_maps, fine_coords, fine_grid_size)

    # Plot the result using your existing function
    plot_umaps_density(saving_path, x_fine, y_fine, mean_combined, std_combined, ratio_threshold, cell_types)

    # Apply filtering step to the mean histogram map
    mean_combined[(np.absolute(mean_combined) < std_combined) | (np.absolute(mean_combined) < ratio_threshold)] = 0

    # Assign per-point values to UMAP coordinates (optional)
    x_indices = np.digitize(umap_coordinates["UMAP_1"].values, bins=x_fine) - 1
    y_indices = np.digitize(umap_coordinates["UMAP_2"].values, bins=y_fine) - 1
    x_indices = np.clip(x_indices, 0, fine_grid_size - 1)
    y_indices = np.clip(y_indices, 0, fine_grid_size - 1)

    umap_coordinates["mesh_X"] = x_indices
    umap_coordinates["mesh_Y"] = y_indices
    umap_coordinates["mean_log_ratio"] = mean_combined[x_indices, y_indices]
    umap_coordinates["std_log_ratio"] = std_combined[x_indices, y_indices]

    return umap_coordinates, x_fine, y_fine


def histogram_interpolation(maps, fine_coords, fine_grid_size):
    """ Perform interpolation of the histogram.

    @param maps: (numpy array) arrays to combine for the interpolation
    @param fine_coords: (numpy array) coordinates of the interpolated mesh
    @param fine_grid_size: (int) indicate the number of bins for the fine grid
    @return: interpolated maps for the fine grid
    """
    interp_mean = np.stack([
        griddata(coords, values, fine_coords, method='linear', fill_value=0).reshape(fine_grid_size, fine_grid_size)
        for coords, values in maps
    ])
    combined = np.mean(interp_mean, axis=0)
    return combined


def histogram_bootstrapping(n_bootstraps, umap1_all, umap2_all, x_edges, y_edges):
    """ Perform bootstrapping for the UMAP density 2D histogram and check if the data are significant or not

    @param n_bootstraps: (int) indicate the number of bootstrapping that will be run
    @param umap1_all: (dataframe) UMAP coordinates for cell type 1
    @param umap2_all: (dataframe) UMAP coordinates for cell type 2
    @param x_edges: (numpy array) indicate the x coordinates for the mesh
    @param y_edges: (numpy array) indicate the y coordinates for the mesh
    @return: all the log-ration computed for each bootstrap
    """
    epsilon = 1e-10
    log_ratios = []

    # Compute the multiple histograms of the UMAP density using bootstrapping
    for i in tqdm(range(n_bootstraps)):
        umap1 = umap1_all.sample(frac=0.5, replace=False, random_state=i)
        umap2 = umap2_all.sample(frac=0.5, replace=False, random_state=i)

        x1, y1 = umap1["UMAP_1"].values, umap1["UMAP_2"].values
        x2, y2 = umap2["UMAP_1"].values, umap2["UMAP_2"].values

        hist1, _, _, _ = binned_statistic_2d(x1, y1, None, statistic='count', bins=[x_edges, y_edges])
        hist2, _, _, _ = binned_statistic_2d(x2, y2, None, statistic='count', bins=[x_edges, y_edges])

        hist1 = hist1 / hist1.sum()
        hist2 = hist2 / hist2.sum()

        ratio = (hist1 + epsilon) / (hist2 + epsilon)
        log_ratio = np.log10(ratio)
        log_ratios.append(log_ratio)

    return np.stack(log_ratios)


def plot_umaps_density(saving_path, x_edges, y_edges, mean_log_ratio, std_log_ratio, ratio_threshold, cell_types):
    """ Plot the density 2D histogram based on the UMAP distribution for the two different cell types.

    @param saving_path: (str) indicate the complete path where to save the figure
    @param x_edges: (numpy array) indicate the x-coordinates of the mesh used for the interpolated 2D histogram
    @param y_edges: (numpy array) indicate the y-coordinates of the mesh used for the interpolated 2D histogram
    @param mean_log_ratio: (numpy array) 2D histogram of the mean density
    @param std_log_ratio: (numpy array) 2D histogram of the std density
    @param ratio_threshold: (float) minimum density ration below which the data are not taken into account
    @param cell_types: (list) indicate the two cell types used for the analysis
    """

    # Plot heatmaps for the mean and std of log-ratio
    fig, axs = plt.subplots(1, 3, figsize=(12, 6))

    divider1 = make_axes_locatable(axs[0])
    vmax = np.max(np.absolute(mean_log_ratio))
    cax1 = divider1.append_axes("right", size="5%", pad=0.05)
    mesh1 = axs[0].pcolormesh(x_edges, y_edges, mean_log_ratio.T, cmap='bwr', shading='auto', vmin=-vmax, vmax=vmax)
    # mesh = ax.pcolormesh(x_edges, y_edges, ratio.T, cmap='bwr', shading='auto', vmin=-2, vmax=2)
    plt.colorbar(mesh1, cax=cax1, label=f'mean log10({cell_types[0]} / {cell_types[1]})')
    axs[0].set_title(f"UMAP Mean Density Ratio ({cell_types[0]} / {cell_types[1]})")
    axs[0].set_xlabel("UMAP_1")
    axs[0].set_ylabel("UMAP_2")
    axs[0].set_aspect('equal', 'box')

    divider2 = make_axes_locatable(axs[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.05)
    mesh2 = axs[1].pcolormesh(x_edges, y_edges, std_log_ratio.T, cmap='bwr', shading='auto', vmin=0, vmax=1.5)
    # mesh = ax.pcolormesh(x_edges, y_edges, ratio.T, cmap='bwr', shading='auto', vmin=-2, vmax=2)
    plt.colorbar(mesh2, cax=cax2, label=f'std log10({cell_types[0]} / {cell_types[1]})')
    axs[1].set_title(f"UMAP Std Density Ratio ({cell_types[0]} / {cell_types[1]})")
    axs[1].set_xlabel("UMAP_1")
    axs[1].set_ylabel("UMAP_2")
    axs[1].set_aspect('equal', 'box')

    filter_map = mean_log_ratio.copy()
    filter_map[(np.absolute(mean_log_ratio) < std_log_ratio) | (np.absolute(mean_log_ratio) < ratio_threshold)] = 0
    # filter_map[(std_log_ratio > 1) | (mean_log_ratio > 1)] = 0
    # filter_map[(std_log_ratio > 0.5) | (mean_log_ratio > 1)] = 0
    max_scale = np.max(np.absolute(filter_map))

    divider3 = make_axes_locatable(axs[2])
    cax3 = divider3.append_axes("right", size="5%", pad=0.05)
    mesh3 = axs[2].pcolormesh(x_edges, y_edges, filter_map.T, cmap='bwr', shading='auto',
                              vmin=-max_scale, vmax=max_scale)
    # mesh = ax.pcolormesh(x_edges, y_edges, ratio.T, cmap='bwr', shading='auto', vmin=-2, vmax=2)
    plt.colorbar(mesh3, cax=cax3, label=f'mean log10({cell_types[0]} / {cell_types[1]})')
    axs[2].set_title(f"UMAP Mean > Std ({cell_types[0]} / {cell_types[1]})")
    axs[2].set_xlabel("UMAP_1")
    axs[2].set_ylabel("UMAP_2")
    axs[2].set_aspect('equal', 'box')

    plt.tight_layout()
    plt.savefig(saving_path, dpi=150)
    plt.close()


def compute_mean_contact_maps(cluster_ids, df, selected_cell_type, cell_labels):
    """ For each custer, compute the average contact maps by pooling all the single contact map found within the
    clusters (for each cell type)
    @param cluster_ids: (list) list of the cluster ids found for a specific cell type
    @param df: (pd dataframe) UMAP embedding and associated clusters computed based on the density ratio
    @param selected_cell_type: (str) indicate the cell type being processed
    @param cell_labels: (list) indicate all the cell types
    @return: results (list of tuples) contains the mean contact maps computed for each cell types
             av_maps (list) list of all the average maps computed for all cell types
             av_fractions (list) list of fractions of data associated to each cluster, independently of cell type.
    """
    # --- Compute all cluster maps and percentages first ---
    results_per_cell_type = []  # list of (cluster_id, cell_type, mean_map, percent)
    for cluster_id in cluster_ids:
        for cell_type_label in cell_labels:
            rows = df[(df["Cell_type"] == cell_type_label) &
                      (df[f"Cluster_id_{selected_cell_type}"] == cluster_id)]
            contact_maps = rows["Contacts"]
            if len(contact_maps) > 0:
                parsed = [parse_decomposition_string(row) for row in contact_maps]
                av_map = np.mean(parsed, axis=0)
                percent = 100 * len(parsed) / len(df[df["Cell_type"] == cell_type_label])
                n_maps = len(parsed)
            else:
                av_map = None
                percent = 0.0
                n_maps = 0
            results_per_cell_type.append((cluster_id, cell_type_label, av_map, percent, n_maps))

    # --- Also create pooled maps ---
    results = []
    for cluster_id in cluster_ids:
        all_rows = df[df[f"Cluster_id_{selected_cell_type}"] == cluster_id]["Contacts"]
        parsed = [parse_decomposition_string(row) for row in all_rows]
        pooled_mean_map = np.mean(parsed, axis=0)
        fraction = len(parsed) / len(df)
        results.append((pooled_mean_map, fraction, len(parsed)))

    return results_per_cell_type, results


def plot_mean_contact_maps_clusters(n_clusters, results, selected_cell_type, saving_folder):
    """ For each cluster, plot the mean contact map for the two cell populations with its associated fraction.

    @param n_clusters: (int) number of clusters
    @param results: (list of tuples) contains for each cell type and each cluster the mean contact map and fraction
    @param selected_cell_type: (str) indicate the selected cell type
    @param saving_folder: (str) indicate the folder where the data will be saved
    """
    n_panels = n_clusters * 2
    n_cols = min(4, 2 * n_clusters)  # max 4 columns
    n_rows = math.ceil(n_panels / n_cols)

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axs = axs.flatten()

    for i, (cluster_id, cell_type_label, mean_map, percent, n_data) in enumerate(results):
        ax = axs[i]
        if mean_map is not None:
            sns.heatmap(squareform(mean_map), cmap="coolwarm", ax=ax, cbar=False)
            ax.set_title(f"Cluster {cluster_id} ({cell_type_label})\n"
                         f"{percent:.1f}% - n_maps={n_data}", fontsize=15)
        else:
            ax.set_title(f"Cluster {cluster_id} ({cell_type_label})\n0% - n_maps=0", fontsize=15)
        ax.axis("off")

    # Turn off any remaining unused axes
    for j in range(i + 1, len(axs)):
        axs[j].axis("off")

    plt.tight_layout()
    plt.savefig(saving_folder, dpi=200)
    plt.close(fig)


def plot_single_contact_maps(df, cluster_list, selected_cell_type, saving_folder, n_sc_maps=1):
    """ Plot single cell contact maps examples for each clusters

    @param df: (pandas dataframe) UMAP embedding and associated clusters computed based on the density ratio
    @param cluster_list: (list) indicate which clusters have been selected
    @param selected_cell_type: (str) indicate the cell type being processed
    @param saving_folder: (str) indicate where to save the plot
    @param n_sc_maps: (int) indicate the number of single-cell maps to plot
    """
    for cluster_id in tqdm(cluster_list):
        rows = df[(df["Cell_type"] == selected_cell_type) & (df[f"Cluster_id_{selected_cell_type}"] == cluster_id)]

        if len(rows) == 0:
            continue

        contact_maps = rows["Contacts"]
        pwd_maps = rows["pwd"]

        # Select subset
        if len(rows) > n_sc_maps:
            idx_selected = np.random.choice(len(rows), size=n_sc_maps, replace=False)
            idx_selected = np.sort(idx_selected)
        else:
            n_sc_maps = len(rows)
            idx_selected = np.arange(len(rows))

        # Parse maps
        contact_parsed = np.vstack([parse_decomposition_string(row) for row in contact_maps])
        contact_parsed = contact_parsed[idx_selected, :]
        pwd_parsed = np.vstack([parse_decomposition_string(row) for row in pwd_maps])
        pwd_parsed = pwd_parsed[idx_selected, :]

        # Compute global vmin and vmax for PWD maps
        #all_pwd_matrices = [squareform(pwd_parsed[i]) for i in range(n_sc_maps)]
        # pwd_min = min(np.nanmin(mat) for mat in all_pwd_matrices)
        # pwd_max = max(np.nanmax(mat) for mat in all_pwd_matrices)
        pwd_min = 0
        pwd_max = 1000

        # Grid size for plotting
        n_cols = int(np.ceil(np.sqrt(n_sc_maps)))
        n_rows = int(np.ceil(n_sc_maps / n_cols))

        # --- Contact Maps ---
        fig_c, axs_c = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        axs_c = np.array(axs_c).reshape(-1)

        for i in range(n_sc_maps):
            if i==0:
                sns.heatmap(squareform(contact_parsed[i]), ax=axs_c[i], cmap="coolwarm", cbar=True)
            else:
                sns.heatmap(squareform(contact_parsed[i]), ax=axs_c[i], cmap="coolwarm", cbar=False)
            axs_c[i].set_title(f"Contact Map {idx_selected[i]}", fontsize=20)
            axs_c[i].axis("off")

        for j in range(n_sc_maps, len(axs_c)):
            axs_c[j].axis("off")

        plt.suptitle(f"{selected_cell_type} Cluster {cluster_id} - Contact Maps", fontsize=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(path.join(saving_folder, f"cluster_{cluster_id}_{selected_cell_type}_contacts.png"), dpi=300)
        plt.close(fig_c)

        # --- PWD Maps ---
        fig_p, axs_p = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        axs_p = np.array(axs_p).reshape(-1)

        for i in range(n_sc_maps):
            if i == 0:
                sns.heatmap(squareform(pwd_parsed[i]), ax=axs_p[i], cmap="nipy_spectral", cbar=True,
                            vmin=pwd_min, vmax=pwd_max)
            else:
                sns.heatmap(squareform(pwd_parsed[i]), ax=axs_p[i], cmap="nipy_spectral", cbar=False,
                            vmin=pwd_min, vmax=pwd_max)
            axs_p[i].set_title(f"PWD Map {idx_selected[i]}")
            axs_p[i].axis("off")

        for j in range(n_sc_maps, len(axs_p)):
            axs_p[j].axis("off")

        plt.suptitle(f"{selected_cell_type} Cluster {cluster_id} - PWD Maps", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(path.join(saving_folder, f"cluster_{cluster_id}_{selected_cell_type}_pwds.png"), dpi=300)
        plt.close(fig_p)


if __name__ == "__main__":

    # -----------------------------
    # Parse command-line arguments
    # -----------------------------
    args = parse_arguments()
    configuration_path = args.param
    with open(configuration_path, "r") as configuration_file:
        param = yaml.load(configuration_file, Loader=yaml.FullLoader)

    # -----------------------------
    # Load user-provided parameters
    # -----------------------------
    root_folder = param['root_folder']
    conditions_dict = param['conditions_dict']
    library_dataset = param['library_dataset']
    dest_folder = param['dest_folder']

    selected_decomposition = param['selected_decomposition']
    locus_description_file = param['locus_description_file']

    # umap parameters
    umap_folder = param['umap_folder']
    umap_embeddings_folder = param['umap_embeddings_folder']
    min_dist = param['min_dist']
    metric = param['metric']
    n_neighbors = param['n_neighbors']
    n_umap_components = param['n_umap_components']
    random_seed = param["random_seed"]

    # parameters for the 2D histogram
    gridsize = param['gridsize']
    min_ratio = param['min_ratio']
    n_bootstrapping = param['n_bootstrapping']
    # shift_list = [(0, 0), (0.25, 0), (0.5, 0), (0, 0.25), (0, 0.5), (0.25, 0.25), (0.5, 0.5), (0.25, 0.5), (0.5, 0.25)]
    shift_list = [(0, 0), (-0.25, 0), (0.25, 0), (-0.5, 0), (0.5, 0),
                  (0, 0.25), (-0.25, 0.25), (0.25, 0.25), (-0.5, 0.25), (0.5, 0.25),
                  (0, -0.25), (-0.25, -0.25), (0.25, -0.25), (-0.5, -0.25), (0.5, -0.25),
                  (0, 0.5), (-0.25, 0.5), (0.25, 0.5), (-0.5, 0.5), (0.5, 0.5),
                  (0, -0.5), (-0.25, -0.5), (0.25, -0.5), (-0.5, -0.5), (0.5, -0.5)]

    # parameters for the triangular plots
    library = pd.read_csv(path.join(root_folder, "data", "barcode_list", library_dataset))
    library["barcode_id"] += 1
    with open(locus_description_file, 'r') as f:
        locus_dict = json.load(f)
    font_dict = {'title': 20,
                 'legend': 17,
                 'tick_label': 15}
    line_separation = 0.04

    # ---------------------------------------------------------------------------------------------------------
    # If the destination folder already exists, check the parameters are the same. Else the analysis is stopped
    # ---------------------------------------------------------------------------------------------------------
    dest_folder = path.join(root_folder, "training", dest_folder,
                            f"Analysis_w_umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}")
    if path.exists(dest_folder):
        with open(path.join(dest_folder, "parameters.yml"), "r") as configuration_file:
            old_param = yaml.load(configuration_file, Loader=yaml.FullLoader)
            param_cmp = param.pop('gridsize', None)
            old_param_cmp = old_param.pop('gridsize', None)
        if param != old_param:
            print(f"A previous analysis was found with different parameters. The analysis was aborted!")
            sys.exit()

    # ----------------------------------------------------------
    # create folders for saving the data and save the parameters
    # ----------------------------------------------------------
    makedirs(dest_folder, exist_ok=True)
    with open(path.join(dest_folder, 'parameters.yml'), 'w') as outfile:
        yaml.dump(param, outfile, default_flow_style=False)

    results_folder = path.join(root_folder, "training", dest_folder, f"results_{gridsize}")
    makedirs(results_folder, exist_ok=True)

    # -------------
    # Load the data
    # --------------
    decomposition_1_path = path.join(root_folder, "training", selected_decomposition,
                                     f"decomposition_{conditions_dict['condition_1_data']}_50p.npy")
    decomposition_2_path = path.join(root_folder, "training", selected_decomposition,
                                     f"decomposition_{conditions_dict['condition_2_data']}_50p.npy")
    CFMs_path = path.join(root_folder, "training", selected_decomposition, "sorted_components.npy")
    representativity_path = path.join(root_folder, "training", selected_decomposition, "sorted_representativity.npy")

    if path.exists(decomposition_1_path) and path.exists(decomposition_2_path) and path.exists(CFMs_path):
        components = np.load(CFMs_path)
        n_components, n_words = components.shape
        representativity = np.load(representativity_path)
        decomposition_1 = np.load(decomposition_1_path)
        decomposition_2 = np.load(decomposition_2_path)
        bc_efficiency_1 = np.load(path.join(root_folder, "training", selected_decomposition,
                                            f"efficiency_{conditions_dict['condition_1_data']}_50p.npy"))
        bc_efficiency_2 = np.load(path.join(root_folder, "training", selected_decomposition,
                                            f"efficiency_{conditions_dict['condition_2_data']}_50p.npy"))
        contact_1 = np.load(path.join(root_folder, "training", selected_decomposition,
                                      f"contact_{conditions_dict['condition_1_data']}_50p.npy"))
        contact_2 = np.load(path.join(root_folder, "training", selected_decomposition,
                                      f"contact_{conditions_dict['condition_2_data']}_50p.npy"))
        decomposition_all = np.concatenate((decomposition_1, decomposition_2), axis=0)
    else:
        print("The analysis is aborted - the reference data were not found!")
        sys.exit()

    # -------------
    # Load the UMAP
    # -------------
    # embedding_filename = f"umap_embedding_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
    # embedding_path = path.join(dest_folder, embedding_filename)

    umap_filename = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.joblib"
    umap_filepath = path.join(root_folder, "training", umap_folder, umap_filename)
    embedding_filepath = path.join(root_folder, "training", umap_embeddings_folder,
                                   f"embeddings_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}")
    if path.exists(umap_filepath) and path.exists(embedding_filepath):
        df_name_1 = (f"embedding_{conditions_dict['condition_1_data']}_{metric}_{min_dist}_{n_neighbors}_"
                     f"{n_umap_components}_{random_seed}.csv")
        df_1 = pd.read_csv(path.join(embedding_filepath, df_name_1))
        df_1["Cell_type"] = conditions_dict['condition_1_tag']
        df_1["Contacts"] = [row for row in contact_1]

        df_name_2 = (f"embedding_{conditions_dict['condition_2_data']}_{metric}_{min_dist}_{n_neighbors}_"
                     f"{n_umap_components}_{random_seed}.csv")
        df_2 = pd.read_csv(path.join(embedding_filepath, df_name_2))
        df_2["Cell_type"] = conditions_dict['condition_2_tag']
        df_2["Contacts"] = [row for row in contact_2]

        df_pure_name = f"embedding_pure_topics_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
        df_pure = pd.read_csv(path.join(embedding_filepath, df_pure_name))

        df_comparison = pd.concat([df_1, df_2], ignore_index=True)
    else:
        print("The analysis is aborted - the UMAP embedding data were not found!")
        sys.exit()

    # plot the UMAP with the positions of the pure topics
    figname = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.png"
    fig_path = path.join(dest_folder, figname)
    plot_umaps(fig_path, n_components, df_comparison, df_pure)

    figname = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.svg"
    fig_path = path.join(dest_folder, figname)
    plot_umaps(fig_path, n_components, df_comparison, df_pure)

    # --------------------------------------------
    # Compare the two cell-types based on the UMAP
    # --------------------------------------------

    # retrieve the cell types used for the analysis
    cell_type_labels = df_comparison["Cell_type"].drop_duplicates().tolist()

    # compute the difference of density for each cell type and save the updated dataframe
    embedding_analyzed_path = path.join(results_folder, f"umap_embedding_{metric}_{min_dist}_{n_neighbors}_"
                                                        f"{n_umap_components}_{random_seed}_{gridsize}.csv")
    grid_path = path.join(results_folder, f"grid_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}.npy")
    if not path.exists(embedding_analyzed_path):
        figname = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_density.svg"
        fig_path = path.join(results_folder, figname)
        df_comparison, x_grid, y_grid = multi_shift_umap_density(fig_path, df_comparison, cell_type_labels,
                                                                 grid_size=gridsize,
                                                                 fine_grid_size=2*gridsize,
                                                                 ratio_threshold=min_ratio,
                                                                 n_bootstraps=n_bootstrapping,
                                                                 shifts=shift_list)

        df_comparison[['UMAP_1', 'UMAP_2', 'best_topic_idx', 'Cell_type', 'Contacts',
                       'mesh_X', 'mesh_Y', 'mean_log_ratio', 'std_log_ratio']].to_csv(embedding_analyzed_path,
                                                                                      index=False)
        grid_concatenated = np.vstack((x_grid, y_grid))
        np.save(grid_path, grid_concatenated)
    else:
        df_comparison = pd.read_csv(embedding_analyzed_path)
        grid_concatenated = np.load(grid_path)
        x_grid = grid_concatenated[0, :]
        y_grid = grid_concatenated[1, :]

    # Get bin edges from UMAP projection (assumes known x_edges, y_edges)
    x_centers = 0.5 * (x_grid[:-1] + x_grid[1:])
    y_centers = 0.5 * (y_grid[:-1] + y_grid[1:])

    # analyse the clusters either enriched for any of the two cell-types
    for cell_type in cell_type_labels:

        # perform clusterization based on cell type
        df_comparison = cluster_density(df_comparison, cell_type, cell_type_labels)

        # Replot UMAP showing the selected clusters for each cell-type
        plot_clustered_umap(df_comparison, f"Cluster_id_{cell_type}", cell_type,
                            path.join(results_folder, f"Overlay_clusters_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_{cell_type}.png"))
        plot_clustered_umap(df_comparison, f"Cluster_id_{cell_type}", cell_type,
                            path.join(results_folder,
                                      f"Overlay_clusters_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_{cell_type}.svg"))

        # plot the selected_clusters
        df_filtered = df_comparison[df_comparison[f"Cluster_id_{cell_type}"] != 0]
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df_filtered, x="UMAP_1", y="UMAP_2", hue=f"Cluster_id_{cell_type}", palette="tab20")
        plt.title("Connected UMAP Bins (Only Clusters with Neighbors)")
        plt.gca().set_aspect("equal", "box")
        plt.legend(title="Cluster ID", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(path.join(results_folder, f"CFMs_cluster_{cell_type}.png"))
        plt.savefig(path.join(results_folder, f"CFMs_cluster_{cell_type}.svg"))

        # define the clusters
        clusters = sorted(df_comparison[f"Cluster_id_{cell_type}"].unique())
        clusters = [c for c in clusters if c > 0]
        n_clusters = len(clusters)

        # # for each cluster, plot a subset of the single-cell contact map
        # single_cell_folder = path.join(results_folder, f"single_cell_maps_{cell_type}")
        # if not path.exists(single_cell_folder):
        #     mkdir(single_cell_folder)
        # plot_single_contact_maps(df_comparison, clusters, cell_type, single_cell_folder, n_sc_maps=25)

        # for each cluster, recompute the average contact maps and plot them on a single graph (using the square format)
        mean_maps_cell_type, mean_maps = compute_mean_contact_maps(clusters, df_comparison, cell_type, cell_type_labels)
        graph_saving_path = path.join(results_folder, f"Side_by_side_CFMs_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_{cell_type}.png")
        plot_mean_contact_maps_clusters(n_clusters, mean_maps_cell_type, cell_type, graph_saving_path)

        mean_maps_cell_type, mean_maps = compute_mean_contact_maps(clusters, df_comparison, cell_type, cell_type_labels)
        graph_saving_path = path.join(results_folder, f"Side_by_side_CFMs_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_{cell_type}.svg")
        plot_mean_contact_maps_clusters(n_clusters, mean_maps_cell_type, cell_type, graph_saving_path)

        # replot the maps using the triangular shape and the indications for the pdx1 locus
        triangular_plot_path = path.join(results_folder, f"Triangular_plot_{cell_type}")
        if not path.exists(triangular_plot_path):
            mkdir(triangular_plot_path)

        for n, (mean_map, fraction_maps, _) in tqdm(enumerate(mean_maps)):
            filename = path.join(triangular_plot_path, f"Mean_contact_map_{n}.png")
            plot_pyramid_topic(n, mean_map, fraction_maps, library, locus_dict, filename,
                               font_dict,
                               line_separation)


### DEPRECATED VERSION
# ### ------------------
#
# if __name__ == "__main__":
#
#     # PARAMETERS =======================================================================================================
#     args = parse_arguments()
#     configuration_path = args.param
#     with open(configuration_path, "r") as configuration_file:
#         param = yaml.load(configuration_file, Loader=yaml.FullLoader)
#
#     # load the latest decompositions for pdx1
#     root_folder = param['root_folder']
#     conditions_dict = param['conditions_dict']
#     dest_folder = param['dest_folder']
#
#     selected_decomposition = param['selected_decomposition']
#     locus_description_file = param['locus_description_file']
#     contact_threshold = param['contact_threshold']  # in nm
#     min_efficiency = param['min_efficiency']
#     max_contact_frequency = param['max_contact_frequency']
#
#     # umap parameters
#     umap_folder = param['umap_folder']
#     min_dist = param['min_dist']
#     metric = param['metric']
#     n_neighbors = param['n_neighbors']
#     n_umap_components = param['n_umap_components']
#     random_seed = param["random_seed"]
#
#     # parameters for the 2D histogram
#     gridsize = param['gridsize']
#     min_ratio = param['min_ratio']
#     n_bootstrapping = param['n_bootstrapping']
#     # shift_list = [(0, 0), (0.25, 0), (0.5, 0), (0, 0.25), (0, 0.5), (0.25, 0.25), (0.5, 0.5), (0.25, 0.5), (0.5, 0.25)]
#     shift_list = [(0, 0), (-0.25, 0), (0.25, 0), (-0.5, 0), (0.5, 0),
#                   (0, 0.25), (-0.25, 0.25), (0.25, 0.25), (-0.5, 0.25), (0.5, 0.25),
#                   (0, -0.25), (-0.25, -0.25), (0.25, -0.25), (-0.5, -0.25), (0.5, -0.25),
#                   (0, 0.5), (-0.25, 0.5), (0.25, 0.5), (-0.5, 0.5), (0.5, 0.5),
#                   (0, -0.5), (-0.25, -0.5), (0.25, -0.5), (-0.5, -0.5), (0.5, -0.5)]
#
#     # parameters for the triangular plots
#     library = pd.read_csv(path.join(root_folder, "data", "barcode_list", conditions_dict["condition_1_data"]))
#     library["barcode_id"] += 1
#     with open(locus_description_file, 'r') as f:
#         locus_dict = json.load(f)
#     font_dict = {'title': 20,
#                  'legend': 17,
#                  'tick_label': 15}
#     line_separation = 0.04
#
#     # if the destination folder already exists, check the parameters are the same. Else the analysis is stopped
#     dest_folder = path.join(root_folder, "training", dest_folder,
#                             f"Analysis_w_umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}")
#     # if path.exists(dest_folder):
#     #     with open(path.join(dest_folder, "parameters_OLD.yml"), "r") as configuration_file:
#     #         old_param = yaml.load(configuration_file, Loader=yaml.FullLoader)
#     #         param_cmp = param.pop('gridsize', None)
#     #         old_param_cmp = old_param.pop('gridsize', None)
#     #     if param != old_param:
#     #         print(f"A previous analysis was found with different parameters. The analysis was aborted!")
#     #         sys.exit()
#
#     # create folders for saving the data and save the parameters
#     makedirs(dest_folder, exist_ok=True)
#     with open(path.join(dest_folder, 'parameters_OLD.yml'), 'w') as outfile:
#         yaml.dump(param, outfile, default_flow_style=False)
#
#     umap_folder = path.join(root_folder, "training", umap_folder)
#     makedirs(umap_folder, exist_ok=True)
#
#     data_folder = path.join(root_folder, "training", dest_folder, "reference_data")
#     makedirs(data_folder, exist_ok=True)
#
#     results_folder = path.join(root_folder, "training", dest_folder, f"results_{gridsize}")
#     makedirs(results_folder, exist_ok=True)
#
#     # REFERENCE DECOMPOSITIONS =========================================================================================
#
#     # decomposition_exocrine_path = path.join(data_folder, "decomposition_exocrine.npy")
#     # decomposition_beta_path = path.join(data_folder, "decomposition_beta.npy")
#     decomposition_1_path = path.join(data_folder, f"decomposition_{conditions_dict['condition_1_tag']}.npy")
#     decomposition_2_path = path.join(data_folder, f"decomposition_{conditions_dict['condition_2_tag']}.npy")
#
#     # # Test similarity between two datasets
#     # compar_folder = "/home/jb/Desktop/Test_traces/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/reference_data_for_comparison"
#     # data_exo = np.load(path.join(compar_folder, "decomposition_Pancreas_ND_exocrine_50p.npy"))
#     # data_exo = np.ascontiguousarray(data_exo)
#     # data_exo = np.round(data_exo, 8).astype(data_exo.dtype)
#     # data_endo = np.load(path.join(compar_folder, "decomposition_Pancreas_ND_endocrine_50p.npy"))
#     # data_endo = np.ascontiguousarray(data_endo)
#     # data_endo = np.round(data_endo, 8).astype(data_endo.dtype)
#     #
#     # data_exo_2 = np.load(decomposition_1_path)
#     # data_exo_2 = np.ascontiguousarray(data_exo_2)
#     # data_exo_2 = np.round(data_exo_2, 8).astype(data_exo_2.dtype)
#     # data_endo_2 = np.load(decomposition_2_path)
#     # data_endo_2 = np.ascontiguousarray(data_endo_2)
#     # data_endo_2 = np.round(data_endo_2, 8).astype(data_endo_2.dtype)
#     #
#     # # Convert to structured arrays (row-wise comparison)
#     # data_exo_view = data_exo.view([('', data_exo.dtype)] * data_exo.shape[1])
#     # data_endo_view = data_endo.view([('', data_endo.dtype)] * data_endo.shape[1])
#     # data_exo_2_view = data_exo_2.view([('', data_exo_2.dtype)] * data_exo_2.shape[1])
#     # mask = np.isin(data_exo_view, data_exo_2_view)
#     # print(np.sum(mask == True))
#     #
#     # data_endo_2_view = data_endo_2.view([('', data_endo_2.dtype)] * data_endo_2.shape[1])
#     # mask = np.isin(data_exo_view, data_endo_2_view)
#     # print(np.sum(mask == True))
#
#     CFMs_path = path.join(data_folder, "components.npy")
#     representativity_path = path.join(data_folder, "representativity.npy")
#
#     if path.exists(decomposition_1_path) and path.exists(decomposition_2_path) and path.exists(CFMs_path):
#         components = np.load(CFMs_path)
#         n_components, n_words = components.shape
#         representativity = np.load(representativity_path)
#         decomposition_1 = np.load(decomposition_1_path)
#         decomposition_2 = np.load(decomposition_2_path)
#         bc_efficiency_1 = np.load(path.join(data_folder, f"efficiency_{conditions_dict['condition_1_tag']}.npy"))
#         bc_efficiency_2 = np.load(path.join(data_folder, f"efficiency_{conditions_dict['condition_2_tag']}.npy"))
#         pwd_1 = np.load(path.join(data_folder, f"pwd_{conditions_dict['condition_1_tag']}.npy"))
#         pwd_2 = np.load(path.join(data_folder, f"pwd_{conditions_dict['condition_2_tag']}.npy"))
#         contact_1 = np.load(path.join(data_folder, f"contact_{conditions_dict['condition_1_tag']}.npy"))
#         contact_2 = np.load(path.join(data_folder, f"contact_{conditions_dict['condition_2_tag']}.npy"))
#
#     else:
#         # load the two dataset
#         pwd_1 = np.load(path.join(root_folder, "data", "pwd", f"{conditions_dict['condition_1_data']}.npy"))
#         bc_efficiency_1 = np.load(path.join(root_folder, "data", "barcode_efficiency",
#                                             f"{conditions_dict['condition_1_data']}.npy"))
#         pwd_2 = np.load(path.join(root_folder, "data", "pwd", f"{conditions_dict['condition_2_data']}.npy"))
#         bc_efficiency_2 = np.load(path.join(root_folder, "data", "barcode_efficiency",
#                                             f"{conditions_dict['condition_2_data']}.npy"))
#
#         # compute the contact maps
#         contact_1 = np.asarray(pwd_1 <= contact_threshold, dtype=int)
#         contact_2 = np.asarray(pwd_2 <= contact_threshold, dtype=int)
#
#         # remove all the cells where there in no contact (else it will create some artefacts on the UMAP)
#         idx_zero = np.where(np.sum(contact_1, axis=1) != 0)
#         pwd_1 = pwd_1[idx_zero[0], :]
#         bc_efficiency_1 = bc_efficiency_1[idx_zero[0]]
#         contact_1 = contact_1[idx_zero[0], :]
#
#         idx_zero = np.where(np.sum(contact_2, axis=1) != 0)
#         pwd_2 = pwd_2[idx_zero[0], :]
#         bc_efficiency_2 = bc_efficiency_2[idx_zero[0]]
#         contact_2 = contact_2[idx_zero[0], :]
#
#         # select the reference decomposition
#         model = load(path.join(root_folder, "training", selected_decomposition, "trained_model.joblib"))
#         components = model.components_
#         n_components, n_words = components.shape
#
#         # apply the model to the dataset
#         decomposition_1 = model.transform(contact_1)
#         decomposition_2 = model.transform(contact_2)
#         decomposition_all = np.concatenate((decomposition_1, decomposition_2), axis=0)
#
#         # # select a small portion of the data
#         # idx = np.random.choice(n_traces, size=5000, replace=False)
#         # decomposition_subset = decomposition[idx, :]
#
#         # reorganize the topics by representativity (this is only used for sanity check to make sure the topics output
#         # from the model are the same that the ones used in the paper)
#         # ### Test for exo and endo ###
#         decomposition_1_subset = decomposition_1[bc_efficiency_1 > 0.65, :]
#         decomposition_2_subset = decomposition_2[bc_efficiency_2 > 0.65, :]
#         decomposition_subset_all = np.concatenate((decomposition_1_subset, decomposition_2_subset), axis=0)
#         representativity, sorted_components_idx = sort_topics_by_representativity(n_components, decomposition_subset_all,
#                                                                                   min_weight=0.1)
#         # ### Test for exo and endo ###
#         # representativity, sorted_components_idx = sort_topics_by_representativity(n_components, decomposition_all,
#         #                                                                           min_weight=0.1)
#
#         decomposition_1 = decomposition_1[:, sorted_components_idx]
#         decomposition_2 = decomposition_2[:, sorted_components_idx]
#         components = components[sorted_components_idx, :]
#         representativity = representativity[sorted_components_idx]
#
#         # save the results
#         np.save(decomposition_1_path, decomposition_1)
#         np.save(decomposition_2_path, decomposition_2)
#         np.save(CFMs_path, components)
#         np.save(representativity_path, representativity)
#         np.save(path.join(data_folder, f"pwd_{conditions_dict['condition_1_tag']}.npy"), pwd_1)
#         np.save(path.join(data_folder, f"efficiency_{conditions_dict['condition_1_tag']}.npy"), bc_efficiency_1)
#         np.save(path.join(data_folder, f"contact_{conditions_dict['condition_1_tag']}.npy"), contact_1)
#         np.save(path.join(data_folder, f"pwd_{conditions_dict['condition_2_tag']}.npy"), pwd_2)
#         np.save(path.join(data_folder, f"efficiency_{conditions_dict['condition_2_tag']}.npy"), bc_efficiency_2)
#         np.save(path.join(data_folder, f"contact_{conditions_dict['condition_2_tag']}.npy"), contact_2)
#
#         # plot the reorganized topics
#         topic_filepath = path.join(dest_folder, "MFCs_sorted.png")
#         plot_topics(components, n_components, representativity, colormap="coolwarm", saving_filename=topic_filepath)
#
#     # FILTERING DATA ===================================================================================================
#
#     # select the data with a proportion of contact below the define threshold. This was required since several maps were
#     # having an unusually high number of contacts which was creating in turn artifactual mean-topic at the end of the
#     # analysis (see labbook June 2025)
#     contact_frequency_1 = np.sum(contact_1, axis=1) / n_words
#     contact_1 = contact_1[contact_frequency_1 < max_contact_frequency, :]
#     pwd_1 = pwd_1[contact_frequency_1 < max_contact_frequency, :]
#     bc_efficiency_1 = bc_efficiency_1[contact_frequency_1 < max_contact_frequency]
#     decomposition_1 = decomposition_1[contact_frequency_1 < max_contact_frequency, :]
#
#     contact_frequency_2 = np.sum(contact_2, axis=1) / n_words
#     contact_2 = contact_2[contact_frequency_2 < max_contact_frequency, :]
#     pwd_2 = pwd_2[contact_frequency_2 < max_contact_frequency, :]
#     bc_efficiency_2 = bc_efficiency_2[contact_frequency_2 < max_contact_frequency]
#     decomposition_2 = decomposition_2[contact_frequency_2 < max_contact_frequency, :]
#
#     # select the data with a minimum barcode efficiency
#     decomposition_1_subset = decomposition_1[bc_efficiency_1 > min_efficiency, :]
#     decomposition_2_subset = decomposition_2[bc_efficiency_2 > min_efficiency, :]
#     decomposition_all_subset = np.concatenate((decomposition_1_subset, decomposition_2_subset), axis=0)
#
#     pwd_1_subset = pwd_1[bc_efficiency_1 > min_efficiency, :]
#     pwd_2_subset = pwd_2[bc_efficiency_2 > min_efficiency, :]
#     contact_1_subset = contact_1[bc_efficiency_1 > min_efficiency, :]
#     contact_2_subset = contact_2[bc_efficiency_2 > min_efficiency, :]
#
#     # REFERENCE UMAP ===================================================================================================
#     embedding_filename = f"umap_embedding_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
#     embedding_path = path.join(dest_folder, embedding_filename)
#     umap_filename = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.joblib"
#     umap_filepath = path.join(umap_folder, umap_filename)
#
#     if path.exists(embedding_path) and path.exists(umap_filepath):
#         df_comparison = pd.read_csv(embedding_path)
#         reducer = load(umap_filepath)
#
#     else:
#         # perform an umap computation or load a previously saved decomposition
#         if not path.exists(umap_filepath):
#             reducer = umap.UMAP(min_dist=min_dist,  # default 0.1
#                                 metric=metric,  # manhattan euclidean hamming  minkowski
#                                 n_neighbors=n_neighbors,
#                                 n_components=n_umap_components,
#                                 random_state=random_seed)
#
#             decomposition_all_subset = np.round(decomposition_all_subset, 8).astype(decomposition_all_subset.dtype)
#             reducer.fit(decomposition_all_subset)
#             dump(reducer, umap_filepath)
#         else:
#             reducer = load(umap_filepath)
#
#         # compute the embedding for each condition
#         embedding_1 = reducer.transform(decomposition_1_subset)
#         df_1 = pd.DataFrame(embedding_1, columns=["UMAP_1", "UMAP_2"])
#         df_1["Best_topic"] = np.argmax(decomposition_1_subset, axis=1)
#         df_1["Cell_type"] = conditions_dict['condition_1_tag']
#         df_1["pwd"] = [row for row in pwd_1_subset]
#         df_1["Contacts"] = [row for row in contact_1_subset]
#
#         embedding_2 = reducer.transform(decomposition_2_subset)
#         df_2 = pd.DataFrame(embedding_2, columns=["UMAP_1", "UMAP_2"])
#         df_2["Best_topic"] = np.argmax(decomposition_2_subset, axis=1)
#         df_2["Cell_type"] = conditions_dict['condition_2_tag']
#         df_2["pwd"] = [row for row in pwd_2_subset]
#         df_2["Contacts"] = [row for row in contact_2_subset]
#
#         df_comparison = pd.concat([df_1, df_2], ignore_index=True)
#         df_comparison.to_csv(embedding_path)
#
#     # compute the embedding for the pure topics
#     pure_topics = np.zeros((n_components, n_components))
#     np.fill_diagonal(pure_topics, 1)
#     embedding_pure_topics = reducer.transform(pure_topics)
#     df_pure = pd.DataFrame(embedding_pure_topics, columns=["UMAP_1", "UMAP_2"])
#     df_pure["Best_topic"] = np.argmax(pure_topics, axis=1)
#
#     embedding_pure_path = path.join(dest_folder, f"umap_embedding_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_pure_topics.csv")
#     df_pure.to_csv(embedding_pure_path)
#
#     # plot the UMAP with the positions of the pure topics
#     figname = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.png"
#     fig_path = path.join(dest_folder, figname)
#     plot_umaps(fig_path, n_components, df_comparison, df_pure)
#
#     # CELL TYPES COMPARISON ============================================================================================
#
#     # retrieve the cell types used for the analysis
#     cell_type_labels = df_comparison["Cell_type"].drop_duplicates().tolist()
#
#     # compute the difference of density for each cell type and save the updated dataframe
#     embedding_analyzed_path = path.join(results_folder, f"umap_embedding_{metric}_{min_dist}_{n_neighbors}_"
#                                                         f"{n_umap_components}_{random_seed}_{gridsize}.csv")
#     grid_path = path.join(results_folder, f"grid_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}.npy")
#     if not path.exists(embedding_analyzed_path):
#         figname = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_density.png"
#         fig_path = path.join(results_folder, figname)
#         df_comparison, x_grid, y_grid = multi_shift_umap_density(fig_path, df_comparison, cell_type_labels,
#                                                                  grid_size=gridsize,
#                                                                  fine_grid_size=2*gridsize,
#                                                                  ratio_threshold=min_ratio,
#                                                                  n_bootstraps=n_bootstrapping,
#                                                                  shifts=shift_list)
#         df_comparison[['UMAP_1', 'UMAP_2', 'Best_topic', 'Cell_type', 'Contacts', 'pwd',
#                        'mesh_X', 'mesh_Y', 'mean_log_ratio', 'std_log_ratio']].to_csv(embedding_analyzed_path,
#                                                                                       index=False)
#         grid_concatenated = np.vstack((x_grid, y_grid))
#         np.save(grid_path, grid_concatenated)
#     else:
#         df_comparison = pd.read_csv(embedding_analyzed_path)
#         grid_concatenated = np.load(grid_path)
#         x_grid = grid_concatenated[0, :]
#         y_grid = grid_concatenated[1, :]
#
#     # Get bin edges from UMAP projection (assumes known x_edges, y_edges)
#     x_centers = 0.5 * (x_grid[:-1] + x_grid[1:])
#     y_centers = 0.5 * (y_grid[:-1] + y_grid[1:])
#
#     # analyse the clusters either enriched for any of the two cell-types
#     for cell_type in cell_type_labels:
#
#         # perform clusterization based on cell type
#         df_comparison = cluster_density(df_comparison, cell_type, cell_type_labels)
#
#         # Replot UMAP showing the selected clusters for each cell-type
#         plot_clustered_umap(df_comparison, f"Cluster_id_{cell_type}", cell_type,
#                             path.join(results_folder, f"Overlay_clusters_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_{cell_type}.png"))
#
#         # plot the selected_clusters
#         df_filtered = df_comparison[df_comparison[f"Cluster_id_{cell_type}"] != 0]
#         plt.figure(figsize=(8, 6))
#         sns.scatterplot(data=df_filtered, x="UMAP_1", y="UMAP_2", hue=f"Cluster_id_{cell_type}", palette="tab20")
#         plt.title("Connected UMAP Bins (Only Clusters with Neighbors)")
#         plt.gca().set_aspect("equal", "box")
#         plt.legend(title="Cluster ID", bbox_to_anchor=(1.05, 1), loc="upper left")
#         plt.tight_layout()
#         plt.savefig(path.join(results_folder, f"CFMs_cluster_{cell_type}.png"))
#
#         # define the clusters
#         clusters = sorted(df_comparison[f"Cluster_id_{cell_type}"].unique())
#         clusters = [c for c in clusters if c > 0]
#         n_clusters = len(clusters)
#
#         # # for each cluster, plot a subset of the single-cell contact map
#         # single_cell_folder = path.join(results_folder, f"single_cell_maps_{cell_type}")
#         # if not path.exists(single_cell_folder):
#         #     mkdir(single_cell_folder)
#         # plot_single_contact_maps(df_comparison, clusters, cell_type, single_cell_folder, n_sc_maps=25)
#
#         # for each cluster, recompute the average contact maps and plot them on a single graph (using the square format)
#         mean_maps_cell_type, mean_maps = compute_mean_contact_maps(clusters, df_comparison, cell_type, cell_type_labels)
#         graph_saving_path = path.join(results_folder, f"Side_by_side_CFMs_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}_{gridsize}_{cell_type}.png")
#         plot_mean_contact_maps_clusters(n_clusters, mean_maps_cell_type, cell_type, graph_saving_path)
#
#         # replot the maps using the triangular shape and the indications for the pdx1 locus
#         triangular_plot_path = path.join(results_folder, f"Triangular_plot_{cell_type}")
#         if not path.exists(triangular_plot_path):
#             mkdir(triangular_plot_path)
#
#         for n, (mean_map, fraction_maps, _) in tqdm(enumerate(mean_maps)):
#             filename = path.join(triangular_plot_path, f"Mean_contact_map_{n}.png")
#             plot_pyramid_topic(n, mean_map, fraction_maps, library, locus_dict, filename,
#                                font_dict,
#                                line_separation)