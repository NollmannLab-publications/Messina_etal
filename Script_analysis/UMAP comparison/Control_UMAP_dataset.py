#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to compare UMAPs and datasets - it is used to perform simple controls on the data
"""

from os import path, mkdir, makedirs
from matplotlib import use
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import umap
use('Agg')


def plot_single_umap(saving_path, n_topics, umap_coordinates, umap_coordinates_pure):
    """ Plot the umaps to represent the topic decomposition & the pure topics for each cell-type

    @param saving_path: (str) path indicating where to save the figure
    @param n_topics: (int) number of topics used for the decomposition
    @param umap_coordinates: (dataframe) embedding of the decomposition
    @param umap_coordinates_pure: (dataframe) embedding of the pure topics
    @return:
    """
    palette = sns.color_palette("tab20", n_colors=n_topics) if n_topics <= 20 else (
        sns.color_palette("hls", n_colors=n_topics))

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    n_data = len(umap_coordinates)

    sns.scatterplot(
        data=umap_coordinates,
        x="UMAP_1", y="UMAP_2",
        hue="Best_topic",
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
            hue="Best_topic",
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
                str(int(row["Best_topic"])),
                fontsize=8,
                weight='bold',
                ha='left',
                va='center'
            )

    ax.set_aspect('equal', 'box')
    ax.set_title(f"UMAP {umap_coordinates['Cell_type'].drop_duplicates()} - {n_data} selected maps")

#    plt.legend(title="Top Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(saving_path, dpi=200)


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
            hue="Best_topic",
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
                hue="Best_topic",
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
                    str(int(row["Best_topic"])),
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


root_folder = "/home/jb/Desktop/Test_traces/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/compare_exocrine_vs_beta/Analysis_w_umap_cosine_0.2_50_2_2"
data_path = path.join(root_folder, "reference_data", "decomposition_beta_ND.npy")
dest_folder = path.join(root_folder, "compare_umap")

min_dist = 0.2
metric = "cosine"
n_neighbors = 50
n_umap_components = 2
random_seed = 50
n_components = 30

#data = np.load(data_path)

# ## First test - define a reducer with the data without any permutations
# ref_umap_filename = f"umap_ref_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.jlb"
# ref_umap_path = path.join(dest_folder, ref_umap_filename)
# ref_embedding_filename = f"embedding_ref_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
# ref_embedding_path = path.join(dest_folder, ref_embedding_filename)
# ref_embedding_pure_filename = f"embedding_ref_pure_topics_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
# ref_embedding_pure_path = path.join(dest_folder, ref_embedding_pure_filename)
#
# if not path.exists(ref_umap_path):
#     ref_reducer = umap.UMAP(min_dist=min_dist,  # default 0.1
#                         metric=metric,  # manhattan euclidean hamming  minkowski
#                         n_neighbors=n_neighbors,
#                         n_components=n_umap_components,
#                         random_state=random_seed)
#
#     ref_reducer.fit(data)
#     dump(ref_reducer, ref_umap_path)
# else:
#     ref_reducer = load(ref_umap_path)
#
# if not path.exists(ref_embedding_path):
#     embedding_1 = ref_reducer.transform(data)
#     df_1 = pd.DataFrame(embedding_1, columns=["UMAP_1", "UMAP_2"])
#     df_1["Best_topic"] = np.argmax(data, axis=1)
#     df_1["Cell_type"] = "ref_no_permutation"
#     df_1.to_csv(ref_embedding_path)
# else:
#     df_1 = pd.read_csv(ref_embedding_path)
#
# # compute the embedding for the pure topics
# if not path.exists(ref_embedding_pure_path):
#     pure_topics = np.zeros((n_components, n_components))
#     np.fill_diagonal(pure_topics, 1)
#     embedding_pure_topics = ref_reducer.transform(pure_topics)
#     df_pure = pd.DataFrame(embedding_pure_topics, columns=["UMAP_1", "UMAP_2"])
#     df_pure["Best_topic"] = np.argmax(pure_topics, axis=1)
#     df_pure.to_csv(ref_embedding_pure_path)
# else:
#     df_pure = pd.read_csv(ref_embedding_pure_path)
#
# # plot the UMAP with the positions of the pure topics
# figname = f"umap_ref_wo_permutation_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.png"
# fig_path = path.join(dest_folder, figname)
# plot_single_umap(fig_path, n_components, df_1, df_pure)
#
# ## Second test - perform a random permutation of the data without modifying the UMAP training
#
# permutation_filename = f"permutation.npy"
# permutation_path = path.join(dest_folder, permutation_filename)
# if not path.exists(permutation_path):
#     col_ids = np.arange(n_components)
#     col_ids = np.random.permutation(col_ids)
#     np.save(permutation_path, col_ids)
# else:
#     col_ids = np.load(permutation_path)
#
# perm_data = data[:, col_ids]
#
# ref_permuted_filename = f"embedding_ref_w_permutation_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
# ref_permuted_path = path.join(dest_folder, ref_permuted_filename)
# if not path.exists(ref_permuted_path):
#     embedding_2 = ref_reducer.transform(perm_data)
#     df_2 = pd.DataFrame(embedding_2, columns=["UMAP_1", "UMAP_2"])
#     df_2["Best_topic"] = np.argmax(perm_data, axis=1)
#     df_2["Cell_type"] = "ref_w_permutation"
#     df_2.to_csv(ref_permuted_path)
# else:
#     df_2 = pd.read_csv(ref_permuted_path)
#
# # plot the UMAP with the positions of the pure topics
# df_comparison = pd.concat([df_1, df_2], ignore_index=True)
# figname = f"umap_ref_permutation_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.png"
# fig_path = path.join(dest_folder, figname)
# plot_umaps(fig_path, n_components, df_comparison, df_pure)
#
# ## Third test - define a reducer with the data without any permutations
# new_umap_filename = f"umap_new_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.jlb"
# new_umap_path = path.join(dest_folder, new_umap_filename)
# new_embedding_filename = f"embedding_new_w_permutation_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
# new_embedding_path = path.join(dest_folder, new_embedding_filename)
# new_embedding_pure_filename = f"embedding_new_pure_topics_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv"
# new_embedding_pure_path = path.join(dest_folder, new_embedding_pure_filename)
#
# if not path.exists(new_umap_path):
#     new_reducer = umap.UMAP(min_dist=min_dist,  # default 0.1
#                             metric=metric,  # manhattan euclidean hamming  minkowski
#                             n_neighbors=n_neighbors,
#                             n_components=n_umap_components,
#                             random_state=random_seed)
#
#     new_reducer.fit(perm_data)
#     dump(new_reducer, new_umap_path)
# else:
#     new_reducer = load(new_umap_path)
#
# if not path.exists(new_embedding_path):
#     embedding_3 = new_reducer.transform(perm_data)
#     df_3 = pd.DataFrame(embedding_3, columns=["UMAP_1", "UMAP_2"])
#     df_3["Best_topic"] = np.argmax(perm_data, axis=1)
#     df_3["Cell_type"] = "new_w_permutation"
#     df_3.to_csv(new_embedding_path)
# else:
#     df_3 = pd.read_csv(new_embedding_path)
#
# # compute the embedding for the pure topics
# if not path.exists(new_embedding_pure_path):
#     pure_topics = np.zeros((n_components, n_components))
#     np.fill_diagonal(pure_topics, 1)
#     # pure_topics = pure_topics[:, col_ids]
#     embedding_pure_topics = new_reducer.transform(pure_topics)
#     df_pure = pd.DataFrame(embedding_pure_topics, columns=["UMAP_1", "UMAP_2"])
#     df_pure["Best_topic"] = np.argmax(pure_topics, axis=1)
#     df_pure.to_csv(new_embedding_pure_path)
# else:
#     df_pure = pd.read_csv(new_embedding_pure_path)
#
# # plot the UMAP with the positions of the pure topics
# figname = f"umap_new_w_permutation_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.png"
# fig_path = path.join(dest_folder, figname)
# plot_single_umap(fig_path, n_components, df_3, df_pure)

## Fourth test - compare UMAPs with the two dataset

# Load the decomposition data used directly from the reference decomposition - this data were already filtered for the
# empty single-cell contact maps and with a minimum barcode efficiency of 50%
data_1_folder = "/home/jb/Desktop/Test_traces/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/reference_data_for_comparison"
data_1_endo = np.load(path.join(data_1_folder, "decomposition_Pancreas_ND_endocrine_50p.npy"))
data_1_exo = np.load(path.join(data_1_folder, "decomposition_Pancreas_ND_exocrine_50p.npy"))
print(f"Dataset 1 : Endo : {len(data_1_endo)} - Exo : {len(data_1_exo)}")

# Load the decomposition data computed from the pwd data (using a contact threshold of 100nm) and the trainied model.
# This data needs to be filtered.
data_2_folder = "/home/jb/Desktop/Test_traces/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/compare_exocrine_vs_beta/Analysis_w_umap_cosine_0.2_50_2_2/reference_data"
data_2_endo = np.load(path.join(data_2_folder, "decomposition_beta_ND.npy"))
eff_2_endo = np.load(path.join(data_2_folder, "efficiency_beta_ND.npy"))
contact_2_endo = np.load(path.join(data_2_folder, "contact_beta_ND.npy"))
data_2_exo = np.load(path.join(data_2_folder, "decomposition_exo_ND.npy"))
eff_2_exo = np.load(path.join(data_2_folder, "efficiency_exo_ND.npy"))
contact_2_exo = np.load(path.join(data_2_folder, "contact_exo_ND.npy"))

n_words = contact_2_endo.shape[1]
max_contact_frequency = 0.4
min_efficiency = 0.5
contact_frequency = np.sum(contact_2_endo, axis=1) / n_words
contact_2_endo = contact_2_endo[(contact_frequency < max_contact_frequency) & (0 < contact_frequency), :]
eff_2_endo = eff_2_endo[contact_frequency < max_contact_frequency]
data_2_endo = data_2_endo[contact_frequency < max_contact_frequency, :]
data_2_endo = data_2_endo[eff_2_endo > min_efficiency, :]

contact_frequency = np.sum(contact_2_exo, axis=1) / n_words
contact_2_exo = contact_2_exo[(contact_frequency < max_contact_frequency) & (0 < contact_frequency), :]
eff_2_exo = eff_2_exo[contact_frequency < max_contact_frequency]
data_2_exo = data_2_exo[contact_frequency < max_contact_frequency, :]
data_2_exo = data_2_exo[eff_2_exo > min_efficiency, :]
print(f"Dataset 2 : Endo : {len(data_2_endo)} - Exo : {len(data_2_exo)}")

# Compare the data
data_1_endo = np.ascontiguousarray(data_1_endo)
data_1_endo = np.round(data_1_endo, 8).astype(data_1_endo.dtype)
data_1_exo = np.ascontiguousarray(data_1_exo)
data_1_exo = np.round(data_1_exo, 8).astype(data_1_exo.dtype)
data_1 = np.concatenate((data_1_endo, data_1_exo), axis=0)

data_2_endo = np.ascontiguousarray(data_2_endo)
# data_2_endo = np.round(data_2_endo, 8).astype(data_2_endo.dtype)
data_2_exo = np.ascontiguousarray(data_2_exo)
# data_2_exo = np.round(data_2_exo, 8).astype(data_2_exo.dtype)
data_2 = np.concatenate((data_2_endo, data_2_exo), axis=0)

data_1_exo_view = data_1_exo.view([('', data_1_exo.dtype)] * data_1_exo.shape[1])
data_2_exo_view = data_2_exo.view([('', data_2_exo.dtype)] * data_2_exo.shape[1])
data_1_endo_view = data_1_endo.view([('', data_1_endo.dtype)] * data_1_endo.shape[1])
data_2_endo_view = data_2_endo.view([('', data_2_endo.dtype)] * data_2_endo.shape[1])

mask = np.isin(data_1_endo_view, data_2_endo_view)
print(f"The number of identical decomposition is {np.sum(mask == True)} for exocrine data")
mask = np.isin(data_1_exo_view, data_2_exo_view)
print(f"The number of identical decomposition is {np.sum(mask == True)} for endocrine data")

# Compute UMAP and compare them
ref_reducer_1 = umap.UMAP(min_dist=min_dist,  # default 0.1
                    metric=metric,  # manhattan euclidean hamming  minkowski
                    n_neighbors=n_neighbors,
                    n_components=n_umap_components,
                    random_state=random_seed)

ref_reducer_1.fit(data_1)
embedding_1 = ref_reducer_1.transform(data_1_endo)
df_1 = pd.DataFrame(embedding_1, columns=["UMAP_1", "UMAP_2"])
df_1["Best_topic"] = np.argmax(data_1_endo, axis=1)
df_1["Cell_type"] = "Data - from decomposition"

# ref_reducer_2 = umap.UMAP(min_dist=min_dist,  # default 0.1
#                     metric=metric,  # manhattan euclidean hamming  minkowski
#                     n_neighbors=n_neighbors,
#                     n_components=n_umap_components,
#                     random_state=random_seed)
#
# ref_reducer_2.fit(data_2)
embedding_2 = ref_reducer_1.transform(data_2_endo)
df_2 = pd.DataFrame(embedding_2, columns=["UMAP_1", "UMAP_2"])
df_2["Best_topic"] = np.argmax(data_2_endo, axis=1)
df_2["Cell_type"] = "Data - reconstructed from model"

df_comparison = pd.concat([df_1, df_2], ignore_index=True)
fig_path = path.join("/home/jb/Desktop", "Test_4.png")
plot_umaps(fig_path, n_components, df_comparison, None)