#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#


"""
This script is used to compute the UMAPs for all the conditions using the reference models used in OM's paper.
Typical launch for Pancreas data:
Compute_UMAP_embeddings.py --root /mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo --min_dist 0.2 --metric cosine --n_neighbors 50 --n_umap_components 2 --random_seed 50
Compute_UMAP_embeddings.py --root /media/jb/Seagate Expansion Drive/Data_olivier/ins2HR_ND_mouse_pancreas --min_dist 0.2 --metric cosine --n_neighbors 50 --n_umap_components 2 --random_seed 50
"""

from joblib import dump, load
from os import path, makedirs
from matplotlib import use
from scipy.spatial.distance import pdist, squareform
from glob import glob
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import argparse
import yaml
import umap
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
        hue="best_topic_idx",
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


if __name__ == '__main__':

    # -----------------------------
    # Parse command-line arguments
    # -----------------------------
    parser = argparse.ArgumentParser(description="Umap script")
    parser.add_argument("--root", required=True, type=str, help="Root folder containing the data and where to save "
                                                      "the results")
    parser.add_argument("--min_dist", required=True, type=float, help="UMAP parameter min-dist")
    parser.add_argument("--metric", required=True, type=str, help="UMAP parameter indicating the metric to use")
    parser.add_argument("--n_neighbors", required=True, type=int, help="UMAP parameter indicating the number of "
                                                             "neighbours")
    parser.add_argument("--n_umap_components", required=False, type=int, help="UMAP parameter indicating the number "
                                                                    "of components to use for the UMAP")
    parser.add_argument("--random_seed", required=False, type=int, help="UMAP parameter indicating the random seed")
    args = parser.parse_args()

    # -----------------------------
    # Load user-provided parameters
    # -----------------------------
    root_folder = args.root
    min_dist = args.min_dist
    metric = args.metric
    n_neighbors = args.n_neighbors
    n_umap_components = args.n_umap_components
    random_seed = args.random_seed

    data_folder = "Additional_analysis/reference_data_for_comparison"
    umap_folder = "Additional_analysis/umap_trainings"
    embedding_dest_folder ="Additional_analysis/embeddings_for_paper"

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

        data_file = glob(path.join(root_folder, data_folder, "decomposition*Pancreas_ND*50p.npy"))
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

    components = np.load(path.join(root_folder, data_folder, "sorted_components.npy"))
    n_components, _ = components.shape

    # define the saving folders
    embedding_saving_folder = path.join(root_folder, embedding_dest_folder,
                                        f"embeddings_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}")
    makedirs(embedding_saving_folder, exist_ok=True)

    graph_saving_folder = path.join(embedding_saving_folder, "embedding_plots")
    makedirs(graph_saving_folder, exist_ok=True)

    control_saving_folder = path.join(embedding_saving_folder, "control_plots")
    makedirs(control_saving_folder, exist_ok=True)

    # ---------------------------------
    # compute the pure topics embedding
    # ---------------------------------
    identity_matrix = np.eye(n_components)  # Each row is a one-hot vector
    pure_embeddings = reducer.transform(identity_matrix)
    pure_df = pd.DataFrame(pure_embeddings, columns=["UMAP_1", "UMAP_2"])
    pure_df["best_topic_idx"] = np.argmax(identity_matrix, axis=0)

    saving_path = path.join(embedding_saving_folder,
                            f"embedding_pure_topics_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv")
    pure_df.to_csv(saving_path)

    # ---------------------------
    # iterate over all the labels
    # ---------------------------
    for label in unique_labels:

        decomposition = np.load(path.join(root_folder, data_folder, f"decomposition_{label}_50p.npy"))
        n_rows, n_components = decomposition.shape
        print(f"Analyzing data from {label} - a total of {len(decomposition)} traces was plotted")

        # return the first and second best topics in the decomposition
        top2_idx = np.argpartition(-decomposition, kth=1, axis=1)[:, :2]  # unsorted top-2 indices
        top2_vals = decomposition[np.arange(n_rows)[:, None], top2_idx]
        order = np.argsort(-top2_vals, axis=1)
        top2_sorted_idx = top2_idx[np.arange(n_rows)[:, None], order]

        best_topic_idx = top2_sorted_idx[:, 0]
        second_topic_idx = top2_sorted_idx[:, 1]
        best_topic_value = decomposition[np.arange(n_rows), best_topic_idx]
        second_topic_value = decomposition[np.arange(n_rows), second_topic_idx]

        # compute the UMAP embedding
        ref_embedding = reducer.transform(decomposition)
        ref_df = pd.DataFrame(ref_embedding, columns=["UMAP_1", "UMAP_2"])

        # add topic columns (indices and values) for the same rows
        ref_df["best_topic_idx"] = best_topic_idx
        ref_df["best_topic_value"] = best_topic_value
        ref_df["second_topic_idx"] = second_topic_idx
        ref_df["second_topic_value"] = second_topic_value

        # save embeddings and plots
        saving_path_embeddings = path.join(embedding_saving_folder,
                                           f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
                                           f"{random_seed}.csv")
        ref_df.to_csv(saving_path_embeddings)

        saving_path_graph = path.join(graph_saving_folder,
                                      f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
                                      f"{random_seed}.png")
        plot_umap(saving_path_graph, n_components, ref_df, pure_df)

        # if label corresponds to ND_Pancreas_exocrine perform a quick check to make sure the pure topics are properly
        # assigned and corresponds to their associated topics
        if label == "Pancreas_ND_exocrine":
            sc_contacts = np.load(path.join(root_folder, data_folder, f"contact_{label}_50p.npy"))
            for n in range(n_components):
                idx = ref_df.index[ref_df["best_topic_idx"] == n]
                selected_sc_contacts = sc_contacts[idx, :]
                mean_contact_map = squareform(np.mean(selected_sc_contacts, axis=0))

                fig, axs = plt.subplots(1, 2, figsize=(10, 5))
                sns.heatmap(mean_contact_map, ax=axs[0], cmap="coolwarm", cbar=True)
                axs[0].set_title(f"Average contact maps for topic #{n}")
                sns.heatmap(squareform(components[n, :]), ax=axs[1], cmap="coolwarm", cbar=True)
                axs[1].set_title(f"Topic #{n}")
                plt.tight_layout()

                fig_name = f"Topic_{n}.png"
                fig_path = path.join(control_saving_folder, fig_name)
                plt.savefig(fig_path)


# # select the reference decomposition and load the decomposition files together with the raw data and the components
# ref_decomposition_50 = np.load(path.join(root_folder, data_folder, "sorted_topics_decomposition_50p.npy"))
# labels_50 = np.load(path.join(root_folder, data_folder, "test_ground_truth_50p.npy"), allow_pickle=True)
# ref_decomposition_65 = np.load(path.join(root_folder, data_folder, "sorted_topics_decomposition_65p.npy"))
# labels_65 = np.load(path.join(root_folder, data_folder, "test_ground_truth_65p.npy"), allow_pickle=True)
# components = np.load(path.join(root_folder, data_folder, "components_topics.npy"))
# unique_labels = np.unique(labels_50)
# n_rows, n_components = ref_decomposition_50.shape
#
# # define the saving folders
# embedding_saving_folder = path.join(root_folder, embedding_dest_folder,
#                                     f"embeddings_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}")
# makedirs(embedding_saving_folder, exist_ok=True)
#
# graph_saving_folder = path.join(embedding_saving_folder, "embedding_plots")
# makedirs(graph_saving_folder, exist_ok=True)
#
# sorted_data_folder = path.join(root_folder, sorted_dest_folder)
#
# # sort the topics by representativity and plot the sorted topics (this was performed historically on Pancreas data)
# data = ref_decomposition_65[(labels_65 == 'Pancreas_ND_endocrine') | (labels_65 == 'Pancreas_ND_exocrine')]
# representativity, sorted_components_idx = sort_topics_by_representativity(n_components, data, min_weight=0.1)
# components = components[sorted_components_idx, :]
# ref_decomposition_50 = ref_decomposition_50[:, sorted_components_idx]
#
# # save the sorted data
# np.save(path.join(sorted_data_folder, "sorted_components.npy"), components)
# np.save(path.join(sorted_data_folder, "sorted_topics_decomposition_50p.npy"), ref_decomposition_50)
# np.save(path.join(sorted_data_folder, "sorted_representativity.npy"), representativity)
# topics_plot_path = path.join(sorted_data_folder, "sorted_topics.png")
# plot_topics(components, n_components, representativity, colormap="coolwarm", saving_filename=topics_plot_path)
#
# # return the first and second best topics in the decomposition
# top2_idx = np.argpartition(-ref_decomposition_50, kth=1, axis=1)[:, :2]  # unsorted top-2 indices
# top2_vals = ref_decomposition_50[np.arange(n_rows)[:, None], top2_idx]
# order = np.argsort(-top2_vals, axis=1)
# top2_sorted_idx = top2_idx[np.arange(n_rows)[:, None], order]
#
# best_topic_idx = top2_sorted_idx[:, 0]
# second_topic_idx = top2_sorted_idx[:, 1]
# best_topic_value = ref_decomposition_50[np.arange(n_rows), best_topic_idx]
# second_topic_value = ref_decomposition_50[np.arange(n_rows), second_topic_idx]
#
# # compute the pure topics embedding
# identity_matrix = np.eye(n_components)  # Each row is a one-hot vector
# pure_embeddings = reducer.transform(identity_matrix)
# pure_df = pd.DataFrame(pure_embeddings, columns=["UMAP_1", "UMAP_2"])
# pure_df["best_topic_idx"] = np.argmax(identity_matrix, axis=0)
#
# saving_path = path.join(embedding_saving_folder,
#                         f"embedding_pure_topics_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv")
# pure_df.to_csv(saving_path)
#
# # for each condition compute the UMAP
# for label in unique_labels:
#     mask = (labels_50 == label)
#     data = ref_decomposition_50[mask]
#     print(f"Analyzing data from {label} - a total of {len(data)} traces was plotted")
#
#     ref_embedding = reducer.transform(data)
#     ref_df = pd.DataFrame(ref_embedding, columns=["UMAP_1", "UMAP_2"])
#
#     # add topic columns (indices and values) for the same rows
#     ref_df["best_topic_idx"] = best_topic_idx[mask]
#     ref_df["best_topic_value"] = best_topic_value[mask]
#     ref_df["second_topic_idx"] = second_topic_idx[mask]
#     ref_df["second_topic_value"] = second_topic_value[mask]
#
#     saving_path_embeddings = path.join(embedding_saving_folder,
#                                        f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
#                                        f"{random_seed}.csv")
#     ref_df.to_csv(saving_path)
#
#     saving_path_graph = path.join(graph_saving_folder,
#                                   f"embedding_{label}_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_"
#                                   f"{random_seed}.png")
#     plot_umap(saving_path_graph, n_components, ref_df, pure_df)
