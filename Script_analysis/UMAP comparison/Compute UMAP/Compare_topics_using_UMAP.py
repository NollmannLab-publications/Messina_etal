#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to compare multiple trainings using a UMAP representation. The idea is to use this to compare
multiple trainings perform on multiple dataset and/or see if the consensus could be defined that way without the need of a reference.
"""
import sys

from joblib import dump, load
from os import path, makedirs
from matplotlib import use
from tqdm import tqdm
from glob import glob
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.decomposition import NMF
from scipy.spatial.distance import pdist, squareform, jensenshannon, cdist
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import umap
import hdbscan

use('Agg')


def parse_decomposition_string(s):
    """ convert csv data from string to numpy array
    @param s: (str) string array
    @return: (numpy array)
    """
    cleaned = s.replace('\n', ' ').replace('[', '').replace(']', '')
    return np.fromstring(cleaned, sep=' ')


def convert_topics(components):
    """ Convert topics array from string to numpy
    @param components: (list of str) list of components in a string format (after csv saving)
    @return: components (np.array)
    """
    conversion = []
    for n, row in enumerate(components):
        conversion.append(parse_decomposition_string(row))
    return np.stack(conversion)


def load_data(data_folders, data_tags, template):
    """ Load the components files and save them into a numpy array

    @param data_folders: (list) indicate the folder where to look for the components files
    @param data_tags: (list) for each data_folder, attribute a tag that will be used to sort the data and compare them
    @param template: (str) indicate a template for the folder containing the data
    @return:
    (list) components : all the loaded components
    (list) tags : for each component, indicate its associated tag
    (dict) indicate for each tags the number of trainings used
    """
    concatenated_components = []
    concatenated_tags = []
    trainings = {}
    for training, tag in zip(data_folders, data_tags):
        files = glob(path.join(root_folder, training, template, "*components*.npy"))
        n_data = len(files)
        trainings[f"{tag}"] = n_data
        print(f'For {tag}, a total of {n_data} training were found and loaded')
        for file in tqdm(files):
            components = np.load(file)
            concatenated_components.append(components)
            concatenated_tags.append([tag] * components.shape[0])

    return concatenated_components, concatenated_tags, trainings


def reassign_noise(embedding_data):
    """ Use a simple KNN algorithm to reassign the points of the UMAP embedding that were not assigned to HDBscan
    cluster.

    @param embedding_data: (dataframe) UMAP embedding with HDBscan cluster assignation
    @return:
    embedding_data: (dataframe) corrected cluster assignation
    knn: (object) trained JNN clusterization model
    """

    # separate from the embedding the data that were assign to a cluster and the noise (assign the value -1)
    df_labeled = embedding_data[embedding_data["cluster"] != -1]
    df_unlabeled = embedding_data[embedding_data["cluster"] == -1]

    # train a knn clustering based on the cluster data - it will use the 20 closest neighbors for the re-assignation
    knn = KNeighborsClassifier(n_neighbors=20)
    knn.fit(df_labeled[["UMAP_1", "UMAP_2"]], df_labeled["cluster"])

    # apply the model to the noise - compute the probability as well. For a given point, if the probability of belonging
    # to a cluster is below 80%, it is definitively assigned as noise.
    predicted = knn.predict(df_unlabeled[["UMAP_1", "UMAP_2"]])
    probs = knn.predict_proba(df_unlabeled[["UMAP_1", "UMAP_2"]])
    max_prob = probs.max(axis=1)
    predicted[max_prob < 0.8] = -1

    # compute the distance to the nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=20).fit(df_labeled[["UMAP_1", "UMAP_2"]])
    distances, indices = nbrs.kneighbors(df_unlabeled[["UMAP_1", "UMAP_2"]])

    # compute the median size of each cluster
    cluster_radii = (
        df_labeled.groupby("cluster")[["UMAP_1", "UMAP_2"]]
        .apply(lambda x: np.median(np.linalg.norm(x - x.mean(), axis=1)))
        .to_dict()
    )

    # among the newly predicted points, check if it not too far from its assigned clusters (define a threshold of twice
    # the median radius of the cluster
    for idx, (cluster_id, dist_list) in enumerate(zip(predicted, distances)):
        if cluster_id == -1:
            continue
        # If cluster has a radius estimate
        if cluster_id in cluster_radii:
            mean_dist = np.mean(dist_list)
            if mean_dist > 2 * cluster_radii[cluster_id]:
                predicted[idx] = -1  # too far from cluster center

    predicted_series = pd.Series(predicted, index=df_unlabeled.index)
    embedding_data.loc[predicted_series.index, "cluster"] = predicted_series

    return embedding_data, knn


def compute_umap_embedding(train_data, param):
    if param['apply_NMF']:
        # Ensure non-negativity before NMF
        nmf_model = NMF(
            n_components=min(dim_reduction_components, train_data.shape[1] - 1),
            init="nndsvda",
            solver="mu",
            beta_loss="kullback-leibler",
            max_iter=2000,
            random_state=random_seed
        )
        X_train = nmf_model.fit_transform(train_data)
    else:
        X_train = train_data

    if metric == "jensenshannon":
        dist_train = squareform(pdist(X_train, metric="jensenshannon"))
        # dist_train = cdist(X_train, X_train, metric=jensenshannon)
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            spread=spread,
            metric="precomputed",
            random_state=random_seed
        )
        embedding = reducer.fit_transform(dist_train)
    else:
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            spread=spread,
            metric=metric,
            random_state=random_seed
        )
        embedding = reducer.fit_transform(X_train)

    return reducer, embedding


def cluster_umap(data, min_size, min_sample, method, alpha, max_size):
    """ Cluster the UMAP

    @param data: (dataframe) input data
    @param min_size: (int) minimum number of points for a cluster
    @param min_sample: (int) density parameter for the clusterization
    @param method: (str) indicate the method use for the clusterization
    @param alpha: (int) distance parameter for the clusterization
    @return
        n_clusters (int) total number of clusters (excluding noise)
        data (dataframe) input data with an added 'cluster' column
    """
    # Run HDBSCAN clustering
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_size,
        max_cluster_size=max_size,
        min_samples=min_sample,
        cluster_selection_method=method,
        alpha=alpha,
        prediction_data=True
    )
    # clusterer = hdbscan.HDBSCAN(min_cluster_size=min_points)
    data = data.copy()  # avoid modifying original data
    clusterer = clusterer.fit(data[["UMAP_1", "UMAP_2"]].to_numpy())
    data['cluster'] = clusterer.labels_

    # Define number of clusters (excluding noise)
    unique_clusters = sorted(data["cluster"].unique())
    n_clusters = len(unique_clusters) - 1

    return n_clusters, data, clusterer


def plot_mean_topics(topics, clusters, colormap="coolwarm", saving_filename=None):
    """ Based on the topics computed by LDA, reformat them as 2D maps and display all of them as an array of subplots

    @param clusters: (numpy array) list of the clusters
    @param saving_filename: (str) indicate the complete path where to save the plot. If None, the plot is simply
    displayed.
    @param colormap: (str) indicate the colormap to be used for display
    @param topics: (numpy array) 2D array containing all the topics output by the LDA
    """
    n_topics = len(clusters)
    plot_array = np.ceil(np.sqrt(n_topics))
    plot_array = int(plot_array)
    fig, axs = plt.subplots(plot_array, plot_array, figsize=(15, 10))

    if n_topics == 1:
        axs = [axs]

    for n_plot, n_cluster in tqdm(enumerate(clusters), desc="plotting topics..."):
        if n_topics > 1:
            idx = np.unravel_index(n_plot, (plot_array, plot_array))
        else:
            idx = 0

        if topics.ndim == 2:
            topic = squareform(topics[n_plot, :])
        else:
            topic = topics[n_plot, :]
        topic = np.nan_to_num(topic, nan=0)

        sns.heatmap(topic, cmap=colormap, ax=axs[idx])
        axs[idx].get_xaxis().set_visible(False)
        axs[idx].get_yaxis().set_visible(True)
        axs[idx].set_aspect('equal')
        axs[idx].set_title(f'{n_cluster}')

    while n_plot < plot_array * plot_array - 1:
        n_plot += 1
        idx = np.unravel_index(n_plot, (plot_array, plot_array))
        fig.delaxes(axs[idx[0]][idx[1]])

    if saving_filename is not None:
        plt.savefig(saving_filename, dpi=200, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def relabel_clusters(pure_clusters, embedding_data, embedding_pure):
    """ Relabel the clusters based on the associated pure topics. For the remaining clusters not associated to any pure
    topic, they are sorted in descending order of size and relabel with an index > to the number of pure topics.

    @param pure_clusters: (list) for each pure topics, indicate to which cluster it belongs
    @param embedding_data: (dataframe) umap embeddings of the data
    @param embedding_pure: (dataframe) umap embeddings for the reference topics
    @return:
    """
    # Create a mapping for clusters associated with pure topics
    cluster_to_pure = {}
    for pure_idx, cluster_id in enumerate(pure_clusters):
        if cluster_id != -1:  # only consider valid clusters
            cluster_to_pure[int(cluster_id)] = pure_idx

    # Get all cluster labels (excluding noise)
    all_clusters = [c for c in embedding_data["cluster"].unique() if c != -1]

    # Identify clusters without any pure topic
    remaining_clusters = [c for c in all_clusters if c not in cluster_to_pure]

    # Sort remaining clusters by size (descending)
    cluster_sizes = embedding_data["cluster"].value_counts()
    remaining_clusters = sorted(remaining_clusters, key=lambda c: cluster_sizes[c], reverse=True)

    # Start labeling new clusters after the last pure topic index (30)
    next_label = len(pure_clusters)
    for c in remaining_clusters:
        cluster_to_pure[c] = next_label
        next_label += 1

    # Apply the mapping to reassign cluster numbers
    embedding_data["cluster_relabelled"] = embedding_data["cluster"].map(cluster_to_pure)
    embedding_data["cluster_relabelled"] = embedding_data["cluster_relabelled"].fillna(-1)

    # Also relabel df_pure for consistency
    embedding_pure["cluster_relabelled"] = [cluster_to_pure.get(c, -1) for c in predicted_pure]

    return cluster_to_pure


def plot_cluster_umap(data, saving_path, col_name="cluster", reference=None):
    """
    Plot the cluster on the UMAP

    @param data: (dataframe) input data
    @param saving_path: (str) path where to save the plot
    @param col_name: (str) indicate the name of the column containing the cluster assignation
    @param reference: (dataframe) reference topic to plot

    @return
        n_clusters (int) total number of clusters (excluding noise)
        data (dataframe) input data with an added 'cluster' column
    """
    # Separate clustered and noise points
    df_clustered = data[data[col_name] != -1].copy()
    df_noise = data[data[col_name] == -1].copy()

    # Define number of clusters (excluding noise)
    unique_clusters = sorted(df_clustered[col_name].unique())
    n_clusters = len(unique_clusters)

    # Set color palette
    palette = sns.color_palette("tab20", n_colors=n_clusters) \
        if n_clusters <= 20 else sns.color_palette("hls", n_colors=n_clusters)
    cluster_to_color = dict(zip(unique_clusters, palette))

    # Create plot
    plt.figure(figsize=(10, 8))

    # Plot clustered points
    # Plot noise in light gray
    sns.scatterplot(
        data=df_noise,
        x="UMAP_1", y="UMAP_2",
        color="lightgray",
        s=60,
        label="Noise"
    )

    sns.scatterplot(
        data=df_clustered,
        x="UMAP_1", y="UMAP_2",
        hue=col_name,
        palette=cluster_to_color,
        s=60,
        legend=False
    )

    # Plot reference pure topics as black stars
    if reference is not None:
        sns.scatterplot(
            data=reference,
            x="UMAP_1", y="UMAP_2",
            s=150,
            marker="*",
            color="black",
            edgecolor='black',
            legend=False)

    # Annotate cluster numbers
    centroids = df_clustered.groupby(col_name)[["UMAP_1", "UMAP_2"]].mean()
    for cluster_id, row in centroids.iterrows():
        plt.text(row["UMAP_1"] + 0.2, row["UMAP_2"] + 0.2, str(int(cluster_id)), fontsize=10, weight='bold',
                 ha='center', va='center', color='black',
                 bbox=dict(facecolor='white', alpha=0.6, boxstyle='round,pad=0.3'))

    plt.title("HDBSCAN Clustering in UMAP Space")
    # plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(saving_path, dpi=200)


def nn_bootstrap(df, n_repeats):
    """ Compute using bootstrap the nearest neighbours distances between the different points of the distribution

    @param df: (pandas dataframe) contains the UMAP coordinates
    @param n_repeats: (int) number of random split to perform
    @return: distances (list) all the nn distances
    """
    for n in range(n_repeats):
        df1 = df.sample(frac=0.5, random_state=42)  # 50% random sample
        df2 = df.drop(df1.index)
        nn = NearestNeighbors(n_neighbors=1).fit(df1[["UMAP_1", "UMAP_2"]])
        nn_dist, _ = nn.kneighbors(df2[["UMAP_1", "UMAP_2"]])
        if n == 0:
            distances = nn_dist.flatten()
        else:
            distances = np.concatenate([distances, nn_dist.flatten()], axis=0)
    return distances


def plot_ref_vs_cluster_means(df_ref_train, combined_embeddings, n_words, saving_path, colormap="coolwarm"):
    """
    Plot each reference topic (2D heatmap) next to the mean topic of its affiliated cluster.
    The layout arranges all pairs into a roughly square grid of (ref, mean) side-by-side panels.

    @param df_ref_train: DataFrame containing reference topics and 'cluster_relabelled'
    @param combined_embeddings: DataFrame containing all clustered data and their topics
    @param n_words: number of features per topic
    @param saving_path: path to save the resulting figure
    @param colormap: matplotlib colormap for heatmaps
    """

    # Compute mean topic for each cluster (excluding noise)
    cluster_means = {}
    for cluster_id in df_ref_train["cluster_relabelled"].unique():
        if cluster_id == -1:
            continue
        cluster_data = combined_embeddings.loc[
            combined_embeddings["cluster_relabelled"] == cluster_id
        ]
        if len(cluster_data) == 0:
            continue
        clustered_components = np.stack(cluster_data["topic"].values)
        if isinstance(clustered_components[0], np.str_):
            clustered_components = convert_topics(clustered_components)
        cluster_means[cluster_id] = np.mean(clustered_components, axis=0)

    # Determine layout
    ref_valid = df_ref_train[df_ref_train["cluster_relabelled"] != -1]
    n_ref = len(ref_valid)
    n_cols = int(np.ceil(np.sqrt(n_ref))) * 2  # each topic pair = 2 columns
    n_rows = int(np.ceil(n_ref / (n_cols / 2)))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    axes = np.atleast_2d(axes)

    # Iterate through each reference topic
    for i, (idx, row) in enumerate(ref_valid.iterrows()):
        cluster_id = row["cluster_relabelled"]
        if cluster_id not in cluster_means:
            continue

        ref_topic = row["topic"]
        if isinstance(ref_topic, np.str_):
            ref_topic = parse_decomposition_string(ref_topic)
        mean_topic = cluster_means[cluster_id]

        # Reshape topics as square maps (assuming they are distance vectors like in plot_mean_topics)
        side = int(np.sqrt(n_words))
        ref_map = squareform(ref_topic) if ref_topic.size != side * side else ref_topic.reshape(side, side)
        mean_map = squareform(mean_topic) if mean_topic.size != side * side else mean_topic.reshape(side, side)

        # Compute subplot indices
        row_idx = i // (n_cols // 2)
        col_ref = (i % (n_cols // 2)) * 2
        col_mean = col_ref + 1

        # Plot reference topic
        ax_ref = axes[row_idx, col_ref]
        sns.heatmap(ref_map, cmap=colormap, ax=ax_ref, cbar=False)
        ax_ref.set_title(f"Ref #{i} (C{cluster_id})")
        ax_ref.axis("off")

        # Plot mean cluster topic
        ax_mean = axes[row_idx, col_mean]
        sns.heatmap(mean_map, cmap=colormap, ax=ax_mean, cbar=False)
        ax_mean.set_title(f"Cluster {cluster_id} Mean")
        ax_mean.axis("off")

    # Remove empty subplots
    for ax in axes.flat:
        if not ax.has_data():
            fig.delaxes(ax)

    fig.suptitle("Reference Topics vs. Cluster Mean Topics", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(saving_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":

    # -------------------------------------------------------------------
    # Parameters
    root_folder = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training"
    training_folders = ["Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/30_topics_100nm"]
    comparison_folders = ["Pdx1LR_ND_mouse_all_tissues_except_pancreas/30_topics_100nm",
                          "Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/20_topics_100nm",
                          "Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/10_topics_100nm"]
    training_tags = ["Pancreas_pdx1_30_CFMs"]
    comparison_tags = ["Tissues_wo_pancreas_pdx1", "Pancreas_pdx1_20_CFMs", "Pancreas_pdx1_10_CFMs"]
    dest_folder = "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/compare_multiple_training_w_umap"
    reference_folder = "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/reference_data_for_comparison_pdx1"

    # LDA training parameters
    cutoff_dist = 100  # in nm
    folder_template = f"*-components_threshold={cutoff_dist}*"

    # umap parameters
    min_dist = 0.5
    metric = "cosine"  # "jensenshannon"  # "cosine"
    n_neighbors = 50
    n_umap_components = 2
    random_seed = 50
    spread = 1

    # normalization & dimensionality reduction
    normalized = True
    apply_NMF = False
    dim_reduction_components = 60

    # hdbscan parameters
    min_size = 60
    min_sample = 1  # Increase it to break apart long clusters
    method = "eom"  # "eom"  # "leaf"
    alpha = 1.0  # Strength of distance scaling — higher = stricter merging

    # -------------------------------------------------------------------
    # Load the reference model and components
    # model = load(path.join(root_folder, pdx1_pancreas, selected_decomposition, "model.jl"))
    # model = load(path.join(root_folder, selected_decomposition, "trained_model.joblib"))
    # ref_components = model.components_
    # n_components, n_words = ref_components.shape

    ref_components = np.load(path.join(root_folder, reference_folder, "sorted_components.npy"))
    ref_representativity = np.load(path.join(root_folder, reference_folder, "sorted_representativity.npy"))
    n_components, n_words = ref_components.shape

    # -------------------------------------------------------------------
    # Load all the data
    all_components, all_tags, n_trainings_dict = load_data(training_folders + comparison_folders,
                                                           training_tags + comparison_tags,
                                                           folder_template)

    # add the reference components
    all_components = all_components + [ref_components]
    all_tags = all_tags + [["ref"] * n_components]

    # concatenate all the data
    all_components = np.concatenate(all_components, axis=0)
    all_tags = np.concatenate(all_tags, axis=0)

    # return the number of trainings for the train data
    n_trainings = sum([n_trainings_dict[tag] for tag in training_tags]) + 1

    # select the training data based on the affiliated tags
    training_tags.append("ref")
    mask = np.isin(all_tags, training_tags)
    trainings_components = all_components[mask, :]
    trainings_tags = all_tags[mask]

    # -------------------------------------------------------------------
    # Normalize the data
    if normalized:
        all_components = np.clip(all_components, 1e-12, None)
        all_components = all_components / all_components.sum(axis=1, keepdims=True)
    else:
        all_components = np.clip(all_components, 1e-12, None)

    # -------------------------------------------------------------------
    # Create the folders where the trained UMAP reducer and the embeddings will be saved
    results_folder = path.join(root_folder, dest_folder,
                               f"UMAP_{metric}_nn-{n_neighbors}_md-{min_dist}_spread-{spread}_seed-{random_seed}"
                               f"_nmf-{apply_NMF}-{dim_reduction_components}_norm-{normalized}")
    makedirs(results_folder, exist_ok=True)

    hdbscan_folder = path.join(results_folder,
                               f"hdbscan_{method}_msize-{min_size}_msample-{min_sample}_alpha-{alpha}")
    makedirs(hdbscan_folder, exist_ok=True)

    # -------------------------------------------------------------------
    # compute umap and embeddings
    umap_path = path.join(results_folder,
                          f"UMAP_{metric}_nn-{n_neighbors}_md-{min_dist}_spread-{spread}_seed-{random_seed}"
                          f"_nmf-{apply_NMF}-{dim_reduction_components}.joblib")
    embedding_path = path.join(results_folder, f"embedding_{metric}_nn-{n_neighbors}_md-{min_dist}_spread-{spread}_"
                                               f"seed-{random_seed}_nmf-{apply_NMF}-{dim_reduction_components}"
                                               f"_norm-{normalized}.csv")
    ref_embedding_path = path.join(results_folder, f"ref_embedding_{metric}_nn-{n_neighbors}_md-{min_dist}_"
                                                   f"spread-{spread}_seed-{random_seed}"
                                                   f"_nmf-{apply_NMF}-{dim_reduction_components}_norm-{normalized}.csv")

    if path.exists(umap_path) and path.exists(embedding_path):
        reducer = load(umap_path)
        df_train = pd.read_csv(embedding_path)
        df_ref_train = pd.read_csv(ref_embedding_path)
    else:
        # train a UMAP reducer and comp
        training_param = {"apply_NMF": apply_NMF,
                          "NMF_components": dim_reduction_components,
                          "random_seed": random_seed,
                          "metric": metric,
                          "n_neighbors": n_neighbors,
                          "min_dist": min_dist,
                          "spread": spread
                          }
        reducer, embedding = compute_umap_embedding(trainings_components, training_param)

        # save the reducer and embedding computed on the trained data
        dump(reducer, umap_path)
        embedding_df = pd.DataFrame(embedding, columns=["UMAP_1", "UMAP_2"])
        embedding_df["tag"] = trainings_tags

        # # test it on new data
        # mask = np.isin(all_tags, ['Tissues_wo_pancreas_pdx1'])
        # test_components = all_components[mask, :]
        # D_test_to_train = cdist(test_components, trainings_components, metric=jensenshannon)

        df_ref_train = embedding_df[embedding_df["tag"] == "ref"]
        df_train = embedding_df
        df_ref_train.to_csv(ref_embedding_path, index=False)
        df_train.to_csv(embedding_path, index=False)

    df_train["topic"] = [row for row in trainings_components]
    df_ref_train["topic"] = [row for row in ref_components]

    # -------------------------------------------------------------------
    # perform the clusterization using hdbscan
    figname = f"cluster_umap_all_datasets_hdbscan.png"
    fig_path = path.join(hdbscan_folder, figname)
    max_cluster_size = n_trainings * 1.5

    n_clusters, df_train, cluster_model = cluster_umap(df_train, min_size, min_sample, method, alpha,
                                                       max_cluster_size)
    plot_cluster_umap(df_train, fig_path, reference=df_ref_train)

    # check if the clusterization can be further improved using a k-neighbors algorithm
    figname = f"cluster_umap_all_datasets_hdbscan_nncluster.png"
    fig_path = path.join(hdbscan_folder, figname)

    df_train, knn_trained = reassign_noise(df_train)
    plot_cluster_umap(df_train, fig_path, reference=df_ref_train)

    # assign pure topics to clusters and relabel the clusters based on the associated pure / reference topic
    predicted_pure = knn_trained.predict(df_ref_train[["UMAP_1", "UMAP_2"]])
    probablity_pure = knn_trained.predict_proba(df_ref_train[["UMAP_1", "UMAP_2"]])
    relabelling_dict = relabel_clusters(predicted_pure, df_train, df_ref_train)

    figname = f"cluster_umap_all_datasets_hdbscan_nncluster_reassigned.png"
    fig_path = path.join(hdbscan_folder, figname)
    plot_cluster_umap(df_train, fig_path, col_name="cluster_relabelled", reference=df_ref_train)

    # -------------------------------------------------------------------
    # Analyse each dataset separately using the training as reference
    results_df = pd.DataFrame(columns=["dataset", "nn_dist"])
    for tag in tqdm(comparison_tags):

        # for each dataset creates a folder
        comparison_folder = path.join(hdbscan_folder, f"comparison_{tag}")
        makedirs(comparison_folder, exist_ok=True)

        # return the number of trainings for the test data
        n_trainings = n_trainings_dict[tag]

        # compute the embedding for the new set of data
        mask = np.isin(all_tags, [tag])
        test_components = all_components[mask, :]
        test_tags = all_tags[mask]

        test_embedding = reducer.transform(test_components)
        df_test = pd.DataFrame(test_embedding, columns=["UMAP_1", "UMAP_2"])
        df_test["tag"] = test_tags
        df_test["topic"] = [row for row in test_components]

        # compute the nn distance distributions between datasets
        nn = NearestNeighbors(n_neighbors=1).fit(df_test[["UMAP_1", "UMAP_2"]])
        nn_dist, _ = nn.kneighbors(df_train[["UMAP_1", "UMAP_2"]])
        nn_dist = nn_dist.flatten()

        new_data = pd.DataFrame({
            "dataset": tag,
            "nn_dist": nn_dist
        })
        results_df = pd.concat([results_df, new_data], ignore_index=True)

        # df_ref = all_data.loc[all_data["tag"].isin(["Pancreas_pdx1"])]
        # df_target = all_data.loc[all_data["tag"] == tag].copy()
        # n_trainings = len(df_target) / n_components

        # plot the UMAP comparing with the ref dataset
        plt.figure(figsize=(10, 8))
        sns.scatterplot(data=df_train, x="UMAP_1", y="UMAP_2", s=50, alpha=0.4, color="blue", edgecolor='none',
                        legend=True)
        sns.scatterplot(data=df_test, x="UMAP_1", y="UMAP_2", s=50, alpha=0.3, color="red", edgecolor='none',
                        legend=True)
        sns.scatterplot(data=df_ref_train, x="UMAP_1", y="UMAP_2", s=150, marker="*", color="black",
                        edgecolor='black', legend=False)

        mean_distance = nn_dist.mean()
        plt.title(f"Pancreas_pdx1 vs. {tag} - {mean_distance:.4f}")
        plt.legend(["Pancreas_pdx1", tag])
        plt.savefig(path.join(comparison_folder, f"umap_comparison_{tag}.png"), dpi=200)

        # plot the clusters
        figname = f"cluster_umap_{tag}.png"
        fig_path = path.join(comparison_folder, figname)
        predicted_labels = knn_trained.predict(df_test[["UMAP_1", "UMAP_2"]])

        # labels, strengths = hdbscan.approximate_predict(cluster_model, df_test[["UMAP_1", "UMAP_2"]].to_numpy())
        df_test['cluster'] = predicted_labels
        df_test["cluster_relabelled"] = df_test["cluster"].map(relabelling_dict).fillna(-1).astype(int)

        for cluster in range(n_clusters):
            if len(df_test.loc[df_test['cluster'] == cluster]) < n_trainings / 4:
                df_test.loc[df_test['cluster'] == cluster, "cluster"] = -1
        # n_clusters, df2 = cluster_umap(df2, min_size, min_sample, method, alpha)
        plot_cluster_umap(df_test, fig_path, reference=df_ref_train)

        # # Plot reference components vs. their cluster mean components
        figname = "ref_vs_cluster_mean_components.png"
        fig_path = path.join(comparison_folder, figname)
        plot_ref_vs_cluster_means(df_ref_train, df_test, n_words, fig_path)

        # for each cluster, plot the average topic associated
        average_topics = np.zeros((n_clusters, n_words))
        for cluster in range(n_clusters):
            selection = df_test.loc[df_test['cluster'] == cluster]
            if len(selection) > 0:
                clustered_components = np.stack(selection["topic"].values)
                if isinstance(clustered_components[0], np.str_):
                    clustered_components = convert_topics(clustered_components)
                average_topics[cluster, :] = np.mean(clustered_components, axis=0)

        idx = np.where(np.mean(average_topics, axis=1) > 0)
        figname = f"{tag}_mean_topic_cluster.png"
        fig_path = path.join(comparison_folder, figname)
        plot_mean_topics(average_topics[idx[0], :], idx[0], colormap="coolwarm", saving_filename=fig_path)

    # # compare the distance distributions for the different datasets
    # results_df["log_dist"] = np.log10(results_df["nn_dist"])
    # fig, ax = plt.subplots(figsize=(10, 6))
    # sns.violinplot(data=results_df, x="dataset", y="log_dist", inner="quartile", legend=True, linewidth=1.2, ax=ax)
    # for violin in ax.collections:
    #     violin.set_facecolor('none')
    # sns.swarmplot(data=results_df, x="dataset", y="log_dist", hue="dataset", dodge=False, palette="tab10", size=2,
    #               ax=ax)
    # plt.title("Distribution of Nearest Neighbor Distances by Dataset")
    # plt.xlabel("Nearest Neighbor Distance")
    # plt.ylabel("Density")
    # fig.tight_layout()
    # fig_path = path.join(comparison_folder, "nn_distances.png")
    # plt.savefig(fig_path)
