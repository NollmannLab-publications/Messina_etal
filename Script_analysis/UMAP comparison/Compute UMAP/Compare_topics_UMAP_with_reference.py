#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to compare multiple trainings for a given dataset (for example Pancreas Pdx1) with a reference
decomposition. The idea is to check whether trainings are similar and if this can be used to define the consensus.
This script was written for the revision of OM's paper.
"""
from joblib import dump, load
from os import path, makedirs
from matplotlib import use
from tqdm import tqdm
from glob import glob
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
# from skimage.metrics import structural_similarity as ssim
from scipy.stats import pearsonr
# from sklearn.mixture import GaussianMixture
from sklearn.semi_supervised import LabelSpreading
from scipy.spatial.distance import squareform
from simulations.topic_decomposition.Analysis_revision_Messina_et_al.Triangular_plot_topic import plot_pyramid_topic
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import umap
import hdbscan
import json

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


def load_dataset(csv_path, data_path, ref_model, sorting_index, umap_model, tag=None):
    """ Load multiple trainings and combined them into a single dataframe

    @param csv_path: (str) path to the csv file containing the combined trainings (should exist if the function was
    already used once)
    @param data_path: (str) path to the trainings folder
    @param ref_model: (object) LDA trained model for the reference training
    @param sorting_index: (array) index that were used to sort the reference topics (associated to the selected model)
    based on representativity - the model does not output topics in representativity.
    @param umap_model: (object) UMAP trained model
    @param tag: (str) indicate the origin of the sample
    @return:
        embeddings_to_compare: (dataframe) combined trainings
    """
    if not path.exists(csv_path):
        components_files = glob(data_path)
        n_trainings = len(components_files)
        embeddings_to_compare = []

        for n_file, file in tqdm(enumerate(components_files)):
            new_components = np.load(file)
            new_decomposition = ref_model.transform(new_components)
            new_decomposition = new_decomposition[:, sorting_index]
            new_embedding = umap_model.transform(new_decomposition)
            new_df = pd.DataFrame(new_embedding, columns=["UMAP_1", "UMAP_2"])
            new_df["topic"] = [row for row in new_components]
            new_df["decomposition"] = n_file
            embeddings_to_compare.append(new_df)

        embeddings_to_compare = pd.concat(embeddings_to_compare, ignore_index=True)
        embeddings_to_compare["sample"] = tag
        embeddings_to_compare["n_trainings"] = n_trainings
        embeddings_to_compare.to_csv(csv_path)
    else:
        embeddings_to_compare = pd.read_csv(csv_path)

    return embeddings_to_compare


def plot_topics(topics, n_topics, rep, colormap="RdBu", saving_filename=None):
    """ Based on the topics computed by LDA, reformat them as 2D maps and display all of them as an array of subplots

    @param rep: (numpy array) list the representativity for all topics
    @param n_topics: (int) number of topics used for the decomposition
    @param saving_filename: (str) indicate the complete path where to save the plot. If None, the plot is simply
    displayed.
    @param colormap: (str) indicate the colormap to be used for display
    @param topics: (numpy array) 2D array containing all the topics output by the LDA
    """
    plot_array = np.ceil(np.sqrt(n_topics)).astype('int')
    fig, axs = plt.subplots(plot_array, plot_array, figsize=(15, 10))

    if n_topics == 1:
        axs = [axs]

    for n_plot in tqdm(range(n_topics), desc="plotting topics..."):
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
        if rep is not None:
            axs[idx].set_title(f'{n_plot}: {np.around(rep[n_plot] * 100, decimals=1)}%')
        else:
            axs[idx].set_title(f'{n_plot}')

    while n_plot < plot_array * plot_array - 1:
        n_plot += 1
        idx = np.unravel_index(n_plot, (plot_array, plot_array))
        fig.delaxes(axs[idx[0]][idx[1]])

    if saving_filename is not None:
        plt.savefig(saving_filename, dpi=200, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_mean_topics(topics, frequency, clusters, colormap="RdBu", saving_filename=None):
    """ Based on the topics computed by LDA, reformat them as 2D maps and display all of them as an array of subplots

    @param frequency: (numpy array) indicate for each cluster the percentage of training assigned to it
    @param clusters: (numpy array) list of the clusters
    @param saving_filename: (str) indicate the complete path where to save the plot. If None, the plot is simply
    displayed.
    @param colormap: (str) indicate the colormap to be used for display
    @param topics: (numpy array) 2D array containing all the topics output by the LDA
    """
    n_topics = len(clusters)
    plot_array = np.ceil(np.sqrt(n_topics)).astype('int')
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
        axs[idx].set_title(f'{n_cluster} - {frequency[n_plot]}%')

    while n_plot < plot_array * plot_array - 1:
        n_plot += 1
        idx = np.unravel_index(n_plot, (plot_array, plot_array))
        fig.delaxes(axs[idx[0]][idx[1]])

    if saving_filename is not None:
        plt.savefig(saving_filename, dpi=200, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def sort_topics_by_representativity(n_topics, LDA_decomposition, min_weight=0.2):
    """ Using the topic decomposition, sort the topic by their representativity.

    @param min_weight: (float) minimum weight threshold above which the topic is considered relevant
    @param n_topics: (int) number of topics output by the LDA analysis
    @param LDA_decomposition: (np.array) topic decomposition for each cell - indicates the weight associated to each
    topic for the decomposition
    @return: topic_frequency (np.array) : frequency of finding each topic within the data (after sorting)
             topic_idx (np.array) : indices used to sort the topics by representativity
    """
    topic_representation = [len(LDA_decomposition[LDA_decomposition[:, n] > min_weight, n])
                            for n in range(n_topics)]
    topic_representation = np.array(topic_representation)
    topic_idx = np.argsort(topic_representation)[::-1]
    topic_frequency = topic_representation / LDA_decomposition.shape[0]

    return topic_frequency, topic_idx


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
        hue="Best_topic",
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
            hue="Best_topic",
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
                str(int(row["Best_topic"])),
                fontsize=9,
                weight='bold',
                ha='left',
                va='center'
            )

    plt.title("UMAP of LDA Topics")
    plt.legend(title="Top Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(saving_path)


def plot_components_umap(n_plots, umap_coordinates_to_compare, umap_coordinates_ref, saving_path):
    """ Plot in the umap space the ref topics and the ones computed from other decompositions

    @param n_plots: (int) number of decompositions to compare
    @param umap_coordinates_to_compare: (dataframe) embeddings of the all the topics of the different trainings
    @param umap_coordinates_ref: (dataframe) embedding of the pure topics
    @param saving_path: (str) path indicating where to save the figure
    """
    palette = sns.color_palette("tab20", n_colors=n_plots) if n_plots <= 20 else (
        sns.color_palette("hls", n_colors=n_plots))

    fig = plt.figure(figsize=(10, 8))

    # Plot decompositions as scatter points colored by decomposition index
    sns.scatterplot(
        data=umap_coordinates_to_compare,
        x="UMAP_1", y="UMAP_2",
        hue="decomposition",
        palette=palette,
        s=50,
        alpha=0.7,
        edgecolor='none',
        legend=False
    )

    # Plot reference pure topics as black stars
    sns.scatterplot(
        data=umap_coordinates_ref,
        x="UMAP_1", y="UMAP_2",
        s=250,
        marker="*",
        color="black",
        edgecolor='black',
        legend=False
    )

    plt.title("Projection of Multiple Decompositions into Reference UMAP Space")
    # plt.legend(title="Decomposition", bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
    plt.tight_layout()
    plt.savefig(saving_path)


def cluster_umap(data, min_size, min_sample, method, alpha):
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
        min_samples=min_sample,
        cluster_selection_method=method,
        alpha=alpha,
        prediction_data=True
    )
    # clusterer = hdbscan.HDBSCAN(min_cluster_size=min_points)
    data = data.copy()  # avoid modifying original data
    clusterer = clusterer.fit(data[["UMAP_1", "UMAP_2"]].to_numpy())
    data['cluster'] = clusterer.labels_
    # data['cluster'] = clusterer.fit_predict(data[["UMAP_1", "UMAP_2"]].to_numpy())  # -1 = noise

    # Define number of clusters (excluding noise)
    unique_clusters = sorted(data["cluster"].unique())
    n_clusters = len(unique_clusters) - 1

    return n_clusters, data, clusterer


def plot_cluster_umap(data, saving_path, col_name="Cluster", reference=None, cluster_to_color=None):
    """
    Plot the cluster on the UMAP

    @param data: (dataframe) input data
    @param saving_path: (str) path where to save the plot
    @param col_name: (str) indicate the name of the column containing the cluster assignation
    @param reference: (dataframe) reference topic to plot
    @param cluster_to_color : (dict) assign tab20 color to cluster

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
    if cluster_to_color is None:
        palette = sns.color_palette("tab20", n_colors=n_clusters) \
            if n_clusters <= 20 else sns.color_palette("hls", n_colors=n_clusters)
        cluster_to_color = dict(zip(unique_clusters, palette))

    # Create plot
    fig = plt.figure(figsize=(10, 8))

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

        for topic_id, row in reference.iterrows():
            plt.text(row["UMAP_1"] + 0.35, row["UMAP_2"] + 0.35, str(int(topic_id)),
                     fontsize=15, weight='bold', ha='center', va='center', color='black',
                     bbox=dict(facecolor='white', alpha=0.6, boxstyle='round,pad=0.3'))
    # # Annotate cluster numbers
    # centroids = df_clustered.groupby(col_name)[["UMAP_1", "UMAP_2"]].mean()
    # for cluster_id, row in centroids.iterrows():
    #     plt.text(row["UMAP_1"]+0.2, row["UMAP_2"]+0.2, str(int(cluster_id)), fontsize=10, weight='bold',
    #              ha='center', va='center', color='black',
    #              bbox=dict(facecolor='white', alpha=0.6, boxstyle='round,pad=0.3'))

    plt.title("HDBSCAN Clustering in UMAP Space")
    # plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.axis('off')
    plt.gca().set_frame_on(False)
    plt.tight_layout()
    plt.savefig(saving_path + ".svg", dpi=200)
    plt.savefig(saving_path + ".png", dpi=200)
    plt.close(fig)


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


def reassign_noise_label_spreading(embedding_data, n_neighbors=15, kernel='knn', alpha=0.2):
    """
    Reassign noise points (-1) in a UMAP embedding using Label Spreading.

    @param embedding_data: (DataFrame) UMAP embedding with HDBSCAN cluster labels.
    @param n_neighbors: (int) number of neighbors for the graph construction (used if kernel='knn')
    @param kernel: (str) either 'knn' or 'rbf'
    @param alpha: (float) clamping factor controlling the amount of label diffusion (0 = strong diffusion)
    @return:
        embedding_data: (DataFrame) updated with reassigned clusters
        label_model: (LabelSpreading) trained model
    """
    df = embedding_data.copy()
    X = df[["UMAP_1", "UMAP_2"]].to_numpy()
    y = df["cluster"].to_numpy()

    # Convert -1 (noise) to -1, rest are labeled
    y_masked = np.where(y == -1, -1, y)

    # Initialize label spreading
    label_model = LabelSpreading(kernel=kernel, n_neighbors=n_neighbors, alpha=alpha, max_iter=30)
    label_model.fit(X, y_masked)

    # Predict new labels
    y_pred = label_model.transduction_

    # Optional: filter low-confidence assignments (optional thresholding)
    probs = label_model.label_distributions_
    max_probs = probs.max(axis=1)
    y_pred[max_probs < 0.9] = -1  # optional confidence filter

    # Update dataframe
    df["cluster_labelspread"] = y_pred
    return df, label_model


def build_relabelling_dict(predicted_ref, embedding_data):
    """
    Build a mapping from original cluster IDs to relabelled topic-based IDs.

    @param predicted_ref: (list or array) cluster ID predicted for each pure topic
    @param embedding_data: (DataFrame) embedding with 'cluster' column
    @return:
        relabelling_dict: {old_cluster_id: new_cluster_id}
    """
    # Associate each pure topic with its cluster
    relabelling_dict = {}
    for pure_idx, cluster_id in enumerate(predicted_ref):
        if cluster_id != -1:  # ignore noise
            relabelling_dict[cluster_id] = pure_idx

    # Get remaining clusters not linked to a pure topic
    all_clusters = [c for c in embedding_data["cluster"].unique() if c != -1]
    remaining_clusters = [c for c in all_clusters if c not in relabelling_dict]

    # Sort remaining clusters by size (descending)
    cluster_sizes = embedding_data["cluster"].value_counts()
    remaining_clusters = sorted(remaining_clusters, key=lambda c: cluster_sizes[c], reverse=True)

    # Continue numbering after pure topics
    next_label = len(predicted_ref)
    for c in remaining_clusters:
        relabelling_dict[c] = next_label
        next_label += 1

    return relabelling_dict


def relabel_clusters(embedding_data, relabelling_dict, col_source="cluster", col_target="cluster_relabelled"):
    """
    Reassign cluster IDs based on a provided relabelling dictionary.

    @param embedding_data: (DataFrame) embedding with a cluster column
    @param relabelling_dict: (dict) {old_cluster_id: new_cluster_id}
    @param col_source: (str) name of column containing original cluster IDs
    @param col_target: (str) name of new column to store relabelled IDs
    @return:
        embedding_data (DataFrame) with a new column of relabelled cluster IDs
    """
    df = embedding_data.copy()
    df[col_target] = df[col_source].map(relabelling_dict)
    df[col_target] = df[col_target].fillna(-1)
    return df


def plot_mean_topics_comparison(topics_current, topics_reference, frequency, clusters,
                                label_current="20 CFMs", label_reference="30 CFMs",
                                colormap="RdBu", saving_filename=None):
    """
    Compare average topics between current and reference datasets.
    Displays each topic pair as a heatmap:
    - upper triangle: current tag
    - lower triangle: reference tag

    @param topics_current: (numpy array) average topics of the current dataset
    @param topics_reference: (numpy array) average topics of the reference dataset
    @param frequency: (numpy array) indicate for each cluster the percentage of training assigned to it
    @param clusters: (numpy array) list of the clusters
    @param label_current: (str) indicate the label to use for the current topics
    @param label_reference: (str) indicate the label to use for the reference topics
    @param colormap: (str) colormap used for display
    @param saving_filename: (str) path where to save the plot
    """

    n_topics = len(clusters)
    plot_array = np.ceil(np.sqrt(n_topics)).astype(int)
    fig, axs = plt.subplots(plot_array, plot_array, figsize=(15, 10))

    if n_topics == 1:
        axs = np.array([[axs]])

    for n_plot, n_cluster in enumerate(clusters):
        idx = np.unravel_index(n_plot, (plot_array, plot_array))
        topic_cur = squareform(topics_current[n_plot, :])
        topic_ref = squareform(topics_reference[n_plot, :])

        # renormalize the maps
        vmin = min(topic_cur.min(), topic_ref.min())
        vmax = max(topic_cur.max(), topic_ref.max())
        topic_cur_norm = (topic_cur - topic_cur.min()) / (topic_cur.max() - topic_cur.min())
        topic_ref_norm = (topic_ref - topic_ref.min()) / (topic_ref.max() - topic_ref.min())

        # Combine upper (current) and lower (reference) triangles
        combined = np.triu(topic_cur_norm) + np.tril(topic_ref_norm)

        sns.heatmap(combined, cmap=colormap, ax=axs[idx],
                    cbar=False, square=True, rasterized=True)
        # axs[idx].set_title(f'{n_cluster} - {frequency[n_plot]}%')
        axs[idx].set_xticks([])
        axs[idx].set_yticks([])

        # add black line along the main diagonal
        axs[idx].plot([0, combined.shape[0]], [0, combined.shape[1]], color='black', linewidth=2.0)
        axs[idx].plot([0, combined.shape[1] - 0], [0., 0.], color='red', linewidth=2.0)  # top
        axs[idx].plot([0, combined.shape[1] - 0], [combined.shape[0] - 0, combined.shape[0] - 0],
                      color='black', linewidth=2.0)  # bottom
        axs[idx].plot([0, 0], [0, combined.shape[0] - 0], color='black', linewidth=2.0)  # left
        axs[idx].plot([combined.shape[1] - 0, combined.shape[1] - 0], [0, combined.shape[0] - 0],
                      color='red', linewidth=2.0)  # right

    # add axis
    first_ax = axs[0, 0]
    first_ax.set_ylabel(label_reference, fontsize=25, fontweight='bold')
    first_ax.xaxis.set_label_position('top')
    first_ax.set_xlabel(label_current, fontsize=25, fontweight='bold', labelpad=10, color='red')

    # remove unused subplots
    for n_plot in range(n_topics, plot_array ** 2):
        idx = np.unravel_index(n_plot, (plot_array, plot_array))
        fig.delaxes(axs[idx])

    plt.tight_layout()
    if saving_filename is not None:
        plt.savefig(saving_filename + ".svg",
                    dpi=200,
                    bbox_inches='tight',
                    transparent=True,
                    format='svg'
                    )
        plt.savefig(saving_filename + ".png",
                    dpi=200,
                    bbox_inches='tight',
                    transparent=True,
                    format='png'
                    )
        plt.close(fig)
    else:
        plt.show()


def cluster_consistency(df):
    """
    Compute intra-cluster similarity metrics (Pearson and SSIM).

    Parameters
    ----------
    df : (pandas dataframe) contains input data - CFMs and assignated clusters

    Returns
    -------
    metrics : dict
        {cluster_id: {"mean_pearson": ..., "mean_ssim": ..., "n_topics": ...}}
    """
    metrics = {}
    labels = df['cluster_relabelled'].to_numpy()
    topics = np.stack(df["topic"].values)
    if isinstance(topics[0], np.str_):
        topics = convert_topics(topics)

    for cluster_id in np.unique(labels):
        if cluster_id == -1:  # skip noise
            continue
        cluster_topics = topics[labels == cluster_id]
        n = len(cluster_topics)
        if n < 2:
            continue
        pearsons, ssims = [], []
        for i in tqdm(range(n)):
            for j in range(i+1, n):
                t1, t2 = cluster_topics[i], cluster_topics[j]
                t1 = squareform(t1)
                t2 = squareform(t2)
                pearsons.append(pearsonr(t1.flatten(), t2.flatten())[0])
                # ssims.append(ssim(t1, t2, data_range=t2.max() - t2.min()))
        metrics[cluster_id] = {
            "mean_pearson": np.median(pearsons),
            "std_pearson": np.std(pearsons),
            # "mean_ssim": np.median(ssims),
            # "std_ssim": np.std(ssims),
            "n_topics": n
        }
    return metrics


# def relabel_clusters(pure_clusters, embedding_data, embedding_pure):
#     """ Relabel the clusters based on the associated pure topics. For the remaining clusters not associated to any pure
#     topic, they are sorted in descending order of size and relabel with an index > to the number of pure topics.
#
#     @param pure_clusters: (list) for each pure topics, indicate to which cluster it belongs
#     @param embedding_data: (dataframe) umap embeddings of the data
#     @param embedding_pure: (dataframe) umap embeddings for the reference topics
#     @return:
#     """
#     # Create a mapping for clusters associated with pure topics
#     cluster_to_pure = {}
#     for pure_idx, cluster_id in enumerate(pure_clusters):
#         if cluster_id != -1:  # only consider valid clusters
#             cluster_to_pure[cluster_id] = pure_idx
#
#     # Get all cluster labels (excluding noise)
#     all_clusters = [c for c in embedding_data["cluster_labelspread"].unique() if c != -1]
#
#     # Identify clusters without any pure topic
#     remaining_clusters = [c for c in all_clusters if c not in cluster_to_pure]
#
#     # Sort remaining clusters by size (descending)
#     cluster_sizes = embedding_data["cluster_labelspread"].value_counts()
#     remaining_clusters = sorted(remaining_clusters, key=lambda c: cluster_sizes[c], reverse=True)
#
#     # Start labeling new clusters after the last pure topic index (30)
#     next_label = len(pure_clusters)
#     for c in remaining_clusters:
#         cluster_to_pure[c] = next_label
#         next_label += 1
#
#     # Apply the mapping to reassign cluster numbers
#     embedding_data["cluster_relabelled"] = embedding_data["cluster_labelspread"].map(cluster_to_pure)
#     embedding_data["cluster_relabelled"].fillna(-1, inplace=True)  # keep noise as -1
#
#     # Also relabel df_pure for consistency
#     embedding_pure["cluster_relabelled"] = [cluster_to_pure.get(c, -1) for c in predicted_pure]
#
#     return embedding_data, embedding_pure, cluster_to_pure
#
# # # Use joblib to load just the metadata - DOES NOT WORK ANYMORE. THERE IS A VERSION ISSUE FOR NUMBA AND UMAP
# # paper_data_path = "/mnt/PALM_dataserv/DATA/Olivier/Thesis/Mouse_project/Topic_analysis/Post_processing_2024/Decomposition_Paper/201bis_PDX1LR_30_components_contact_Brain_ND_all_Kidney_ND_all_Liver_ND_all_Lung_ND_all_Lymphnode_ND_all_Pancreas_HFD_endocrine_Pancreas_HFD_exocrine_Pancreas_ND_endocrine_Pancreas_ND_exocrine_Thymus_ND_all"
# # umap_path = path.join(paper_data_path, "Analysis/Umaps/trained_umap_reducer.joblib")
# # original_model_path = path.join(paper_data_path, "trained_model.joblib")


if __name__ == "__main__":

    # ======================================================================================================
    # PARAMETERS
    # ======================================================================================================

    # load the latest decompositions for pdx1
    root_folder = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training"
    pancreas_pdx1 = "Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/30_topics_100nm"
    pancreas_pdx1_10cfms = "Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/10_topics_100nm"
    pancreas_pdx1_20cfms = "Pdx1LR_ND_mouse_pancreas_exo_endo/trainings/20_topics_100nm"
    tissue_pdx1 = "Pdx1LR_ND_mouse_all_tissues_except_pancreas/30_topics_100nm"
    tissue_pdx1_20cfms = "Pdx1LR_ND_mouse_all_tissues_except_pancreas/20_topics_100nm"
    pancreas_ins2 = "ins2HR_ND_mouse_pancreas/barcode_efficiency_55"
    tissue_ins2 = "ins2HR_ND_mouse_all_tissues_except_pancreas/barcode_efficiency_55"
    pancreas_isl1 = "isl1LR_ND_mouse_pancreas"
    selected_model = "Pdx1LR_ND_mouse_pancreas_exo_endo/ref_decomposition/201bis_PDX1LR_30_components_contact_Brain_ND_all_Kidney_ND_all_Liver_ND_all_Lung_ND_all_Lymphnode_ND_all_Pancreas_HFD_endocrine_Pancreas_HFD_exocrine_Pancreas_ND_endocrine_Pancreas_ND_exocrine_Thymus_ND_all"
    decompositions_folder = "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/reference_data_for_comparison_pdx1"
    umap_trainings = "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/umap_trainings"
    dest_folder = "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/compare_multiple_trainings_w_ref"
    # dest_folder = "Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/compare_multiple_training_10vs30_cfms"

    # define the ref_tags = data type on which the analysis will be performed (UMAP & clusterization)
    ref_tags = ["pancreas_pdx1"]

    # define the tags that will be used for the comparison
    compare_tags = ["pancreas_pdx1", "tissue_pdx1", "tissue_pdx1_20cfms", "pancreas_pdx1_10cfms", "pancreas_pdx1_20cfms"]

    # umap parameters
    min_dist = 0.3
    metric = "cosine"  # "euclidean"  # "cosine"
    n_neighbors = 50
    n_umap_components = 2
    spread = 1
    random_seed = 25

    # hdbscan parameters
    min_size = 75
    min_sample = 1  # Increase it to break apart long clusters
    method = "eom"  # "eom"  # "leaf"
    alpha = 1.  # Strength of distance scaling — higher = stricter merging

    # update the dest_folder based on the UMAP parameters and hdbscan
    results_folder_umap = path.join(root_folder, dest_folder,
                                    f"umap_{metric}_md-{min_dist}_nn-{n_neighbors}_c-{n_umap_components}_sp-{spread}"
                                    f"_rs-{random_seed}")
    results_folder_dbscan = path.join(results_folder_umap, f"dbscan_{method}_size-{min_size}_sample-{min_sample}"
                                                           f"_a-{alpha}")
    makedirs(results_folder_umap, exist_ok=True)
    makedirs(results_folder_dbscan, exist_ok=True)

    # ======================================================================================================
    # REFERENCE UMAP AND DECOMPOSITION
    # ======================================================================================================

    # select the reference LDA decomposition
    model = load(path.join(root_folder, selected_model, "trained_model.joblib"))
    components = np.load(path.join(root_folder, decompositions_folder, "sorted_components.npy"))
    representativity = np.load(path.join(root_folder, decompositions_folder, "sorted_representativity.npy"))
    representativity_sorting_index = np.load(path.join(root_folder, decompositions_folder, "sorting_index.npy"))
    decomposition = np.load(path.join(root_folder, decompositions_folder, "decomposition_Pancreas_ND_exocrine_50p.npy"))
    n_traces, n_components = decomposition.shape
    _, n_words = components.shape

    # plot the reorganized topics (to check the order is the same that in the paper)
    if not path.exists(path.join(results_folder_umap, "MFCs_sorted.png")):
        topic_filepath = path.join(root_folder, results_folder_umap, "MFCs_sorted.png")
        plot_topics(components, n_components, representativity, colormap="RdBu", saving_filename=topic_filepath)

    # perform an umap computation or load a previously saved decomposition
    umap_filename = f"umap_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.joblib"
    umap_filepath = path.join(root_folder, umap_trainings, umap_filename)
    if not path.exists(umap_filepath):
        reducer = umap.UMAP(min_dist=min_dist,  # default 0.1
                            metric=metric,  # manhattan euclidean hamming  minkowski
                            n_neighbors=n_neighbors,
                            n_components=n_umap_components,
                            random_state=1)

        reducer.fit(decomposition)
        dump(reducer, umap_filepath)
    else:
        reducer = load(umap_filepath)

    # compute the embedding for the pure topics
    pure_path = path.join(root_folder, results_folder_umap, "pure_topics.csv")
    if not path.exists(path.join(results_folder_umap, "pure_topics.csv")):
        pure_topics = np.zeros((n_components, n_components))
        np.fill_diagonal(pure_topics, 1)
        embedding_pure_topics = reducer.transform(pure_topics)
        df_pure = pd.DataFrame(embedding_pure_topics, columns=["UMAP_1", "UMAP_2"])
        df_pure["Best_topic"] = np.argmax(pure_topics, axis=1)
        df_pure.to_csv(pure_path)
    else:
        df_pure = pd.read_csv(pure_path)

    # ======================================================================================================
    # LOAD DATASETS
    # ======================================================================================================

    embedding_dict = {}
    tags = ref_tags + compare_tags

    for tag in tags:
        # csv_path = path.join(root_folder, dest_folder, "trainings",
        #                      f"{tag}_trainings_{metric}_{min_dist}_{n_neighbors}_{n_umap_components}_{random_seed}.csv")
        csv_path = path.join(results_folder_umap,
                             f"{tag}_trainings_{metric}_md-{min_dist}_nn-{n_neighbors}_uc-{n_umap_components}_"
                             f"rs-{random_seed}.csv")
        data_path = path.join(root_folder, eval(tag), '**', 'components*.npy')
        # ref_path = path.join(root_folder, selected_decomposition)
        embedding_dict[tag] = load_dataset(csv_path, data_path, model, representativity_sorting_index, reducer,
                                           tag=tag)

        figname = f"umap_{metric}_md-{min_dist}_nn-{n_neighbors}_uc-{n_umap_components}_rs{random_seed}_{tag}.png"
        fig_path = path.join(results_folder_umap, figname)
        n_trainings = embedding_dict[tag]["n_trainings"].drop_duplicates().to_list()[0]
        plot_components_umap(n_trainings, embedding_dict[tag], df_pure, fig_path)

    combined_embeddings = pd.concat(
        [embedding_dict[key] for key in ref_tags if key in embedding_dict],
        ignore_index=True)

    embeddings_to_compare = pd.concat(
        [embedding_dict[key] for key in compare_tags if key in embedding_dict],
        ignore_index=True)

    # ======================================================================================================
    # CLUSTERIZATION USING THE REFERENCE DATASETS
    # ======================================================================================================
    # perform clusterization of the reference data et plot the results
    n_clusters, combined_embeddings, cluster_model = cluster_umap(combined_embeddings,
                                                                  min_size,
                                                                  min_sample,
                                                                  method,
                                                                  alpha)

    # curate the clusters using a label_spreading algo based on knn - reassign the noise if possible
    n_neighbors_spreading = 30
    alpha_spreading = 0.2
    combined_embeddings, ls_model = reassign_noise_label_spreading(combined_embeddings,
                                                                   n_neighbors=n_neighbors_spreading,
                                                                   kernel='knn',
                                                                   alpha=alpha_spreading)

    # combined_embeddings, knn = reassign_noise(combined_embeddings)

    # assign pure topics to clusters and relabel the clusters based on the associated pure / reference topic
    predicted_pure = ls_model.predict(df_pure[["UMAP_1", "UMAP_2"]].to_numpy())
    cluster_relabelling_dict = build_relabelling_dict(predicted_pure, combined_embeddings)
    combined_embeddings = relabel_clusters(combined_embeddings, cluster_relabelling_dict,
                                           col_source="cluster_labelspread",
                                           col_target="cluster_relabelled")
    df_pure["cluster_relabelled"] = [cluster_relabelling_dict.get(c, -1) for c in predicted_pure]

    # assign clusters to the other datasets
    predicted_clusters = ls_model.predict(embeddings_to_compare[["UMAP_1", "UMAP_2"]].to_numpy())
    embeddings_to_compare["cluster_labelspread"] = predicted_clusters
    embeddings_to_compare = relabel_clusters(embeddings_to_compare, cluster_relabelling_dict,
                                             col_source="cluster_labelspread",
                                             col_target="cluster_relabelled")

    # probablity_pure = ls_model.predict_proba(df_pure[["UMAP_1", "UMAP_2"]])
    # combined_embeddings, df_pure, relabelling_dict = relabel_clusters(predicted_pure, combined_embeddings, df_pure)

    # map colormap to keep the same organization before and after cluster re-assignation (only the label of the
    # clusters will change on the graph)
    orig_clusters = sorted(c for c in combined_embeddings["cluster"].unique() if c != -1)
    n_clusters = len([c for c in orig_clusters if c != -1])
    if n_clusters <= 20:
        palette = sns.color_palette("tab20", n_colors=n_clusters)
    else:
        palette = sns.color_palette("hls", n_colors=n_clusters)
    original_cluster_colors = dict(zip(orig_clusters, palette))
    relabelled_colors = {new_id: original_cluster_colors[old_id]
                         for old_id, new_id in cluster_relabelling_dict.items()
                         if old_id in original_cluster_colors}

    # # plot the results for the reference data
    # figname = (f"all_data_cluster_size-{min_size}_sample-{min_sample}_methods-{method}_a-{alpha}"
    #            f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}.svg")
    # fig_path = path.join(results_folder_dbscan, figname)
    # plot_cluster_umap(combined_embeddings, fig_path,
    #                   col_name="cluster_relabelled",
    #                   reference=df_pure,
    #                   cluster_to_color=relabelled_colors)

    # ======================================================================================================
    # FOR EACH CLUSTER COMPUTE THE AVERAGE COMPONENTS
    # ======================================================================================================
    embedding = combined_embeddings.loc[combined_embeddings['sample'].isin(ref_tags)]
    cluster_counts = embedding["cluster_relabelled"].value_counts().sort_index()
    n_cluster = len(cluster_counts) - 1
    n_trainings = sum(embedding["n_trainings"].drop_duplicates().to_list())

    ref_average_topics = np.zeros((n_clusters, n_words))
    ref_average_topics_freq = np.zeros((n_clusters,))

    # compute metrics for each cluster and save the result
    cluster_metrics = cluster_consistency(embedding)
    cluster_metrics = pd.DataFrame.from_dict(cluster_metrics, orient='index')
    cluster_metrics.index.name = "cluster_id"
    filename = (f"reference_cluster_metrics_{min_size}_sample-{min_sample}_methods-{method}_a-{alpha}"
               f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}.csv")
    metrics_path = path.join(results_folder_dbscan, filename)
    cluster_metrics.to_csv(metrics_path, float_format="%.4f")

    # compute mean topics
    for i, cluster in enumerate(range(n_clusters)):
        selection = embedding.loc[embedding['cluster_relabelled'] == cluster]
        if len(selection) > 0:
            clustered_components = np.stack(selection["topic"].values)
            if isinstance(clustered_components[0], np.str_):
                clustered_components = convert_topics(clustered_components)
            ref_average_topics[cluster, :] = np.mean(clustered_components, axis=0)
            ref_average_topics_freq[cluster] = np.around(len(selection) / n_trainings, decimals=2)

    # ======================================================================================================
    # USING THE GLOBAL MODEL, CLUSTER EACH DATASET INDEPENDENTLY
    # ======================================================================================================
    for tag in ref_tags + compare_tags:
        if tag in ref_tags:
            embedding = combined_embeddings.loc[combined_embeddings['sample'] == tag]
        else:
            embedding = embeddings_to_compare.loc[embeddings_to_compare['sample'] == tag]

        n_trainings = embedding["n_trainings"].drop_duplicates().to_list()[0]

        # return the amount of data not assign to any cluster and the average data per cluster
        cluster_counts = embedding["cluster_relabelled"].value_counts().sort_index()
        n_cluster = len(cluster_counts) - 1
        if -1 in cluster_counts.index:
            p_unassigned = cluster_counts[-1] / len(embedding) * 100
        else:
            p_unassigned = 0
        mean_occupancy = cluster_counts[0:n_cluster - 1].mean()
        std_occupancy = cluster_counts[0:n_cluster - 1].std()
        print(f"For the following condition : {tag}")
        print(f"percentage of unassigned data : {np.around(p_unassigned, decimals=1)}%")
        print(f"In average, the percentage of occupancy for each cluster is : "
              f"{np.around(mean_occupancy / n_trainings * 100, decimals=1)}% +/-"
              f"{np.around(std_occupancy / n_trainings * 100, decimals=1)}")

        # cleanup the clusters that do not contain enough data
        for label in np.unique(embedding["cluster_relabelled"]):
            if label == -1:
                continue  # skip existing noise
            if len(embedding[embedding["cluster_relabelled"] == label]) < n_trainings / 10:
                embedding.loc[embedding["cluster_relabelled"] == label, "cluster_relabelled"] = -1

        figname = (f"{tag}_cluster_{min_size}_sample-{min_sample}_methods-{method}_a-{alpha}"
                   f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}")
        fig_path = path.join(results_folder_dbscan, figname)
        plot_cluster_umap(embedding, fig_path,
                          col_name="cluster_relabelled",
                          reference=df_pure,
                          cluster_to_color=relabelled_colors)

        # save embedding as npy file (for figures)
        npy_name = (f"{tag}_cluster_{min_size}_sample-{min_sample}_methods-{method}_a-{alpha}"
                    f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}.npy")
        npy_path = path.join(results_folder_dbscan, npy_name)
        np.save(npy_path, embedding)

        # for each cluster, plot the average topic associated to each cluster
        average_topics = np.zeros((n_clusters, n_words))
        average_topics_freq = np.zeros((n_clusters,))

        for i, cluster in enumerate(range(n_clusters)):
            selection = embedding.loc[embedding['cluster_relabelled'] == cluster]
            if len(selection) > 0:
                clustered_components = np.stack(selection["topic"].values)
                if isinstance(clustered_components[0], np.str_):
                    clustered_components = convert_topics(clustered_components)
                average_topics[cluster, :] = np.mean(clustered_components, axis=0)
                average_topics_freq[cluster] = np.around(len(selection) / n_trainings, decimals=2)

        compare_tags = ["tissue_pdx1", "tissue_pdx1_20cfms", "pancreas_pdx1_10cfms", "pancreas_pdx1_20cfms"]
        if tag in ["tissue_pdx1", "pancreas_pdx1"]:
            label_current = "30 CFMs"
        elif tag in ["tissue_pdx1_20cfms", "pancreas_pdx1_20cfms"]:
            label_current = "20 CFMs"
        elif tag in ["tissue_pdx1_10cfms", "pancreas_pdx1_10cfms"]:
            label_current = "10 CFMs"
        else:
            label_current = tag

        idx = np.where(np.mean(average_topics, axis=1) > 0)
        figname = (f"{tag}_comparison_mean_topic_cluster_{min_size}"
                   f"_sample-{min_sample}_methods-{method}_a-{alpha}"
                   f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}")
        fig_path = path.join(results_folder_dbscan, figname)
        plot_mean_topics_comparison(average_topics[idx[0], :], ref_average_topics[idx[0], :],
                                    average_topics_freq[idx[0]], idx[0],
                                    label_current="Mean CFMs",
                                    label_reference="Ref CFMs",
                                    colormap="RdBu_r",
                                    saving_filename=fig_path)

        # If the tag corresponds to the reference, perform a comparison between the reference topic and
        # the mean computed for each cluster associated to a reference topic.

        if tag in ref_tags:
            pure_topic_labels = np.array([i for i, c in enumerate(predicted_pure) if c != -1])
            idx = np.where(np.mean(average_topics, axis=1) > 0)[0]  # clusters that exist in this condition
            valid = np.intersect1d(idx, pure_topic_labels)  # keep only those that correspond to an assigned pure topic

            figname = (f"{tag}_comparison_mean_topic_cluster_vs_pure_{min_size}"
                       f"_sample-{min_sample}_methods-{method}_a-{alpha}"
                       f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}")
            fig_path = path.join(results_folder_dbscan, figname)
            pure_ref_topics = components  # sorted pure topics / CFMs
            plot_mean_topics_comparison(
                average_topics[valid, :],
                pure_ref_topics[valid, :],
                average_topics_freq[valid],
                valid,
                label_current="Mean CFMs",
                label_reference="Ref CFMs",
                colormap="RdBu_r",
                saving_filename=fig_path
            )

        # save average topics as npy file (for figures)
        npy_name = (f"{tag}_mean_topic_cluster_{min_size}_sample-{min_sample}_methods-{method}_a-{alpha}"
                    f"_nn-{n_neighbors_spreading}_a-{alpha_spreading}.npy")
        npy_path = path.join(results_folder_dbscan, npy_name)
        np.save(npy_path, average_topics)

        # plot the triangular topics
        library = pd.read_csv(path.join("/home/jb/Desktop/Test_traces/2025_FOF_format/data", "barcode_list", "Pdx1LR_ND_mouse_pancreas_exocrine"))
        library["barcode_id"] += 1
        with open("/home/jb/Repositories/lab_scripts/simulations/topic_decomposition/Analysis_revision_Messina_et_al/locus_pdx1_LR.json", 'r') as f:
            locus_dict = json.load(f)
        font_dict = {'title': 20,
                     'legend': 17,
                     'tick_label': 15}
        line_separation = 0.04

        triangular_plot_path = path.join(results_folder_dbscan, f"Triangular_plot_{tag}")
        makedirs(triangular_plot_path, exist_ok=True)

        for n, mean_map in tqdm(enumerate(average_topics)):
            mean_freq = average_topics_freq[n]
            filename = path.join(triangular_plot_path, f"Mean_topic_cluster_{n}.svg")
            plot_pyramid_topic(n, mean_map, mean_freq, library, locus_dict, filename,
                               font_dict,
                               line_separation)
            filename = path.join(triangular_plot_path, f"Mean_topic_cluster_{n}.png")
            plot_pyramid_topic(n, mean_map, mean_freq, library, locus_dict, filename,
                               font_dict,
                               line_separation)
