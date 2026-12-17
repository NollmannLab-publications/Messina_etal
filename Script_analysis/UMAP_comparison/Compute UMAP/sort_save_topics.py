#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to plot the topics ordered by representativity
"""

from tqdm import tqdm
from os import path, makedirs
from matplotlib import use
from scipy.spatial.distance import squareform
from simulations.topic_decomposition.Analysis_revision_Messina_et_al.Triangular_plot_topic import plot_pyramid_topic
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
use('Agg')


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
    topic_frequency = topic_frequency[topic_idx]

    return topic_frequency, topic_idx


def plot_decomposition(LDA_decomposition, n_topics, training_path):
    """ Plot a graph illustrating the representativity of each topic for the decompositions

    @param LDA_decomposition:
    @param n_topics:
    @param training_path:
    @return:
    """
    lda_decomposition_ordered = np.empty((0, n_topics), dtype=int)
    idx = np.argmax(LDA_decomposition, axis=1)
    for n_topic in range(n_topics):
        selection = LDA_decomposition[idx == n_topic, :]
        sorted_selection_idx = np.argsort(selection[:, n_topic])[::-1]  # sort them is descending order
        lda_decomposition_ordered = np.concatenate((lda_decomposition_ordered, selection[sorted_selection_idx, :]),
                                                   axis=0)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(1, 1, 1)
    sns.heatmap(lda_decomposition_ordered, cmap="RdBu_r", ax=ax)
    ax.get_xaxis().set_visible(False)
    ax.get_xaxis().set_visible(True)
    saving_filename = path.join(training_path, f'topic_decomposition.png')
    plt.savefig(saving_filename, dpi=150, bbox_inches='tight')
    saving_filename = path.join(training_path, f'topic_decomposition.svg')
    plt.savefig(saving_filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_topics(topics, n_topics, rep, colormap="coolwarm", saving_filename=None):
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


# parameters
# root = "/media/jb/Seagate Expansion Drive/Data_olivier/Human_data_filtered_imputed/30-components_threshold=125.0_maxiters=4000_online_data_prop_1.0_batch_512_normalized_True_imputed_True_b539b5"
# root = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Bintu_HCT116_chr21_WT_40_83/2025_05_12/20_components/20-components_threshold=150.0_maxiters=3000_online_data_prop_1.0_batch_512_normalized_False_imputed_False_b645eb"
root = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Bintu_HCT116_chr21_RAD21_depleted_40_83/2025_05_21_coherence/15-components_threshold=150.0_maxiters=3000_online_data_prop_1.0_batch_512_normalized_False_imputed_False_2a3388"
# root = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/2025_04_4_compare_contact_cutoff/30-components_threshold=200.0_maxiters=4000_online_data_prop_1.0_batch_512_normalized_False_28abc9"
dest = "/home/jb/Desktop/Figures_Olivier/Fig_S10/10_GI/Decomposition_Bintu_RAD21_150nm_2a3388"
library_path = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/data/barcode_list/Bintu_HCT116_chr21_*_40_83"
# library_path = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/data/barcode_list/Pdx1LR_ND_mouse_pancreas_exo_endo"

library = pd.read_csv(library_path)
library["barcode_id"] += 1
locus = {"genes": {}, "CTCF": {}, "CREs": {}}
font_dict = {'title': 20,
             'legend': 17,
             'tick_label': 15}
line_separation = 0.04

# load the data
components = np.load(path.join(root, "components.npy"))
decomposition = np.load(path.join(root, "decomposition_train.npy"))
n_components = len(components)

# sort topics by representativity
representativity, sorted_components_idx = sort_topics_by_representativity(n_components, decomposition, min_weight=0.1)
components = components[sorted_components_idx, :]
decomposition = decomposition[:, sorted_components_idx]

# plot topic decomposition
plot_decomposition(decomposition, n_components, dest)

# save the sorted components as well as the representativiy as npy file
np.save(path.join(dest, "representativity.npy"), representativity)
np.save(path.join(dest, "components.npy"), components)

# replot the maps using the triangular shape and the indications for the pdx1 locus
triangular_plot_path = path.join(dest, f"Triangular_plot")
if not path.exists(triangular_plot_path):
    makedirs(triangular_plot_path, exist_ok=True)

for n in tqdm(range(n_components)):
    filename = path.join(triangular_plot_path, f"CFM_{n}.png")
    plot_pyramid_topic(n, components[n, :], representativity[n], library, locus, filename,
                       font_dict,
                       line_separation)