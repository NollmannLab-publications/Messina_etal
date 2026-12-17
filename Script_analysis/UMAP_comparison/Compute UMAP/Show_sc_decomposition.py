#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
Created on Sat April 5th 2025
@author: jb

This script is used to plot a decomposition of a contact map showing the three most important topics
"""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from os import path, mkdir
from scipy.spatial.distance import squareform
from matplotlib import use
from joblib import load
from tqdm import tqdm
from glob import glob
from pathlib import Path
import h5py
use('TkAgg')


def load_model(path):
    """ Function used to load a previously trained model for LDA (from scikit-learn website)

    @param path: (str) complete path indicating where to save the object and with which filename
    @return model: (class) instantiation of an LDA class
    """
    model = load(path)
    return model


def heatmap_with_colorbar(ax, data, cmap, title, c_limits=None):
    """
    Plot a heatmap on a given axes with a manual colorbar of the same height.
    """
    # Plot the heatmap without the automatic colorbar.
    if c_limits is None:
        hm = sns.heatmap(data, cmap=cmap, ax=ax, cbar=False)
    else:
        hm = sns.heatmap(data, cmap=cmap, ax=ax, cbar=False, vmax=c_limits)
    ax.set_title(title)
    ax.set_aspect('equal')

    # Create a divider for the axes to append the colorbar axes.
    # divider = make_axes_locatable(ax)
    # cax = divider.append_axes("right", size="5%", pad=0.05)
    # Create the colorbar using the mappable from the heatmap.
    # plt.colorbar(hm.collections[0], cax=cax)


if __name__ == '__main__':

    # define the parameters
    # ---------------------
    root_folder = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format"
    tag = "Pdx1LR_ND_mouse_pancreas_exo_endo"
    key_word = "201bis_PDX1LR_30_components_contact_Brain_ND_all_Kidney_ND_all_Liver_ND_all_Lung_ND_all_Lymphnode_ND_all_Pancreas_HFD_endocrine_Pancreas_HFD_exocrine_Pancreas_ND_endocrine_Pancreas_ND_exocrine_Thymus_ND_all"
    saving_folder = "training/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/sorted_data_for_paper"
    contact_threshold = 100
    weight_threshold = 0.25

    # look for the components files matching the parameters
    # -----------------------------------------------------
    starting_folder = Path(path.join(root_folder, 'training', f'{tag}'))
    keyword_folder = starting_folder.rglob(key_word)
    selected_folders = []
    for folder in keyword_folder:
        if any(folder.glob('components*.npy')):
            selected_folders.append(folder)

    # loop over the folder to analyze the topics
    # ------------------------------------------
    for folder in sorted(selected_folders):

        # dest_folder = path.join(folder, "decomposition_examples")
        dest_folder = path.join(root_folder, saving_folder, "decomposition_examples")
        if not path.exists(dest_folder):
            mkdir(dest_folder)

        model_name = glob(path.join(folder, '*model*.joblib'))
        model = load(model_name[0])
        components = model.components_
        pwd_raw_data = np.load(path.join(root_folder, 'data', 'pwd', 'Pdx1LR_ND_mouse_pancreas_exo_endo.npy'))
        efficiency_raw_data = np.load(path.join(root_folder, 'data', 'barcode_efficiency', 'Pdx1LR_ND_mouse_pancreas_exo_endo.npy'))

        # convert pwd to contact
        contact_raw_data = np.asarray(pwd_raw_data <= contact_threshold, dtype=int)
        contact_raw_data_higher = np.asarray(pwd_raw_data <= contact_threshold + 50, dtype=int)

        # select the traces with at least
        pwd_raw_data = pwd_raw_data[efficiency_raw_data > 0.85]
        contact_raw_data = contact_raw_data[efficiency_raw_data > 0.85]
        contact_raw_data_higher = contact_raw_data_higher[efficiency_raw_data > 0.85]

        # apply the model to decompose the contact into topics
        decomposition = model.transform(contact_raw_data)

        # look for the traces where at least three topics have a weight above the weight_threshold value
        for row_index, row in tqdm(enumerate(decomposition)):
            # Check if there are at least 3 values above threshold (meaning three topics with a representation above the
            # specified threshold weight_threshold)
            if np.sum(row > weight_threshold) >= 3:

                # Get the indices of the top 3 highest values in descending order
                top6_idx = np.argsort(row)[-6:][::-1]

                # plot the result in a figure and save the data
                fig, axs = plt.subplots(3, 3, figsize=(15, 17))

                d_min = np.min(pwd_raw_data[row_index, :])
                pwd_map = squareform(pwd_raw_data[row_index, :])
                np.fill_diagonal(pwd_map, np.around(d_min))
                contact_map = squareform(contact_raw_data[row_index, :])
                contact_map_higher = squareform(contact_raw_data_higher[row_index, :])

                heatmap_with_colorbar(axs[0, 0], pwd_map, "coolwarm_r", 'Pairwise distance\nmap', c_limits=700)
                heatmap_with_colorbar(axs[0, 1], contact_map, "binary", 'Contact map\n (100 nm)')
                heatmap_with_colorbar(axs[0, 2], contact_map_higher, "binary", 'Contact map\n (150 nm)')

                for n, idx in enumerate(top6_idx):
                    topic = squareform(components[idx, :])
                    title = f'{np.around(decomposition[row_index, idx] * 100, decimals=1)}%'
                    if n < 3:
                        heatmap_with_colorbar(axs[1, n], topic, "coolwarm", title)
                    else:
                        heatmap_with_colorbar(axs[2, n - 3], topic, "coolwarm", title)

                # save the data associated to the selected trace
                # see commented section for the code use to open the h5 file and read the data
                with h5py.File(path.join(dest_folder, f"data_{row_index}.h5"), "w") as f:
                    f.create_dataset("pwd", data=pwd_map)
                    f.create_dataset("contact", data=contact_map)
                    for n, idx in enumerate(top6_idx):
                        topic = squareform(components[idx, :])
                        weight = np.around(decomposition[row_index, idx] * 100, decimals=1)
                        f.create_dataset(f"topic_{n}", data=topic)
                        f.create_dataset(f"weight_{n}", data=weight)
                    f.attrs["description"] = f"data_trace_{row_index}"

                # tr_index = 6
                # data_folder = "/mnt/grey/DATA/users/JB/Topic_analysis/2025_FOF_format/training/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/sorted_data_for_paper/decomposition_examples"
                #
                # with h5py.File(path.join(data_folder, f"data_{tr_index}.h5"), "r") as f:
                #     # read datasets
                #     pwd_map = f["pwd"][:]
                #     contact_map = f["contact"][:]
                #
                #     topics = {}
                #     weights = {}
                #     for n in range(6):
                #         topics[f"topic_{n}"] = f[f"topic_{n}"][:]
                #         weights[f"weight_{n}"] = f[f"weight_{n}"][()]
                #
                #     # read attributes
                #     description = f.attrs["description"]

                # Loop through all axes to apply formatting
                for ax in axs.flat:
                    # Remove y-axis ticks and labels
                    ax.tick_params(axis='y', which='both', left=False, labelleft=False)
                    # Optionally adjust x-axis tick labels (if needed)
                    ax.get_xaxis().set_visible(True)
                    ticks = np.arange(0, 24 + 1, 4)
                    ax.set_xticks(ticks)
                    ax.set_xticklabels(ticks, fontsize=25)

                    # Adjust the title font properties
                    ax.title.set_fontsize(30)

                    # Make sure all spines are visible (i.e., add a box)
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_linewidth(1.5)
                        spine.set_color('black')

                # Save the figure with tight layout so that all labels are included
                plt.savefig(path.join(dest_folder, f"decomposition_{row_index}.png"),
                            dpi=200, bbox_inches='tight')
                plt.savefig(path.join(dest_folder, f"decomposition_{row_index}.svg"),
                            dpi=200, bbox_inches='tight')
                plt.close(fig)

