#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#

"""
This script is used to plot the UMAP from the csv files saved from Computed_UMAP_embeddings.npy.
"""

from glob import glob
from os import path
from matplotlib import use
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
use('Agg')


# Define the folder where the UMAP csv files are saved and which conditions to analyse
root = "/media/jb/Seagate Expansion Drive/Data_olivier/Pdx1LR_ND_mouse_pancreas_exo_endo/Additional_analysis/embeddings_for_paper/embeddings_cosine_0.3_50_2_25"
tissue = "Pancreas_ND"
dest_folder = "/home/jb/Desktop/Figures_Olivier/Fig_S8/S8_E"

# Open the csv file and concatenate the data if necessary
data_files = glob(path.join(root, f"*{tissue}*csv"))
data = []
for file in data_files:
    data.append(pd.read_csv(file))

data = pd.concat(data)
n_topics = len(data["best_topic_idx"].drop_duplicates())

# Load the data for the pure topics
pure_data_file = glob(path.join(root, "*pure_topics*csv"))
pure_data = pd.read_csv(pure_data_file[0])

# Plot the umap and save it as svg file USING THE FIRST BEST TOPIC as colormap
palette = sns.color_palette("tab20", n_colors=n_topics) if n_topics <= 20 else (
    sns.color_palette("hls", n_colors=n_topics))

fig = plt.figure(figsize=(10, 8))
sns.scatterplot(
    data=data,
    x="UMAP_1", y="UMAP_2",
    # hue="best_topic_idx",
    hue="second_topic_idx",
    palette=palette,
    s=50,
    alpha=0.7,
    edgecolor='none',
    legend=False
)

sns.scatterplot(
    data=pure_data,
    x="UMAP_1", y="UMAP_2",
    hue="best_topic_idx",
    palette=palette,
    s=250,
    marker="*",
    alpha=0.7,
    edgecolor='black',
    legend=False
)

for _, row in pure_data.iterrows():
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

saving_path = path.join(dest_folder, f"umap_{tissue}.svg")
plt.savefig(saving_path, dpi=150)