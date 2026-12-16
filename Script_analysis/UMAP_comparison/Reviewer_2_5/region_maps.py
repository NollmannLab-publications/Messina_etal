#!/usr/bin/env python3
"""Condition-specific contact maps for all connected differential UMAP regions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm, ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform


def mean_pairwise_cosine(vectors):
    """Mean cosine over distinct allele pairs, without an NxN matrix."""
    if len(vectors) < 2:
        return np.nan
    norms = np.sqrt(vectors.sum(axis=1, dtype=np.float64))
    if np.any(norms == 0):
        raise ValueError("Unexpected empty contact vector in an assigned region")
    total = np.sum(vectors / norms[:, None], axis=0)
    n = len(vectors)
    return float((total @ total - n) / (n * (n - 1)))


def pearson(a, b):
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or not (a.std() and b.std()):
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def summarize_region(contacts, frame, column, region):
    inside = frame[column].to_numpy() == region
    cell_types = frame.cell_type.to_numpy()
    maps, records = {}, {}
    for kind in ("Exocrine", "Beta", "Pooled"):
        mask = inside if kind == "Pooled" else inside & (cell_types == kind)
        vectors = contacts[mask]
        n = len(vectors)
        mean = vectors.mean(axis=0) if n else np.full(contacts.shape[1], np.nan)
        maps[kind] = mean
        records[kind] = (n, float(mean.sum()) if n else np.nan, mean_pairwise_cosine(vectors))
    maps["Exocrine_minus_Beta"] = maps["Exocrine"] - maps["Beta"]
    return maps, records


def cluster_overview(frame, name, grid_size):
    regions = frame[f"{name}_region"].to_numpy()
    # UMAP returns float32; preserve its original grid boundaries after CSV round-trip.
    xy = frame[[f"{name}_umap1", f"{name}_umap2"]].to_numpy(dtype=np.float32)
    fig, (grid_ax, ax) = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    grid = [np.linspace(lo, hi, 2 * grid_size) for lo, hi in zip(xy.min(0), xy.max(0))]
    bins = tuple(np.clip(np.searchsorted(g, values, side="right") - 1, 0, len(g)-1)
                 for g, values in zip(grid, xy.T))
    cells = np.full((2*grid_size, 2*grid_size), np.nan)
    for x, y, region in zip(*bins, regions):
        if np.isfinite(cells[x,y]) and cells[x,y] != region:
            raise ValueError("Inconsistent saved region assignments in a differential-grid cell")
        cells[x,y] = region
    edges = [np.r_[g, g[-1] + (g[-1]-g[-2])] for g in grid]
    # Show the occupied grid, with white unoccupied pixels and grey unassigned pixels.
    grid_ax.pcolormesh(*edges, np.sign(cells).T, shading="flat",
                       cmap=ListedColormap(["#3267a1","#dddddd","#b54036"]),
                       norm=BoundaryNorm([-1.5,-.5,.5,1.5],3))
    grid_ax.set(title="Connected differential-grid regions",
                xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal")
    ax.scatter(*xy.T, s=1, c="#dddddd", alpha=.65, lw=0, rasterized=True)
    colors = {1: "#b54036", -1: "#3267a1"}
    for region in sorted(np.unique(regions[regions != 0]), key=lambda r: (r < 0, abs(r))):
        mask = regions == region
        ax.scatter(*xy[mask].T, s=3, c=colors[int(np.sign(region))], alpha=.7, lw=0,
                   rasterized=True)
        center = np.median(xy[mask], axis=0)
        # Place the label at the actual assigned allele nearest the median.
        points = xy[mask]
        point = points[np.argmin(np.sum((points - center)**2, axis=1))]
        for target in (ax, grid_ax):
            target.text(*point, str(region), fontsize=9, weight="bold", ha="center", va="center",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0], marker="o", linestyle="", color=c, label=lab)
                       for c, lab in (("#b54036","Exocrine-enriched"),("#3267a1","Beta-enriched"),
                                      ("#dddddd","Unassigned"))], loc="best", frameon=False)
    ax.set(title="Alleles assigned to regions",
           xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal")
    fig.suptitle(name.replace("_", " "))
    return fig


def plot_atlas_page(regions, saved, name, population_sizes):
    fig, axes = plt.subplots(len(regions), 4, figsize=(11, 2.45*len(regions)+.5),
                             squeeze=False, layout="constrained")
    mean_norm = Normalize(0, 1)
    diff_norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    kinds = ("Exocrine", "Beta", "Pooled", "Exocrine_minus_Beta")
    for row, rid in enumerate(regions):
        maps, counts = saved[rid]
        exo_n, beta_n = counts["Exocrine"][0], counts["Beta"][0]
        exo_frac, beta_frac = exo_n/population_sizes["Exocrine"], beta_n/population_sizes["Beta"]
        for col, kind in enumerate(kinds):
            ax = axes[row, col]
            values = maps[kind]
            if np.isfinite(values).any():
                ax.imshow(squareform(values), cmap="RdBu_r" if col == 3 else "Blues",
                          norm=diff_norm if col == 3 else mean_norm, interpolation="none")
            else:
                ax.text(.5, .5, "No alleles" if col != 3 else "Not estimable",
                        transform=ax.transAxes, ha="center", va="center")
            ax.set(xticks=[], yticks=[], aspect="equal")
            if col < 3:
                ax.set_title(f"{kind} · n={counts[kind][0]:,}", fontsize=9)
            else:
                ax.set_title("Exocrine − beta", fontsize=9)
            if col == 0:
                enrichment = "Exo" if rid > 0 else "Beta"
                ax.set_ylabel(f"Region {rid} ({enrichment})\nExo {exo_frac:.1%} · Beta {beta_frac:.1%}",
                              fontsize=9, color="#b54036" if rid > 0 else "#3267a1")
    fig.suptitle(f"{name.replace('_',' ')} · mean contact frequency by differential region", fontsize=12)
    fig.colorbar(ScalarMappable(norm=mean_norm,cmap="Blues"), ax=axes[:,:3],
                 label="Mean binary contact", shrink=.65)
    fig.colorbar(ScalarMappable(norm=diff_norm,cmap="RdBu_r"), ax=axes[:,3],
                 label="Exo − beta", shrink=.65)
    return fig


def save_region_atlas(contacts, frame, output, grid_size=15):
    """Export all signed regions, separate condition means, and descriptive coherence."""
    names = [col[:-7] for col in frame.columns if col.endswith("_region")
             and f"{col[:-7]}_umap1" in frame and f"{col[:-7]}_umap2" in frame]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, array_maps = [], {}
    population_sizes = frame.cell_type.value_counts().to_dict()
    for name in names:
        column = f"{name}_region"
        regions = sorted(frame.loc[frame[column] != 0,column].unique(),
                         key=lambda r: (r < 0, abs(r)))
        saved = {}
        for region in regions:
            maps, counts = summarize_region(contacts, frame, column, region)
            saved[region] = maps, counts
            array_maps.update({f"{name}_{region}_{kind}": squareform(mean) for kind, mean in maps.items()})
            for kind in ("Exocrine","Beta","Pooled"):
                n, mean_contacts, coherence = counts[kind]
                denom = len(frame) if kind == "Pooled" else population_sizes[kind]
                records.append(dict(representation=name, region=region,
                    enrichment="Exocrine" if region > 0 else "Beta", cell_type=kind,
                    n_alleles=n, population_fraction=n/denom, mean_contacts=mean_contacts,
                    exocrine_minus_beta_fraction=(counts["Exocrine"][0]/population_sizes["Exocrine"]
                                                 - counts["Beta"][0]/population_sizes["Beta"]),
                    mean_pairwise_cosine=coherence,
                    exocrine_beta_map_pearson=pearson(maps["Exocrine"], maps["Beta"])))
        with PdfPages(output / f"region_atlas_{name}.pdf") as pdf:
            overview = cluster_overview(frame, name, grid_size)
            pdf.savefig(overview, dpi=240)
            overview.savefig(output / f"region_clusters_{name}.png", dpi=240)
            overview.savefig(output / f"region_clusters_{name}.svg", dpi=240)
            plt.close(overview)
            # Paginate instead of producing one unwieldy figure for many regions.
            for start in range(0, len(regions), 4):
                fig = plot_atlas_page(regions[start:start+4], saved, name, population_sizes)
                pdf.savefig(fig, dpi=240)
                fig.savefig(output / f"region_maps_{name}_page{start//4+1:02d}.png", dpi=240)
                plt.close(fig)
    columns = ["representation","region","enrichment","cell_type","n_alleles",
               "population_fraction","mean_contacts","exocrine_minus_beta_fraction","mean_pairwise_cosine","exocrine_beta_map_pearson"]
    pd.DataFrame(records, columns=columns).to_csv(output / "region_contact_maps_by_condition.csv", index=False)
    np.savez_compressed(output / "region_contact_maps_by_condition.npz", **array_maps)


def load_saved_run(input_dir, run_dir):
    """Reconstruct exact input rows of a previous run, validating source hashes."""
    from reviewer_2_5_umap import POPULATIONS, CELL_TYPES, file_hash, scan_contacts, validate_saved_rows
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    assignments = pd.read_csv(run_dir / "trace_assignments.csv", dtype={"trace_id": str})
    if set(assignments.cell_type) != set(CELL_TYPES):
        raise ValueError("Unexpected populations in saved assignments")
    by_population = {item["population"]: item for item in metadata["populations"]}
    frames, matrices = [], []
    for pop, kind in zip(POPULATIONS, CELL_TYPES):
        item = by_population[pop]
        expected = item["inputs"]["contact"]
        path = input_dir / expected["name"]
        if file_hash(path) != expected["sha256"]:
            raise ValueError(f"{path.name}: input hash differs from original run")
        preprocessing = item["contact_preprocessing"]
        options = {k: preprocessing[k] for k in ("input_kind","distance_unit","contact_threshold_nm")}
        if options["contact_threshold_nm"] is None:
            options["contact_threshold_nm"] = 100.0
        options.update(preprocessing.get("quality_filters", {}))
        _, vectors, kept = scan_contacts(path, materialize=True, **options)
        subset = assignments[assignments.cell_type == kind].copy()
        positions = validate_saved_rows(subset.contact_row.to_numpy(), kept, item)
        frames.append(subset)
        matrices.append(vectors[positions])
    return np.concatenate(matrices), pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    contacts, frame = load_saved_run(args.input_dir, args.run_dir)
    metadata = json.loads((args.run_dir / "run_metadata.json").read_text())
    save_region_atlas(contacts, frame, args.output_dir, metadata["config"]["grid_size"])
    print(f"Regional maps saved in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
