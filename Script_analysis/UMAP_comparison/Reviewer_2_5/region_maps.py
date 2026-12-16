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
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform


def positive_probability(value):
    """Argparse validator for finite, positive probability-scale limits."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number in (0, 1]") from exc
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("expected a finite number in (0, 1]")
    return number


def colormap_name(value):
    if value not in matplotlib.colormaps:
        raise argparse.ArgumentTypeError(f"unknown Matplotlib colormap: {value}")
    return value


def add_plot_options(parser):
    parser.add_argument("--contact-vmax", type=positive_probability, default=.6,
                        help="Upper color limit for all mean contact maps (default 0.6)")
    parser.add_argument("--difference-vmax", type=positive_probability, default=.5,
                        help="Symmetric absolute color limit for exo-beta maps (default 0.5)")
    parser.add_argument("--contact-cmap", type=colormap_name, default="RdBu_r",
                        help="Mean-map colormap (default RdBu_r: blue low, red high)")
    parser.add_argument("--difference-cmap", type=colormap_name, default="RdBu_r",
                        help="Difference-map colormap (default RdBu_r: blue negative, red positive)")
    parser.add_argument("--map-shape", choices=("square", "triangle"), default="square",
                        help="Atlas map geometry (triangle matches Fig. 4h-i orientation)")


def plot_options(args):
    return {key: getattr(args, key) for key in
            ("contact_vmax", "difference_vmax", "contact_cmap", "difference_cmap", "map_shape")}


def draw_contact_map(ax, values, cmap, norm, map_shape):
    """Plot unmodified frequencies, as a square or a rotated upper triangle."""
    matrix = squareform(values)
    n = len(matrix)
    if map_shape == "square":
        return ax.imshow(matrix, cmap=cmap, norm=norm, interpolation="none")
    i, j = np.triu_indices(n, 1)
    centers = np.column_stack(((i+j)/2+1, (j-i)/2))
    offsets = np.array([[-.5, 0], [0, -.5], [.5, 0], [0, .5]])
    artist = PolyCollection(centers[:,None,:]+offsets[None,:,:], array=values,
                            cmap=cmap, norm=norm, edgecolors="none", antialiased=False)
    ax.add_collection(artist)
    ax.set(xlim=(.5, n+.5), ylim=(0,n/2), aspect="equal")
    return artist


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


def plot_atlas_page(regions, saved, name, population_sizes, *, contact_vmax=.6,
                    difference_vmax=.5, contact_cmap="RdBu_r",
                    difference_cmap="RdBu_r", map_shape="square"):
    fig, axes = plt.subplots(len(regions), 4, figsize=(11, (1.7 if map_shape == "triangle" else 2.45)*len(regions)+.5),
                             squeeze=False, layout="constrained")
    mean_norm = Normalize(0, contact_vmax, clip=True)
    diff_norm = TwoSlopeNorm(vmin=-difference_vmax, vcenter=0, vmax=difference_vmax)
    kinds = ("Exocrine", "Beta", "Pooled", "Exocrine_minus_Beta")
    for row, rid in enumerate(regions):
        maps, counts = saved[rid]
        exo_n, beta_n = counts["Exocrine"][0], counts["Beta"][0]
        exo_frac, beta_frac = exo_n/population_sizes["Exocrine"], beta_n/population_sizes["Beta"]
        for col, kind in enumerate(kinds):
            ax = axes[row, col]
            values = maps[kind]
            if np.isfinite(values).any():
                draw_contact_map(ax, values, difference_cmap if col == 3 else contact_cmap,
                                 diff_norm if col == 3 else mean_norm, map_shape)
            else:
                ax.text(.5, .5, "No alleles" if col != 3 else "Not estimable",
                        transform=ax.transAxes, ha="center", va="center")
            ax.set(xticks=[], yticks=[], aspect="equal")
            if map_shape == "triangle":
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if np.isfinite(values).any():
                    n_barcodes = len(squareform(values))
                    ax.set_xticks(sorted(set([1, *range(5, n_barcodes+1, 5), n_barcodes])))
                    ax.tick_params(axis="x", labelsize=6, length=2, pad=1)
            if col < 3:
                ax.set_title(f"{kind} · n={counts[kind][0]:,}", fontsize=9)
            else:
                ax.set_title("Exocrine − beta", fontsize=9)
            if col == 0:
                if rid is None:
                    ax.set_ylabel("All selected alleles", fontsize=9)
                else:
                    enrichment = "Exo" if rid > 0 else "Beta"
                    ax.set_ylabel(f"Region {rid} ({enrichment})\nExo {exo_frac:.1%} · Beta {beta_frac:.1%}",
                                  fontsize=9, color="#b54036" if rid > 0 else "#3267a1")
    fig.suptitle(f"{name.replace('_',' ')} · mean contact frequency", fontsize=12)
    fig.colorbar(ScalarMappable(norm=mean_norm,cmap=contact_cmap), ax=axes[:,:3],
                 label="Mean binary contact", shrink=.85, extend="max" if contact_vmax < 1 else "neither")
    fig.colorbar(ScalarMappable(norm=diff_norm,cmap=difference_cmap), ax=axes[:,3],
                 label="Exo − beta", shrink=.85, extend="both" if difference_vmax < 1 else "neither")
    return fig


def save_region_atlas(contacts, frame, output, grid_size=15, *, contact_vmax=.6,
                      difference_vmax=.5, contact_cmap="RdBu_r",
                      difference_cmap="RdBu_r", map_shape="square"):
    """Export all signed regions, separate condition means, and descriptive coherence."""
    names = [col[:-7] for col in frame.columns if col.endswith("_region")
             and f"{col[:-7]}_umap1" in frame and f"{col[:-7]}_umap2" in frame]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, array_maps = [], {}
    population_sizes = frame.cell_type.value_counts().to_dict()
    settings = dict(contact_vmax=contact_vmax, difference_vmax=difference_vmax,
                    contact_cmap=contact_cmap, difference_cmap=difference_cmap, map_shape=map_shape)
    (output / "region_plot_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    # Provide an ensemble reference with identical scales; no additional filtering.
    ref_maps, ref_counts = {}, {}
    for kind in ("Exocrine", "Beta", "Pooled"):
        vectors = contacts if kind == "Pooled" else contacts[frame.cell_type.to_numpy() == kind]
        ref_maps[kind] = vectors.mean(axis=0)
        ref_counts[kind] = (len(vectors), float(ref_maps[kind].sum()), np.nan)
    ref_maps["Exocrine_minus_Beta"] = ref_maps["Exocrine"] - ref_maps["Beta"]
    fig = plot_atlas_page([None], {None: (ref_maps, ref_counts)}, "Ensemble reference",
                          population_sizes, **settings)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(output / f"ensemble_contact_maps.{ext}", dpi=300)
    plt.close(fig)
    np.savez_compressed(output / "ensemble_contact_maps.npz",
                        **{kind: squareform(values) for kind, values in ref_maps.items()})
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
                    exocrine_beta_map_pearson=pearson(maps["Exocrine"], maps["Beta"]),
                    ensemble_map_pearson=pearson(maps[kind], ref_maps[kind])))
        with PdfPages(output / f"region_atlas_{name}.pdf") as pdf:
            overview = cluster_overview(frame, name, grid_size)
            pdf.savefig(overview, dpi=240)
            overview.savefig(output / f"region_clusters_{name}.png", dpi=240)
            overview.savefig(output / f"region_clusters_{name}.svg", dpi=240)
            plt.close(overview)
            # Paginate instead of producing one unwieldy figure for many regions.
            for start in range(0, len(regions), 4):
                fig = plot_atlas_page(regions[start:start+4], saved, name, population_sizes, **settings)
                pdf.savefig(fig, dpi=240)
                for ext in ("png", "pdf", "svg"):
                    fig.savefig(output / f"region_maps_{name}_page{start//4+1:02d}.{ext}", dpi=300)
                plt.close(fig)
    columns = ["representation","region","enrichment","cell_type","n_alleles",
               "population_fraction","mean_contacts","exocrine_minus_beta_fraction","mean_pairwise_cosine","exocrine_beta_map_pearson","ensemble_map_pearson"]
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
    add_plot_options(parser)
    args = parser.parse_args()
    contacts, frame = load_saved_run(args.input_dir, args.run_dir)
    metadata = json.loads((args.run_dir / "run_metadata.json").read_text())
    save_region_atlas(contacts, frame, args.output_dir, metadata["config"]["grid_size"], **plot_options(args))
    print(f"Regional maps saved in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
