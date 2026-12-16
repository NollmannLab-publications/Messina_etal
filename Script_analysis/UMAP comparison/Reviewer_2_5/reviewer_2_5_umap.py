#!/usr/bin/env python3
"""Compare raw contacts and 3DTopic weights for the same Pdx1 allele traces.

Requires numpy, scipy, matplotlib, pandas, and umap-learn. Example:
    python reviewer_2_5_umap.py --input-dir /path/to/arrays --output-dir reviewer_2_5

Inputs use the repository's contact_<population>_50p.npy and
decomposition_<population>_50p.npy naming. Optionally add both
contact_<population>_trace_ids.npy and decomposition_<population>_trace_ids.npy
(1-D strings or integers) for each population. If row correspondence is
documented by the common export, use --assume-matched-order.
"""
import argparse
import hashlib
import itertools
import json
import os
import tempfile
from importlib.metadata import version
from math import isqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import griddata
from scipy.ndimage import label
from scipy.spatial.distance import squareform


POPULATIONS = ("Pancreas_ND_exocrine", "Pancreas_ND_endocrine")
CELL_TYPES = ("Exocrine", "Beta")
SETTINGS = dict(metric="cosine", min_dist=0.3, n_neighbors=50,
                n_components=2, random_state=25, n_jobs=1)


def load_population(directory, population, assume_order):
    paths = {kind: directory / f"{kind}_{population}_50p.npy"
             for kind in ("contact", "decomposition")}
    contacts, weights = (np.load(path, mmap_mode="r", allow_pickle=False) for path in paths.values())
    if contacts.ndim != 2 or weights.ndim != 2 or len(contacts) != len(weights):
        raise ValueError(f"{population}: expected paired 2D arrays with equal row counts")
    pairs = contacts.shape[1]
    barcodes = (1 + isqrt(1 + 8 * pairs)) // 2
    if pairs == 0 or barcodes * (barcodes - 1) // 2 != pairs:
        raise ValueError(f"{population}: contacts must use condensed barcode-pair order")
    if len(contacts) < 4 or any(np.any((chunk != 0) & (chunk != 1))
                               for chunk in np.array_split(contacts, max(1, (len(contacts) + 4095) // 4096))):
        raise ValueError(f"{population}: expected binary contact vectors and at least four traces")
    if np.any(~contacts.any(axis=1)):
        raise ValueError(f"{population}: zero-contact traces found. Check the original Fig. 4 export.")
    if weights.shape[1] < 2 or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{population}: invalid CFM weights")
    if not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f"{population}: expected normalized CFM weights")
    id_paths = {kind: directory / f"{kind}_{population}_trace_ids.npy" for kind in paths}
    if any(path.exists() for path in id_paths.values()):
        ids = {kind: np.load(path, allow_pickle=False) for kind, path in id_paths.items()}
        for kind, values in ids.items():
            if values.shape != (len(contacts),) or values.dtype.kind not in "iUSu":
                raise ValueError(f"{population}: invalid {kind} trace IDs")
            ids[kind] = pd.Index(values.astype(str))
            if ids[kind].has_duplicates or "" in ids[kind]:
                raise ValueError(f"{population}: repeated or empty {kind} trace IDs")
        weight_rows = ids["decomposition"].get_indexer(ids["contact"])
        if np.any(weight_rows < 0):
            raise ValueError(f"{population}: contact and CFM trace IDs differ")
        trace_ids = ids["contact"].to_numpy()
        alignment = "Verified by trace ID"
        paths.update({f"{kind}_ids": path for kind, path in id_paths.items()})
    elif assume_order:
        weight_rows = np.arange(len(contacts))
        trace_ids = weight_rows.astype(str)
        alignment = "Assumed common export order"
    else:
        raise ValueError(f"{population}: provide paired trace IDs or use --assume-matched-order "
                         "if the common export guarantees row order")
    metadata = dict(population=population, alignment=alignment, n_traces=len(contacts),
                    inputs={kind: {"name": path.name, "sha256": file_hash(path)}
                            for kind, path in paths.items()})
    return contacts.astype(np.uint8), weights[weight_rows], trace_ids, weight_rows, metadata


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def histograms(points, half_samples, edges, grid_size):
    """Assign bins once per shift before counting each half-sample."""
    valid = np.ones(len(points), dtype=bool)
    indices = []
    for values, bounds in zip(points.T, edges):
        valid &= (values >= bounds[0]) & (values <= bounds[-1])
        indices.append(np.minimum(np.searchsorted(bounds, values, side="right") - 1,
                                  grid_size - 1))
    flat = np.where(valid, indices[0] * grid_size + indices[1], grid_size**2)
    counts = [np.bincount(flat[rows], minlength=grid_size**2 + 1)[:-1]
              for rows in half_samples]
    return np.asarray(counts).reshape(-1, grid_size, grid_size)


def occupancy(coordinates, sizes, grid_size, repetitions, symmetric_filter=False, min_ratio=0):
    """Match the shifted-grid, half-sample occupancy analysis in the revision code."""
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    if np.any(lower == upper):
        raise ValueError("Degenerate UMAP coordinates")
    grid = [np.linspace(lo, hi, 2 * grid_size) for lo, hi in zip(lower, upper)]
    query = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1)
    groups = np.split(coordinates, [sizes[0]])
    samples = [[np.random.RandomState(seed).choice(size, round(size / 2), replace=False).astype(np.int32)
                for seed in range(repetitions)] for size in sizes]
    mean = np.zeros(query.shape[:2])
    std = np.zeros_like(mean)
    shifts = (0, -0.25, 0.25, -0.5, 0.5)
    for shift in itertools.product(shifts, repeat=2):
        offset = np.asarray(shift) * (upper - lower) / grid_size
        edges = [np.linspace(lo, hi, grid_size + 1)
                 for lo, hi in zip(lower + offset, upper + offset)]
        probabilities = []
        for points, half_samples in zip(groups, samples):
            counts = histograms(points, half_samples, edges, grid_size)
            totals = counts.sum(axis=(1, 2), keepdims=True)
            valid = totals[:, 0, 0] > 0
            probabilities.append((counts, totals, valid))
        exo, beta = probabilities
        valid = exo[2] & beta[2]
        if not valid.any():
            raise ValueError("No half-samples within a shifted grid")
        ratio = np.log10((exo[0][valid] / exo[1][valid] + 1e-10) /
                         (beta[0][valid] / beta[1][valid] + 1e-10))
        mean_shift, std_shift = ratio.mean(axis=0), ratio.std(axis=0)
        # Preserve the manuscript rule by default and permit a two-sided sensitivity check.
        cutoff_value = np.abs(mean_shift) if symmetric_filter else mean_shift
        mean_shift[(std_shift > 1) | (cutoff_value > 1)] = 0
        centers = [(edge[1:] + edge[:-1]) / 2 for edge in edges]
        centers = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1).reshape(-1, 2)
        mean += griddata(centers, mean_shift.ravel(), query, method="linear", fill_value=0)
        std += griddata(centers, std_shift.ravel(), query, method="linear", fill_value=0)
    mean /= 25
    std /= 25
    mean[(np.abs(mean) < std) | (np.abs(mean) < min_ratio)] = 0
    bins = tuple(np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 1)
                 for edges, values in zip(grid, coordinates.T))
    occupied = np.zeros_like(mean, dtype=bool)
    occupied[bins] = True
    regions = np.zeros_like(mean, dtype=int)
    for sign in (1, -1):
        ids, _ = label((sign * mean > 0) & occupied)
        counts = np.bincount(ids.ravel())
        ids[counts[ids] < 2] = 0
        trace_counts = np.bincount(ids[bins], minlength=len(counts))
        ranked = sorted(np.unique(ids[ids > 0]), key=lambda k: (-trace_counts[k], k))
        for rank, region in enumerate(ranked, start=1):
            regions[ids == region] = sign * rank
    return grid, mean, regions[bins]


def describe_regions(groups, contacts, cell_types, representation):
    records, maps = [], {}
    for region in np.unique(groups[groups != 0]):
        inside = groups == region
        by_type = [inside & (cell_types == kind) for kind in CELL_TYPES]
        fractions = [mask.sum() / (cell_types == kind).sum()
                     for mask, kind in zip(by_type, CELL_TYPES)]
        records.append(dict(representation=representation, region=region,
                            enrichment="Exocrine" if region > 0 else "Beta",
                            exocrine_n=by_type[0].sum(), beta_n=by_type[1].sum(),
                            exocrine_fraction=fractions[0], beta_fraction=fractions[1],
                            exocrine_minus_beta=fractions[0] - fractions[1]))
        maps[region] = contacts[inside].mean(axis=0)
    return records, maps


def save_comparison(results, contacts, frame, output):
    rows, comparisons, map_outputs = [], [], {}
    maps_by_representation = {}
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    vmax = max(0.01, *(np.abs(result[2]).max() for result in results.values()))
    map_vmax = 0.01
    map_artists = []
    for row, (name, (xy, grid, mean, groups)) in enumerate(results.items()):
        records, maps = describe_regions(groups, contacts, frame.cell_type.to_numpy(), name)
        maps_by_representation[name] = maps
        rows.extend(records)
        map_outputs.update({f"{name}_{region}": squareform(values) for region, values in maps.items()})
        frame[f"{name}_umap1"], frame[f"{name}_umap2"] = xy.T
        frame[f"{name}_region"] = groups
        for color, cell_type in zip(("#b54036", "#3267a1"), CELL_TYPES):
            mask = frame.cell_type == cell_type
            axes[row, 0].scatter(*xy[mask].T, s=1, alpha=0.33, lw=0, c=color,
                                 label=cell_type, rasterized=True)
        im = axes[row, 1].pcolormesh(*grid, mean.T, cmap="RdBu_r", shading="nearest",
                                     vmin=-vmax, vmax=vmax)
        for ax in axes[row, :2]:
            ax.set(xticks=[], yticks=[], aspect="equal")
        axes[row, 0].set_ylabel(name.replace("_", " "))
        for column, sign in ((2, 1), (3, -1)):
            ax = axes[row, column]
            candidates = [r for r in records if r["region"] * sign > 0]
            candidates = [r for r in candidates if sign * r['exocrine_minus_beta'] > 0]
            if not candidates:
                ax.text(.5, .5, "No enriched region", ha="center", va="center")
                ax.set_axis_off()
                continue
            best = max(candidates, key=lambda r: sign * r["exocrine_minus_beta"])
            values = maps[best["region"]]
            map_vmax = max(map_vmax, values.max())
            image = ax.imshow(squareform(values), cmap="magma", vmin=0)
            center = xy[groups == best["region"]].mean(axis=0)
            axes[row, 1].text(*center, str(best["region"]), ha="center", va="center",
                              fontsize=8, bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
            map_artists.append(image)
            ax.set(xlabel=f"Region {best['region']}\nExo {best['exocrine_fraction']:.1%} · Beta {best['beta_fraction']:.1%}",
                   xticks=[], yticks=[])
    for ax, title in zip(axes[0], ("Allele traces", "Differential occupancy",
                                   "Exocrine-enriched map", "Beta-enriched map")):
        ax.set_title(title, fontsize=11)
    axes[0, 0].legend(markerscale=5, frameon=False, loc="best")
    figure.colorbar(im, ax=axes[:, 1], label="log₁₀(exocrine / beta)", shrink=.65)
    for image in map_artists:
        image.set_clim(0, map_vmax)
    if map_artists:
        figure.colorbar(map_artists[0], ax=axes[:, 2:], label="Mean binary contact", shrink=.65)
    for ext in ("pdf", "svg", "png"):
        figure.savefig(output / f"reviewer_2_5_matched_umap.{ext}", dpi=240)
    plt.close(figure)
    raw, cfm = (value[3] for value in results.values())
    for cell_type in (*CELL_TYPES, "Pooled"):
        in_type = np.ones(len(frame), dtype=bool) if cell_type == "Pooled" else frame.cell_type.eq(cell_type)
        for name, sign in zip(CELL_TYPES, (1, -1)):
            a, b = in_type & (raw * sign > 0), in_type & (cfm * sign > 0)
            union = (a | b).sum()
            comparisons.append(dict(cell_type=cell_type, enrichment=name, raw_n=a.sum(),
                                    cfm_n=b.sum(), shared_n=(a & b).sum(), union_n=union,
                                    jaccard=(a & b).sum() / union if union else np.nan))
    columns = ["representation", "region", "enrichment", "exocrine_n", "beta_n",
               "exocrine_fraction", "beta_fraction", "exocrine_minus_beta"]
    pd.DataFrame(rows, columns=columns).to_csv(output / "region_occupancy.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "matched_trace_overlap.csv", index=False)
    baseline = contacts.mean(axis=0)
    agreement = []
    for (raw_id, raw_map), (cfm_id, cfm_map) in itertools.product(
            maps_by_representation["Raw_contacts"].items(),
            maps_by_representation["3DTopic_weights"].items()):
        if raw_id * cfm_id < 0:
            continue
        a, b = raw_map - baseline, cfm_map - baseline
        correlation = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
        in_raw, in_cfm = raw == raw_id, cfm == cfm_id
        agreement.append(dict(raw_region=raw_id, cfm_region=cfm_id,
                              shared_n=(in_raw & in_cfm).sum(),
                              jaccard=(in_raw & in_cfm).sum() / (in_raw | in_cfm).sum(),
                              centered_map_pearson=correlation))
    pd.DataFrame(agreement, columns=["raw_region", "cfm_region", "shared_n", "jaccard",
                                     "centered_map_pearson"]).to_csv(
                                         output / "matched_region_patterns.csv", index=False)
    frame.to_csv(output / "trace_assignments.csv", index=False)
    np.savez_compressed(output / "region_contact_maps.npz", **map_outputs)


def load_config(path):
    with path.open() as stream:
        config = yaml.safe_load(stream)
    settings = {**SETTINGS, **config["umap"]}
    if settings["n_components"] != 2 or settings["n_neighbors"] < 2:
        raise ValueError("This analysis requires a two-dimensional UMAP and >=2 neighbors")
    if (config["grid_size"] < 2 or config["half_samples"] < 2
            or config["min_ratio"] < 0):
        raise ValueError("Invalid occupancy settings")
    config["umap"] = settings
    return config


def embedding(matrix, sizes, settings, name, input_metadata, cache_dir):
    """Reuse only an embedding whose inputs, settings, and UMAP version match."""
    from umap import UMAP

    transform_versions = {p: version(p) for p in (
        "umap-learn", "numpy", "scipy", "scikit-learn", "numba", "pynndescent")}
    cache_spec = dict(representation=name, settings=settings, sizes=sizes,
                      inputs=input_metadata, versions=transform_versions,
                      method="fit_pooled_transform_each_v1")
    key = hashlib.sha256(json.dumps(cache_spec, sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}_{key}.npy"
    if path.exists():
        xy = np.load(path, allow_pickle=False)
        if xy.shape == (sum(sizes), 2) and np.isfinite(xy).all():
            print(f"Using cached {name} embedding", flush=True)
            return xy
    print(f"Computing {name} UMAP ({len(matrix):,} traces)", flush=True)
    reducer = UMAP(**settings)
    # Match the existing fit-on-both-populations and transform-per-population workflow.
    training = np.round(matrix, 8).astype(matrix.dtype, copy=False)
    reducer.fit(training)
    xy = np.concatenate([reducer.transform(group) for group in np.split(matrix, [sizes[0]])])
    if not np.isfinite(xy).all():
        raise ValueError(f"{name}: UMAP returned nonfinite coordinates")
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as stream:
        temporary = Path(stream.name)
        np.save(stream, xy)
    os.replace(temporary, path)
    return xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("parameters.yml"))
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).with_name(".cache"))
    parser.add_argument("--assume-matched-order", action="store_true")
    parser.add_argument("--half-samples", type=int, help="Override the configured resampling count")
    parser.add_argument("--symmetric-filter", action="store_true",
                        help="Apply the shifted-grid cutoff to absolute log-ratios")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.half_samples is not None:
        config["half_samples"] = args.half_samples
    if config["half_samples"] < 2:
        parser.error("--half-samples must be at least 2")
    datasets = [load_population(args.input_dir, population, args.assume_matched_order)
                for population in POPULATIONS]
    if datasets[0][0].shape[1] != datasets[1][0].shape[1]:
        raise ValueError("The two populations must have identical barcode-pair counts")
    if datasets[0][1].shape[1] != datasets[1][1].shape[1]:
        raise ValueError("The two populations must have the same number of reference CFMs")
    contacts, weights = (np.concatenate([dataset[index] for dataset in datasets])
                         for index in (0, 1))
    sizes = [len(dataset[0]) for dataset in datasets]
    if sum(sizes) <= config["umap"]["n_neighbors"]:
        raise ValueError("The pooled dataset must contain more traces than n_neighbors")
    frame = pd.DataFrame(dict(cell_type=np.repeat(CELL_TYPES, sizes),
                              trace_id=np.concatenate([data[2] for data in datasets]),
                              contact_row=np.concatenate([np.arange(size) for size in sizes]),
                              cfm_row=np.concatenate([data[3] for data in datasets])))
    input_metadata = [data[4] for data in datasets]
    del datasets
    results = {}
    for name, matrix in (("Raw_contacts", contacts), ("3DTopic_weights", weights)):
        xy = embedding(matrix, sizes, config["umap"], name, input_metadata, args.cache_dir)
        print(f"Calculating differential occupancy for {name}", flush=True)
        results[name] = (xy, *occupancy(xy, sizes, config["grid_size"], config["half_samples"],
                                       symmetric_filter=args.symmetric_filter,
                                       min_ratio=config["min_ratio"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_comparison(results, contacts, frame, args.output_dir)
    metadata = dict(config=config, symmetric_filter=args.symmetric_filter,
                    populations=input_metadata,
                    versions={p: version(p) for p in ("umap-learn", "numpy", "scipy", "pandas",
                                                      "matplotlib", "scikit-learn", "numba", "pynndescent")})
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results saved in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
