#!/usr/bin/env python3
"""Analyze raw Pdx1 contact maps; optionally compare with matched 3DTopic weights.

Requires numpy, scipy, matplotlib, pandas, and umap-learn. Example:
    python reviewer_2_5_umap.py --input-dir /path/to/arrays --output-dir reviewer_2_5

Raw mode needs only contact_<population>_50p.npy (square matrices or condensed
vectors). Use --mode matched to also load decomposition_<population>_50p.npy.
For matched mode optionally add both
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


def scan_contacts(path, materialize=False):
    """Inspect condensed vectors or trace-by-square contact matrices in chunks.

    The repository's Hi-M preprocessing converts missing pairs to zero and
    flattens the strict upper triangle. Nonbinary data are not thresholded here.
    """
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    info = dict(shape=list(data.shape), dtype=str(data.dtype),
                size_bytes=path.stat().st_size)
    if data.dtype.kind not in "biuf":
        raise ValueError(f"{path.name}: expected real numeric or boolean maps")
    if data.ndim == 3 and data.shape[1] == data.shape[2] and data.shape[1] >= 2:
        barcodes = data.shape[1]
        pairs = barcodes * (barcodes - 1) // 2
        upper = np.triu_indices(barcodes, k=1)
        layout = "square_matrices"
    elif data.ndim == 2:
        pairs = data.shape[1]
        barcodes = (1 + isqrt(1 + 8 * pairs)) // 2
        if pairs == 0 or barcodes * (barcodes - 1) // 2 != pairs:
            raise ValueError(f"{path.name}: cannot infer barcode count from {pairs} features")
        upper = None
        layout = "condensed_upper_triangle"
    else:
        raise ValueError(f"{path.name}: expected (alleles, barcodes, barcodes) or (alleles, pairs)")
    vectors = np.empty((len(data), pairs), dtype=np.uint8) if materialize else None
    counts = np.zeros(len(data), dtype=np.int32)
    nan_values = inf_values = nonbinary = asymmetric = 0
    finite_min, finite_max = np.inf, -np.inf
    for start in range(0, len(data), 4096):
        end = min(start + 4096, len(data))
        part = data[start:end]
        if upper is None:
            block = part
        else:
            block = part[:, upper[0], upper[1]]
            lower = part[:, upper[1], upper[0]]
            # NaN and zero both encode an absent contact in the source workflow.
            asymmetric += int(np.any(
                np.where(np.isnan(block), 0, block) != np.where(np.isnan(lower), 0, lower),
                axis=1).sum())
        finite = np.isfinite(block)
        nan_values += int(np.isnan(block).sum())
        inf_values += int(np.isinf(block).sum())
        nonbinary += int((finite & (block != 0) & (block != 1)).sum())
        if finite.any():
            finite_min = min(finite_min, float(block[finite].min()))
            finite_max = max(finite_max, float(block[finite].max()))
        is_contact = block == 1
        counts[start:end] = is_contact.sum(axis=1)
        if materialize:
            vectors[start:end] = is_contact
    fractions = counts / pairs
    kept = np.flatnonzero(counts > 0)
    problems = []
    if nonbinary:
        problems.append("finite off-diagonal values other than 0/1; verify these are binary contacts, not distances")
    if inf_values:
        problems.append("infinite off-diagonal values")
    if asymmetric:
        problems.append("asymmetric contact maps after missing pairs are encoded as zero")
    if len(kept) < 4:
        problems.append("fewer than four nonempty traces")
    info.update(layout=layout, n_barcodes=barcodes, n_pairs=pairs,
                n_input_traces=len(data), n_retained_traces=len(kept),
                nan_values=nan_values, inf_values=inf_values,
                nonbinary_values=nonbinary, asymmetric_rows=asymmetric,
                minimum=finite_min if np.isfinite(finite_min) else None,
                maximum=finite_max if np.isfinite(finite_max) else None,
                zero_contact_rows=int((counts == 0).sum()),
                fraction_ge_0_4_rows=int((fractions >= .4).sum()),
                contact_fraction_quantiles=np.quantile(fractions, [0,.25,.5,.75,1]).tolist()
                if len(fractions) else None,
                ready=not problems, problems=problems)
    if materialize:
        if problems:
            raise ValueError(f"{path.name}: " + "; ".join(problems) +
                             ". Run inspect_arrays.py for details.")
        vectors = vectors[kept] if len(kept) != len(data) else vectors
    return info, vectors, kept


def read_trace_ids(path, size):
    values = np.load(path, allow_pickle=False)
    if values.shape != (size,) or values.dtype.kind not in "iUSu":
        raise ValueError(f"{path.name}: invalid trace IDs")
    ids = pd.Index(values.astype(str))
    if ids.has_duplicates or "" in ids:
        raise ValueError(f"{path.name}: repeated or empty trace IDs")
    return ids


def load_contacts(directory, population):
    path = directory / f"contact_{population}_50p.npy"
    summary, contacts, contact_rows = scan_contacts(path, materialize=True)
    id_path = directory / f"contact_{population}_trace_ids.npy"
    ids = read_trace_ids(id_path, summary["n_input_traces"]) if id_path.exists() else None
    trace_ids = ids[contact_rows].to_numpy() if ids is not None else contact_rows.astype(str)
    input_metadata = {"contact": {"name": path.name, "sha256": file_hash(path)}}
    if ids is not None:
        input_metadata["contact_ids"] = {"name": id_path.name, "sha256": file_hash(id_path)}
    metadata = dict(population=population, alignment="Not required (raw contacts only)",
                    n_traces=len(contacts), contact_preprocessing=summary,
                    inputs=input_metadata)
    if summary["zero_contact_rows"]:
        print(f"{population}: excluded {summary['zero_contact_rows']:,} zero-contact traces "
              f"(cosine distance; original row indices retained)", flush=True)
    if summary["nan_values"]:
        print(f"{population}: encoded {summary['nan_values']:,} missing pairs as zero "
              "(matches original Hi-M contact preprocessing)", flush=True)
    return contacts, trace_ids, contact_rows, metadata, ids


def load_population(directory, population, assume_order, raw=None):
    """Optional paired analysis using trace IDs or documented common export order."""
    contacts, trace_ids, contact_rows, raw_meta, contact_ids = (
        load_contacts(directory, population) if raw is None else raw)
    path = directory / f"decomposition_{population}_50p.npy"
    weights = np.load(path, mmap_mode="r", allow_pickle=False)
    if weights.ndim != 2 or weights.shape[1] < 2 or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{population}: invalid CFM weights")
    if not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f"{population}: expected normalized CFM weights")
    id_path = directory / f"decomposition_{population}_trace_ids.npy"
    if contact_ids is not None or id_path.exists():
        if contact_ids is None or not id_path.exists():
            raise ValueError(f"{population}: provide both contact and decomposition trace ID files")
        weight_ids = read_trace_ids(id_path, len(weights))
        weight_rows = weight_ids.get_indexer(contact_ids[contact_rows])
        if np.any(weight_rows < 0):
            raise ValueError(f"{population}: some retained contacts have no matching CFM trace ID")
        # Any additional weight IDs must correspond to known contact rows (e.g. excluded empty maps).
        if np.any(contact_ids.get_indexer(weight_ids) < 0):
            raise ValueError(f"{population}: decomposition contains unknown trace IDs")
        alignment = "Verified by trace ID"
    elif assume_order:
        if len(weights) != raw_meta["contact_preprocessing"]["n_input_traces"]:
            raise ValueError(f"{population}: unequal original row counts; cannot assume common order")
        weight_rows = contact_rows.copy()
        alignment = "Assumed common export order"
    else:
        raise ValueError(f"{population}: provide paired trace IDs or use --assume-matched-order "
                         "if the common export guarantees row order")
    paths = dict(raw_meta["inputs"])
    paths["decomposition"] = {"name": path.name, "sha256": file_hash(path)}
    if id_path.exists():
        paths["decomposition_ids"] = {"name": id_path.name, "sha256": file_hash(id_path)}
    metadata = dict(raw_meta, alignment=alignment, inputs=paths)
    return weights[weight_rows], weight_rows, metadata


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
    figure, axes = plt.subplots(len(results), 4, figsize=(12, 3.2 * len(results)),
                               squeeze=False, layout="constrained")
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
        suffix = "matched" if len(results) == 2 else "raw"
        figure.savefig(output / f"reviewer_2_5_{suffix}_umap.{ext}", dpi=240)
    plt.close(figure)
    columns = ["representation", "region", "enrichment", "exocrine_n", "beta_n",
               "exocrine_fraction", "beta_fraction", "exocrine_minus_beta"]
    pd.DataFrame(rows, columns=columns).to_csv(output / "region_occupancy.csv", index=False)
    if len(results) == 2:
        raw, cfm = (value[3] for value in results.values())
        for cell_type in (*CELL_TYPES, "Pooled"):
            in_type = np.ones(len(frame), dtype=bool) if cell_type == "Pooled" else frame.cell_type.eq(cell_type)
            for name, sign in zip(CELL_TYPES, (1, -1)):
                a, b = in_type & (raw * sign > 0), in_type & (cfm * sign > 0)
                union = (a | b).sum()
                comparisons.append(dict(cell_type=cell_type, enrichment=name, raw_n=a.sum(),
                                        cfm_n=b.sum(), shared_n=(a & b).sum(), union_n=union,
                                        jaccard=(a & b).sum() / union if union else np.nan))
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
                      method="fit_pooled_transform_each_v2")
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
    parser.add_argument("--mode", choices=("raw", "matched"), default="raw",
                        help="Raw contacts only (default), or paired raw and 3DTopic analysis")
    parser.add_argument("--assume-matched-order", action="store_true",
                        help="Matched mode only: declare common original trace order")
    parser.add_argument("--half-samples", type=int, help="Override the configured resampling count")
    parser.add_argument("--symmetric-filter", action="store_true",
                        help="Apply the shifted-grid cutoff to absolute log-ratios")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.half_samples is not None:
        config["half_samples"] = args.half_samples
    if config["half_samples"] < 2:
        parser.error("--half-samples must be at least 2")
    raw_data = [load_contacts(args.input_dir, population) for population in POPULATIONS]
    if raw_data[0][0].shape[1] != raw_data[1][0].shape[1]:
        raise ValueError("The two populations must have identical barcode-pair counts")
    sizes = [len(data[0]) for data in raw_data]
    if sum(sizes) <= config["umap"]["n_neighbors"]:
        raise ValueError("The pooled dataset must contain more traces than n_neighbors")
    contacts = np.concatenate([data[0] for data in raw_data])
    frame = pd.DataFrame(dict(cell_type=np.repeat(CELL_TYPES, sizes),
                              trace_id=np.concatenate([data[1] for data in raw_data]),
                              contact_row=np.concatenate([data[2] for data in raw_data])))
    raw_metadata = [data[3] for data in raw_data]
    input_metadata = raw_metadata
    representations = [("Raw_contacts", contacts, raw_metadata)]
    if args.mode == "matched":
        pairs = [load_population(args.input_dir, population, args.assume_matched_order, raw=data)
                 for population, data in zip(POPULATIONS, raw_data)]
        if pairs[0][0].shape[1] != pairs[1][0].shape[1]:
            raise ValueError("The two populations must have the same number of reference CFMs")
        weights = np.concatenate([pair[0] for pair in pairs])
        frame["cfm_row"] = np.concatenate([pair[1] for pair in pairs])
        input_metadata = [pair[2] for pair in pairs]
        representations.append(("3DTopic_weights", weights, input_metadata))
        del pairs
    del raw_data
    results = {}
    for name, matrix, inputs in representations:
        xy = embedding(matrix, sizes, config["umap"], name, inputs, args.cache_dir)
        print(f"Calculating differential occupancy for {name}", flush=True)
        results[name] = (xy, *occupancy(xy, sizes, config["grid_size"], config["half_samples"],
                                       symmetric_filter=args.symmetric_filter,
                                       min_ratio=config["min_ratio"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_comparison(results, contacts, frame, args.output_dir)
    metadata = dict(mode=args.mode, config=config, symmetric_filter=args.symmetric_filter,
                    populations=input_metadata,
                    versions={p: version(p) for p in ("umap-learn", "numpy", "scipy", "pandas",
                                                      "matplotlib", "scikit-learn", "numba", "pynndescent")})
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results saved in {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
