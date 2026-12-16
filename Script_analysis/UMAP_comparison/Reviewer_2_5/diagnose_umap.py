#!/usr/bin/env python3
"""Overlay quality metrics on a saved raw-contact UMAP without refitting it."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import pandas as pd

from reviewer_2_5_umap import CELL_TYPES, POPULATIONS, file_hash, scan_contacts


def collect_quality(input_dir, run_dir):
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    assignments = pd.read_csv(run_dir / "trace_assignments.csv", dtype={"trace_id": str})
    required = {"cell_type", "contact_row", "Raw_contacts_umap1", "Raw_contacts_umap2",
                "Raw_contacts_region"}
    if not required.issubset(assignments.columns):
        raise ValueError(f"Missing columns: {required - set(assignments.columns)}")
    if set(assignments.cell_type) != set(CELL_TYPES):
        raise ValueError("Unexpected populations in saved trace assignments")
    if not np.isfinite(assignments[["Raw_contacts_umap1", "Raw_contacts_umap2"]]).all().all():
        raise ValueError("Nonfinite saved UMAP coordinates")
    by_population = {item["population"]: item for item in metadata["populations"]}
    frames, matrices, retention, provenance = [], [], [], []
    for pop, cell_type in zip(POPULATIONS, CELL_TYPES):
        item = by_population[pop]
        expected = item["inputs"]["contact"]
        path = input_dir / expected["name"]
        if file_hash(path) != expected["sha256"]:
            raise ValueError(f"{path.name}: input hash differs from the original UMAP run")
        preprocessing = item["contact_preprocessing"]
        options = {k: preprocessing[k] for k in ("input_kind", "distance_unit", "contact_threshold_nm")}
        if options["contact_threshold_nm"] is None:
            options["contact_threshold_nm"] = 100.0
        options.update(preprocessing.get("quality_filters", {}))
        info, vectors, kept, qc = scan_contacts(path, materialize=True, return_quality=True, **options)
        subset = assignments[assignments.cell_type == cell_type].copy()
        rows = subset.contact_row.to_numpy()
        if not np.issubdtype(rows.dtype, np.integer) or not np.array_equal(np.sort(rows), kept):
            raise ValueError(f"{pop}: saved row assignments differ from the reconstructed input selection")
        if len(rows) != item["n_traces"]:
            raise ValueError(f"{pop}: saved trace count disagrees with metadata")
        for key, values in qc.items():
            subset[key] = values[rows]
        matrices.append(vectors[np.searchsorted(kept, rows)])
        frames.append(subset)
        provenance.append({"population": pop, "input": expected, "conversion": options,
                           "n_original": info["n_input_traces"], "n_embedded": len(rows)})
        for minimum in (1, 3, 5, 10):
            mask = (qc["n_contacts"] >= minimum) & (qc["contact_fraction_all_pairs"] < .4)
            if "barcode_efficiency" in qc:
                mask &= qc["barcode_efficiency"] > .5
            retention.append(dict(cell_type=cell_type, min_contacts=minimum,
                                  max_contact_fraction=.4,
                                  min_barcode_efficiency=.5 if "barcode_efficiency" in qc else np.nan,
                                  n_input=info["n_input_traces"], n_retained=int(mask.sum()),
                                  fraction_retained=float(mask.mean())))
    frame = pd.concat(frames, ignore_index=True)
    packed = np.packbits(np.concatenate(matrices), axis=1)
    _, inverse, multiplicities = np.unique(packed, axis=0, return_inverse=True, return_counts=True)
    frame["identical_pattern_count"] = multiplicities[inverse]
    return frame, pd.DataFrame(retention), provenance


def plot_quality(frame, output):
    specs = [("n_contacts", "Contacts per allele", "viridis", True),
             ("n_detected_barcodes", "Detected barcodes (inferred)", "cividis", False),
             ("identical_pattern_count", "Alleles with identical contact pattern", "magma", True),
             ("contact_fraction_observed", "Contact fraction among observed pairs", "viridis", False)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained", sharex=True, sharey=True)
    # Random but reproducible ordering; no population is systematically overplotted.
    order = np.random.default_rng(25).permutation(len(frame))
    x, y = frame.Raw_contacts_umap1.to_numpy(), frame.Raw_contacts_umap2.to_numpy()
    for ax, (key, title, cmap, log) in zip(axes.ravel(), specs):
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
        if key not in frame:
            ax.text(.5, .5, "Not recoverable from binary-only input", transform=ax.transAxes,
                    ha="center", va="center")
            continue
        values = frame[key].to_numpy()
        valid = order[np.isfinite(values[order])]
        norm = LogNorm(vmin=1, vmax=max(1.01, np.max(values[valid]))) if log else Normalize(
            vmin=0, vmax=max(.01, np.max(values[valid])))
        artist = ax.scatter(x[valid], y[valid], c=values[valid], cmap=cmap, norm=norm,
                            s=2, linewidths=0, alpha=.8, rasterized=True)
        fig.colorbar(artist, ax=ax, shrink=.8)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"raw_umap_quality.{ext}", dpi=240)
    plt.close(fig)


def write_summary(frame, output):
    keys = [k for k in ("n_contacts", "n_detected_barcodes", "n_observed_pairs",
                        "barcode_efficiency", "identical_pattern_count", "contact_fraction_observed",
                        "contact_fraction_all_pairs") if k in frame]
    groupings = [(["cell_type"], "quality_by_population.csv"),
                 (["cell_type", "Raw_contacts_region"], "quality_by_region.csv")]
    for grouping, name in groupings:
        group = frame.groupby(grouping)
        summary = group[keys].agg(["median", "mean", "min", "max"])
        summary.columns = ["_".join(col) for col in summary.columns]
        summary.insert(0, "n_alleles", group.size())
        summary.to_csv(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Directory with original trace_assignments.csv and run_metadata.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    frame, retention, provenance = collect_quality(args.input_dir, args.run_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "trace_quality.csv", index=False)
    retention.to_csv(args.output_dir / "filter_retention.csv", index=False)
    write_summary(frame, args.output_dir)
    plot_quality(frame, args.output_dir)
    (args.output_dir / "quality_metadata.json").write_text(json.dumps({
        "source_run": str(args.run_dir.resolve()), "populations": provenance,
        "barcode_efficiency": "inferred from presence in finite upper-triangle pairs; lower bound if pairs are missing within detected loci",
        "identical_pattern_count": "pooled exact multiplicity of the binary vector among embedded alleles"
    }, indent=2) + "\n")
    print(retention.to_string(index=False))
    print(f"Quality outputs saved in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
