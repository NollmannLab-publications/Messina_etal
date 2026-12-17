#!/usr/bin/env python3
"""Inspect the Fig. 4 population exports before allocating UMAP arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

from reviewer_2_5_umap import (POPULATIONS, add_input_options, input_options,
                               add_filter_options, filter_options,
                               load_population, scan_contacts)


def summarize(path, kind, **conversion):
    if kind == "contact":
        return scan_contacts(path, **conversion)[0]
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    info = {"shape": list(data.shape), "dtype": str(data.dtype), "size_bytes": path.stat().st_size}
    if data.ndim != 2 or not np.issubdtype(data.dtype, np.number) and data.dtype != bool:
        return info
    nonfinite = nonnormalized = negative = 0
    finite_min, finite_max = np.inf, -np.inf
    for start in range(0, len(data), 4096):
        chunk = data[start:start + 4096]
        finite = np.isfinite(chunk)
        nonfinite += int((~finite).sum())
        negative += int((chunk < 0).sum())
        if finite.any():
            finite_min = min(finite_min, float(chunk[finite].min()))
            finite_max = max(finite_max, float(chunk[finite].max()))
        nonnormalized += int((~np.isclose(chunk.sum(axis=1), 1, atol=1e-5)).sum())
    info.update(nonfinite_values=nonfinite, negative_values=negative,
                minimum=finite_min if np.isfinite(finite_min) else None,
                maximum=finite_max if np.isfinite(finite_max) else None,
                nonnormalized_rows=nonnormalized)
    return info



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--mode", choices=("raw", "matched"), default="raw")
    parser.add_argument("--assume-matched-order", action="store_true")
    add_input_options(parser)
    add_filter_options(parser)
    args = parser.parse_args()
    conversion = {**input_options(parser, args), **filter_options(parser, args)}
    report = {}
    kinds = ("contact", "decomposition") if args.mode == "matched" else ("contact",)
    for population in POPULATIONS:
        entry = {}
        for kind in kinds:
            path = args.input_dir / f"{kind}_{population}_50p.npy"
            if path.exists():
                try:
                    entry[kind] = summarize(path, kind, **conversion)
                except (ValueError, OSError, TypeError) as error:
                    entry[kind] = {"error": str(error)}
            else:
                entry[kind] = {"missing": str(path)}
        if args.mode == "matched":
            try:
                weights, _, meta = load_population(
                    args.input_dir, population, args.assume_matched_order, **conversion)
                entry["alignment"] = meta["alignment"]
                entry["n_traces"] = len(weights)
            except (ValueError, OSError, TypeError) as error:
                entry["alignment"] = str(error)
        else:
            entry["alignment"] = "Not required (raw contacts only)"
        report[population] = entry
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
