#!/usr/bin/env python3
"""Inspect the Fig. 4 population exports before allocating UMAP arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

from reviewer_2_5_umap import POPULATIONS, load_population


def summarize(path, kind):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    info = {"shape": list(data.shape), "dtype": str(data.dtype), "size_bytes": path.stat().st_size}
    if data.ndim != 2 or not np.issubdtype(data.dtype, np.number) and data.dtype != bool:
        return info
    missing = nonfinite = nonbinary = zero_contacts = high_contacts = nonnormalized = 0
    finite_min = np.inf
    finite_max = -np.inf
    fractions = []
    for start in range(0, len(data), 4096):
        chunk = data[start:start + 4096]
        finite = np.isfinite(chunk)
        missing += int(np.isnan(chunk).sum())
        nonfinite += int((~finite).sum())
        if finite.any():
            finite_min = min(finite_min, float(chunk[finite].min()))
            finite_max = max(finite_max, float(chunk[finite].max()))
        if kind == "contact":
            nonbinary += int(((chunk != 0) & (chunk != 1)).sum())
            contacts = (chunk == 1).sum(axis=1)
            zero_contacts += int((contacts == 0).sum())
            fraction = contacts / chunk.shape[1] if chunk.shape[1] else np.zeros(len(chunk))
            fractions.extend(fraction.tolist())
            high_contacts += int((fraction >= .4).sum())
        else:
            nonnormalized += int((~np.isclose(chunk.sum(axis=1), 1, atol=1e-5)).sum())
    info.update(nan_values=missing, nonfinite_values=nonfinite,
                minimum=finite_min if np.isfinite(finite_min) else None,
                maximum=finite_max if np.isfinite(finite_max) else None)
    if kind == "contact":
        info.update(nonbinary_values=nonbinary, zero_contact_rows=zero_contacts,
                    fraction_ge_0_4_rows=high_contacts,
                    contact_fraction_quantiles=np.quantile(fractions, [0,.25,.5,.75,1]).tolist()
                    if fractions else None)
    else:
        info["nonnormalized_rows"] = nonnormalized
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--assume-matched-order", action="store_true")
    args = parser.parse_args()
    report = {}
    for population in POPULATIONS:
        entry = {}
        for kind in ("contact", "decomposition"):
            path = args.input_dir / f"{kind}_{population}_50p.npy"
            if path.exists():
                try:
                    entry[kind] = summarize(path, kind)
                except (ValueError, OSError, TypeError) as error:
                    entry[kind] = {"error": str(error)}
            else:
                entry[kind] = {"missing": str(path)}
        try:
            contacts, weights, _, _, meta = load_population(
                args.input_dir, population, args.assume_matched_order)
            entry["alignment"] = meta["alignment"]
            entry["n_traces"] = len(contacts)
            del contacts, weights
        except (ValueError, OSError, TypeError) as error:
            entry["alignment"] = str(error)
        report[population] = entry
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
