# Reviewer 2.5 — matched raw-contact and 3DTopic UMAP

This analysis asks whether cell-type-associated differences in Pdx1 chromatin organization can be recovered directly from raw binary contact maps, without first learning chromatin folding motifs (CFMs). It compares raw contacts and 3DTopic weights for the same allele traces, using the pooled UMAP and differential-occupancy workflow in the revision scripts. The original scripts and input files are not changed.

## Setup

Install [uv](https://docs.astral.sh/uv/) if necessary. From this directory:

```bash
uv python install 3.11
uv sync --locked
```

The local `.venv` is independent of the rest of the repository. `uv.lock` records the resolved dependencies. The analysis is CPU-based; no GPU or CUDA setup is required.

## Input data and alignment

Set the directory containing the existing Fig. 4 population exports:

```bash
DATA="$HOME/Documents/ChatGPT/mouseHiM_paper"
uv run --locked inspect_arrays.py --input-dir "$DATA" --output results/input_diagnostics.json
```

Expected files:

| Population | Raw contact vectors | 3DTopic weights |
| --- | --- | --- |
| Exocrine | `contact_Pancreas_ND_exocrine_50p.npy` | `decomposition_Pancreas_ND_exocrine_50p.npy` |
| Beta (endocrine) | `contact_Pancreas_ND_endocrine_50p.npy` | `decomposition_Pancreas_ND_endocrine_50p.npy` |

Use the already-filtered binary contact arrays (100 nm threshold) and corresponding normalized weights in the common reference CFM basis. Contacts must be two-dimensional (traces × condensed upper-triangle barcode pairs, in the same order as SciPy `squareform`); weights must be traces × CFMs. The program checks binary values, nonzero contact rows, normalized weights, matching trace counts and matching feature counts. The diagnostic additionally reports nonfinite values, contact sparsity, and the number of highly contacted rows. Do not silently drop, impute or reorder input rows without documenting the change.

For verifiable row matching, supply one-dimensional unique string or integer ID arrays named `contact_Pancreas_ND_exocrine_trace_ids.npy`, `decomposition_Pancreas_ND_exocrine_trace_ids.npy`, and correspondingly for `endocrine`. The program matches the weights to the contact IDs, checks both populations separately, and exports both original row indices. If trace IDs are unavailable, but the original common export demonstrably guarantees equal row order, add `--assume-matched-order`. Equal array lengths alone do **not** establish alignment. Without either trace IDs or a deliberate declaration, the analysis refuses to proceed. No source data are included in Git.

## Run the primary comparison

```bash
uv run --locked reviewer_2_5_umap.py \
    --input-dir "$DATA" \
    --output-dir results/primary
```

If the original export guarantees matched order and the ID arrays are unavailable, append `--assume-matched-order` to that command. If the diagnostic reports invalid inputs, correct the input mapping or revisit the original export instead.

The settings in `parameters.yml` use cosine distance, 50 neighbors, minimum distance 0.3, two dimensions, random state 25, and one UMAP worker for reproducibility. Each representation is fitted jointly on both populations and each population is transformed separately, matching the existing embedding procedure. Differential occupancy uses a 15 × 15 bin grid, 25 grid shifts, 1,000 repeated random half-samples without replacement, separate within-population normalization, log10(exocrine/beta), and interpolation onto a 30 × 30 grid. Both representations use identical parameters and half-sample seeds. The primary analysis retains the original one-sided shifted-grid filtering rule. The connected occupied regions use four-neighbor connectivity; regions consisting of a single occupied grid pixel are excluded consistently in both representations. The UMAP coordinates are cached by file hashes, settings and relevant dependency versions, so subsequent occupancy checks do not need to recompute the UMAP.

A quick smoke run with `--half-samples 10` verifies execution but should not be used for manuscript results. The full resampling and initial UMAP may take time depending on the dataset size.

## Sensitivity check

The original shifted-grid rule rejects bins with mean log-ratio > 1 or standard deviation > 1. This is not symmetric between populations. The following applies the same cutoff to absolute log-ratios in both representations, reusing cached UMAP embeddings:

```bash
uv run --locked reviewer_2_5_umap.py \
    --input-dir "$DATA" \
    --output-dir results/symmetric \
    --symmetric-filter
```

Use the same ID/order option as for the primary comparison. A reproducibility check with another UMAP seed can be performed by copying `parameters.yml`, changing `random_state`, and passing `--config alternate.yml` with a different output directory.

## Outputs

- `reviewer_2_5_matched_umap.{pdf,svg,png}`: cell-type points, shared-scale differential occupancy and raw contact maps for the region with the largest signed difference in normalized cell-type occupancy in each representation and each direction. All raw maps use a shared scale. Raw maps describe mean binary contact frequency, not missing-pair-corrected probabilities if zeros also encode missing observations.
- `region_occupancy.csv`: all retained regions, counts, within-cell-type fractions, and fraction differences.
- `matched_trace_overlap.csv`: same-direction trace overlap and Jaccard index for raw and CFM-derived enriched regions, by population and pooled.
- `matched_region_patterns.csv`: same-direction region-pair overlap, Jaccard and Pearson correlation of their contact patterns after subtracting the pooled mean contact map.
- `trace_assignments.csv`: per-trace row indices, cell type, both UMAP embeddings and both region assignments.
- `region_contact_maps.npz`: mean raw contact maps for all regions, including those not shown in the figure.
- `run_metadata.json`: settings, dependency versions, input SHA-256 hashes and alignment status.

The embeddings have independent coordinate systems, so raw and CFM UMAP positions are not compared directly. The meaningful comparisons are the extent and direction of differential occupancy, matched trace overlap, and contact-pattern agreement. This is a descriptive structural comparison, not a significance test or validation on independent samples; resampling allele traces is not resampling biological replicates. The result on real pancreas data must be inspected before drawing a conclusion for the reviewer.
