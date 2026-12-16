# Reviewer 2.5 — direct UMAP of raw contacts

This analysis asks whether cell-type-associated differences in Pdx1 chromatin
organization can be recovered directly from raw binary contact maps without
learning chromatin folding motifs (CFMs). The default mode uses **only contact
maps**. An optional matched mode compares raw-contact and 3DTopic-weight UMAPs
for the same allele traces, including trace-level overlap and contact-pattern
agreement. The original scripts and input files are not changed.

## Setup

Install [uv](https://docs.astral.sh/uv/) if necessary. From this directory:

```bash
uv python install 3.11
uv sync --locked
```

The local `.venv` is independent of the rest of the repository. If a parent
project environment is already activated, deactivate it before running uv.
`uv.lock` records the resolved dependencies. The analysis is CPU-based.

## Raw inputs

Set the directory containing the existing Fig. 4 population exports:

```bash
DATA="$HOME/Documents/ChatGPT/mouseHiM_paper"
uv run --locked inspect_arrays.py --input-dir "$DATA" --output results/input_diagnostics.json
```

Only these two files are required in raw mode (they may contain either binary contacts or pairwise distances):

| Population | Raw contact maps |
| --- | --- |
| Exocrine | `contact_Pancreas_ND_exocrine_50p.npy` |
| Beta (endocrine) | `contact_Pancreas_ND_endocrine_50p.npy` |

Both square arrays (alleles × barcodes × barcodes, e.g. N × 25 × 25) and
condensed arrays (alleles × barcode pairs) are supported. The program extracts
the strict upper triangle of a square array (300 features for 25 barcodes),
in the same order as the repository's `him_map_2d_to_1d` and SciPy
`squareform`. The diagonal is omitted; symmetric maps are required.
For binary contact input (the default), finite off-diagonal entries must be
binary (0/1). For distance input use the explicit conversion described below. Missing pairs
(NaN) are encoded as zero, as in the repository's `pwd_to_contact`. Infinities
and nonbinary values are rejected.

Zero-contact traces are excluded and counted (as in the original LDA
preprocessing; cosine distance is undefined for an empty vector).
`trace_assignments.csv` retains original row indices even when rows are
excluded. The diagnostic reports the full input shapes, off-diagonal value
range, missing/nonbinary/asymmetric values, number of empty traces and
contact-fraction quantiles. It also reports how many maps have at least 40%
contacts, but does not silently apply an additional high-contact filter.
Use the same already-filtered allele population as the published figure for
a strict comparison and verify that the input counts agree with the original
analysis. If zero encodes missing, mean contact maps are not corrected for
missing-pair availability.

## Pairwise distance input

Some exports named `contact_*.npy` actually contain continuous pairwise
distances. Use explicit distance mode, and **confirm the units from the
original data export** rather than inferring them from the value range.
For example, for distances in micrometers:

```bash
uv run --locked inspect_arrays.py --input-dir "$DATA" \
    --input-kind distances --distance-unit um --contact-threshold-nm 100

uv run --locked reviewer_2_5_umap.py --input-dir "$DATA" \
    --input-kind distances --distance-unit um --contact-threshold-nm 100 \
    --output-dir results/raw_100nm
```

For distances in nanometers use `--distance-unit nm` instead. The contact
definition follows the original `pwd_to_contact`: positive distances at or
below 100 nm (0.1 micrometers) become 1; larger distances, zeros and NaNs
become 0. No continuous distances are passed to UMAP in this mode. The strict
upper triangle is used as in the repository's `him_map_2d_to_1d`. Small
upper/lower differences are reported, including the number of discrepancies
that change binary contact assignment. No symmetrization or averaging is
applied. Negative or infinite values are rejected. The conversion settings
and exclusion counts are recorded in the run metadata and embedding cache key.
The original files are read-only.

## Run the raw-only analysis (binary inputs)

```bash
uv run --locked reviewer_2_5_umap.py \
    --input-dir "$DATA" \
    --output-dir results/raw
```

No decomposition files or paired trace IDs are required. If a contact trace-ID
array (see below) is supplied, the original trace IDs are exported; otherwise
the original row indices are used.

Both populations are fitted jointly and transformed separately, matching the
existing embedding procedure. UMAP uses cosine distance, 50 neighbors,
minimum distance 0.3, two dimensions, random state 25, and one worker for
reproducibility. The initial computation on tens of thousands of traces can
take substantial time. Differential occupancy uses a 15 × 15 bin grid,
25 grid shifts, 1,000 repeated random half-samples without replacement,
separate within-population normalization, log10(exocrine/beta), and
interpolation onto a 30 × 30 grid. Both representations (if requested)
use identical parameters and half-sample seeds.

The primary analysis retains the original one-sided shifted-grid filtering
rule. Connected occupied regions use four-neighbor connectivity; regions
consisting of a single occupied grid pixel are excluded. The coordinates
are cached by input hashes, settings and relevant dependency versions.
Use `--half-samples 10` for a quick occupancy smoke run; the full resampling
(default 1,000) is required for manuscript results.

## Optional matched comparison with 3DTopic

Use this only when the corresponding weights are available. Supply
`decomposition_Pancreas_ND_exocrine_50p.npy` and
`decomposition_Pancreas_ND_endocrine_50p.npy`: normalized allele × CFM
weights in the common reference CFM basis.

For verifiable row matching, supply one-dimensional unique string or integer
ID arrays named `contact_Pancreas_ND_exocrine_trace_ids.npy`,
`decomposition_Pancreas_ND_exocrine_trace_ids.npy`, and correspondingly for
`endocrine`. The program matches the weights to the retained contact IDs
and exports the original row indices. If trace IDs are unavailable but a
common export demonstrably guarantees equal original row order, add
`--assume-matched-order`. Equal array lengths alone do **not** establish
alignment. Without a verified or declared pairing, only the raw analysis is
appropriate.

```bash
uv run --locked inspect_arrays.py --mode matched --input-dir "$DATA"
uv run --locked reviewer_2_5_umap.py --mode matched \
    --input-dir "$DATA" --output-dir results/matched
```

For distance inputs, pass the same explicit distance conversion flags in both commands. Use the same raw inputs as the raw-only run to reuse its embedding cache.
The matched run also checks normalized nonnegative finite weights and
compatible CFM counts.

## Sensitivity check

The original shifted-grid rule rejects bins with mean log-ratio > 1 or standard
deviation > 1. This is not symmetric between populations. Apply the same
cutoff to absolute log-ratios by using `--symmetric-filter`, e.g.:

```bash
uv run --locked reviewer_2_5_umap.py \
    --input-dir "$DATA" --output-dir results/raw_symmetric --symmetric-filter
```

Use a separate output directory for each analysis. This reuses cached
embeddings. To test another UMAP seed, copy `parameters.yml`, change
`random_state`, and pass `--config alternate.yml`.

## Outputs

- `reviewer_2_5_raw_umap.{pdf,svg,png}` (or `reviewer_2_5_matched_umap.*`):
  cell-type points, differential occupancy and raw contact maps for the
  selected enriched regions, using shared scales in matched mode.
- `region_occupancy.csv`: retained regions, counts, within-cell-type fractions,
  and fraction differences.
- `trace_assignments.csv`: original row indices, cell types, embedding
  coordinates and region assignments.
- `region_contact_maps.npz`: mean raw contact maps for all regions.
- `run_metadata.json`: settings, dependency versions, input hashes, alignment
  status and preprocessing counts.
- Matched mode only: `matched_trace_overlap.csv` (same-direction trace
  overlap and Jaccard indices) and `matched_region_patterns.csv` (same-direction
  region-pair overlap and Pearson correlation of contact patterns after
  subtracting the pooled mean contact map).

Raw and CFM UMAP embeddings have independent coordinate systems, so raw
positions cannot be directly compared with CFM positions. Compare occupancy,
contact patterns and (when paired files are available) trace-level overlap.
This is a descriptive structural comparison, not a significance test or
validation on independent samples; resampling allele traces is not resampling
biological replicates. Inspect real pancreas results before drawing conclusions.

No source data or generated results are stored in Git.

Input-format regression tests can be run with:

```bash
uv run --locked python -m unittest test_input_formats
```

## Diagnose the existing UMAP (no refit)

After a raw run, use the saved trace coordinates and original distance input
files. The diagnostic verifies the original input SHA-256 hashes and row
selection before joining quality metrics to the saved embedding.

```bash
uv run --locked diagnose_umap.py --input-dir "$DATA" \
    --run-dir "$DATA/results/raw_100nm" \
    --output-dir "$DATA/results/raw_100nm_qc"
```

This produces four UMAP overlays (contact count, detected barcode count,
pooled exact binary-pattern multiplicity, and contact frequency among observed
pairs), in PDF, PNG and SVG; per-allele quality data; region/population
summaries; and a filter-retention table for thresholds of 1, 3, 5 and 10
contacts. The barcode count is inferred from barcodes having at least one
finite off-diagonal distance, a lower-bound proxy if measured barcodes have
missing pair distances. It is not inferred from binary-only arrays.
The diagnostic counts repetitions among the embedded alleles, not all original
maps. No new UMAP is fitted and the previous outputs are left unchanged.

## Quality-filtered sensitivity runs

The default preprocessing still keeps all nonempty binary contact vectors.
To reproduce the documented comparison filters on distance data, use a
strict minimum inferred barcode efficiency of 50% and a strict maximum contact
fraction (among all possible pairs) of 40%. Additional minimum contact
counts are sensitivity tests, not the original criterion.

```bash
uv run --locked reviewer_2_5_umap.py --input-dir "$DATA" \
    --input-kind distances --distance-unit um --contact-threshold-nm 100 \
    --min-barcode-efficiency 0.5 --max-contact-fraction 0.4 \
    --min-contacts 1 --output-dir "$DATA/results/raw_100nm_qc_min1"
```

Use the same options with `inspect_arrays.py` to check exclusion counts before
a full run. Change `--min-contacts` to 3, 5 or 10 and use a separate output
directory for each sensitivity analysis. Thresholds, retained row indices and
sequential exclusion counts are recorded; each distinct selection gets a
different embedding cache key. The 50% cutoff is computed from the distance
pairs and may not exactly reproduce original per-barcode efficiency files.

## Differential-region contact-map atlas

The existing signed differential occupancy grid is segmented into
4-connected regions of occupied pixels with the same sign (excluding isolated
pixels). Positive region IDs indicate exocrine-favored differential grid
signals; negative IDs indicate beta-favored signals. These are not HDBSCAN
clusters. Check the actual population occupancy fractions as well as the
grid sign, since interpolated/resampled signals do not guarantee that the
overall occupancy difference in every small region has that sign.

Each run now produces a multipage `region_atlas_Raw_contacts.pdf` (and, in
paired mode, `region_atlas_3DTopic_weights.pdf`). The first page shows the
labeled connected grid regions and assigned allele points. For **every** region,
the remaining pages show the exocrine, beta, pooled, and exocrine-minus-beta
mean contact maps, with allele counts and population fractions. All mean maps
use the same 0–0.6 scale by default (blue low, red high, `RdBu_r`);
difference maps use a symmetric -0.5–0.5 scale (blue beta-favored, red
exocrine-favored). These limits are visualization only. A map
without any alleles for a condition is undefined, not zero. Missing pairs
retain the original zero encoding, so these means are over all selected
alleles, not just observed pairs.

To generate these outputs from an existing run without fitting UMAP again:

```bash
uv run --locked region_maps.py --input-dir "$DATA" \
    --run-dir "$DATA/results/raw_100nm_qc_min5" \
    --output-dir "$DATA/results/raw_100nm_qc_min5_regions"
```

The standalone script validates hashes and reconstructed row selection against
the original run. In addition to PDF, PNG and SVG overview plots, it writes
`region_contact_maps_by_condition.csv` (allele counts, occupancy, average contact
count, exocrine/beta map correlation, and mean pairwise cosine similarity
among distinct alleles) and `region_contact_maps_by_condition.npz` (the actual
symmetric matrices). The mean pairwise cosine is a descriptive structural
coherence metric, not a direct estimate of the number of underlying CFMs.
Compare patterns and within-region coherence on matched allele selections.

### Manuscript-ready visualization

The following options work in both `region_maps.py` and
`reviewer_2_5_umap.py` (the latter also applies the mean color settings to its
summary contact maps). They do not change frequencies, clustering or
occupancy. For example, render the existing min=5 run with a 0–0.3 mean
scale, a ±0.5 difference scale, and triangular maps:

```bash
uv run --locked region_maps.py --input-dir "$DATA" \
    --run-dir "$DATA/results/raw_100nm_qc_min5" \
    --output-dir "$DATA/results/raw_100nm_qc_min5_manuscript" \
    --contact-vmax 0.3 --difference-vmax 0.5 \
    --contact-cmap RdBu_r --difference-cmap RdBu_r --map-shape triangle
```

All pages share the selected limits; the colorbar extensions denote possible
saturation, not rescaling of the saved data. For subtler differences try
`--difference-vmax 0.2`. Use the same limits when comparing min=1 and min=5.
The default geometry is square. The optional triangle uses the strict upper
triangle, with 1-based barcode indices; it does not include locus-specific
CTCF/gene annotations. Individual pages are also exported in PDF, SVG and
300-dpi PNG. The exact options are recorded in `region_plot_settings.json`.

`ensemble_contact_maps.{pdf,svg,png,npz}` shows the all-selected-allele
exocrine, beta, pooled and difference maps at the same scales. The per-region
CSV includes `ensemble_map_pearson`, the correlation of each mean map with
its corresponding ensemble mean over unique off-diagonal pairs. This is
descriptive: genomic distance effects and inclusion of the region in the
ensemble can increase correlation. It is not a direct measure of motif mixing.

## Coverage-matched control

To control for differing amounts of missing pairwise information, use
`--match-coverage` on distance maps, after quality filtering. The script
selects equal numbers of exocrine and beta alleles within each exact joint
stratum of detected-barcode count and observed-pair count, without replacement.
It refits UMAP on these balanced populations; the seed and row selection
hashes are recorded, and `coverage_matching.csv` reports retention per stratum.
This balances total coverage, not the identity of missing barcode pairs or
biological replicates.

```bash
uv run --locked reviewer_2_5_umap.py --input-dir "$DATA" \
    --input-kind distances --distance-unit um --contact-threshold-nm 100 \
    --min-barcode-efficiency 0.5 --max-contact-fraction 0.4 \
    --min-contacts 5 --match-coverage --coverage-seed 25 \
    --output-dir "$DATA/results/raw_100nm_qc_min5_coverage_matched"
```

Use a separate output directory for each matching seed. The diagnostic and
standalone atlas scripts support these matched selections as well.
