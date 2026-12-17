"""Input regression tests (uv run --locked python -m unittest test_input_formats)."""
import tempfile
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reviewer_2_5_umap import CELL_TYPES, POPULATIONS, file_hash, load_contacts, load_population, scan_contacts
from diagnose_umap import collect_quality
from reviewer_2_5_umap import match_coverage, validate_saved_rows
from region_maps import summarize_region, save_region_atlas, load_saved_run, plot_atlas_page, positive_probability, colormap_name


class InputFormatsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.population = POPULATIONS[0]
        self.path = self.directory / f"contact_{self.population}_50p.npy"
        self.upper = np.triu_indices(25, 1)
        self.vectors = np.zeros((6, 300))
        self.vectors[1:, 0] = 1
        self.vectors[2, 4] = np.nan
        self.maps = np.zeros((6, 25, 25))
        self.maps[:, self.upper[0], self.upper[1]] = self.vectors
        self.maps[:, self.upper[1], self.upper[0]] = self.vectors
        self.maps[:, np.arange(25), np.arange(25)] = 1

    def tearDown(self):
        self.temp.cleanup()

    def test_square_and_condensed_agree(self):
        np.save(self.path, self.maps)
        summary, square, rows = scan_contacts(self.path, materialize=True)
        self.assertEqual(summary["n_pairs"], 300)
        self.assertEqual(summary["nan_values"], 1)
        self.assertEqual(summary["zero_contact_rows"], 1)
        np.testing.assert_array_equal(rows, np.arange(1, 6))
        np.save(self.path, self.vectors)
        _, condensed, _ = scan_contacts(self.path, materialize=True)
        np.testing.assert_array_equal(square, condensed)

    def test_nonbinary_and_asymmetric_inputs_fail(self):
        self.maps[1, 0, 1] = 2
        np.save(self.path, self.maps)
        summary, _, _ = scan_contacts(self.path)
        self.assertFalse(summary["ready"])
        self.assertEqual(summary["nonbinary_values"], 1)
        self.assertEqual(summary["asymmetric_rows"], 1)
        with self.assertRaises(ValueError):
            scan_contacts(self.path, materialize=True)

    def test_distance_units_threshold_and_upper_triangle(self):
        distances = np.where(self.maps == 1, .05, .5)
        distances[np.isnan(self.maps)] = np.nan
        # The inclusive threshold, zero-distance rule and asymmetric lower
        # triangle should reproduce the original strict-upper conversion.
        distances[1, 0, 1] = .1
        distances[1, 1, 0] = .12
        distances[2, 0, 2] = 0
        distances[2, 2, 0] = 0
        np.save(self.path, distances)
        stats, binary_um, rows = scan_contacts(
            self.path, materialize=True, input_kind="distances", distance_unit="um")
        self.assertTrue(stats["ready"])
        self.assertEqual(stats["contact_threshold_input_units"], .1)
        self.assertEqual(stats["contact_disagreement_rows"], 1)
        self.assertEqual(stats["nan_values"], 1)
        np.testing.assert_array_equal(rows, np.arange(1, 6))
        self.assertEqual(binary_um[0, 0], 1)
        self.assertEqual(binary_um[1, 1], 0)
        np.save(self.path, distances * 1000)
        stats_nm, binary_nm, rows_nm = scan_contacts(
            self.path, materialize=True, input_kind="distances", distance_unit="nm")
        self.assertEqual(stats_nm["contact_threshold_input_units"], 100)
        np.testing.assert_array_equal(binary_um, binary_nm)
        np.testing.assert_array_equal(rows, rows_nm)
        with self.assertRaises(ValueError):
            scan_contacts(self.path, materialize=True, input_kind="distances")
        distances[1, 0, 1] = -1
        np.save(self.path, distances)
        with self.assertRaises(ValueError):
            scan_contacts(self.path, materialize=True, input_kind="distances",
                          distance_unit="um")

    def test_quality_filters_and_detection_proxy(self):
        maps = np.full((8, 25, 25), np.nan)
        for k, (barcode_count, n_contacts) in enumerate([(12,5),(13,1),(13,3),
                                                         (13,4),(25,120),(25,5),(25,6),(25,7)]):
            i, j = np.triu_indices(barcode_count, 1)
            maps[k, i, j] = maps[k, j, i] = .5
            maps[k, i[:n_contacts], j[:n_contacts]] = .05
            maps[k, j[:n_contacts], i[:n_contacts]] = .05
        np.save(self.path, maps)
        stats, matrix, kept, qc = scan_contacts(
            self.path, materialize=True, input_kind="distances", distance_unit="um",
            min_contacts=3, min_barcode_efficiency=.5, max_contact_fraction=.4,
            return_quality=True)
        np.testing.assert_array_equal(kept, [2,3,5,6,7])
        np.testing.assert_array_equal(qc["n_detected_barcodes"], [12,13,13,13,25,25,25,25])
        np.testing.assert_array_equal(qc["n_contacts"], [5,1,3,4,120,5,6,7])
        self.assertEqual(stats["exclusion_counts"],
                         dict(below_min_contacts=1, high_contact_fraction=1, low_barcode_efficiency=1))
        self.assertEqual(qc["n_observed_pairs"][0], 66)
        self.assertAlmostEqual(qc["contact_fraction_observed"][0], 5/66)
        np.testing.assert_array_equal(matrix.sum(axis=1), qc["n_contacts"][kept])

    def test_raw_without_decomposition_and_optional_id_alignment(self):
        np.save(self.path, self.maps)
        raw = load_contacts(self.directory, self.population)
        np.testing.assert_array_equal(raw[2], np.arange(1, 6))
        ids = np.array([f"trace_{i}" for i in range(6)])
        np.save(self.directory / f"contact_{self.population}_trace_ids.npy", ids)
        order = np.array([3, 5, 1, 2, 4])
        weights = np.array([[.2, .8], [.3, .7], [.4, .6], [.5, .5], [.6, .4]])
        np.save(self.directory / f"decomposition_{self.population}_50p.npy", weights)
        np.save(self.directory / f"decomposition_{self.population}_trace_ids.npy", ids[order])
        aligned, weight_rows, metadata = load_population(self.directory, self.population, False)
        np.testing.assert_array_equal(ids[order][weight_rows], ids[1:])
        np.testing.assert_array_equal(aligned, weights[weight_rows])
        self.assertEqual(metadata["alignment"], "Verified by trace ID")

    def test_quality_join_old_run_and_hash_check(self):
        run = self.directory / "run"
        run.mkdir()
        frames, metadata = [], []
        for pop, cell_type in zip(POPULATIONS, CELL_TYPES):
            path = self.directory / f"contact_{pop}_50p.npy"
            distances = np.where(self.maps == 1, .05, .5)
            distances[np.isnan(self.maps)] = np.nan
            np.save(path, distances)
            rows = np.arange(1, 6)[::-1]
            frames.append(pd.DataFrame(dict(cell_type=cell_type, contact_row=rows,
                              Raw_contacts_umap1=rows, Raw_contacts_umap2=-rows,
                              Raw_contacts_region=0)))
            metadata.append(dict(population=pop, n_traces=5,
                                 inputs={"contact": {"name": path.name, "sha256": file_hash(path)}},
                                 contact_preprocessing=dict(input_kind="distances",
                                     distance_unit="um", contact_threshold_nm=100)))
        pd.concat(frames).to_csv(run / "trace_assignments.csv", index=False)
        (run / "run_metadata.json").write_text(json.dumps({"populations": metadata}))
        vectors, assignment = load_saved_run(self.directory, run)
        self.assertEqual(len(vectors), 10)
        np.testing.assert_array_equal(assignment.contact_row, np.tile(rows, 2))
        frame, retention, _ = collect_quality(self.directory, run)
        self.assertEqual(len(frame), 10)
        self.assertTrue((frame.identical_pattern_count == 10).all())
        self.assertTrue((frame.n_contacts == 1).all())
        self.assertTrue((frame.Raw_contacts_umap1 == frame.contact_row).all())
        self.assertEqual(retention.query("min_contacts == 3").n_retained.sum(), 0)
        np.save(path, distances + 1)
        with self.assertRaisesRegex(ValueError, "input hash"):
            collect_quality(self.directory, run)

    def test_exact_coverage_matching(self):
        raw, quality = [], []
        for k, counts in enumerate(([13]*5+[25]*5, [13]*3+[25]*4+[20]*2)):
            rows = np.arange(len(counts))*2
            contacts = np.ones((len(rows), 3), dtype=np.uint8)
            raw.append((contacts, rows.astype(str), rows, dict(population=POPULATIONS[k]), None))
            n = np.asarray(counts)
            quality.append(dict(n_detected_barcodes=n, n_observed_pairs=n*(n-1)//2))
        matched, table = match_coverage(raw, quality, 25)
        repeated, _ = match_coverage(raw, quality, 25)
        self.assertEqual(table.retained_per_population.sum(), 7)
        for k, (data, replay) in enumerate(zip(matched, repeated)):
            self.assertEqual(len(data[2]), 7)
            np.testing.assert_array_equal(data[2], replay[2])
            positions = validate_saved_rows(data[2][::-1], raw[k][2], data[3])
            np.testing.assert_array_equal(raw[k][2][positions], data[2][::-1])
            wrong = data[2].copy()
            wrong[0] = next(x for x in raw[k][2] if x not in wrong)
            with self.assertRaisesRegex(ValueError, "recorded"):
                validate_saved_rows(wrong, raw[k][2], data[3])

    def test_region_condition_maps(self):
        contacts = np.array([[1,0,0],[1,1,0],[0,1,0],[0,0,1],[0,0,1]], dtype=np.uint8)
        frame = pd.DataFrame(dict(cell_type=["Exocrine","Exocrine","Beta","Beta","Beta"],
                     Raw_contacts_region=[1,1,1,-1,-1],
                     Raw_contacts_umap1=[0,.1,.2,2,2.1], Raw_contacts_umap2=[0,.1,.2,2,2.1]))
        maps, counts = summarize_region(contacts, frame, "Raw_contacts_region", 1)
        np.testing.assert_array_equal(maps["Exocrine"], [1,.5,0])
        np.testing.assert_array_equal(maps["Beta"], [0,1,0])
        np.testing.assert_array_equal(maps["Exocrine_minus_Beta"], [1,-.5,0])
        self.assertAlmostEqual(counts["Exocrine"][2], 1/np.sqrt(2))
        output = self.directory / "atlas"
        save_region_atlas(contacts, frame, output, contact_vmax=.3, difference_vmax=.2, map_shape="triangle")
        with np.load(output / "region_contact_maps_by_condition.npz") as arrays:
            self.assertEqual(len(arrays.files),8)
            self.assertTrue(np.isnan(arrays["Raw_contacts_-1_Exocrine"][0,1]))
        summary = pd.read_csv(output / "region_contact_maps_by_condition.csv")
        self.assertEqual(len(summary),6)
        self.assertTrue((output / "region_maps_Raw_contacts_page01.svg").exists())
        self.assertTrue((output / "ensemble_contact_maps.pdf").exists())
        config = json.loads((output / "region_plot_settings.json").read_text())
        self.assertEqual(config["contact_vmax"], .3)
        self.assertEqual(config["difference_vmax"], .2)
        with np.load(output / "ensemble_contact_maps.npz") as ensemble:
            np.testing.assert_array_equal(ensemble["Pooled"][np.triu_indices(3,1)], contacts.mean(axis=0))
        with np.load(output / "region_contact_maps_by_condition.npz") as arrays:
            np.testing.assert_array_equal(arrays["Raw_contacts_1_Exocrine"][np.triu_indices(3,1)], [1,.5,0])
        import matplotlib.pyplot as plt
        fig = plot_atlas_page([1], {1: (maps, counts)}, "Test",
                              {"Exocrine":2,"Beta":3}, contact_vmax=.3,
                              difference_vmax=.2, contact_cmap="RdBu_r")
        # Actual image norms and colorbars agree, even when values exceed the limits.
        self.assertEqual(fig.axes[0].images[0].get_clim(), (0,.3))
        self.assertEqual(fig.axes[3].images[0].get_clim(), (-.2,.2))
        self.assertEqual(fig.axes[0].images[0].get_cmap().name, "RdBu_r")
        plt.close(fig)
        for bad in ("0", "-1", "nan", "inf", "1.1"):
            import argparse
            with self.assertRaises(argparse.ArgumentTypeError):
                positive_probability(bad)
        self.assertEqual(positive_probability(".5"),.5)
        self.assertEqual(colormap_name("RdBu_r"),"RdBu_r")
        self.assertEqual(summary.query("region == -1 and cell_type == 'Exocrine'").n_alleles.iloc[0],0)


if __name__ == "__main__":
    unittest.main()
