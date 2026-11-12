"""Pre-freeze relief corrections, not repairs of saved intermediates.

Small corner fixtures bypass disk openings to isolate the topology stage. Real
openings and previews are exercised separately, including serialized reporting.
"""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from glowflake.gif_io import decode_layers, read_intermediate
from glowflake.manufacturing import clean_relief, components, opening
from glowflake.pipeline import preview
from glowflake.profiles import Backing, Design, Material, Printer


def identity_opening(mask, width_mm, pitch):
    return mask.copy()


class ManufacturingTopologyTests(unittest.TestCase):
    def setUp(self):
        self.printer = Printer(raster_pitch_mm=.125)
        self.design = Design(diameter_mm=50, seed=42)
        self.unlimited = replace(self.design, max_relief_removed_fraction=1)

    def assert_invariants(self, before, snow, after, minimum_n=6):
        self.assertEqual(after.dtype, before.dtype)
        self.assertTrue(np.all(after <= before))
        self.assertTrue(np.all(after[snow] >= minimum_n))
        np.testing.assert_array_equal(after[~snow], before[~snow])
        np.testing.assert_array_equal(after > 0, before > 0)
        self.assertTrue(set(np.unique(after)) <= set(np.unique(before)) | {minimum_n})
        previous = np.ones(after.shape, dtype=bool)
        # Independent superlevel-mask oracle, including the padded image edge.
        for level in np.unique(after[after > 0]):
            mask = after >= level
            self.assertFalse(np.any(mask & ~previous))
            self.assertFalse(np.any(mask & ~(before >= level)))
            padded = np.pad(mask, 1)
            a, b = padded[:-1, :-1], padded[:-1, 1:]
            c, d = padded[1:, :-1], padded[1:, 1:]
            self.assertFalse(np.any((a & d & ~b & ~c) | (b & c & ~a & ~d)))
            previous = mask

    def assert_thresholds(self, before, snow, after, report, minimum_n=6):
        levels = np.unique(before[snow])
        self.assertEqual([entry['layer_count'] for entry in report['thresholds']],
                         levels[levels > minimum_n].tolist())
        for entry in report['thresholds']:
            level = entry['layer_count']
            original = (before >= level) & snow
            retained = (after >= level) & snow
            self.assertEqual(entry['removed_pixels'], int(original.sum()-retained.sum()))
            self.assertEqual(entry['retained_pixels'], int(retained.sum()))
            self.assertEqual(entry['retained_components'], components(retained))
        self.assertEqual(report['removed_layer_pixels'],
                         report['width_opening']['removed_layer_pixels'] + report['topology']['removed_layer_pixels'])

    def assert_width_stable(self, layers, snow, minimum_n=6):
        levels = np.unique(layers[snow])
        for level in levels[levels > minimum_n]:
            region = (layers >= level) & snow
            np.testing.assert_array_equal(
                opening(region, self.printer.extrusion_width_mm, self.printer.raster_pitch_mm), region)

    def clean_fixture(self, values, *, snow=None, minimum_n=6, design=None):
        layers = np.asarray(values)
        snow = layers > 0 if snow is None else np.asarray(snow, dtype=bool)
        original, original_snow = layers.copy(), snow.copy()
        with patch('glowflake.manufacturing.opening', side_effect=identity_opening):
            result, report = clean_relief(layers, snow, self.printer,
                                          design or self.design, minimum_n)
        np.testing.assert_array_equal(layers, original)
        np.testing.assert_array_equal(snow, original_snow)
        self.assert_invariants(original, snow, result, minimum_n)
        self.assert_thresholds(original, snow, result, report, minimum_n)
        self.assertEqual(report['width_opening']['correction_passes'], 0)
        changed = int(np.count_nonzero(result != original))
        removed = int(np.sum(original.astype(np.int64)-result))
        self.assertEqual(report['changed_pixels'], changed)
        self.assertEqual(report['removed_layer_pixels'], removed)
        self.assertEqual(report['topology']['changed_pixels'], changed)
        self.assertEqual(report['topology']['removed_layer_pixels'], removed)
        relief = int(np.sum(original[snow]-minimum_n))
        self.assertAlmostEqual(report['removed_relief_fraction'], removed/relief if relief else 0)
        self.assertIn('diagonal', report['topology']['method'])
        json.dumps(report)  # Reports must remain serializable by the preview API.
        return result, report

    def assert_counts(self, report, corners, pixels, passes, removed):
        topology = report['topology']
        self.assertEqual(topology['corrected_corners'], corners)
        self.assertEqual(topology['changed_pixels'], pixels)
        self.assertEqual(topology['passes'], passes)
        self.assertEqual(topology['removed_layer_pixels'], removed)

    def test_exact_seed_42_corner_lowers_only_17_to_16(self):
        for dtype in (np.int32, np.int64, np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                layers = np.array([[21, 16], [16, 17]], dtype=dtype)
                result, report = self.clean_fixture(layers)
                np.testing.assert_array_equal(result, [[21, 16], [16, 16]])
                self.assert_counts(report, 1, 1, 1, 1)
                self.assertAlmostEqual(report['removed_relief_fraction'], 1/46)
                self.assertEqual([entry['removed_pixels'] for entry in report['thresholds']], [0, 1, 0])
                self.assertEqual([entry['retained_pixels'] for entry in report['thresholds']], [4, 1, 1])

    def test_other_diagonal_uses_maximum_of_unequal_low_heights(self):
        result, report = self.clean_fixture([[6, 21], [17, 16]])
        np.testing.assert_array_equal(result, [[6, 21], [16, 16]])
        self.assert_counts(report, 1, 1, 1, 1)

    def test_safe_ties_lower_both_without_directional_bias(self):
        layers = np.array([[21, 16], [16, 21]], dtype=np.int32)
        for turns in range(4):
            for reflected in (False, True):
                with self.subTest(turns=turns, reflected=reflected):
                    fixture = np.rot90(np.fliplr(layers) if reflected else layers, turns)
                    result, report = self.clean_fixture(fixture, design=self.unlimited)
                    np.testing.assert_array_equal(result, np.full((2, 2), 16))
                    self.assert_counts(report, 1, 2, 1, 10)

    def test_connected_upper_terrace_still_has_local_corner_contact(self):
        layers = np.array([[9, 9, 9], [9, 6, 9], [6, 9, 9]], dtype=np.int32)
        self.assertEqual(components(layers >= 9), 1)
        result, report = self.clean_fixture(layers, design=self.unlimited)
        np.testing.assert_array_equal(result, [[9, 9, 9], [6, 6, 9], [6, 6, 9]])
        self.assert_counts(report, 1, 2, 1, 6)

    def test_new_contacts_require_another_simultaneous_pass(self):
        layers = [[12, 6, 6], [6, 9, 8], [6, 8, 6]]
        result, report = self.clean_fixture(layers, design=self.unlimited)
        np.testing.assert_array_equal(result, [[12, 6, 6], [6, 6, 6], [6, 6, 6]])
        self.assert_counts(report, 2, 3, 2, 7)
        repeated, repeat_report = self.clean_fixture(result, design=self.unlimited)
        np.testing.assert_array_equal(repeated, result)
        self.assert_counts(repeat_report, 0, 0, 0, 0)

    def test_shared_pixel_takes_lowest_target_without_double_counting(self):
        layers = [[21, 16, 21], [16, 17, 12], [21, 12, 21]]
        result, report = self.clean_fixture(layers)
        np.testing.assert_array_equal(result, [[21, 16, 21], [16, 12, 12], [21, 12, 21]])
        self.assert_counts(report, 4, 1, 1, 5)

    def test_real_nested_openings_leave_normal_relief_unchanged(self):
        layers = np.zeros((19, 21), dtype=np.int32)
        layers[2:-2, 2:-2] = 3
        layers[4:-4, 4:-4] = 6
        layers[6:-6, 6:-6] = 12
        layers[8:-8, 8:-8] = 21
        snow = layers >= 6
        original = layers.copy()
        result, report = clean_relief(layers, snow, self.printer, self.design, 6)
        np.testing.assert_array_equal(result, original)
        np.testing.assert_array_equal(layers, original)
        self.assert_invariants(original, snow, result)
        self.assert_thresholds(original, snow, result, report)
        self.assert_width_stable(result, snow)
        self.assert_counts(report, 0, 0, 0, 0)
        self.assertEqual(report['screening_passes'], 1)
        self.assertEqual(report['width_opening']['correction_passes'], 0)
        self.assertEqual(report['removed_layer_pixels'], 0)
        self.assertEqual(report['removed_relief_fraction'], 0)

    def test_existing_opening_removal_is_not_reported_as_topology_removal(self):
        layers = np.pad(np.full((11, 11), 16, dtype=np.int32), 3)
        layers[8, 8] = 17
        snow = layers > 0
        original = layers.copy()
        result, report = clean_relief(layers, snow, self.printer, self.design, 6)
        self.assert_invariants(original, snow, result)
        self.assert_thresholds(original, snow, result, report)
        self.assert_width_stable(result, snow)
        np.testing.assert_array_equal(layers, original)
        self.assertEqual(report['screening_passes'], 2)
        self.assertEqual(report['width_opening']['correction_passes'], 1)
        self.assertEqual(result[8, 8], 16)
        self.assertEqual(report['changed_pixels'], 1)
        self.assertEqual(report['removed_layer_pixels'], 1)
        self.assert_counts(report, 0, 0, 0, 0)

    def test_real_corner_pruning_requires_width_rescreening_and_original_budget(self):
        for backed in (False, True):
            with self.subTest(backed=backed):
                layers = np.pad(np.full((8, 8), 6, dtype=np.int32), 1)
                layers[2:5, 2:5] = layers[5:8, 5:8] = 12
                if backed:
                    layers[layers == 0] = 3
                    layers = np.pad(layers, 1)
                snow = layers >= 6
                original = layers.copy()
                peaks = layers >= 12
                self.assertEqual(int(peaks.sum()), 18)
                np.testing.assert_array_equal(
                    opening(peaks, self.printer.extrusion_width_mm, self.printer.raster_pitch_mm), peaks)
                # The first topology correction removes only two of 18 pixels,
                # but their two notched 3x3 peaks no longer pass the width screen.
                with self.assertRaisesRegex(ValueError, '100.00%.*12 layer-pixels of topology correction.*max_relief_removed_fraction'):
                    clean_relief(layers, snow, self.printer, self.design, 6)
                np.testing.assert_array_equal(layers, original)
                result, report = clean_relief(layers, snow, self.printer, self.unlimited, 6)
                np.testing.assert_array_equal(result, np.where(snow, 6, original))
                np.testing.assert_array_equal(layers, original)
                self.assert_invariants(original, snow, result)
                self.assert_thresholds(original, snow, result, report)
                self.assert_width_stable(result, snow)
                self.assert_counts(report, 1, 2, 1, 12)
                self.assertEqual(report['screening_passes'], 3)
                self.assertEqual(report['width_opening'], {
                    'correction_passes': 1, 'changed_pixels': 16, 'removed_layer_pixels': 96,
                })
                self.assertEqual(report['changed_pixels'], 18)
                self.assertEqual(report['removed_layer_pixels'], 108)
                self.assertEqual(report['removed_relief_fraction'], 1)
                self.assertEqual(report['thresholds'], [{
                    'layer_count': 12, 'removed_pixels': 18, 'retained_pixels': 0, 'retained_components': 0,
                }])
                repeated, repeat_report = clean_relief(result, snow, self.printer, self.unlimited, 6)
                np.testing.assert_array_equal(repeated, result)
                self.assert_counts(repeat_report, 0, 0, 0, 0)
                self.assertEqual(repeat_report['screening_passes'], 1)
                self.assertEqual(repeat_report['removed_layer_pixels'], 0)

    def test_alternating_screening_guard_allows_final_unchanged_verification(self):
        layers = np.pad(np.full((8, 8), 6, dtype=np.int32), 1)
        layers[2:5, 2:5] = layers[5:8, 5:8] = 12
        original = layers.copy()
        with (
            patch('glowflake.manufacturing._RELIEF_SCREENING_MAX_PASSES', 1),
            self.assertRaisesRegex(ValueError, 'width/topology screening.*1 correction passes.*fresh preview.*pitch'),
        ):
            clean_relief(layers, layers > 0, self.printer, self.unlimited, 6)
        with patch('glowflake.manufacturing._RELIEF_SCREENING_MAX_PASSES', 2):
            result, report = clean_relief(layers, layers > 0, self.printer, self.unlimited, 6)
        np.testing.assert_array_equal(layers, original)
        self.assert_width_stable(result, layers > 0)
        self.assertEqual(report['screening_passes'], 3)
        self.assert_counts(report, 1, 2, 1, 12)

    def test_floor_only_and_single_row_or_column_are_unchanged(self):
        for values in ([[6, 6], [6, 6]], [[21]], [[21, 16, 17]], [[21], [16], [17]]):
            with self.subTest(values=values):
                result, report = self.clean_fixture(values)
                np.testing.assert_array_equal(result, values)
                self.assert_counts(report, 0, 0, 0, 0)
                self.assertEqual(report['removed_relief_fraction'], 0)

    def test_backing_and_outside_are_preserved_during_correction(self):
        layers = np.pad(np.full((6, 6), 3, dtype=np.int32), 1)
        layers[3:5, 3:5] = [[21, 16], [16, 17]]
        result, report = self.clean_fixture(layers, snow=layers >= 6, minimum_n=8)
        expected = layers.copy()
        expected[4, 4] = 16
        np.testing.assert_array_equal(result, expected)
        self.assert_counts(report, 1, 1, 1, 1)

    def test_protected_high_is_never_lowered_even_when_smaller_or_tied(self):
        for backing in (9, 12):
            with self.subTest(backing=backing):
                result, report = self.clean_fixture(
                    [[backing, 6], [6, 12]], snow=[[False, True], [True, True]],
                    design=self.unlimited)
                np.testing.assert_array_equal(result, [[backing, 6], [6, 6]])
                self.assert_counts(report, 1, 1, 1, 6)

    def test_impossible_structural_and_backing_floor_contacts_rejected(self):
        cases = [
            ([[6, 0], [0, 6]], [[True, False], [False, True]]),
            ([[9, 3], [3, 6]], [[True, False], [False, True]]),
            ([[3, 0], [0, 3]], [[False, False], [False, False]]),
            # Connected footprint: an islands-only screen cannot find this corner.
            ([[6, 6, 6], [6, 0, 6], [0, 6, 6]],
             [[True, True, True], [True, False, True], [False, True, True]]),
            # The first pass exposes a contact between two protected backing cells.
            ([[12, 6, 6], [6, 9, 8], [6, 8, 6]],
             [[True, True, True], [True, True, False], [True, False, True]]),
        ]
        for values, mask in cases:
            with self.subTest(values=values):
                layers, snow = np.array(values, dtype=np.int32), np.array(mask)
                original, original_snow = layers.copy(), snow.copy()
                with (
                    patch('glowflake.manufacturing.opening', side_effect=identity_opening),
                    self.assertRaisesRegex(ValueError, 'grid corner .*structural/backing floor.*fresh preview.*pitch'),
                ):
                    clean_relief(layers, snow, self.printer, self.unlimited, 6)
                np.testing.assert_array_equal(layers, original)
                np.testing.assert_array_equal(snow, original_snow)

    def test_topology_alone_can_exceed_default_budget(self):
        layers = np.array([[12, 6], [6, 12]], dtype=np.int32)
        original = layers.copy()
        with (
            patch('glowflake.manufacturing.opening', side_effect=identity_opening),
            self.assertRaisesRegex(ValueError, '100.00%.*12 layer-pixels of topology correction.*max_relief_removed_fraction'),
        ):
            clean_relief(layers, layers > 0, self.printer, self.design, 6)
        np.testing.assert_array_equal(layers, original)

    def test_openings_and_topology_share_the_15_percent_budget(self):
        layers = np.array([[21, 16, 17], [16, 27, 16]], dtype=np.int32)
        opened = np.array([[21, 16, 17], [16, 17, 16]], dtype=np.int32)
        snow = layers > 0
        original = layers.copy()
        relief = int(np.sum(layers-6))
        self.assertEqual(int(np.sum(layers-opened)), 10)
        self.assertLess(10/relief, self.design.max_relief_removed_fraction)
        self.assertGreater(12/relief, self.design.max_relief_removed_fraction)

        def prune_peak(mask, width_mm, pitch):
            # Monotone, idempotent mock opening: the center needs its 17-layer
            # anchor. Later verification passes must not resurrect removed cells.
            kept = mask.copy()
            kept[1, 1] &= mask[0, 2]
            return kept

        for design in (self.unlimited, self.design):
            # Legal nested masks remove ten layers at one pixel, not ten pixels.
            with patch('glowflake.manufacturing.opening', side_effect=prune_peak):
                if design is self.design:
                    with self.assertRaisesRegex(ValueError, '15.58%.*2 layer-pixels of topology correction.*max_relief_removed_fraction'):
                        clean_relief(layers, snow, self.printer, design, 6)
                else:
                    result, report = clean_relief(layers, snow, self.printer, design, 6)
                    self.assert_invariants(layers, snow, result)
                    np.testing.assert_array_equal(result, [[21, 16, 16], [16, 16, 16]])
                    self.assert_counts(report, 2, 2, 1, 2)
                    self.assertEqual(report['changed_pixels'], 2)
                    self.assertEqual(report['removed_layer_pixels'], 12)
                    self.assertAlmostEqual(report['removed_relief_fraction'], 12/relief)
                    self.assert_thresholds(original, snow, result, report)
                    self.assertEqual([entry['removed_pixels'] for entry in report['thresholds']], [0, 2, 1, 1])
                    self.assertEqual([entry['retained_pixels'] for entry in report['thresholds']], [6, 1, 1, 0])
            np.testing.assert_array_equal(layers, original)

    def test_exact_budget_boundary_is_allowed(self):
        result, report = self.clean_fixture([[21, 16], [16, 17]],
                                           design=replace(self.design, max_relief_removed_fraction=1/46))
        self.assertEqual(result[1, 1], 16)
        self.assert_counts(report, 1, 1, 1, 1)

    def test_convergence_guard_rejects_instead_of_returning_partial_correction(self):
        layers = np.array([[12, 6, 6], [6, 9, 8], [6, 8, 6]], dtype=np.int32)
        original = layers.copy()
        with patch('glowflake.manufacturing._RELIEF_TOPOLOGY_MAX_PASSES', 1):
            with (
                patch('glowflake.manufacturing.opening', side_effect=identity_opening),
                self.assertRaisesRegex(ValueError, 'did not converge within 1 passes.*fresh preview.*pitch'),
            ):
                clean_relief(layers, layers > 0, self.printer, self.unlimited, 6)
            # A final detection pass must still allow convergence at the limit.
            _, report = self.clean_fixture([[21, 16], [16, 17]])
            self.assert_counts(report, 1, 1, 1, 1)
        np.testing.assert_array_equal(layers, original)

    def test_sparse_legal_levels_and_random_maps_are_rotation_reflection_equivariant(self):
        rng = np.random.default_rng(42)
        legal = np.array([6, 9, 16, 17, 21], dtype=np.int32)
        for case in range(20):
            layers = np.pad(rng.choice(legal, size=(5, 6)), 1)
            expected, report = self.clean_fixture(layers, design=self.unlimited)
            for turns in range(4):
                for reflected in (False, True):
                    with self.subTest(case=case, turns=turns, reflected=reflected):
                        before = np.rot90(np.fliplr(layers) if reflected else layers, turns)
                        after = np.rot90(np.fliplr(expected) if reflected else expected, turns)
                        result, transformed_report = self.clean_fixture(before, design=self.unlimited)
                        np.testing.assert_array_equal(result, after)
                        self.assertEqual(transformed_report['topology'], report['topology'])

    def test_preview_freezes_corrected_layers_and_separate_topology_report(self):
        material = Material('log', 'Synthetic log', 3, 'logarithmic', 'illustrative', curvature=8)
        with tempfile.TemporaryDirectory() as temporary:
            for backed in (False, True):
                with self.subTest(backed=backed):
                    design = replace(self.design, backing=Backing(enabled=backed, wrap_radius_mm=2, margin_mm=.3))
                    captured = {}

                    def capture(layers, snow, printer, design, minimum_n, captured=captured):
                        original = layers.copy()
                        result, report = clean_relief(layers, snow, printer, design, minimum_n)
                        np.testing.assert_array_equal(layers, original)
                        self.assert_invariants(original, snow, result, minimum_n)
                        self.assert_thresholds(original, snow, result, report, minimum_n)
                        self.assert_width_stable(result, snow, minimum_n)
                        captured.update(layers=result.copy(), snow=snow.copy(), report=report)
                        return result, report

                    output = Path(temporary)/str(backed)
                    with patch('glowflake.pipeline.manufacturing.clean_relief', side_effect=capture):
                        preview(self.printer, material, design, output)
                    indices, metadata = read_intermediate(output)
                    layers = decode_layers(indices, metadata)
                    np.testing.assert_array_equal(layers, captured['layers'])
                    report = metadata['manufacturing']['relief']
                    self.assertEqual(report, captured['report'])
                    self.assertGreater(report['topology']['corrected_corners'], 0)
                    self.assertGreater(report['topology']['removed_layer_pixels'], 0)
                    self.assertLess(report['topology']['removed_layer_pixels'], report['removed_layer_pixels'])
                    self.assertLessEqual(report['removed_relief_fraction'], .15)
                    self.assertTrue(set(np.unique(layers[captured['snow']]))
                                    <= set(metadata['quantization']['available_layers']))
                    self.assertEqual(metadata['backing']['actual_layer_count'], 3 if backed else 0)


if __name__ == '__main__':
    unittest.main()
