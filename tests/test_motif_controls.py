from dataclasses import replace
from pathlib import Path
import unittest

from glowflake.metadata import digest
from glowflake.primitives import snowflake
from glowflake.profiles import Design, Material, Printer, config_dict, from_dict
from glowflake.vector_io import read_vector


class MotifControlTests(unittest.TestCase):
    def test_control_validation(self):
        for field, invalid in [('branch_pairs', (0, 9, 2.5, True, '3')),
                               ('secondary_branches', (0, 1, 'false')),
                               ('terminal_plates', (0, 1, 'true'))]:
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    from_dict(Design, {field: value})

    def test_seeded_choices_and_draw_order(self):
        seeded = snowflake(Printer(), Design(seed=42))
        params = seeded.parameters
        choices = {key: params[key] for key in ('branch_pairs', 'secondary_branches', 'terminal_plates')}
        self.assertEqual(choices, dict(branch_pairs=4, secondary_branches=True, terminal_plates=True))
        self.assertAlmostEqual(params['central_radius_mm'], 7.789042757089357)
        self.assertAlmostEqual(params['side_lengths_mm'][0], 9.93870293033515)
        for name, value in choices.items():
            with self.subTest(field=name):
                forced = snowflake(Printer(), Design(seed=42, **{name: value}))
                self.assertEqual(forced.parameters, params)
                self.assertEqual(forced.polygon.wkb, seeded.polygon.wkb)

    def test_pair_limits_build_the_requested_number_on_each_arm(self):
        for pairs in (1, 8):
            with self.subTest(pairs=pairs):
                flake = snowflake(Printer(), Design(branch_pairs=pairs, secondary_branches=False,
                                                     terminal_plates=False))
                self.assertEqual(flake.parameters['branch_pairs'], pairs)
                self.assertEqual(sum(f.kind == 'branch' for f in flake.facets), 6 * (1 + 2 * pairs))
                self.assertEqual(sum(f.kind == 'plate' for f in flake.facets), 1)

    def test_twigs_and_tip_plates_are_independent(self):
        design = Design(branch_pairs=1, secondary_branches=False, terminal_plates=False)
        plain = snowflake(Printer(), design)
        for name, kind, added in [('secondary_branches', 'branch', 12), ('terminal_plates', 'plate', 6)]:
            with self.subTest(field=name):
                flake = snowflake(Printer(), replace(design, **{name: True}))
                self.assertIs(flake.parameters[name], True)
                self.assertEqual(len(flake.facets), len(plain.facets) + added)
                self.assertEqual(sum(f.kind == kind for f in flake.facets),
                                 sum(f.kind == kind for f in plain.facets) + added)
                self.assertGreater(flake.polygon.area, plain.polygon.area)

    def test_saved_configuration_hash_and_explicit_override_roundtrip(self):
        example = Path(__file__).resolve().parents[1] / 'examples/vector-seed-42'
        _, metadata = read_vector(example)
        saved = metadata['configuration']
        printer = from_dict(Printer, saved['printer'])
        material = from_dict(Material, saved['material'])
        design = from_dict(Design, saved['design'])
        self.assertEqual(digest(config_dict(printer, material, design)), metadata['configuration_sha256'])
        for override in ({'branch_pairs': 4}, {'secondary_branches': False}, {'terminal_plates': False}):
            with self.subTest(override=override):
                explicit = replace(design, **override)
                config = config_dict(printer, material, explicit)
                self.assertEqual(config['design'], {**saved['design'], **override})
                self.assertEqual(from_dict(Design, config['design']), explicit)
                self.assertNotEqual(digest(config), metadata['configuration_sha256'])
