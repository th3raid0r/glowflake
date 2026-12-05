import tempfile
import unittest
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from glowflake.primitives import snowflake
from glowflake.profiles import Backing, Design, Material, Printer
from glowflake.stl import read_binary_stl, validate_mesh
from glowflake.vector_geometry import generate
from glowflake.vector_mesh import export_vector_stl


class VectorGeometryTests(unittest.TestCase):
    printer = Printer()
    material = Material('test', 'Test', 3, 'linear', 'illustrative')
    design = Design(max_levels=4)

    @classmethod
    def setUpClass(cls):
        cls.levels = generate(cls.printer, cls.material, cls.design)

    def test_long_diagonal_edges_not_pixel_steps(self):
        # A rounded corner can contain tiny diagonal chords even on a staircase.
        # Require a single straight edge spanning many pixels on both axes.
        for count, region in self.levels.items():
            with self.subTest(count=count):
                parts = region.geoms if isinstance(region, MultiPolygon) else [region]
                self.assertTrue(any(min(abs(x-u), abs(y-v)) > 20*self.printer.raster_pitch_mm
                                    for part in parts for (x, y), (u, v)
                                    in pairwise(part.exterior.coords)))

    def test_printable_schedule_and_containment(self):
        # .20 mm first layer, .12 mm thereafter: layer 6 reaches .80 mm;
        # layer 24 is the last below 3 mm. Linear response spaces counts evenly.
        self.assertEqual(sorted(self.levels), [6, 12, 18, 24])
        for lo, hi in pairwise(sorted(self.levels)):
            lower, upper = self.levels[lo], self.levels[hi]
            self.assertTrue(upper.is_valid and not upper.is_empty)
            self.assertTrue(lower.covers(upper))
            self.assertLess(upper.area, lower.area)

    def test_corrected_footprint_within_budgets(self):
        original = snowflake(self.printer, self.design).polygon
        actual = self.levels[min(self.levels)]
        self.assertLessEqual(actual.symmetric_difference(original).area / original.area,
                             self.design.max_footprint_change_fraction)
        for a, b in ((original, actual), (actual, original)):
            self.assertTrue(a.buffer(self.design.max_footprint_displacement_mm).covers(b))
        core = actual.buffer(-self.printer.min_branch_width_mm / 2)
        self.assertTrue(isinstance(core, Polygon) and not core.is_empty)

    def test_manufacturing_limits_reject_instead_of_silently_clipping(self):
        for changes, reason in [({'max_footprint_change_fraction': 0}, 'area or displacement'),
                                ({'max_footprint_displacement_mm': .001}, 'area or displacement'),
                                ({'max_relief_removed_fraction': 0}, 'pruning')]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                generate(self.printer, self.material, replace(self.design, **changes))
        with self.assertRaisesRegex(ValueError, 'printer bed'):
            generate(replace(self.printer, build_x_mm=20), self.material, self.design)

    def test_backing_rounds_up_and_reserves_relief_layers(self):
        backing = Backing(enabled=True, thickness_mm=.45, min_relief_layers=5, margin_mm=1)
        levels = generate(self.printer, self.material, replace(self.design, backing=backing))
        base, first, *rest = sorted(levels)
        self.assertEqual((base, first), (4, 9))
        self.assertTrue(rest)
        self.assertLessEqual(len(levels), self.design.max_levels)
        self.assertGreater(levels[base].area, levels[first].area)
        for lo, hi in pairwise(sorted(levels)):
            self.assertTrue(levels[lo].covers(levels[hi]))


class VectorMeshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / 'fixture.stl'

    def export(self, regions, schedule):
        metadata = {'levels': [{'layer_count': n, 'height_mm': z} for n, z in schedule],
                    'svg_sha256': '0'*64, 'configuration': {}, 'print_settings': {}}
        return export_vector_stl(regions, metadata, self.output)

    def check_caps(self, expected, volume):
        mesh = read_binary_stl(self.output)
        topology = validate_mesh(mesh)
        self.assertEqual(topology['connected_components'], 1)
        self.assertAlmostEqual(topology['volume_mm3'], volume)
        triangles = mesh.vertices[mesh.faces]
        z = triangles[:, :, 2]
        self.assertEqual(set(np.unique(z)), set(expected))
        for height, shape in expected.items():
            with self.subTest(height=height):
                cap = unary_union([Polygon(t[:, :2]) for t in triangles[(z == height).all(axis=1)]])
                self.assertTrue(cap.equals(shape))

    def test_through_hole(self):
        ring = box(-4, -3, 4, 3).difference(box(-2, -1, 2, 1))
        self.export({6: ring}, [(6, .75)])
        self.check_caps({0: ring, .75: ring}, (48-8)*.75)

    def test_nested_multipart_shared_edges(self):
        base = box(0, 0, 10, 6)
        middle = MultiPolygon([box(0, 0, 3, 4), box(6, 1, 10, 5)])
        peak = Polygon([(0, 0), (3, 0), (0, 4)])
        self.export({12: peak, 4: base, 8: middle}, [(4, .5), (8, 1), (12, 1.5)])
        self.check_caps({0: base, .5: base-middle, 1: middle-peak, 1.5: peak},
                        .5*(60 + 28 + 6))

    def test_invalid_inputs_leave_no_mesh_or_sidecar(self):
        ring = box(0, 0, 8, 6).difference(box(2, 2, 4, 4))
        for regions, schedule, reason in [
                ({4: ring, 8: box(1, 1, 5, 5)}, [(4, .5), (8, 1)], 'not nested'),
                ({4: ring}, [(5, .5)], 'match'),
                ({4: ring, 8: ring}, [(4, .5), (8, .5)], 'strictly increasing'),
                ({4: Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])}, [(4, .5)], 'valid nonempty')]:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    self.export(regions, schedule)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.output.with_suffix('.stl.json').exists())
