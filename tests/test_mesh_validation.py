"""Relief certification fixtures are independent of the mesh constructor."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import shapely

from glowflake.stl import Mesh, read_binary_stl, validate_mesh, write_binary_stl
from glowflake.validate import _coverage, validate_relief_mesh


def fixture(values, *, pitch=.1, origin=(0., 0.)):
    """Small voxel-boundary oracle, with all walls split at every mapped Z.

    Unlike production contour triangulation, this deliberately keeps every cell
    edge. The two triangulations still represent exactly the same surface.
    """
    indices = np.asarray(values, dtype=np.uint8)
    depth, width = indices.shape
    heights = np.array([0.] + [.2 + (i - 1)*.12 for i in range(1, int(indices.max()) + 1)])
    vertices, faces, segments, cell_polygons = [], [], [], []
    vertex_ids = {}
    terraces = []

    def vertex(x, y, z):
        key = (x, y, z)
        if key not in vertex_ids:
            vertex_ids[key] = len(vertices)
            vertices.append(key)
        return vertex_ids[key]

    def quad(points):
        a, b, c, d = [vertex(*p) for p in points]
        faces.extend(((a, b, c), (a, c, d)))

    for row, col in zip(*np.nonzero(indices)):
        level = int(indices[row, col])
        corners = [(col, -row - 1), (col + 1, -row - 1),
                   (col + 1, -row), (col, -row)]
        cell_polygons.append((level, shapely.Polygon(corners)))
        quad([(x, y, level) for x, y in corners])
        quad([(x, y, 0) for x, y in reversed(corners)])
        neighbors = ((row + 1, col), (row, col + 1), (row - 1, col), (row, col - 1))
        for i, (nr, nc) in enumerate(neighbors):
            neighbor = int(indices[nr, nc]) if 0 <= nr < depth and 0 <= nc < width else 0
            if neighbor >= level:
                continue
            a, b = corners[i], corners[(i + 1) % 4]
            segments.append((*a, *b, level, neighbor))
            for low in range(neighbor, level):
                quad([(*a, low), (*b, low), (*b, low + 1), (*a, low + 1)])
    for level in range(1, len(heights)):
        cells = [polygon for i, polygon in cell_polygons if i == level]
        if cells:
            terraces.extend((level, polygon) for polygon in shapely.get_parts(shapely.coverage_union_all(cells)))
    bottom = list(shapely.get_parts(shapely.coverage_union_all([p for _, p in cell_polygons])))
    contours = SimpleNamespace(terraces=terraces, bottom=bottom,
                               segments=np.asarray(segments, dtype=np.int64))
    points = np.asarray(vertices, dtype=np.float64)
    points[:, :2] = np.asarray(origin) + points[:, :2]*pitch
    points[:, 2] = heights[points[:, 2].astype(np.int64)]
    mesh = Mesh(points, np.asarray(faces, dtype=np.int64))
    metadata = {
        'grid': {'width': width, 'height': depth, 'mm_per_pixel': pitch, 'origin_mm': list(origin),
                 'origin_location': 'upper_left_cell_corner', 'column_axis': '+X', 'row_axis': '-Y'},
        'levels': [{'index': i, 'layer_count': i, 'height_mm': float(h), 'material': bool(i)}
                   for i, h in enumerate(heights)],
        'configuration': {
            'printer': {'build_x_mm': 220., 'build_y_mm': 220., 'build_z_mm': 220.,
                        'first_layer_mm': .2, 'layer_height_mm': .12, 'contour_tolerance_mm': .05},
            'design': {'max_height_mm': 3.},
        },
    }
    return mesh, indices, metadata, contours


def rounded(mesh):
    return Mesh(mesh.vertices.astype(np.float32).astype(np.float64), mesh.faces.copy())


class ReliefValidationTests(unittest.TestCase):
    def test_json_evidence_and_no_mutation(self):
        mesh, indices, metadata, contours = fixture([[1, 1], [1, 1]])
        vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
        original_indices, original_metadata = indices.copy(), copy.deepcopy(metadata)
        original_segments = contours.segments.copy()
        original_polygons = [p.wkb for _, p in contours.terraces] + [p.wkb for p in contours.bottom]
        report = validate_relief_mesh(mesh, indices, metadata, contours)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report['topology'], validate_mesh(mesh))
        self.assertTrue(report['agreement']['exact_surface_coverage'])
        self.assertAlmostEqual(report['agreement']['expected_volume_mm3'], .008)
        self.assertTrue(report['self_intersections']['checked'])
        self.assertFalse(report['self_intersections']['found'])
        self.assertIn('not a general 3D', report['self_intersections']['scope'])
        self.assertFalse(report['precision']['coordinates_snapped'])
        self.assertTrue(report['layers']['global_schedule'])
        self.assertFalse(report['symmetry']['checked'])
        np.testing.assert_array_equal(mesh.vertices, vertices)
        np.testing.assert_array_equal(mesh.faces, faces)
        np.testing.assert_array_equal(indices, original_indices)
        np.testing.assert_array_equal(contours.segments, original_segments)
        self.assertEqual(metadata, original_metadata)
        self.assertEqual([p.wkb for _, p in contours.terraces] + [p.wkb for p in contours.bottom], original_polygons)

    def test_terraces_and_wall_rectangle_t_junctions(self):
        args = fixture([[1, 2, 3], [1, 2, 3]])
        report = validate_relief_mesh(*args)
        self.assertEqual(report['agreement']['horizontal_groups'], 4)
        self.assertAlmostEqual(report['agreement']['expected_volume_mm3'], 2*(.2 + .32 + .44)*.01)
        self.assertEqual(report['agreement']['triangles_checked'], len(args[0].faces))

    def test_both_directions_and_facing_signs_of_segments(self):
        args = fixture([[1, 2], [1, 2]])
        before = validate_relief_mesh(*args)
        segments = args[3].segments
        args[3].segments = segments[:, [2, 3, 0, 1, 5, 4]]
        after = validate_relief_mesh(*args)
        self.assertEqual(before, after)

    def test_incorrect_left_right_contract_is_rejected(self):
        args = fixture([[1, 2], [1, 2]])
        args[3].segments = args[3].segments[:, [0, 1, 2, 3, 5, 4]]
        with self.assertRaisesRegex(ValueError, 'plane|facing|coverage'):
            validate_relief_mesh(*args)

    def test_multiple_polygons_at_one_height(self):
        args = fixture([[2, 1, 2]])
        self.assertEqual(sum(i == 2 for i, _ in args[3].terraces), 2)
        self.assertTrue(validate_relief_mesh(*args)['agreement']['top_caps'])

    def test_compressed_segments_need_not_match_triangle_diagonals(self):
        args = fixture(np.ones((3, 4), dtype=np.uint8))
        args[3].segments = np.array([[0, -3, 4, -3, 1, 0], [4, -3, 4, 0, 1, 0],
                                     [4, 0, 0, 0, 1, 0], [0, 0, 0, -3, 1, 0]], dtype=np.int64)
        report = validate_relief_mesh(*args)
        self.assertEqual(report['agreement']['expected_wall_rectangles'], 4)
        self.assertAlmostEqual(report['agreement']['footprint_area_mm2'], .12)

    def test_through_hole_is_preserved(self):
        args = fixture([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
        report = validate_relief_mesh(*args)
        self.assertEqual(len(args[3].bottom[0].interiors), 1)
        topology = report['topology']
        self.assertEqual(topology['vertices'] - topology['edges'] + topology['triangles'], 0)
        self.assertAlmostEqual(topology['volume_mm3'], .016)
        self.assertAlmostEqual(report['agreement']['footprint_area_mm2'], .08)

    def test_filling_hole_is_not_accepted_as_same_footprint(self):
        _, indices, metadata, contours = fixture([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
        mesh, *_ = fixture(np.ones((3, 3), dtype=np.uint8))
        validate_mesh(mesh)
        with self.assertRaisesRegex(ValueError, 'plane|coverage'):
            validate_relief_mesh(mesh, indices, metadata, contours)

    def test_equal_area_equal_volume_wrong_shape_is_rejected(self):
        _, indices, metadata, contours = fixture([[1, 1, 0], [1, 0, 0]])
        mesh, *_ = fixture([[1, 1, 0], [0, 1, 0]])
        self.assertAlmostEqual(validate_mesh(mesh)['volume_mm3'], .006)
        with self.assertRaisesRegex(ValueError, 'plane|coverage'):
            validate_relief_mesh(mesh, indices, metadata, contours)

    def test_wrong_height_is_rejected_without_snapping(self):
        args = fixture([[1]])
        args[0].vertices[args[0].vertices[:, 2] > 0, 2] += 1e-10
        validate_mesh(args[0])
        with self.assertRaisesRegex(ValueError, 'off-grid Z'):
            validate_relief_mesh(*args)

    def test_off_grid_xy_is_rejected_even_inside_contour_tolerance(self):
        args = fixture([[1]])
        args[0].vertices[0, 0] += 1e-10
        validate_mesh(args[0])
        with self.assertRaisesRegex(ValueError, 'off-grid X'):
            validate_relief_mesh(*args)

    def test_sloped_top_using_legal_grid_and_heights_is_rejected(self):
        args = fixture([[1, 2]])
        vertices = args[0].vertices
        selected = (vertices[:, 0] == 0) & (vertices[:, 1] == 0) & (vertices[:, 2] == .2)
        self.assertEqual(np.count_nonzero(selected), 1)
        vertices[selected, 2] = .32
        validate_mesh(args[0])
        with self.assertRaisesRegex(ValueError, 'Sloped|unsupported'):
            validate_relief_mesh(*args)

    def test_shifted_wall_on_legal_but_unexpected_plane(self):
        args = fixture([[1, 0]])
        args[0].vertices[:, 0] += .1
        validate_mesh(args[0])
        with self.assertRaisesRegex(ValueError, 'unexpected plane'):
            validate_relief_mesh(*args)

    def test_removed_overlapping_and_inverted_caps(self):
        for damage in ('remove', 'overlap', 'invert'):
            with self.subTest(damage=damage):
                args = fixture([[1]])
                if damage == 'remove':
                    args[0].faces = args[0].faces[1:]
                elif damage == 'overlap':
                    args[0].faces = np.concatenate((args[0].faces, args[0].faces[:1]))
                else:
                    args[0].faces[0] = args[0].faces[0, ::-1]
                with self.assertRaises(ValueError):
                    validate_relief_mesh(*args)

    def test_planar_coverage_rejects_overlap_and_hanging_nodes(self):
        cases = [
            [shapely.Polygon([(0, 0), (2, 0), (0, 2)]),
             shapely.Polygon([(1, 0), (3, 0), (1, 2)])],
            [shapely.Polygon([(0, 0), (2, 0), (0, 2)]),
             shapely.Polygon([(0, 0), (0, -1), (1, 0)])],
        ]
        for triangles in cases:
            with self.subTest(triangles=triangles), self.assertRaisesRegex(ValueError, 'coverage'):
                _coverage(np.array(triangles, dtype=object), 'Test cap')

    def test_triangle_unions_use_coverage_not_generic_overlay(self):
        args = fixture(np.ones((8, 8), dtype=np.uint8))
        with patch('glowflake.validate.shapely.union_all', side_effect=AssertionError('generic triangle union')):
            validate_relief_mesh(*args)

    def test_pixel_count_volume_is_independently_checked(self):
        args = fixture([[1, 1], [1, 1]])
        args[1][0, 0] = 0  # Deliberately violate the constructor's membership promise.
        with self.assertRaisesRegex(ValueError, 'pixel counts'):
            validate_relief_mesh(*args)

    def test_layer_schedule_and_height_limits(self):
        for damage in ('schedule', 'layer_count', 'max_height', 'build_z'):
            with self.subTest(damage=damage):
                args = fixture([[1, 2]])
                if damage == 'schedule':
                    args[2]['levels'][1]['height_mm'] += .01
                elif damage == 'layer_count':
                    args[2]['levels'][1]['layer_count'] = 1.5
                elif damage == 'max_height':
                    args[2]['configuration']['design']['max_height_mm'] = .25
                else:
                    args[2]['configuration']['printer']['build_z_mm'] = .25
                with self.assertRaisesRegex(ValueError, 'schedule|layer counts|maximum height'):
                    validate_relief_mesh(*args)

    def test_bed_width_and_depth_limits(self):
        for axis in 'xy':
            with self.subTest(axis=axis):
                args = fixture([[1, 1], [1, 1]])
                args[2]['configuration']['printer'][f'build_{axis}_mm'] = .15
                with self.assertRaisesRegex(ValueError, 'bed width/depth'):
                    validate_relief_mesh(*args)

    def test_chunked_classification_and_large_cap_groups(self):
        args = fixture(np.ones((128, 128), dtype=np.uint8))
        self.assertGreater(len(args[0].faces), 65_536)
        report = validate_relief_mesh(*args)
        self.assertEqual(report['agreement']['largest_planar_group'], 32_768)
        self.assertEqual(report['agreement']['triangles_checked'], len(args[0].faces))


class SerializedReliefTests(unittest.TestCase):
    def test_actual_stl_readback_rounds_all_expected_coordinates(self):
        args = fixture([[1, 2, 3], [1, 2, 3]], pitch=.05, origin=(-1.23456789, 2.34567891))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'relief.stl'
            write_binary_stl(path, args[0])
            mesh = read_binary_stl(path)
        report = validate_relief_mesh(mesh, *args[1:], serialized=True)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report['precision']['serialized'])
        self.assertGreater(report['precision']['xy_displacement_bound_mm'], 0)
        self.assertGreater(report['precision']['z_displacement_mm'], 0)
        self.assertLessEqual(report['agreement']['volume_error_mm3'], report['agreement']['volume_error_bound_mm3'])
        with self.assertRaisesRegex(ValueError, 'off-grid'):
            validate_relief_mesh(mesh, *args[1:])
        with self.assertRaisesRegex(ValueError, 'off-grid'):
            validate_relief_mesh(*args, serialized=True)

    def test_rounding_at_translated_origin_has_bounded_volume_error(self):
        args = fixture([[1, 2], [1, 2]], origin=(1000.1234, -2000.2345))
        report = validate_relief_mesh(rounded(args[0]), *args[1:], serialized=True)
        agreement = report['agreement']
        self.assertGreater(agreement['volume_error_mm3'], 1e-9)
        self.assertLessEqual(agreement['volume_error_mm3'], agreement['volume_error_bound_mm3'])
        self.assertAlmostEqual(report['topology']['volume_mm3'], agreement['coordinate_converted_volume_mm3'])

    def test_float32_collapse_is_rejected_before_topology(self):
        args = fixture([[1]], origin=(2**24, 0.))
        for serialized in (False, True):
            with self.subTest(serialized=serialized), self.assertRaisesRegex(ValueError, 'Float32.*collapses'):
                mesh = rounded(args[0]) if serialized else args[0]
                validate_relief_mesh(mesh, *args[1:], serialized=serialized)

    def test_float32_contour_tolerance_not_just_topology(self):
        args = fixture([[1]], pitch=.05, origin=(16384.0009, 0.))
        args[2]['configuration']['printer']['contour_tolerance_mm'] = .0001
        mesh = rounded(args[0])
        validate_mesh(mesh)
        with self.assertRaisesRegex(ValueError, 'Float32 XY displacement.*contour tolerance'):
            validate_relief_mesh(mesh, *args[1:], serialized=True)

    def test_float32_pitch_eighth_is_strict_even_with_loose_tolerance(self):
        args = fixture([[1]], pitch=.1, origin=(1048576.03125, 0.))
        args[2]['configuration']['printer']['contour_tolerance_mm'] = 1.
        mesh = rounded(args[0])
        validate_mesh(mesh)
        with self.assertRaisesRegex(ValueError, 'pitch/8'):
            validate_relief_mesh(mesh, *args[1:], serialized=True)

    def test_nearby_float32_coordinate_is_not_snapped(self):
        args = fixture([[1]])
        mesh = rounded(args[0])
        x = mesh.vertices[:, 0].max()
        mesh.vertices[mesh.vertices[:, 0] == x, 0] = np.nextafter(np.float32(x), np.float32(np.inf))
        validate_mesh(mesh)
        with self.assertRaisesRegex(ValueError, 'off-grid X'):
            validate_relief_mesh(mesh, *args[1:], serialized=True)


class FootprintSymmetryTests(unittest.TestCase):
    def test_conservative_bidirectional_boundary_bound(self):
        args = fixture([[1, 1], [1, 1]], pitch=1., origin=(-1., 1.))
        args[2]['symmetry'] = {'rotation_deg': 60, 'tolerance_mm': 1.}
        report = validate_relief_mesh(*args)['symmetry']
        self.assertTrue(report['checked'])
        self.assertTrue(report['includes_hole_boundaries'])
        self.assertLessEqual(report['maximum_sample_spacing_mm'], 1.)
        self.assertGreaterEqual(report['boundary_displacement_bound_mm'], (3**.5 - 1)/2)
        self.assertLessEqual(report['boundary_displacement_bound_mm'], 1.)
        self.assertEqual(len(report['directed_sample_maxima_mm']), 2)

    def test_stored_raster_statistic_cannot_override_failed_final_symmetry(self):
        args = fixture([[1, 1], [1, 1]], pitch=1., origin=(-1., 1.))
        args[2]['symmetry'] = {'rotation_deg': 60, 'tolerance_mm': .1,
                               'raster_boundary_displacement_mm': 0.}
        with self.assertRaisesRegex(ValueError, 'Final footprint.*symmetry bound'):
            validate_relief_mesh(*args)

    def test_symmetry_uses_final_rounded_footprint_and_holes(self):
        args = fixture([[1, 1, 1], [1, 0, 1], [1, 1, 1]], pitch=.1, origin=(-.15, .15))
        args[2]['symmetry'] = {'rotation_deg': 60, 'tolerance_mm': .2}
        report = validate_relief_mesh(rounded(args[0]), *args[1:], serialized=True)['symmetry']
        self.assertGreaterEqual(report['samples_per_direction'], 16)
        self.assertLessEqual(report['maximum_sample_spacing_mm'], .1)

    def test_expensive_symmetry_does_not_silently_skip_validation(self):
        args = fixture([[1]])
        args[2]['symmetry'] = {'rotation_deg': 60, 'tolerance_mm': 1e-12}
        with self.assertRaisesRegex(ValueError, 'boundary samples'):
            validate_relief_mesh(*args)


if __name__ == '__main__':
    unittest.main()
