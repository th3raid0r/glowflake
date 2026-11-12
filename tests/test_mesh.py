"""Saved-relief meshing regressions; invalid inputs must never be repaired.

Small cell-union and unit-edge oracles check the contour constructor independently
of its triangulation. Synthetic fixtures use legal heights, but deliberately keep
one-cell features: export must preserve the inspected GIF, not rerun manufacturing.
"""

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely
from PIL import Image

from glowflake.gif_io import digest, read_intermediate, write_intermediate
from glowflake.mesh import Contours, build_mesh, export_stl, extract_contours
from glowflake.pipeline import preview
from glowflake.primitives import Grid
from glowflake.profiles import Backing, Design, Material, Printer, config_dict
from glowflake.stl import Mesh, read_binary_stl, validate_mesh
from glowflake.validate import validate_relief_mesh


def unit_edges(segments):
    """Expand compressed directed edges, normalizing to rightward/upward."""
    result = Counter()
    for x1, y1, x2, y2, left, right in segments:
        if x1 > x2 or y1 > y2:
            x1, y1, x2, y2, left, right = x2, y2, x1, y1, right, left
        dx, dy = int(np.sign(x2 - x1)), int(np.sign(y2 - y1))
        for step in range(int(x2 - x1 + y2 - y1)):
            x, y = x1 + step*dx, y1 + step*dy
            result[(x, y, x + dx, y + dy, left, right)] += 1
    return result


def cell_edges(indices):
    depth, width = indices.shape
    result = Counter()
    for row in range(depth + 1):
        for col in range(width):
            north = int(indices[row - 1, col]) if row else 0
            south = int(indices[row, col]) if row < depth else 0
            if north != south:
                result[(col, -row, col + 1, -row, north, south)] += 1
    for col in range(width + 1):
        for row in range(depth):
            west = int(indices[row, col - 1]) if col else 0
            east = int(indices[row, col]) if col < width else 0
            if west != east:
                result[(col, -row - 1, col, -row, west, east)] += 1
    return result


class SavedReliefTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def save(self, values, name='relief', *, pitch=.1, origin=(0., 0.),
             backed=False, padding=1):
        layers = np.pad(np.asarray(values, dtype=np.int32), padding)
        depth, width = layers.shape
        printer = Printer(raster_pitch_mm=pitch)
        material = Material('synthetic', 'Synthetic mesh fixture', 3, 'linear', 'illustrative')
        design = Design(backing=Backing(enabled=backed))
        grid = Grid(origin[0] + (np.arange(width) + .5)*pitch,
                    origin[1] - (np.arange(depth) + .5)*pitch, pitch)
        path = self.root/name
        write_intermediate(path, layers, {
            'configuration': config_dict(printer, material, design),
            'grid': grid.metadata(),
        })
        indices, metadata = read_intermediate(path)
        return path, indices, metadata

    def snapshot(self, relief, metadata_path=None):
        paths = [relief/'relief.gif', metadata_path or relief/'relief.json']
        return {path: path.read_bytes() for path in paths}

    def assert_unchanged(self, snapshot):
        for path, content in snapshot.items():
            self.assertEqual(path.read_bytes(), content, str(path))

    def assert_no_export(self, output):
        self.assertFalse(os.path.lexists(output))
        self.assertFalse(os.path.lexists(str(output) + '.json'))
        self.assertEqual(list(output.parent.glob('.glowflake-mesh-*')), [])

    def assert_contours(self, indices, contours):
        self.assertIsInstance(contours, Contours)
        self.assertIsInstance(contours.terraces, list)
        self.assertIsInstance(contours.bottom, list)
        self.assertEqual(contours.segments.ndim, 2)
        self.assertEqual(contours.segments.shape[1], 6)
        self.assertTrue(np.issubdtype(contours.segments.dtype, np.integer))
        dx = contours.segments[:, 2] - contours.segments[:, 0]
        dy = contours.segments[:, 3] - contours.segments[:, 1]
        self.assertTrue(np.all((dx == 0) != (dy == 0)))
        self.assertTrue(np.all(contours.segments[:, 4] != contours.segments[:, 5]))
        self.assertEqual(unit_edges(contours.segments), cell_edges(indices))
        self.assertEqual(len(contours.bottom), 1)
        self.assertEqual({i for i, _ in contours.terraces}, set(np.unique(indices)) - {0})
        all_cells = []
        for index in np.unique(indices[indices > 0]):
            cells = [shapely.box(col, -row - 1, col + 1, -row)
                     for row, col in zip(*np.nonzero(indices == index))]
            all_cells.extend(cells)
            polygons = [polygon for i, polygon in contours.terraces if i == index]
            self.assertTrue(shapely.coverage_is_valid(polygons))
            self.assertTrue(shapely.equals(shapely.union_all(polygons), shapely.union_all(cells)))
            self.assertEqual(sum(p.area for p in polygons), len(cells))
        polygons = [p for _, p in contours.terraces] + contours.bottom
        for polygon in polygons:
            self.assertIsInstance(polygon, shapely.Polygon)
            self.assertTrue(polygon.is_valid)
            coordinates = shapely.get_coordinates(polygon)
            np.testing.assert_array_equal(coordinates, np.rint(coordinates))
        self.assertTrue(shapely.equals(contours.bottom[0], shapely.union_all(all_cells)))
        # Color transitions along the footprint must survive bottom triangulation.
        outer = contours.segments[np.any(contours.segments[:, 4:] == 0, axis=1)]
        endpoints = set(map(tuple, outer[:, :4].reshape(-1, 2)))
        self.assertTrue(endpoints <= set(map(tuple, shapely.get_coordinates(contours.bottom))))

    def assert_geometry(self, mesh, indices, metadata, contours, *, serialized=False):
        self.assertIsInstance(mesh, Mesh)
        topology = validate_mesh(mesh)
        report = validate_relief_mesh(mesh, indices, metadata, contours, serialized=serialized)
        self.assertEqual(report['topology'], topology)
        self.assertEqual(topology['connected_components'], 1)
        for key in ('watertight', 'consistent_winding', 'vertex_manifold'):
            self.assertTrue(topology[key])
        self.assertTrue(report['agreement']['exact_surface_coverage'])
        self.assertTrue(report['layers']['global_schedule'])
        self.assertTrue(report['self_intersections']['checked'])
        self.assertFalse(report['self_intersections']['found'])
        self.assertEqual(report['precision']['serialized'], serialized)
        self.assertFalse(report['precision']['coordinates_snapped'])
        printer = metadata['configuration']['printer']
        heights = np.array([0.] + [printer['first_layer_mm'] + (level['layer_count'] - 1)*
                                  printer['layer_height_mm'] for level in metadata['levels'][1:]])
        expected_volume = float(heights[indices].sum())*metadata['grid']['mm_per_pixel']**2
        self.assertAlmostEqual(report['agreement']['expected_volume_mm3'], expected_volume, places=9)
        self.assertLessEqual(abs(topology['volume_mm3'] - expected_volume),
                             report['agreement']['volume_error_bound_mm3'] + 1e-12)
        if serialized:
            heights = heights.astype(np.float32).astype(np.float64)
        np.testing.assert_array_equal(np.unique(mesh.vertices[:, 2]), heights)
        return report

    def assert_export_report(self, output, report, metadata):
        sidecar = Path(str(output) + '.json')
        self.assertEqual(json.loads(sidecar.read_text()), report)
        self.assertEqual(report['schema'], 'glowflake.mesh/1')
        self.assertEqual(report['units'], 'mm')
        self.assertEqual(report['stl_sha256'], hashlib.sha256(output.read_bytes()).hexdigest())
        self.assertEqual(report['report_sha256'],
                         digest({k: v for k, v in report.items() if k != 'report_sha256'}))
        for key in ('gif_sha256', 'metadata_sha256', 'configuration_sha256'):
            self.assertEqual(report['source'][key], metadata[key])
        for key in ('configuration', 'grid', 'levels'):
            self.assertEqual(report[key], metadata[key])
        self.assertEqual(report['contours']['maximum_approximation_mm'], 0.)
        self.assertTrue(report['print_settings']['solid_fill'])
        self.assertEqual(report['print_settings']['first_layer_mm'], .2)
        self.assertEqual(report['print_settings']['layer_height_mm'], .12)
        self.assertTrue(report['validation']['precision']['serialized'])
        self.assertEqual(list(output.parent.glob('.glowflake-mesh-*')), [])

    def rewrite_metadata(self, relief, mutate, *, changed_gif=False):
        path = relief/'relief.json'
        metadata = json.loads(path.read_text())
        mutate(metadata)
        if changed_gif:
            metadata['gif_sha256'] = hashlib.sha256((relief/'relief.gif').read_bytes()).hexdigest()
        metadata['metadata_sha256'] = digest({k: v for k, v in metadata.items()
                                               if k != 'metadata_sha256'})
        path.write_text(json.dumps(metadata))


class ContourMeshTests(SavedReliefTestCase):
    def test_rectangles_have_constant_triangle_count_not_per_pixel_cubes(self):
        counts = []
        for height, width in ((1, 1), (3, 7), (120, 200)):
            with self.subTest(shape=(height, width)):
                _, indices, metadata = self.save(np.full((height, width), 6), f'{height}x{width}')
                contours = extract_contours(indices, metadata)
                self.assertEqual(len(contours.segments), 4)
                self.assertEqual(len(contours.terraces), 1)
                self.assertEqual(len(contours.bottom), 1)
                self.assertEqual(contours.bottom[0].area, height*width)
                self.assertEqual(contours.bottom[0].bounds, (1, -height - 1, width + 1, -1))
                mesh = build_mesh(indices, metadata, contours=contours)
                self.assert_geometry(mesh, indices, metadata, contours)
                self.assertEqual(len(mesh.vertices), 8)
                counts.append(len(mesh.faces))
        self.assertEqual(counts, [12, 12, 12])

    def test_multilevel_junctions_wall_zippers_and_shared_bottom_nodes(self):
        cases = {
            'outer-steps': [[6, 12, 9], [6, 12, 9]],
            'three-way': [[6, 9], [12, 12]],
            'four-way': [[6, 9], [12, 15]],
            'nested-meets-side': [[6, 6, 6, 9], [6, 12, 12, 9],
                                  [6, 12, 12, 9], [6, 6, 6, 9]],
        }
        for name, values in cases.items():
            for rotation in range(4):
                with self.subTest(case=name, rotation=rotation):
                    _, indices, metadata = self.save(np.rot90(values, rotation), f'{name}-{rotation}')
                    contours = extract_contours(indices, metadata)
                    self.assert_contours(indices, contours)
                    self.assert_geometry(build_mesh(indices, metadata, contours=contours),
                                         indices, metadata, contours)

    def test_through_holes_survive_in_caps_bottom_and_walls(self):
        ring = np.array([[6, 6, 9, 9, 9], [6, 0, 0, 0, 9], [6, 0, 0, 0, 9],
                         [6, 0, 0, 0, 9], [6, 6, 6, 6, 6]])
        two_holes = np.full((7, 10), 6)
        two_holes[2:5, 2:4] = two_holes[2:5, 6:8] = 0
        for holes, values in ((1, ring), (2, two_holes)):
            with self.subTest(holes=holes):
                _, indices, metadata = self.save(values, f'holes-{holes}')
                contours = extract_contours(indices, metadata)
                self.assert_contours(indices, contours)
                self.assertEqual(len(contours.bottom[0].interiors), holes)
                report = self.assert_geometry(build_mesh(indices, metadata), indices, metadata, contours)
                topology = report['topology']
                self.assertEqual(topology['vertices'] - topology['edges'] + topology['triangles'],
                                 2 - 2*holes)

    def test_one_cell_neck_keeps_lobes_connected_without_widening(self):
        values = [[9, 9, 9, 0, 0, 0, 12, 12, 12],
                  [9, 9, 9, 6, 6, 6, 12, 12, 12],
                  [9, 9, 9, 0, 0, 0, 12, 12, 12]]
        _, indices, metadata = self.save(values)
        contours = extract_contours(indices, metadata)
        self.assert_contours(indices, contours)
        report = self.assert_geometry(build_mesh(indices, metadata), indices, metadata, contours)
        self.assertEqual(report['agreement']['occupied_pixels'], 21)
        self.assertEqual(len(contours.bottom[0].interiors), 0)

    def test_separate_upper_components_are_supported_by_one_lower_slab(self):
        values = np.full((5, 9), 6)
        values[1:4, 1:3] = values[1:4, 6:8] = 12
        values[2, 4] = 9
        _, indices, metadata = self.save(values)
        contours = extract_contours(indices, metadata)
        self.assert_contours(indices, contours)
        self.assertEqual(sum(i == 3 for i, _ in contours.terraces), 2)
        self.assert_geometry(build_mesh(indices, metadata), indices, metadata, contours)

    def test_rotated_edge_touching_maps_negative_origin_and_physical_scale(self):
        values = [[0, 6, 6, 9, 9], [0, 6, 12, 12, 9], [0, 6, 12, 12, 9]]
        for pitch in (.1, .125):
            for rotation in range(4):
                with self.subTest(pitch=pitch, rotation=rotation):
                    _, indices, metadata = self.save(
                        np.rot90(values, rotation), f'{pitch}-{rotation}', pitch=pitch,
                        origin=(-7.375, -2.625), padding=0)
                    contours = extract_contours(indices, metadata)
                    self.assert_contours(indices, contours)
                    mesh = build_mesh(indices, metadata, contours=contours)
                    report = self.assert_geometry(mesh, indices, metadata, contours)
                    rows, cols = np.nonzero(indices)
                    ox, oy = metadata['grid']['origin_mm']
                    expected = [[ox + cols.min()*pitch, oy - (rows.max() + 1)*pitch, 0.],
                                [ox + (cols.max() + 1)*pitch, oy - rows.min()*pitch,
                                 metadata['levels'][-1]['height_mm']]]
                    np.testing.assert_array_equal(report['topology']['bounds_mm'], expected)
                    self.assertTrue(np.all(mesh.vertices[:, :2] < 0))

    def test_absent_pixels_are_not_a_rectangular_base_or_zero_height_top(self):
        _, indices, metadata = self.save([[0, 6, 6, 0], [0, 6, 0, 0], [0, 6, 9, 9]])
        contours = extract_contours(indices, metadata)
        self.assert_contours(indices, contours)
        self.assertEqual(contours.bottom[0].area, 6)
        for row, col in zip(*np.nonzero(indices == 0)):
            self.assertFalse(contours.bottom[0].covers(shapely.Point(col + .5, -row - .5)))
        mesh = build_mesh(indices, metadata)
        self.assert_geometry(mesh, indices, metadata, contours)
        triangles = mesh.vertices[mesh.faces]
        bottom = triangles[np.all(triangles[:, :, 2] == 0, axis=1)]
        normals = np.cross(bottom[:, 1] - bottom[:, 0], bottom[:, 2] - bottom[:, 0])
        self.assertTrue(np.all(normals[:, 2] < 0))

    def test_supplied_contours_and_inputs_are_reused_without_mutation(self):
        relief, indices, metadata = self.save([[6, 12, 9], [6, 12, 9]])
        snapshot = self.snapshot(relief)
        original_indices, original_metadata = indices.copy(), copy.deepcopy(metadata)
        contours = extract_contours(indices, metadata)
        segments = contours.segments.copy()
        polygons = [p.wkb for _, p in contours.terraces] + [p.wkb for p in contours.bottom]
        implicit = build_mesh(indices, metadata)
        with patch('glowflake.mesh.extract_contours', side_effect=AssertionError('must reuse contours')):
            explicit = build_mesh(indices, metadata, contours=contours)
        np.testing.assert_array_equal(explicit.vertices, implicit.vertices)
        np.testing.assert_array_equal(explicit.faces, implicit.faces)
        self.assert_geometry(explicit, indices, metadata, contours)
        np.testing.assert_array_equal(indices, original_indices)
        self.assertEqual(metadata, original_metadata)
        np.testing.assert_array_equal(contours.segments, segments)
        self.assertEqual([p.wkb for _, p in contours.terraces] + [p.wkb for p in contours.bottom], polygons)
        self.assert_unchanged(snapshot)


class RejectedMeshTests(SavedReliefTestCase):
    def test_contour_resource_guard_fails_before_polygon_construction(self):
        _, indices, metadata = self.save([[6, 9], [6, 9]])
        with (patch('glowflake.mesh.MAX_CONTOUR_SEGMENTS', 2),
              patch('glowflake.mesh._polygons', side_effect=AssertionError('too late')),
              self.assertRaisesRegex(ValueError, 'Contour complexity')):
            extract_contours(indices, metadata)

    def test_triangle_resource_guards_caps_and_wall_allocation(self):
        _, indices, metadata = self.save([[6]])
        contours = extract_contours(indices, metadata)
        for limit in (2, 10):
            with (self.subTest(limit=limit), patch('glowflake.mesh.MAX_TRIANGLES', limit),
                  self.assertRaisesRegex(ValueError, 'triangles')):
                build_mesh(indices, metadata, contours=contours)

    def test_disconnected_and_diagonal_contacts_at_every_height_are_rejected(self):
        cases = {
            'islands': ([[6, 0, 6]], 'disconnected'),
            'lower-point-only': ([[6, 0], [0, 6]], 'disconnected|point-only'),
            # Connected by a different route; a component count alone misses this pinch.
            'lower-connected-pinch': ([[6, 6, 6], [6, 0, 6], [6, 6, 0]], 'diagonal'),
            'upper-diagonal': ([[12, 6], [6, 12]], 'diagonal'),
            'upper-other-diagonal': ([[6, 12], [12, 6]], 'diagonal'),
            'upper-unequal-heights': ([[12, 6], [9, 15]], 'diagonal'),
            'preview-threshold-17': ([[21, 16], [16, 17]], 'diagonal'),
        }
        for name, (values, message) in cases.items():
            with self.subTest(case=name):
                relief, indices, metadata = self.save(values, name)
                snapshot = self.snapshot(relief)
                original = indices.copy()
                for api in (extract_contours, build_mesh):
                    with self.subTest(api=api.__name__), self.assertRaisesRegex(ValueError, message):
                        api(indices, metadata)
                output = self.root/f'{name}.stl'
                with self.assertRaisesRegex(ValueError, message):
                    export_stl(relief, output)
                self.assert_no_export(output)
                self.assert_unchanged(snapshot)
                np.testing.assert_array_equal(indices, original)

    def test_empty_wrong_shape_dtype_and_unmapped_index_maps_are_rejected(self):
        _, indices, metadata = self.save([[6, 9]])
        unmapped = indices.copy()
        unmapped[1, 1] = 255
        cases = (np.zeros_like(indices), np.empty((0, 0), dtype=np.uint8),
                 indices.ravel(), indices.astype(np.int32), indices[:-1], unmapped)
        for number, invalid in enumerate(cases):
            for api in (extract_contours, build_mesh):
                with self.subTest(case=number, api=api.__name__), self.assertRaises(ValueError):
                    api(invalid, metadata)

    def test_saved_empty_gif_is_rejected_without_filling_or_changing_it(self):
        relief, _, _ = self.save([[6]])
        path = relief/'relief.gif'
        with Image.open(path) as image:
            empty = image.copy()
        empty.paste(0, (0, 0, empty.width, empty.height))
        empty.save(path, optimize=False, transparency=0)
        self.rewrite_metadata(relief, lambda m: None, changed_gif=True)
        snapshot = self.snapshot(relief)
        output = self.root/'empty.stl'
        with self.assertRaises(ValueError):
            export_stl(relief, output)
        self.assert_no_export(output)
        self.assert_unchanged(snapshot)

    def test_corrupted_saved_pairs_fail_without_changing_gif_or_json(self):
        for corruption in ('gif-hash', 'metadata-hash', 'illegal-height', 'dimensions'):
            with self.subTest(corruption=corruption):
                relief, _, _ = self.save([[6, 9]], corruption)
                if corruption == 'gif-hash':
                    path = relief/'relief.gif'
                    path.write_bytes(path.read_bytes() + b'corrupted')
                elif corruption == 'metadata-hash':
                    path = relief/'relief.json'
                    metadata = json.loads(path.read_text())
                    metadata['configuration']['design']['seed'] = 7
                    path.write_text(json.dumps(metadata))
                elif corruption == 'illegal-height':
                    self.rewrite_metadata(relief, lambda m: m['levels'][1].update(height_mm=.81))
                else:
                    self.rewrite_metadata(relief, lambda m: m['grid'].update(width=99))
                snapshot = self.snapshot(relief)
                output = self.root/f'{corruption}.stl'
                with self.assertRaises(ValueError):
                    export_stl(relief, output)
                self.assert_no_export(output)
                self.assert_unchanged(snapshot)


class MeshExportTests(SavedReliefTestCase):
    def test_binary_exports_are_deterministic_with_verified_report_and_float32_readback(self):
        relief, indices, metadata = self.save([[6, 12, 9], [6, 12, 9]], origin=(-3.27, -1.13))
        snapshot = self.snapshot(relief)
        contours = extract_contours(indices, metadata)
        native = build_mesh(indices, metadata, contours=contours)
        self.assert_geometry(native, indices, metadata, contours)
        outputs = [self.root/'nested'/'first.stl', self.root/'second.stl']
        for source, output in zip((relief, relief/'relief.gif'), outputs):
            report = export_stl(source, output)
            self.assert_export_report(output, report, metadata)
            self.assertEqual(report['source']['relief'], str(source))
            reopened = read_binary_stl(output)
            validation = self.assert_geometry(reopened, indices, metadata, contours, serialized=True)
            self.assertEqual(report['validation'], validation)
            expected = native.vertices[native.faces].astype(np.float32).astype(np.float64)
            np.testing.assert_array_equal(reopened.vertices[reopened.faces], expected)
            self.assertFalse(np.array_equal(native.vertices, reopened.vertices))
            self.assertGreater(validation['precision']['xy_displacement_bound_mm'], 0)
            self.assertGreater(validation['precision']['z_displacement_mm'], 0)
            self.assertAlmostEqual(report['volume_before_serialization_mm3'],
                                   validate_mesh(native)['volume_mm3'])
        self.assertEqual(outputs[0].read_bytes(), outputs[1].read_bytes())
        self.assert_unchanged(snapshot)

    def test_backing_three_layers_is_point_44_mm_not_an_added_first_layer(self):
        relief, indices, metadata = self.save(
            [[3, 3, 3, 3, 3], [3, 6, 9, 12, 3], [3, 3, 3, 3, 3]], backed=True)
        snapshot = self.snapshot(relief)
        contours = extract_contours(indices, metadata)
        mesh = build_mesh(indices, metadata, contours=contours)
        self.assert_geometry(mesh, indices, metadata, contours)
        np.testing.assert_allclose(np.unique(mesh.vertices[:, 2]), [0., .44, .8, 1.16, 1.52],
                                   rtol=0, atol=1e-15)
        self.assertEqual(metadata['levels'][1]['layer_count'], 3)
        self.assertEqual(metadata['levels'][1]['height_mm'], .44)
        output = self.root/'backed.stl'
        report = export_stl(relief, output)
        self.assert_export_report(output, report, metadata)
        reopened = read_binary_stl(output)
        self.assert_geometry(reopened, indices, metadata, contours, serialized=True)
        np.testing.assert_array_equal(np.unique(reopened.vertices[:, 2]),
                                      np.array([0., .44, .8, 1.16, 1.52], dtype=np.float32).astype(float))
        self.assert_unchanged(snapshot)

    def test_gif_with_explicit_non_sibling_metadata_path(self):
        relief, indices, metadata = self.save([[6, 9]])
        external = self.root/'saved metadata.json'
        (relief/'relief.json').rename(external)
        snapshot = self.snapshot(relief, external)
        output = self.root/'explicit.STL'
        report = export_stl(relief/'relief.gif', output, metadata_path=external)
        self.assert_export_report(output, report, metadata)
        self.assert_geometry(read_binary_stl(output), indices, metadata,
                             extract_contours(indices, metadata), serialized=True)
        self.assertFalse((relief/'relief.json').exists())
        self.assert_unchanged(snapshot)

    def test_existing_stl_sidecar_directories_and_symlinks_are_never_overwritten(self):
        relief, _, _ = self.save([[6]])
        snapshot = self.snapshot(relief)
        target = self.root/'protected-target'
        target.write_bytes(b'keep the symlink target')
        for destination in ('stl', 'sidecar', 'both'):
            for kind in ('file', 'directory', 'symlink', 'dangling-symlink'):
                with self.subTest(destination=destination, kind=kind):
                    parent = self.root/f'{destination}-{kind}'
                    parent.mkdir()
                    output = parent/'shape.stl'
                    sidecar = Path(str(output) + '.json')
                    paths = [output, sidecar] if destination == 'both' else [
                        output if destination == 'stl' else sidecar]
                    for path in paths:
                        if kind == 'file':
                            path.write_bytes(b'existing output')
                        elif kind == 'directory':
                            path.mkdir()
                        else:
                            path.symlink_to(target if kind == 'symlink' else parent/'missing-target')
                    with self.assertRaisesRegex(ValueError, 'already exists'):
                        export_stl(relief, output)
                    self.assertEqual(set(parent.iterdir()), set(paths))
                    for path in paths:
                        if kind == 'file':
                            self.assertEqual(path.read_bytes(), b'existing output')
                        elif kind == 'directory':
                            self.assertTrue(path.is_dir())
                            self.assertEqual(list(path.iterdir()), [])
                        else:
                            self.assertTrue(path.is_symlink())
                            self.assertEqual(path.readlink(), target if kind == 'symlink' else parent/'missing-target')
                    self.assertEqual(target.read_bytes(), b'keep the symlink target')
        self.assert_unchanged(snapshot)

    def test_non_stl_extension_is_rejected_before_output_creation(self):
        relief, _, _ = self.save([[6]])
        output = self.root/'wrong.obj'
        with self.assertRaisesRegex(ValueError, 'extension'):
            export_stl(relief, output)
        self.assert_no_export(output)

    def test_partial_write_and_readback_failures_remove_staging_and_outputs(self):
        relief, _, _ = self.save([[6, 9]])
        snapshot = self.snapshot(relief)

        def partial_write(path, mesh):
            Path(path).write_bytes(b'partial STL')
            raise OSError('injected partial write failure')

        def reject_serialized(mesh, indices, metadata, contours, **kwargs):
            if kwargs.get('serialized'):
                raise ValueError('injected serialized validation failure')
            return validate_relief_mesh(mesh, indices, metadata, contours, **kwargs)

        cases = [('write_binary_stl', partial_write, OSError),
                 ('read_binary_stl', ValueError('injected readback failure'), ValueError),
                 ('validate_relief_mesh', reject_serialized, ValueError),
                 ('Path.write_text', OSError('injected report write failure'), OSError)]
        for target, failure, exception in cases:
            with self.subTest(stage=target):
                output = self.root/f'{target}.stl'
                with patch(f'glowflake.mesh.{target}', side_effect=failure) as mocked:
                    with self.assertRaisesRegex(exception, 'injected'):
                        export_stl(relief, output)
                    self.assertTrue(mocked.called)
                self.assert_no_export(output)
                self.assert_unchanged(snapshot)

    def test_failed_sidecar_install_retains_verified_stl_and_reports_partial_install(self):
        relief, _, _ = self.save([[6]])
        snapshot = self.snapshot(relief)
        output = self.root/'failed-install.stl'
        sidecar = Path(str(output) + '.json')
        real_link = os.link

        def fail_sidecar(source, destination):
            if Path(destination) == sidecar:
                self.assertTrue(output.is_file())
                raise OSError('injected sidecar install failure')
            return real_link(source, destination)

        with (patch('glowflake.mesh.os.link', side_effect=fail_sidecar),
              self.assertRaisesRegex(OSError, 'STL was installed.*injected sidecar')):
            export_stl(relief, output)
        self.assertTrue(validate_mesh(read_binary_stl(output))['watertight'])
        self.assertFalse(sidecar.exists())
        self.assertEqual(list(output.parent.glob('.glowflake-mesh-*')), [])
        self.assert_unchanged(snapshot)

    def test_failed_sidecar_install_never_deletes_concurrent_stl_replacement(self):
        relief, _, _ = self.save([[6]])
        output = self.root/'replaced.stl'
        sidecar = Path(str(output) + '.json')
        real_link = os.link

        def replace_then_fail(source, destination):
            if Path(destination) == sidecar:
                output.unlink()
                output.write_bytes(b'another writer replaced the STL')
                raise OSError('injected failure after concurrent replacement')
            return real_link(source, destination)

        with (patch('glowflake.mesh.os.link', side_effect=replace_then_fail),
              self.assertRaisesRegex(OSError, 'left untouched')):
            export_stl(relief, output)
        self.assertEqual(output.read_bytes(), b'another writer replaced the STL')
        self.assertFalse(sidecar.exists())
        self.assertEqual(list(output.parent.glob('.glowflake-mesh-*')), [])

    def test_destination_created_during_install_is_preserved(self):
        relief, _, _ = self.save([[6]])
        snapshot = self.snapshot(relief)
        real_link = os.link
        for destination in ('stl', 'sidecar'):
            with self.subTest(destination=destination):
                output = self.root/f'race-{destination}.stl'
                sidecar = Path(str(output) + '.json')
                raced = output if destination == 'stl' else sidecar

                def race(source, target, raced=raced):
                    if Path(target) == raced:
                        raced.write_bytes(b'concurrent writer')
                    return real_link(source, target)

                with (patch('glowflake.mesh.os.link', side_effect=race),
                      self.assertRaises(OSError)):
                    export_stl(relief, output)
                self.assertEqual(raced.read_bytes(), b'concurrent writer')
                if destination == 'stl':
                    self.assertFalse(os.path.lexists(sidecar))
                else:
                    self.assertTrue(validate_mesh(read_binary_stl(output))['watertight'])
                self.assertEqual(list(output.parent.glob('.glowflake-mesh-*')), [])
                self.assert_unchanged(snapshot)


class MeshCliTests(SavedReliefTestCase):
    def cli(self, *arguments):
        return subprocess.run([sys.executable, '-m', 'glowflake', 'mesh', *map(str, arguments)],
                              cwd=Path(__file__).resolve().parents[1], capture_output=True,
                              text=True, timeout=30, check=False)

    def test_cli_json_success_directory_gif_and_explicit_metadata(self):
        for mode in ('directory', 'gif', 'explicit-metadata'):
            with self.subTest(mode=mode):
                relief, indices, metadata = self.save([[6, 12, 9], [6, 12, 9]], mode)
                source = relief if mode == 'directory' else relief/'relief.gif'
                external = None
                arguments = ['--relief', source]
                if mode == 'explicit-metadata':
                    external = self.root/'CLI metadata.json'
                    (relief/'relief.json').rename(external)
                    arguments.extend(['--metadata', external])
                snapshot = self.snapshot(relief, external)
                output = self.root/'output files'/f'{mode}.stl'
                result = self.cli(*arguments, '--output', output, '--json')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, '')
                report = json.loads(result.stdout)
                self.assert_export_report(output, report, metadata)
                self.assert_geometry(read_binary_stl(output), indices, metadata,
                                     extract_contours(indices, metadata), serialized=True)
                self.assert_unchanged(snapshot)

    def test_cli_errors_exit_two_with_stderr_and_no_partial_outputs(self):
        for failure in ('corrupt', 'diagonal', 'missing', 'existing-stl', 'existing-sidecar', 'extension'):
            with self.subTest(failure=failure):
                values = [[12, 6], [6, 12]] if failure == 'diagonal' else [[6, 9]]
                relief, _, _ = self.save(values, failure)
                if failure == 'corrupt':
                    path = relief/'relief.gif'
                    path.write_bytes(path.read_bytes() + b'changed')
                snapshot = self.snapshot(relief)
                output = self.root/f'{failure}.stl'
                if failure == 'extension':
                    output = output.with_suffix('.obj')
                existing = None
                if failure in ('existing-stl', 'existing-sidecar'):
                    existing = output if failure == 'existing-stl' else Path(str(output) + '.json')
                    existing.write_bytes(b'do not overwrite')
                source = self.root/'not-a-saved-relief' if failure == 'missing' else relief
                result = self.cli('--relief', source, '--output', output, '--json')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, '')
                self.assertIn('glowflake:', result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                if existing is None:
                    self.assert_no_export(output)
                else:
                    self.assertEqual(existing.read_bytes(), b'do not overwrite')
                    other = Path(str(output) + '.json') if existing == output else output
                    self.assertFalse(os.path.lexists(other))
                self.assert_unchanged(snapshot)

    def test_cli_missing_required_output_is_usage_error_two(self):
        relief, _, _ = self.save([[6]])
        result = self.cli('--relief', relief, '--json')
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, '')
        self.assertIn('--output', result.stderr)
        self.assertIn('usage:', result.stderr)


class SnowflakeMeshTests(SavedReliefTestCase):
    """Require actual previews to export, without hiding integration failures.

    The initial log/seed-42 preview emits layer counts [[21, 16], [16, 17]]
    at corner (78, 133) unbacked, (80, 135) backed: diagonal contact at threshold
    17. Meshing correctly rejects this. Keep these end-to-end tests unskipped;
    topology must be resolved before freezing the preview, not by changing it
    during export. The same four cells are a rejection regression above.
    """

    def preview_and_export(self, backed):
        printer = Printer(raster_pitch_mm=.125)
        material = Material('log', 'Synthetic log', 3, 'logarithmic', 'illustrative', curvature=8)
        design = Design(diameter_mm=50, seed=42)
        if backed:
            design = replace(design, backing=Backing(enabled=True, wrap_radius_mm=2, margin_mm=.3))
        relief = self.root/'snowflake'
        preview(printer, material, design, relief)
        indices, metadata = read_intermediate(relief)
        snapshot = self.snapshot(relief)
        self.addCleanup(self.assert_unchanged, snapshot)
        self.assertEqual(metadata['grid']['mm_per_pixel'], .125)
        self.assertEqual(metadata['configuration']['design']['diameter_mm'], 50)
        self.assertEqual(metadata['configuration']['design']['seed'], 42)
        self.assertEqual(metadata['backing']['actual_layer_count'], 3 if backed else 0)
        if backed:
            self.assertGreater(metadata['backing']['backing_only_pixels'], 0)
            self.assertEqual(metadata['levels'][1]['height_mm'], .44)
        else:
            self.assertGreaterEqual(metadata['levels'][1]['layer_count'], 6)
        first, second = self.root/'snowflake.stl', self.root/'repeat.stl'
        report = export_stl(relief, first)
        repeated = export_stl(relief/'relief.gif', second)
        self.assert_export_report(first, report, metadata)
        self.assert_export_report(second, repeated, metadata)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        contours = extract_contours(indices, metadata)
        validation = self.assert_geometry(read_binary_stl(first), indices, metadata, contours,
                                          serialized=True)
        self.assertEqual(report['validation'], validation)
        self.assertTrue(validation['symmetry']['checked'])
        self.assertLessEqual(validation['symmetry']['boundary_displacement_bound_mm'],
                             metadata['symmetry']['tolerance_mm'])
        self.assertAlmostEqual(report['volume_before_serialization_mm3'],
                               metadata['statistics']['volume_mm3'], places=8)
        self.assert_unchanged(snapshot)

    def test_actual_unbacked_preview_seed_42_at_point_125_mm(self):
        self.preview_and_export(False)

    def test_actual_backed_preview_seed_42_at_point_125_mm(self):
        self.preview_and_export(True)


if __name__ == '__main__':
    unittest.main()
