import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from glowflake.stl import Mesh, read_binary_stl, validate_mesh, write_binary_stl


def tetrahedron():
    return Mesh(np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=np.float64),
                np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]], dtype=np.int64))


def cube():
    return Mesh(np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                          [0,0,1], [1,0,1], [1,1,1], [0,1,1]], dtype=np.float64),
                np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7],
                          [0,1,5], [0,5,4], [1,2,6], [1,6,5],
                          [2,3,7], [2,7,6], [3,0,4], [3,4,7]], dtype=np.int64))


def square_tube():
    ring = np.array([[0,0], [3,0], [3,3], [0,3], [1,1], [2,1], [2,2], [1,2]])
    vertices = np.concatenate([np.column_stack((ring, np.full(8, z))) for z in (0, 1)])
    faces = []

    def quad(a, b, c, d):
        faces.extend([[a,b,c], [a,c,d]])

    for i in range(4):
        j = (i+1) % 4
        quad(i, i+4, j+4, j)
        quad(i+8, j+8, j+12, i+12)
        quad(i, j, j+8, i+8)
        quad(j+4, i+4, i+12, j+12)
    return Mesh(vertices.astype(np.float64), np.array(faces, dtype=np.int64))


def torus(major_steps=32, minor_steps=16):
    u = np.arange(major_steps)[:, None]*2*np.pi/major_steps
    v = np.arange(minor_steps)[None, :]*2*np.pi/minor_steps
    vertices = np.stack(np.broadcast_arrays((3+np.cos(v))*np.cos(u),
                                             (3+np.cos(v))*np.sin(u), np.sin(v)), axis=-1)
    a = np.arange(major_steps*minor_steps).reshape(major_steps, minor_steps)
    b = np.roll(a, -1, axis=0)
    c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
    faces = np.concatenate((np.stack((a,b,c), axis=-1).reshape(-1, 3),
                            np.stack((a,c,d), axis=-1).reshape(-1, 3)))
    return Mesh(vertices.reshape(-1, 3), faces)


def combine(first, second):
    return Mesh(np.concatenate((first.vertices, second.vertices)),
                np.concatenate((first.faces, second.faces + len(first.vertices))))


def binary_stl(mesh):
    """Independent small-fixture encoder, also usable for invalid topology."""
    records = []
    for triangle in mesh.vertices[mesh.faces].astype(np.float32).astype(np.float64):
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        normal /= np.linalg.norm(normal)
        records.append(struct.pack('<12fH', *normal, *triangle.ravel(), 0))
    return b'independent test STL'.ljust(80, b'\0') + struct.pack('<I', len(records)) + b''.join(records)


class MeshValidationTests(unittest.TestCase):
    def test_tetrahedron_and_json_report(self):
        report = validate_mesh(tetrahedron())
        self.assertAlmostEqual(report['volume_mm3'], 1/6)
        self.assertEqual({key: value for key, value in report.items() if key != 'volume_mm3'}, {
            'vertices': 4, 'triangles': 4, 'edges': 6, 'connected_components': 1,
            'watertight': True, 'consistent_winding': True, 'vertex_manifold': True,
            'bounds_mm': [[0.,0.,0.], [1.,1.,1.]],
        })
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_cube_bounds_volume_and_no_mutation(self):
        mesh = cube()
        mesh.vertices = mesh.vertices*np.array([2.,3.,4.]) + [-2.,5.,10.]
        vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
        report = validate_mesh(mesh)
        self.assertEqual((report['vertices'], report['triangles'], report['edges']), (8,12,18))
        self.assertEqual(report['bounds_mm'], [[-2.,5.,10.], [0.,8.,14.]])
        self.assertEqual(report['volume_mm3'], 24.)
        np.testing.assert_array_equal(mesh.vertices, vertices)
        np.testing.assert_array_equal(mesh.faces, faces)

    def test_through_hole_is_one_valid_shell(self):
        report = validate_mesh(square_tube())
        self.assertEqual((report['vertices'], report['triangles'], report['edges']), (16,32,48))
        self.assertAlmostEqual(report['volume_mm3'], 8.)
        self.assertTrue(report['vertex_manifold'])

    def test_periodic_triangulation(self):
        mesh = torus(64, 32)
        report = validate_mesh(mesh)
        self.assertEqual(report['vertices'], 2048)
        self.assertEqual(report['triangles'], 4096)
        expected = 64*32*3/2*np.sin(2*np.pi/64)*np.sin(2*np.pi/32)
        self.assertAlmostEqual(report['volume_mm3'], expected)

    def test_translation_and_small_scale_do_not_destroy_volume(self):
        for scale, translation in ((1., 1e12), (1e-100, 0.)):
            with self.subTest(scale=scale, translation=translation):
                mesh = tetrahedron()
                mesh.vertices = mesh.vertices*scale + translation
                self.assertAlmostEqual(validate_mesh(mesh)['volume_mm3']/(scale**3/6), 1.)

    def test_vertex_and_face_order_do_not_matter(self):
        mesh = cube()
        order = np.array([4,0,7,3,2,5,1,6])
        inverse = np.argsort(order)
        reordered = Mesh(mesh.vertices[order], np.roll(inverse[mesh.faces[::-1]], 1, axis=1))
        self.assertEqual(validate_mesh(reordered), validate_mesh(mesh))

    def test_nonfinite_coordinates(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                mesh = tetrahedron()
                mesh.vertices[0,0] = value
                with self.assertRaisesRegex(ValueError, 'finite'):
                    validate_mesh(mesh)

    def test_invalid_shapes_and_empty_arrays(self):
        valid = tetrahedron()
        for vertices, faces in ((np.empty((0,3)), valid.faces),
                                (valid.vertices, np.empty((0,3), dtype=int)),
                                (valid.vertices.ravel(), valid.faces),
                                (valid.vertices, valid.faces.ravel()),
                                (np.zeros((4,2)), valid.faces),
                                (valid.vertices, np.zeros((4,4), dtype=int))):
            with self.subTest(vertices=vertices.shape, faces=faces.shape), self.assertRaises(ValueError):
                validate_mesh(Mesh(vertices, faces))

    def test_non_real_coordinates_and_noninteger_indices(self):
        valid = tetrahedron()
        for vertices in (valid.vertices.astype(complex), valid.vertices.astype(str),
                         valid.vertices.astype(bool), valid.vertices.astype(object)):
            with self.subTest(dtype=vertices.dtype), self.assertRaisesRegex(ValueError, 'real numbers'):
                validate_mesh(Mesh(vertices, valid.faces))
        for faces in (valid.faces.astype(float), valid.faces.astype(bool),
                      valid.faces.astype(object)):
            with self.subTest(dtype=faces.dtype), self.assertRaisesRegex(ValueError, 'integers'):
                validate_mesh(Mesh(valid.vertices, faces))

    def test_invalid_indices_including_unsigned_overflow(self):
        for value, dtype in ((-1, np.int64), (4, np.int64), (2**64-1, np.uint64)):
            with self.subTest(value=value):
                mesh = tetrahedron()
                mesh.faces = mesh.faces.astype(dtype)
                mesh.faces[0,0] = value
                with self.assertRaisesRegex(ValueError, 'invalid vertex indices'):
                    validate_mesh(mesh)

    def test_unused_and_duplicate_vertices(self):
        mesh = tetrahedron()
        mesh.vertices = np.vstack((mesh.vertices, [2.,2.,2.]))
        with self.assertRaisesRegex(ValueError, 'unused vertices'):
            validate_mesh(mesh)
        mesh.vertices[-1] = mesh.vertices[0]
        mesh.faces[0,0] = 4
        with self.assertRaisesRegex(ValueError, 'duplicate vertices'):
            validate_mesh(mesh)

    def test_duplicate_triangles_in_any_order(self):
        for permutation in ((0,1,2), (1,2,0), (2,1,0)):
            with self.subTest(permutation=permutation):
                mesh = tetrahedron()
                mesh.faces = np.vstack((mesh.faces, mesh.faces[0, list(permutation)]))
                with self.assertRaisesRegex(ValueError, 'duplicate triangles'):
                    validate_mesh(mesh)

    def test_repeated_vertex_and_collinear_degenerate_triangles(self):
        mesh = tetrahedron()
        mesh.faces[0,0] = mesh.faces[0,1]
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            validate_mesh(mesh)
        mesh = tetrahedron()
        mesh.vertices[2] = [2.,0.,0.]
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            validate_mesh(mesh)

    def test_missing_face(self):
        for factory in (tetrahedron, cube):
            for i in range(len(factory().faces)):
                with self.subTest(mesh=factory.__name__, face=i):
                    mesh = factory()
                    mesh.faces = np.delete(mesh.faces, i, axis=0)
                    with self.assertRaisesRegex(ValueError, 'boundary edges'):
                        validate_mesh(mesh)

    def test_inconsistent_winding(self):
        for factory in (tetrahedron, cube):
            for i in range(len(factory().faces)):
                with self.subTest(mesh=factory.__name__, face=i):
                    mesh = factory()
                    mesh.faces[i] = mesh.faces[i, ::-1]
                    with self.assertRaisesRegex(ValueError, 'inconsistent winding'):
                        validate_mesh(mesh)

    def test_nonmanifold_edge(self):
        first, second = tetrahedron(), tetrahedron()
        second.vertices[2:] = [[0.,-1.,0.], [0.,0.,-1.]]
        vertices = np.vstack((first.vertices, second.vertices[2:]))
        faces = np.vstack((first.faces, np.array([0,1,4,5])[second.faces]))
        with self.assertRaisesRegex(ValueError, 'Nonmanifold edges'):
            validate_mesh(Mesh(vertices, faces))

    def test_bowtie_vertex_with_two_individually_closed_shells(self):
        mesh = tetrahedron()
        vertices = np.vstack((mesh.vertices, -mesh.vertices[1:]))
        faces = np.vstack((mesh.faces, np.array([0,4,5,6])[mesh.faces[:, ::-1]]))
        with self.assertRaisesRegex(ValueError, 'vertex.*single fan'):
            validate_mesh(Mesh(vertices, faces))

    def test_bowtie_vertex_with_one_edge_connected_shell(self):
        mesh = torus(8, 8)
        # These nonadjacent vertices have disjoint neighborhoods. Identifying
        # them leaves face adjacency connected, but gives vertex 0 two links.
        mesh.faces[mesh.faces == 32] = 0
        mesh.vertices = np.delete(mesh.vertices, 32, axis=0)
        mesh.faces[mesh.faces > 32] -= 1
        with self.assertRaisesRegex(ValueError, 'vertex.*single fan'):
            validate_mesh(mesh)

    def test_disconnected_shells(self):
        second = tetrahedron()
        second.vertices += 3.
        with self.assertRaisesRegex(ValueError, 'connected shells'):
            validate_mesh(combine(tetrahedron(), second))

    def test_nested_cavity_is_also_a_second_shell(self):
        outer, inner = cube(), cube()
        outer.vertices *= 3.
        inner.vertices += 1.
        inner.faces = inner.faces[:, ::-1]
        with self.assertRaisesRegex(ValueError, 'connected shells'):
            validate_mesh(combine(outer, inner))

    def test_zero_and_negative_volume(self):
        mesh = tetrahedron()
        mesh.vertices[3] = [.25,.25,0.]
        with self.assertRaisesRegex(ValueError, 'volume must be positive'):
            validate_mesh(mesh)
        mesh = cube()
        mesh.faces = mesh.faces[:, ::-1]
        with self.assertRaisesRegex(ValueError, 'volume must be positive'):
            validate_mesh(mesh)

    def test_unrepresentable_volume_is_rejected(self):
        mesh = tetrahedron()
        mesh.vertices *= 1e104
        with self.assertRaisesRegex(ValueError, 'volume must be finite'):
            validate_mesh(mesh)


class BinaryStlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'mesh.stl'
        self.data = binary_stl(tetrahedron())

    def read_bytes(self, data, **kwargs):
        self.path.write_bytes(data)
        return read_binary_stl(self.path, **kwargs)

    def test_independent_little_endian_fixture(self):
        mesh = self.read_bytes(self.data)
        self.assertEqual(mesh.vertices.dtype, np.dtype(np.float64))
        self.assertTrue(np.issubdtype(mesh.faces.dtype, np.integer))
        self.assertEqual(validate_mesh(mesh), validate_mesh(tetrahedron()))
        np.testing.assert_array_equal(mesh.vertices[mesh.faces], tetrahedron().vertices[tetrahedron().faces])

    def test_round_trip_tetrahedron_cube_and_through_hole(self):
        for mesh in (tetrahedron(), cube(), square_tube()):
            with self.subTest(triangles=len(mesh.faces)):
                vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
                self.assertIsNone(write_binary_stl(self.path, mesh))
                self.assertEqual(self.path.stat().st_size, 84+50*len(mesh.faces))
                reopened = read_binary_stl(self.path)
                self.assertEqual(validate_mesh(reopened), validate_mesh(mesh))
                np.testing.assert_array_equal(reopened.vertices[reopened.faces], mesh.vertices[mesh.faces])
                np.testing.assert_array_equal(mesh.vertices, vertices)
                np.testing.assert_array_equal(mesh.faces, faces)

    def test_float32_rounding_and_computed_normals(self):
        mesh = tetrahedron()
        mesh.vertices = mesh.vertices @ np.array([[1.,.2,.3], [.4,2.,.6], [.7,.8,3.]])
        mesh.vertices += [1234.56789, -2345.67891, .123456789]
        write_binary_stl(self.path, mesh)
        data = self.path.read_bytes()
        for i in range(len(mesh.faces)):
            values = struct.unpack_from('<12fH', data, 84+50*i)
            points = np.array(values[3:12]).reshape(3,3)
            computed = np.cross(points[1]-points[0], points[2]-points[0])
            computed /= np.linalg.norm(computed)
            np.testing.assert_allclose(values[:3], computed, rtol=1e-7, atol=1e-7)
            self.assertEqual(values[-1], 0)
        reopened = read_binary_stl(self.path)
        expected = mesh.vertices.astype(np.float32).astype(np.float64)
        np.testing.assert_array_equal(reopened.vertices[reopened.faces], expected[mesh.faces])
        self.assertGreater(validate_mesh(reopened)['volume_mm3'], 0)

    def test_chunked_write_and_read(self):
        mesh = square_tube()
        with patch('glowflake.stl._CHUNK_TRIANGLES', 3):
            write_binary_stl(self.path, mesh)
            reopened = read_binary_stl(self.path)
            self.assertEqual(validate_mesh(reopened), validate_mesh(mesh))

    def test_binary_header_may_start_with_solid(self):
        data = b'solid not an ASCII STL'.ljust(80, b' ') + self.data[80:]
        self.assertEqual(validate_mesh(self.read_bytes(data))['triangles'], 4)

    def test_exact_welding_does_not_merge_nearby_vertices(self):
        mesh = tetrahedron()
        mesh.vertices[1,0] = np.float32(1e-7)
        reopened = self.read_bytes(binary_stl(mesh))
        self.assertEqual(len(reopened.vertices), 4)
        self.assertGreater(validate_mesh(reopened)['volume_mm3'], 0)

    def test_signed_zero_coordinates_weld(self):
        data = bytearray(self.data)
        struct.pack_into('<f', data, 84+12, -0.)
        mesh = self.read_bytes(data)
        self.assertEqual(len(mesh.vertices), 4)
        self.assertTrue(validate_mesh(mesh)['watertight'])

    def test_reader_leaves_topology_to_validator_without_repairs(self):
        mesh = cube()
        mesh.faces = mesh.faces[:-1]
        reopened = self.read_bytes(binary_stl(mesh))
        self.assertEqual(len(reopened.faces), 11)
        with self.assertRaisesRegex(ValueError, 'boundary edges'):
            validate_mesh(reopened)
        mesh = tetrahedron()
        mesh.faces = np.vstack((mesh.faces, mesh.faces[0]))
        reopened = self.read_bytes(binary_stl(mesh))
        self.assertEqual(len(reopened.faces), 5)
        with self.assertRaisesRegex(ValueError, 'duplicate triangles'):
            validate_mesh(reopened)

    def test_truncated_headers(self):
        for size in (0, 79, 80, 83):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'header'):
                self.read_bytes(self.data[:size])

    def test_count_length_mismatches_and_trailing_data(self):
        for data in (self.data[:-1], self.data[:-50], self.data+b'\0',
                     self.data+b'\0'*50, self.data[:80]+struct.pack('<I', 3)+self.data[84:],
                     self.data[:80]+struct.pack('<I', 5)+self.data[84:]):
            with self.subTest(length=len(data)), self.assertRaisesRegex(ValueError, 'length'):
                self.read_bytes(data)

    def test_empty_file_and_ascii_are_not_binary_meshes(self):
        with self.assertRaisesRegex(ValueError, 'at least one triangle'):
            self.read_bytes(b'\0'*84)
        with self.assertRaises(ValueError):
            self.read_bytes(b'solid mesh\nendsolid mesh\n')

    def test_triangle_limit_precedes_payload_allocation(self):
        with patch('glowflake.stl.np.fromfile', side_effect=AssertionError('must not allocate')):
            with self.assertRaisesRegex(ValueError, 'max_triangles'):
                self.read_bytes(self.data, max_triangles=3)
            with self.assertRaisesRegex(ValueError, 'max_triangles'):
                self.read_bytes(self.data[:80]+struct.pack('<I', 0xffffffff))
            with self.assertRaisesRegex(ValueError, 'length'):
                self.read_bytes(self.data[:-1])
        self.assertEqual(len(self.read_bytes(self.data, max_triangles=np.int64(4)).faces), 4)

    def test_invalid_triangle_limits(self):
        for limit in (0, -1, True, np.bool_(True), 1.5, '4', None, 2**32):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'max_triangles'):
                self.read_bytes(self.data, max_triangles=limit)

    def test_nonzero_attribute_count(self):
        data = bytearray(self.data)
        struct.pack_into('<H', data, 84+48, 1)
        with self.assertRaisesRegex(ValueError, 'attribute'):
            self.read_bytes(data)

    def test_nonfinite_coordinates_and_normals(self):
        for offset in (84, 84+12, 84+44):
            for value in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(offset=offset, value=value):
                    data = bytearray(self.data)
                    struct.pack_into('<f', data, offset, value)
                    with self.assertRaisesRegex(ValueError, 'finite'):
                        self.read_bytes(data)

    def test_wrong_reversed_zero_and_nonunit_normals(self):
        for normal in ((0.,0.,1.), (1.,0.,0.), (0.,0.,0.), (0.,0.,-2.)):
            with self.subTest(normal=normal):
                data = bytearray(self.data)
                struct.pack_into('<3f', data, 84, *normal)
                with self.assertRaisesRegex(ValueError, 'normals'):
                    self.read_bytes(data)

    def test_degenerate_stored_triangle(self):
        data = bytearray(self.data)
        data[84+24:84+36] = data[84+12:84+24]
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            self.read_bytes(data)

    def test_writer_rejects_invalid_mesh_before_opening_output(self):
        self.path.write_bytes(b'leave existing output alone')
        mesh = cube()
        mesh.faces = mesh.faces[:-1]
        with self.assertRaises(ValueError):
            write_binary_stl(self.path, mesh)
        self.assertEqual(self.path.read_bytes(), b'leave existing output alone')

    def test_writer_triangle_resource_guard(self):
        mesh = tetrahedron()
        mesh.faces = np.broadcast_to(mesh.faces[:1], (2_000_001, 3))
        with self.assertRaisesRegex(ValueError, 'max_triangles'):
            write_binary_stl(self.path, mesh)
        self.assertFalse(self.path.exists())

    def test_writer_rejects_float32_overflow_and_vertex_collapse(self):
        huge, collapsed = tetrahedron(), tetrahedron()
        huge.vertices *= 1e39
        collapsed.vertices += 1e8
        for mesh, message in ((huge, 'float32'), (collapsed, 'duplicate vertices')):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    write_binary_stl(self.path, mesh)
                self.assertFalse(self.path.exists())

    def test_writer_rejects_float32_degeneracy_without_vertex_collapse(self):
        mesh = tetrahedron()
        mesh.vertices[1] = [1.,1.,0.]
        mesh.vertices[2] = [2.,2.+1e-8,0.]
        self.assertGreater(validate_mesh(mesh)['volume_mm3'], 0)
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            write_binary_stl(self.path, mesh)
        self.assertFalse(self.path.exists())

    def test_writes_are_deterministic_and_overwrite_is_callers_responsibility(self):
        write_binary_stl(self.path, tetrahedron())
        first = self.path.read_bytes()
        write_binary_stl(self.path, tetrahedron())
        self.assertEqual(self.path.read_bytes(), first)
        write_binary_stl(self.path, cube())
        self.assertEqual(read_binary_stl(self.path).faces.shape, (12,3))


if __name__ == '__main__':
    unittest.main()
