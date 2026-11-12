"""Indexed mesh validation and strict binary STL I/O, in millimeters.

These checks establish topology, winding and positive signed volume, not freedom
from self-intersections. The generating contours must establish that separately.
"""

import math
import os
import stat
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

MAX_TRIANGLES = 2_000_000
_CHUNK_TRIANGLES = 65_536
_NORMAL_TOLERANCE = 1e-5
_STL_RECORD = np.dtype([
    ('normal', '<f4', (3,)),
    ('vertices', '<f4', (3, 3)),
    ('attribute', '<u2'),
])


@dataclass
class Mesh:
    """Vertices are an (N, 3) float64 array; faces are (M, 3) integer indices."""
    vertices: np.ndarray
    faces: np.ndarray


def _mesh_arrays(mesh, max_triangles=None):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("Mesh vertices must be a nonempty (N, 3) array")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Mesh faces must be a nonempty (M, 3) array")
    if max_triangles is not None and len(faces) > max_triangles:
        raise ValueError(f"Mesh exceeds max_triangles={max_triangles:,}")
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("Mesh face indices must be integers")
    if not (np.issubdtype(vertices.dtype, np.floating) or
            np.issubdtype(vertices.dtype, np.integer)):
        raise ValueError("Mesh coordinates must be real numbers")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("Mesh has invalid vertex indices")
    if len(vertices) > 3*len(faces):
        raise ValueError("Mesh contains unused vertices")
    with np.errstate(over='ignore', invalid='ignore'):
        vertices = np.asarray(vertices, dtype=np.float64)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("Mesh coordinates must be finite")
    return vertices, np.asarray(faces, dtype=np.int64)


def _duplicate_rows(rows):
    ordered = rows[np.lexsort(rows.T[::-1])]
    return bool(np.any(np.all(ordered[1:] == ordered[:-1], axis=1)))


def _triangle_normals(triangles):
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        cross = np.cross(triangles[:, 1] - triangles[:, 0],
                         triangles[:, 2] - triangles[:, 0])
        lengths = np.hypot.reduce(cross, axis=1)
    if not np.all(np.isfinite(lengths)):
        raise ValueError("Triangle area is not finite")
    if np.any(lengths == 0):
        raise ValueError("Degenerate triangles must have nonzero area")
    return cross, lengths


def _volume_and_bounds(vertices, faces):
    bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
    # A nearby reference avoids cancellation for meshes translated far from zero.
    reference = bounds[0]/2 + bounds[1]/2
    contributions = []
    for start in range(0, len(faces), _CHUNK_TRIANGLES):
        triangles = vertices[faces[start:start + _CHUNK_TRIANGLES]]
        cross, _ = _triangle_normals(triangles)
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            terms = np.einsum('ij,ij->i', triangles[:, 0] - reference, cross/6)
            subtotal = float(np.sum(terms, dtype=np.float64))
        if not np.all(np.isfinite(terms)) or not math.isfinite(subtotal):
            raise ValueError("Mesh volume must be finite and positive")
        contributions.append(subtotal)
    try:
        volume = math.fsum(contributions)
    except OverflowError as exc:
        raise ValueError("Mesh volume must be finite and positive") from exc
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("Mesh volume must be positive (outward winding required)")
    return volume, bounds.tolist()


def _edge_twins(faces):
    # Half-edge i = 3*face + corner runs from that corner to the next one.
    starts = faces.ravel()
    ends = np.roll(faces, -1, axis=1).ravel()
    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    order = np.lexsort((high, low))
    low, high = low[order], high[order]
    changes = (low[1:] != low[:-1]) | (high[1:] != high[:-1])
    offsets = np.concatenate(([0], np.flatnonzero(changes) + 1, [len(order)]))
    counts = np.diff(offsets)
    if np.any(counts > 2):
        raise ValueError("Nonmanifold edges must have exactly two incident triangles")
    if np.any(counts != 2):
        raise ValueError("Mesh has boundary edges; a watertight mesh is required")
    first, second = order[::2], order[1::2]
    if np.any(starts[first] != ends[second]):
        raise ValueError("Mesh has inconsistent winding across shared edges")
    twins = np.empty_like(order)
    twins[first], twins[second] = second, first
    return twins, len(counts)


def _component_count(neighbors, degree):
    size = len(neighbors)//degree
    graph = csr_matrix((np.ones(len(neighbors), dtype=np.uint8), neighbors,
                        np.arange(0, len(neighbors) + 1, degree)), shape=(size, size))
    return int(connected_components(graph, directed=True, connection='strong',
                                    return_labels=False))


def validate_mesh(mesh):
    """Return a JSON-safe report for one closed, outward, vertex-manifold shell.

    Reject invalid geometry rather than welding, reorienting or otherwise
    repairing it. A handle/through-hole is allowed, but a second shell is not.
    Self-intersections are deliberately outside this validator's scope.
    """
    vertices, faces = _mesh_arrays(mesh)
    if np.any(np.bincount(faces.ravel(), minlength=len(vertices)) == 0):
        raise ValueError("Mesh contains unused vertices")
    if _duplicate_rows(vertices):
        raise ValueError("Mesh contains duplicate vertices")
    canonical = np.sort(faces, axis=1)
    if np.any(canonical[:, 1:] == canonical[:, :-1]):
        raise ValueError("Degenerate triangles contain repeated vertex indices")
    if _duplicate_rows(canonical):
        raise ValueError("Mesh contains duplicate triangles")
    del canonical
    twins, edge_count = _edge_twins(faces)

    # Crossing an edge and advancing to the next corner rotates about a vertex.
    # Its permutation cycles are the vertex links. Closed edge-manifold meshes
    # have one or more cycles per used vertex; exactly one is the single-fan test.
    next_corners = twins + 1
    next_corners[twins % 3 == 2] -= 3
    if _component_count(next_corners, 1) != len(vertices):
        raise ValueError("Nonmanifold vertex links: every vertex must have a single fan")
    del next_corners
    # Twin face adjacency is symmetric, so its strongly connected components
    # are precisely the connected shells, without a second sparse transpose.
    components = _component_count(twins//3, 3)
    if components != 1:
        raise ValueError(f"Mesh has {components} connected shells; exactly one is required")
    volume, bounds = _volume_and_bounds(vertices, faces)
    return {
        'vertices': len(vertices),
        'triangles': len(faces),
        'edges': edge_count,
        'connected_components': components,
        'watertight': True,
        'consistent_winding': True,
        'vertex_manifold': True,
        'volume_mm3': volume,
        'bounds_mm': bounds,
    }


def read_binary_stl(path, max_triangles=MAX_TRIANGLES):
    """Read a strict binary STL, welding only exactly equal stored coordinates.

    Require zero attribute counts and finite unit normals matching the stored
    triangles (absolute component tolerance 1e-5). Missing/zero normals are not
    silently repaired. This checks the file and its triangles; use validate_mesh
    on the returned mesh to enforce closed-shell topology and positive volume.
    """
    if (isinstance(max_triangles, (bool, np.bool_)) or
            not isinstance(max_triangles, (int, np.integer)) or
            not 1 <= max_triangles <= 0xffffffff):
        raise ValueError("max_triangles must be an integer between 1 and 4294967295")
    with Path(path).open('rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Binary STL input must be a regular file")
        header = stream.read(84)
        if len(header) != 84:
            raise ValueError("Binary STL header is truncated")
        count = struct.unpack_from('<I', header, 80)[0]
        if count == 0:
            raise ValueError("Binary STL must contain at least one triangle")
        if count > max_triangles:
            raise ValueError(f"Binary STL exceeds max_triangles={max_triangles:,}")
        if info.st_size != 84 + count*_STL_RECORD.itemsize:
            raise ValueError("Binary STL length does not match its triangle count")
        records = np.fromfile(stream, dtype=_STL_RECORD, count=count)
        if len(records) != count or stream.read(1):
            raise ValueError("Binary STL length changed while reading")
    if np.any(records['attribute'] != 0):
        raise ValueError("Binary STL attribute counts must be zero")
    for start in range(0, count, _CHUNK_TRIANGLES):
        chunk = records[start:start + _CHUNK_TRIANGLES]
        triangles = chunk['vertices'].astype(np.float64)
        stored = chunk['normal'].astype(np.float64)
        if not np.all(np.isfinite(triangles)) or not np.all(np.isfinite(stored)):
            raise ValueError("Binary STL coordinates and normals must be finite")
        cross, lengths = _triangle_normals(triangles)
        if np.any(np.abs(stored - cross/lengths[:, None]) > _NORMAL_TOLERANCE):
            raise ValueError("Binary STL normals disagree with computed unit normals")
    vertices, inverse = np.unique(records['vertices'].reshape(-1, 3), axis=0,
                                  return_inverse=True)
    return Mesh(vertices.astype(np.float64), inverse.reshape(-1, 3).astype(np.int64))


def write_binary_stl(path, mesh):
    """Write a validated mesh as little-endian float32 millimeter triangles.

    At most MAX_TRIANGLES triangles are accepted. Check float32 representability
    before opening the destination, and compute normals from the rounded points.
    The caller is responsible for staging, readback and overwrite protection;
    this function overwrites path and does not create parent directories.
    """
    vertices, faces = _mesh_arrays(mesh, max_triangles=MAX_TRIANGLES)
    validate_mesh(Mesh(vertices, faces))
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        stored_vertices = vertices.astype('<f4')
    if not np.all(np.isfinite(stored_vertices)):
        raise ValueError("Mesh coordinates cannot be represented as finite float32")
    rounded = stored_vertices.astype(np.float64)
    if not np.array_equal(rounded, vertices):
        if _duplicate_rows(rounded):
            raise ValueError("Float32 conversion creates duplicate vertices")
        # With unchanged indices and distinct vertices the topology is unchanged,
        # but rounding can still flatten a triangle or reverse the signed volume.
        _volume_and_bounds(rounded, faces)
    with Path(path).open('wb') as stream:
        stream.write(b'glowflake binary STL; coordinates in millimeters'.ljust(80, b'\0'))
        stream.write(struct.pack('<I', len(faces)))
        for start in range(0, len(faces), _CHUNK_TRIANGLES):
            chunk_faces = faces[start:start + _CHUNK_TRIANGLES]
            records = np.zeros(len(chunk_faces), dtype=_STL_RECORD)
            records['vertices'] = stored_vertices[chunk_faces]
            cross, lengths = _triangle_normals(rounded[chunk_faces])
            records['normal'] = cross/lengths[:, None]
            records.tofile(stream)
