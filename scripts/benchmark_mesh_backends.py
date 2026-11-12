"""Synthetic contour-backend experiment, NOT a production STL implementation.

Run from the project root (no optional dependency required for CDT):
    .venv/bin/python -B scripts/benchmark_mesh_backends.py --repeats 5

Optional comparison, without changing .venv or runtime dependency declarations:
    .venv/bin/python -m pip install --no-cache-dir --no-deps --only-binary=:all: \
        --target /tmp/glowflake-mesh-benchmark manifold3d==3.5.4
    PYTHONPATH=/tmp/glowflake-mesh-benchmark .venv/bin/python -B \
        scripts/benchmark_mesh_backends.py --require-manifold --repeats 7 \
        --output examples/mesh-backends-benchmark.json

Installation needs separately approved network access. No installation is performed
by this script. --output is optional; otherwise no files are written. Inputs are
small analytic polygon stacks, not raster contours or a complete glowflake export.
All non-wrapped coordinates are explicit straight segments; no smoothing, pixels,
voxel cubes, mesh repair, tolerance welding, or unconstrained triangulation is used.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import scipy
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree


@dataclass
class Case:
    name: str
    polygons: list
    heights: list
    note: str
    expectation: str = 'regular'


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    stages_ms: dict
    caps: list
    native: object = None


def parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    if geometry.geom_type == 'MultiPolygon':
        return list(geometry.geoms)
    raise ValueError(f'Expected polygonal geometry, got {geometry.geom_type}')


def rings(geometry):
    for polygon in parts(geometry):
        yield polygon.exterior
        yield from polygon.interiors


def polygon_map(geometry, ring_function):
    polygons = [orient(Polygon(ring_function(p.exterior),
                              [ring_function(r) for r in p.interiors]), sign=1.0)
                for p in parts(geometry)]
    return polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)


def compress_ring(ring):
    """Remove only EXACTLY collinear forward vertices, never approximate a curve."""
    points = np.asarray(ring.coords)[:-1, :2]
    before = points - np.roll(points, 1, axis=0)
    after = np.roll(points, -1, axis=0) - points
    cross = before[:, 0]*after[:, 1] - before[:, 1]*after[:, 0]
    keep = (cross != 0) | (np.sum(before*after, axis=1) <= 0)
    return points[keep]


def compressed(polygons):
    return [polygon_map(p, compress_ring) for p in polygons]


def vertex_count(polygons):
    return sum(len(r.coords)-1 for p in polygons for r in rings(p))


def make_cases():
    dense = Polygon([(x, 0) for x in range(256)]
                    + [(256, y) for y in range(64)]
                    + [(x, 64) for x in range(256, 0, -1)]
                    + [(0, y) for y in range(64, 0, -1)])

    def neck(width):
        outline = unary_union([box(0, 0, 4, 6), box(4, 3-width/2, 8, 3+width/2),
                               box(8, 0, 12, 6)])
        return outline.difference(unary_union([box(1, 1, 3, 2), box(9, 1, 11, 2)]))

    diagonal = unary_union([box(1, 1, 4, 4), box(4, 4, 7, 7)])
    comb = unary_union([box(0, 0, 128, 4)]
                       + [box(4*k, 4, 4*k+2, 16) for k in range(32)])
    tips = unary_union([box(4*k, 2, 4*k+2, 12) for k in range(0, 32, 2)])
    # Reuse the existing backing operation; do not reimplement wrapping here.
    from glowflake.backing import footprint
    from glowflake.profiles import Backing
    u = unary_union([box(0, 0, 2, 10), box(4, 0, 6, 10), box(0, 0, 6, 2)])
    backing = footprint(u, Backing(enabled=True, wrap_radius_mm=2,
                                  margin_mm=0.6, fill_holes=False), 0.05)
    cases = [
        Case('rectangle', [box(0, 0, 12, 8)], [2], 'Minimal flat rectangular solid.'),
        Case('rectangle_dense_collinear', [dense], [2],
             '640 supplied boundary vertices compress to four without shape change.'),
        Case('neck_and_two_holes', [neck(0.125)], [2],
             'Grid-aligned 0.125-wide bridge with two through holes; no cleanup.'),
        Case('neck_1e-9_precision_probe', [neck(1e-9)], [2],
             'Deliberately sub-grid bridge tests numerical limits, not printability.',
             'precision_probe'),
        Case('stepped_terraces', [box(0, 0, 20, 16), box(2, 2, 18, 14),
                                  box(4, 4, 16, 12), box(6, 6, 14, 10)], [1, 2, 3, 4],
             'Four interior nested rectangular levels.'),
        Case('shared_collinear_interfaces', [box(0, 0, 12, 8), box(0, 0, 8, 6),
                                            box(0, 2, 4, 6)], [1, 2, 3],
             'Upper boundaries coincide with lower boundaries and end mid-edge.'),
        Case('hole_terraces', [box(0, 0, 20, 16).difference(box(7, 5, 13, 11)),
                               box(1, 1, 19, 15).difference(box(6, 4, 14, 12)),
                               box(2, 2, 18, 14).difference(box(5, 3, 15, 13))],
             [1, 2, 3], 'Three terraces around a persistent through hole.'),
        Case('shared_edge_16_levels', [box(i, 0, 48-i, 32-i) for i in range(16)],
             list(range(1, 17)), 'Sixteen nested rectangles share the y=0 boundary.'),
        Case('comb_32_teeth', [box(0, 0, 128, 18), comb, tips], [1, 2, 3],
             'Many terrace junctions and disconnected supported upper regions.'),
        Case('diagonal_upper_equal', [box(0, 0, 8, 8), diagonal], [1, 2],
             'Upper squares meet only at one XY corner, hence a vertical contact edge.',
             'nonmanifold_contact'),
        Case('diagonal_upper_unequal', [box(0, 0, 8, 8), diagonal, box(1, 1, 4, 4)],
             [1, 2, 3], 'Unequal peak heights still share a singular edge below z=2.',
             'nonmanifold_contact'),
        Case('wrapped_backed_u', [backing, u, unary_union([box(0.5, 3, 1.5, 9),
                                                         box(4.5, 3, 5.5, 9)])],
             [1, 2, 3], 'Existing backing.footprint on a synthetic U, not a rasterized '
             'snowflake; curved backing segments are preserved, not simplified.'),
    ]
    for case in cases:
        if any(not p.is_valid or p.is_empty for p in case.polygons):
            raise ValueError(f'Invalid fixture: {case.name}')
        if any(not lower.covers(upper) for lower, upper
               in zip(case.polygons, case.polygons[1:])):
            raise ValueError(f'Non-nested fixture: {case.name}')
        if any(b <= a for a, b in zip([0, *case.heights], case.heights)):
            raise ValueError(f'Non-increasing heights: {case.name}')
    return cases


def node_boundaries(polygons, roofs):
    """Global XY nodes BEFORE caps/walls; independent compression is insufficient.

    This deliberately straightforward STRtree/ring pass is a prototype, not the
    parent's planned exact integer-grid contour arrangement. For the nested test
    shapes it adds shared endpoints without changing any boundary geometry.
    """
    network = unary_union([p.boundary for p in polygons])
    coordinates = np.unique(shapely.get_coordinates(network), axis=0)
    tree = STRtree(np.asarray(shapely.points(coordinates), dtype=object))

    def split_ring(ring):
        result = []
        points = np.asarray(ring.coords)[:, :2]
        for a, b in pairwise(points):
            indices = tree.query(LineString([a, b]), predicate='intersects')
            candidates = coordinates[indices]
            # Endpoints are included explicitly even for floating-point boundaries.
            candidates = np.unique(np.vstack([a, b, candidates]), axis=0)
            direction = b-a
            t = (candidates-a) @ direction / (direction @ direction)
            result.extend(candidates[np.argsort(t)][:-1])
        return result

    return ([polygon_map(p, split_ring) for p in polygons],
            [polygon_map(p, split_ring) for p in roofs], len(coordinates))


def cdt_mesh(case, noded=True):
    start = time.perf_counter()
    polygons = compressed(case.polygons)
    prepared = time.perf_counter()
    roofs = [p.difference(polygons[i+1]) if i+1 < len(polygons) else p
             for i, p in enumerate(polygons)]
    if noded:
        polygons, roofs, _ = node_boundaries(polygons, roofs)
    arranged = time.perf_counter()
    triangle_coordinates = []
    caps = []
    for polygon, z, upwards in [(polygons[0], 0, False),
                                *zip(roofs, case.heights, [True]*len(roofs))]:
        triangles = list(shapely.constrained_delaunay_triangles(polygon).geoms)
        caps.append((polygon, triangles))
        for triangle in triangles:
            xy = np.asarray(triangle.exterior.coords)[:3, :2]
            a, b = xy[1]-xy[0], xy[2]-xy[0]
            if (a[0]*b[1]-a[1]*b[0] > 0) != upwards:
                xy = xy[::-1]
            triangle_coordinates.append(np.column_stack([xy, np.full(3, z)]))
    triangulated = time.perf_counter()
    for polygon, low, high in zip(polygons, [0, *case.heights[:-1]], case.heights):
        for ring in rings(polygon):
            # Exterior CCW, holes CW: polygon material is always to the left.
            for a, b in zip(ring.coords, list(ring.coords)[1:]):
                a0, b0 = (*a[:2], low), (*b[:2], low)
                a1, b1 = (*a[:2], high), (*b[:2], high)
                triangle_coordinates.extend([[a0, b0, b1], [a0, b1, a1]])
    vertices, inverse = np.unique(np.asarray(triangle_coordinates).reshape(-1, 3),
                                  axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    done = time.perf_counter()
    return Mesh(vertices, faces, {
        'compression': 1000*(prepared-start),
        'roof_overlay_and_global_noding': 1000*(arranged-prepared),
        'cdt_and_cap_assembly': 1000*(triangulated-arranged),
        'walls_and_exact_indexing': 1000*(done-triangulated),
    }, caps)


def manifold_mesh(case, manifold, overlapping=False):
    start = time.perf_counter()
    polygons = compressed(case.polygons)
    prepared = time.perf_counter()
    solids = []
    for polygon, low, high in zip(polygons, [0, *case.heights[:-1]], case.heights):
        contours = [np.asarray(r.coords)[:-1, :2] for r in rings(polygon)]
        section = manifold.CrossSection(contours, manifold.FillRule.Positive)
        base = 0 if overlapping else low
        solids.append(section.extrude(high-base).translate((0, 0, base)))
    extruded = time.perf_counter()
    solid = manifold.Manifold.batch_boolean(solids, manifold.OpType.Add)
    # Boolean evaluation is lazy: extraction MUST be inside the timed region.
    mesh = solid.to_mesh64()
    vertices = np.asarray(mesh.vert_properties)[:, :3].copy()
    faces = np.asarray(mesh.tri_verts, dtype=np.int64).copy()
    done = time.perf_counter()
    return Mesh(vertices, faces, {
        'compression': 1000*(prepared-start),
        'cross_sections_and_lazy_extrusions': 1000*(extruded-prepared),
        'union_materialization_and_mesh64_extraction': 1000*(done-extruded),
    }, [], solid)


def topology(vertices, faces):
    """Both edge incidence and vertex links matter; edge counts alone miss pinches."""
    edge_uses = defaultdict(list)
    links = defaultdict(list)
    face_keys = Counter()
    for face in faces:
        a, b, c = map(int, face)
        face_keys[tuple(sorted((a, b, c)))] += 1
        for u, v in ((a, b), (b, c), (c, a)):
            edge_uses[tuple(sorted((u, v)))].append(1 if u < v else -1)
        links[a].append((b, c))
        links[b].append((c, a))
        links[c].append((a, b))
    bad_links = 0
    disconnected_links = 0
    for edges in links.values():
        adjacency = defaultdict(list)
        for a, b in edges:
            adjacency[a].append(b)
            adjacency[b].append(a)
        unseen = set(adjacency)
        components = 0
        while unseen:
            components += 1
            pending = [unseen.pop()]
            while pending:
                for neighbor in adjacency[pending.pop()]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        pending.append(neighbor)
        disconnected_links += components != 1
        bad_links += components != 1 or any(len(v) != 2 for v in adjacency.values())
    boundary = sum(len(v) == 1 for v in edge_uses.values())
    overfull = sum(len(v) > 2 for v in edge_uses.values())
    inconsistent = sum(len(v) == 2 and sum(v) != 0 for v in edge_uses.values())
    repeated = sum(len(set(map(int, f))) != 3 for f in faces)
    duplicates = sum(count-1 for count in face_keys.values())
    used = len(links)
    return {
        'used_vertices': used,
        'edges': len(edge_uses),
        'boundary_edges': boundary,
        'overfull_edges': overfull,
        'inconsistently_oriented_edges': inconsistent,
        'nonmanifold_vertex_links': bad_links,
        'disconnected_vertex_links': disconnected_links,
        'repeated_index_faces': repeated,
        'duplicate_faces': duplicates,
        'euler_characteristic': used-len(edge_uses)+len(faces),
        'closed_oriented_2manifold': bool(len(faces) and not any(
            (boundary, overfull, inconsistent, bad_links, repeated, duplicates))),
    }


def mesh_section(mesh, z):
    """Independent triangle-plane section; parity retains holes after polygonize."""
    triangles = mesh.vertices[mesh.faces]
    active = triangles[(triangles[:, :, 2].min(axis=1) < z)
                       & (triangles[:, :, 2].max(axis=1) > z)]
    segments = []
    for triangle in active:
        points = []
        for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]),
                     (triangle[2], triangle[0])):
            if a[2] > b[2]:
                a, b = b, a
            if a[2] < z < b[2]:
                # Same low->high order on both incident faces avoids roundoff gaps.
                points.append(a[:2] + (z-a[2])/(b[2]-a[2])*(b[:2]-a[:2]))
        if len(points) != 2:
            raise ValueError('Section plane hits a mesh vertex; choose another sample')
        segments.append(points)
    if not segments:
        return Polygon()
    segment_array = np.asarray(segments)
    cells = list(polygonize(unary_union([LineString(s) for s in segments])))
    a, b = segment_array[:, 0], segment_array[:, 1]
    filled = []
    for cell in cells:
        x, y = cell.representative_point().coords[0]
        crossing = (a[:, 1] > y) != (b[:, 1] > y)
        ca, cb = a[crossing], b[crossing]
        hits = ca[:, 0] + (y-ca[:, 1])*(cb[:, 0]-ca[:, 0])/(cb[:, 1]-ca[:, 1])
        if np.count_nonzero(hits > x) % 2:
            filled.append(cell)
    return unary_union(filled) if filled else Polygon()


def counts(geometry):
    polygons = parts(geometry)
    return {'components': len(polygons), 'holes': sum(len(p.interiors) for p in polygons)}


def expected_metrics(case):
    roofs = [p.difference(case.polygons[i+1]) if i+1 < len(case.polygons) else p
             for i, p in enumerate(case.polygons)]
    dz = np.diff([0, *case.heights])
    return {
        'volume': float(sum(p.area*d for p, d in zip(case.polygons, dz))),
        'surface_area': float(case.polygons[0].area + sum(p.area for p in roofs)
                              + sum(p.length*d for p, d in zip(case.polygons, dz))),
    }


def cap_constraints(caps):
    missing = 0
    boundary_segments = 0
    max_area_error = 0.0
    for polygon, triangles in caps:
        edges = {tuple(sorted((a, b))) for t in triangles
                 for a, b in zip(t.exterior.coords, list(t.exterior.coords)[1:])}
        for ring in rings(polygon):
            for a, b in zip(ring.coords, list(ring.coords)[1:]):
                boundary_segments += 1
                missing += tuple(sorted((a, b))) not in edges
        combined = unary_union(triangles)
        max_area_error = max(max_area_error, polygon.symmetric_difference(combined).area,
                             abs(sum(t.area for t in triangles)-polygon.area))
    return {'boundary_segments': boundary_segments, 'missing_segments': missing,
            'max_coverage_or_overlap_area_error': max_area_error}


def validate(case, mesh):
    expected = expected_metrics(case)
    vertices, faces = mesh.vertices, mesh.faces
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    double_areas = np.linalg.norm(normals, axis=1)
    origin = vertices.mean(axis=0) if len(vertices) else np.zeros(3)
    volume = float(np.einsum('ij,ij->i', triangles[:, 0]-origin, normals).sum()/6)
    area = float(double_areas.sum()/2)
    raw = topology(vertices, faces)
    welded, inverse = np.unique(vertices, axis=0, return_inverse=True)
    exact = topology(welded, inverse[faces])
    # Diagnostic only. This NEVER changes the benchmark's generated mesh.
    rounded, inverse_rounded = np.unique(np.round(vertices, 9), axis=0, return_inverse=True)
    near = topology(rounded, inverse_rounded[faces])
    float32 = vertices.astype(np.float32).astype(np.float64)
    welded32, inverse32 = np.unique(float32, axis=0, return_inverse=True)
    topology32 = topology(welded32, inverse32[faces])
    triangles32 = float32[faces]
    normals32 = np.cross(triangles32[:, 1]-triangles32[:, 0],
                         triangles32[:, 2]-triangles32[:, 0])
    zero32 = int(np.count_nonzero(np.linalg.norm(normals32, axis=1) == 0))
    scale = max(1.0, float(np.ptp(vertices, axis=0).max())) if len(vertices) else 1.0
    zero = int(np.count_nonzero(double_areas == 0))
    tiny = int(np.count_nonzero(double_areas <= scale*scale*1e-14))
    sections = []
    for polygon, low, high in zip(case.polygons, [0, *case.heights[:-1]], case.heights):
        z = (low+high)/2
        if np.any(vertices[:, 2] == z):
            z = low + 0.371*(high-low)
        try:
            actual = mesh_section(mesh, z)
            sections.append({
                'z': z,
                'symmetric_difference_area': float(polygon.symmetric_difference(actual).area),
                'boundary_hausdorff_distance': (float(polygon.boundary.hausdorff_distance(actual.boundary))
                                                if not actual.is_empty else None),
                'expected': counts(polygon), 'actual': counts(actual),
            })
        except (ValueError, shapely.errors.GEOSException) as exc:
            sections.append({'z': z, 'error': str(exc)})
    geometry_matches = (
        abs(volume-expected['volume']) <= 1e-9*max(1, expected['volume'])
        and abs(area-expected['surface_area']) <= 1e-9*max(1, expected['surface_area'])
        and all('error' not in s and s['expected'] == s['actual']
                and s['symmetric_difference_area'] <= 1e-9*max(1, p.area)
                and s['boundary_hausdorff_distance'] is not None
                and s['boundary_hausdorff_distance'] <= 1e-9*scale
                for s, p in zip(sections, case.polygons)))
    result = {
        'expected': expected, 'signed_volume': volume, 'surface_area': area,
        'volume_absolute_error': abs(volume-expected['volume']),
        'surface_area_absolute_error': abs(area-expected['surface_area']),
        'zero_area_triangles': zero,
        'triangles_below_scale_squared_times_1e-14': tiny,
        'raw_index_topology': raw,
        'exact_coordinate_weld_topology': exact,
        'round_9_decimal_diagnostic_topology': near,
        'float32_stl_topology_probe': {
            'exact_coordinate_weld_topology': topology32,
            'zero_area_triangles': zero32,
            'max_coordinate_change': float(np.abs(float32-vertices).max()) if len(vertices) else 0.0,
            'topology_checks_pass': bool(topology32['closed_oriented_2manifold'] and not zero32),
            'scope': 'In-memory coordinate cast only, no STL export or full float32 geometry validation.',
        },
        'duplicate_coordinate_vertices': len(vertices)-len(welded),
        'sections': sections,
        'geometry_matches_within_relative_1e-9': bool(geometry_matches),
        'float64_surface_checks_pass': bool(geometry_matches and exact['closed_oriented_2manifold']
                                   and not zero and np.isfinite(vertices).all()),
        'self_intersection_check': 'Not performed; topology/area/sections are necessary, not a full proof.',
    }
    if mesh.caps:
        result['cdt_constraints'] = cap_constraints(mesh.caps)
        result['float64_surface_checks_pass'] &= result['cdt_constraints']['missing_segments'] == 0
    if mesh.native is not None:
        result['native'] = {
            'status': str(mesh.native.status()),
            'volume': mesh.native.volume(),
            'surface_area': mesh.native.surface_area(),
            'tolerance': mesh.native.get_tolerance(),
            'components': len(mesh.native.decompose()),
        }
    return result


def cdt_collinear_probe():
    """Test GEOS itself WITHOUT compression, on a roof with a hole and extra nodes."""
    polygon = Polygon([(0, 0), (2, 0), (4, 0), (6, 0), (6, 4), (0, 4)],
                      holes=[[(1, 1), (1, 2), (2, 2), (3, 2), (3, 1)]])
    triangles = list(shapely.constrained_delaunay_triangles(polygon).geoms)
    return {'triangles': len(triangles), **cap_constraints([(polygon, triangles)])}


def benchmark(case, builder, repeats, warmups):
    for _ in range(warmups):
        builder(case)
    elapsed = []
    stages = defaultdict(list)
    triangle_counts = []
    mesh = None
    for _ in range(repeats):
        start = time.perf_counter()
        mesh = builder(case)
        elapsed.append(1000*(time.perf_counter()-start))
        triangle_counts.append(len(mesh.faces))
        for name, duration in mesh.stages_ms.items():
            stages[name].append(duration)
    if mesh is None:
        raise ValueError('At least one measured repetition is required')
    return {
        'timing_ms': {'median': statistics.median(elapsed), 'min': min(elapsed),
                      'max': max(elapsed), 'samples': elapsed},
        'stage_median_ms': {name: statistics.median(values) for name, values in stages.items()},
        'triangles': len(mesh.faces), 'vertices': len(mesh.vertices),
        'triangle_counts_stable': len(set(triangle_counts)) == 1,
        'validation': validate(case, mesh),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmups', type=int, default=1)
    parser.add_argument('--case', action='append', help='Run a named case; repeat to select several.')
    parser.add_argument('--output', type=Path, help='Write JSON; existing files are not overwritten.')
    parser.add_argument('--require-manifold', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error('repeats must be positive and warmups non-negative')
    if args.output and (not args.output.parent.is_dir() or args.output.exists()):
        parser.error('--output needs an existing parent directory and a new filename')
    if not hasattr(shapely, 'constrained_delaunay_triangles'):
        parser.error('This experiment needs Shapely >=2.1 and GEOS >=3.10')
    try:
        manifold3d = importlib.import_module('manifold3d')
        manifold_version = importlib.metadata.version('manifold3d')
    except ImportError:
        manifold3d = None
        manifold_version = None
    if args.require_manifold and manifold3d is None:
        parser.error('Manifold3D is unavailable; install it separately, not as a runtime dependency')
    cases = make_cases()
    if args.case:
        unknown = set(args.case)-{c.name for c in cases}
        if unknown:
            parser.error(f'Unknown cases: {sorted(unknown)}')
        cases = [c for c in cases if c.name in args.case]
    builders: dict[str, Callable[[Case], Mesh]] = {'cdt_terraces': cdt_mesh}
    if manifold3d:
        builders.update({
            'manifold_slabs': lambda c: manifold_mesh(c, manifold3d),
            'manifold_overlapping': lambda c: manifold_mesh(c, manifold3d, overlapping=True),
        })
    report = {
        'schema_version': 1,
        'created_utc': datetime.now(UTC).isoformat(),
        'environment': {
            'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(),
            'logical_cpus': os.cpu_count(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'shapely': shapely.__version__, 'geos': shapely.geos_version_string,
            'manifold3d': manifold_version,
            'thread_environment': {k: os.environ.get(k) for k in
                                   ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TBB_NUM_THREADS')},
        },
        'method': {
            'scope': 'Synthetic nested polygon stacks only; not end-to-end glowflake or raster contour extraction.',
            'repeats': args.repeats, 'warmups_per_case_backend': args.warmups,
            'timing': 'perf_counter wall time; includes exact-collinear compression, assembly, '
                      'and materialized indexed mesh. Fixture creation/imports/validation/JSON excluded.',
            'cdt': 'Difference roofs at each height, flat bottom, one boundary wall per height '
                   'interval; global XY noding after compression before all caps and walls.',
            'manifold_slabs': 'Extrude threshold i only over [z_previous, z_i], then batch Add union.',
            'manifold_overlapping': 'Extrude threshold i over [0, z_i], then batch Add union.',
            'comparison_limit': 'Python CDT assembly versus compiled Manifold; not isolated kernel '
                                'speed, production throughput, peak memory, or an asymptotic guarantee.',
            'precision': 'float64 mesh extraction; exact-coordinate topology plus diagnostic rounding '
                         'to 9 decimals and an in-memory float32 STL topology probe. No actual '
                         'welding repair, snapping, simplification, or STL export.',
            'geometry_tolerance': 'Relative 1e-9 volume/area; section boundary distance 1e-9 times '
                                  'mesh extent; section component and hole counts must match exactly.',
            'nonmanifold_contact_policy': 'Report, do not repair: a zero-width XY corner contact '
                                          'can become a non-manifold vertical edge above a solid base.',
            'unavailable_backends': [] if manifold3d else ['manifold_slabs', 'manifold_overlapping'],
        },
        'cdt_uncompressed_collinear_hole_probe': cdt_collinear_probe(),
        'cases': [],
    }
    unexpected = []
    for case in cases:
        prepared = compressed(case.polygons)
        source = json.dumps({'heights': case.heights,
                             'wkb': [p.wkb_hex for p in case.polygons]}, sort_keys=True)
        entry = {
            'name': case.name, 'note': case.note, 'expectation': case.expectation,
            'input': {'heights': case.heights, 'polygons_wkt': [shapely.to_wkt(p, rounding_precision=-1)
                                                             for p in case.polygons],
                      'sha256': hashlib.sha256(source.encode()).hexdigest(),
                      'raw_ring_vertices': vertex_count(case.polygons),
                      'compressed_ring_vertices': vertex_count(prepared),
                      'threshold_counts': [counts(p) for p in case.polygons]},
            'backends': {},
        }
        for name, builder in builders.items():
            try:
                result = benchmark(case, builder, args.repeats, args.warmups)
                check = result['validation']
                verdict = 'PASS' if check['float64_surface_checks_pass'] else 'LIMIT'
                if not check['float32_stl_topology_probe']['topology_checks_pass']:
                    verdict += ' / STL32_TOPOLOGY_LIMIT'
                print(f'{case.name:30} {name:22} {result["timing_ms"]["median"]:9.3f} ms '
                      f'{result["triangles"]:6} triangles  {verdict}', flush=True)
                if case.expectation == 'regular' and not (
                        check['float64_surface_checks_pass']
                        and check['float32_stl_topology_probe']['topology_checks_pass']):
                    unexpected.append(f'{case.name}/{name}')
            except (ValueError, RuntimeError, TypeError, shapely.errors.GEOSException) as exc:
                result = {'error': f'{type(exc).__name__}: {exc}'}
                print(f'{case.name:30} {name:22} ERROR {result["error"]}', flush=True)
                unexpected.append(f'{case.name}/{name}')
            entry['backends'][name] = result
        if case.name in ('shared_collinear_interfaces', 'shared_edge_16_levels'):
            control = validate(case, cdt_mesh(case, noded=False))
            entry['unnoded_cdt_negative_control'] = control
            if control['exact_coordinate_weld_topology']['closed_oriented_2manifold']:
                unexpected.append(f'{case.name}/negative_control_did_not_fail')
        report['cases'].append(entry)
    report['unexpected_failures_on_regular_cases'] = unexpected
    if args.output:
        with args.output.open('x') as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write('\n')
        print(f'JSON: {args.output}')
    if not manifold3d:
        print('Manifold3D unavailable: no solid-union comparison was run.')
    if unexpected:
        print('Unexpected failures: '+', '.join(unexpected), file=sys.stderr)
    return bool(unexpected)


if __name__ == '__main__':
    raise SystemExit(main())
