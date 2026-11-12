"""Exact cell-boundary terraces from the authoritative, already inspected relief.

The planar arrangement is built once for every height. Only collinear runs with
identical neighbors are compressed, so junctions cannot disappear independently
on adjacent terraces. No smoothing, voxel cubes, mesh repair or requantization.
"""

import hashlib
import json
import os
import platform
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.errors import GEOSException

from . import __version__
from .gif_io import digest, read_intermediate
from .manufacturing import components
from .stl import MAX_TRIANGLES, Mesh, read_binary_stl, write_binary_stl
from .validate import validate_relief_mesh

MAX_CONTOUR_SEGMENTS = 500_000


@dataclass
class Contours:
    terraces: list
    bottom: list
    # Integer pixel coordinates, X right / Y up; labels are left/right of edge.
    segments: np.ndarray


def _check_backend():
    if not hasattr(shapely, 'constrained_delaunay_triangles') or shapely.geos_version < (3, 12, 0):
        raise ValueError('Meshing requires Shapely >= 2.1 with GEOS >= 3.12; upgrade Shapely')


def _check_map(indices: np.ndarray, metadata: dict):
    if (not isinstance(indices, np.ndarray) or indices.ndim != 2
            or indices.dtype != np.uint8 or not np.any(indices)):
        raise ValueError('Meshing requires a nonempty two-dimensional uint8 index map')
    grid: dict = metadata['grid']
    if indices.shape != (grid['height'], grid['width']):
        raise ValueError('Height map dimensions disagree with the grid')
    if set(np.unique(indices)) != set(range(len(metadata['levels']))):
        raise ValueError('Height map indices disagree with its mappings')
    if components(indices > 0) != 1:
        raise ValueError('Solid footprint has disconnected islands or point-only contacts')
    padded = np.pad(indices, 1)
    a, b = padded[:-1, :-1], padded[:-1, 1:]
    c, d = padded[1:, :-1], padded[1:, 1:]
    # Some open Z interval has two diagonally touching solids iff the smaller
    # opposite height exceeds both other heights. This includes upper terraces,
    # not just disconnected islands in the bed footprint.
    singular = ((np.minimum(a, d) > np.maximum(b, c))
                | (np.minimum(b, c) > np.maximum(a, d)))
    if np.any(singular):
        row, col = np.argwhere(singular)[0]
        raise ValueError(f'Nonmanifold diagonal terrace contact at grid corner ({col}, {row}); '
                         'generate and inspect a fresh preview with another seed or pitch. '
                         'The saved relief will not be repaired or changed during export')
    return padded


def _runs(first: np.ndarray, second: np.ndarray, vertical: bool = False) -> np.ndarray:
    keys = first.astype(np.uint16)*256 + second
    keys[first == second] = 0
    if vertical:
        keys = keys.T
    starts = (keys != 0) & np.concatenate((np.ones((len(keys), 1), bool),
                                         keys[:, 1:] != keys[:, :-1]), axis=1)
    count = np.count_nonzero(starts)
    if count > MAX_CONTOUR_SEGMENTS:
        raise ValueError(f'Contour complexity exceeds {MAX_CONTOUR_SEGMENTS:,} segments; '
                         'generate a coarser preview or request fewer levels')
    planes, begin = np.nonzero(starts)
    del starts
    ends = (keys != 0) & np.concatenate((keys[:, :-1] != keys[:, 1:],
                                       np.ones((len(keys), 1), bool)), axis=1)
    _, end = np.nonzero(ends)
    end = end + 1
    values = keys[planes, begin]
    if vertical:
        # Upwards edges: west is left, east is right.
        return np.column_stack((planes, -end, planes, -begin, values//256, values % 256))
    # Rightwards edges: north is left, south is right.
    return np.column_stack((begin, -planes, end, -planes, values//256, values % 256))


def _polygons(segments, indices):
    lines = shapely.linestrings(segments[:, :4].reshape(-1, 2, 2))
    polygons, cuts, dangles, invalid = shapely.polygonize_full(lines)
    if any(not geometry.is_empty for geometry in (cuts, dangles, invalid)):
        raise ValueError('Cell contour arrangement has open or invalid boundaries')
    parts = shapely.get_parts(polygons)
    if not len(parts) or not shapely.coverage_is_valid(parts):
        raise ValueError('Cell contours do not form a nonoverlapping polygon arrangement')
    points = shapely.get_coordinates(shapely.point_on_surface(parts))
    cols = np.floor(points[:, 0]).astype(int)
    rows = np.floor(-points[:, 1]).astype(int)
    labels = indices[rows, cols]
    return [(int(index), polygon) for index, polygon in zip(labels, parts) if index]


def extract_contours(indices: np.ndarray, metadata: dict):
    """Construct and check one exact, noded arrangement in integer pixel space."""
    _check_backend()
    padded = _check_map(indices, metadata)
    horizontal = _runs(padded[:-1, 1:-1], padded[1:, 1:-1])
    vertical = _runs(padded[1:-1, :-1], padded[1:-1, 1:], vertical=True)
    segments = np.concatenate((horizontal, vertical)).astype(np.int64)
    if len(segments) > MAX_CONTOUR_SEGMENTS:
        raise ValueError(f'Contour complexity exceeds {MAX_CONTOUR_SEGMENTS:,} segments; '
                         'generate a coarser preview or request fewer levels')
    try:
        terraces = _polygons(segments, indices)
        counts = np.bincount(indices.ravel(), minlength=len(metadata['levels']))
        areas = np.zeros(len(counts))
        for index, polygon in terraces:
            areas[index] += polygon.area
        if not np.array_equal(areas[1:], counts[1:]):
            raise ValueError('Contour areas disagree with saved pixel-cell membership')
        outer = segments[np.any(segments[:, 4:] == 0, axis=1)]
        bottom = [polygon for _, polygon in _polygons(outer, indices)]
        if len(bottom) != 1 or bottom[0].area != np.count_nonzero(indices):
            raise ValueError('Bottom contours disagree with the connected saved footprint')
    except GEOSException as exc:
        raise ValueError(f'Contour construction failed: {exc}') from exc
    return Contours(terraces, bottom, segments)


def _caps(contours):
    polygons = [p for _, p in contours.terraces] + contours.bottom
    labels = np.array([i for i, _ in contours.terraces] + [0]*len(contours.bottom))
    estimate = sum(len(p.exterior.coords)-3
                   + sum(len(r.coords)+1 for r in p.interiors) for p in polygons)
    if estimate > MAX_TRIANGLES:
        raise ValueError(f'Contour triangulation exceeds {MAX_TRIANGLES:,} triangles')
    triangles, parents = shapely.get_parts(shapely.constrained_delaunay_triangles(polygons),
                                          return_index=True)
    xy = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
    if not np.all(xy == np.rint(xy)):
        raise ValueError('Contour triangulation introduced off-grid vertices')
    result = np.empty((len(triangles), 3, 3), dtype=np.int64)
    result[:, :, :2] = xy
    result[:, :, 2] = labels[parents, None]
    ab, ac = xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]
    cross = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
    if np.any(cross == 0):
        raise ValueError('Contour triangulation produced a degenerate cap')
    reverse = (cross > 0) == (labels[parents] == 0)
    result[reverse] = result[reverse][:, [0, 2, 1]]
    return result


def _walls(segments, cap_count):
    incident = {}
    for x1, y1, x2, y2, left, right in segments:
        incident.setdefault((x1, y1), set()).update((left, right))
        incident.setdefault((x2, y2), set()).update((left, right))
    incident = {key: sorted(values) for key, values in incident.items()}
    count = 0
    for x1, y1, x2, y2, left, right in segments:
        low, high = sorted((left, right))
        count += sum(low <= z <= high for z in incident[x1, y1])
        count += sum(low <= z <= high for z in incident[x2, y2]) - 2
    if cap_count + count > MAX_TRIANGLES:
        raise ValueError(f'Mesh exceeds {MAX_TRIANGLES:,} triangles; generate a coarser preview '
                         'or request fewer levels')
    result = np.empty((count, 3, 3), dtype=np.int64)
    n = 0
    for x1, y1, x2, y2, left, right in segments:
        low, high = sorted((left, right))
        a, b = (x1, y1), (x2, y2)
        if right > left:
            a, b = b, a
        az = [z for z in incident[a] if low <= z <= high]
        bz = [z for z in incident[b] if low <= z <= high]
        i = j = 0
        # Zipper the two vertical sides without adding vertices to either side.
        # Inserting every Z at both ends would itself introduce new T-junctions.
        while i < len(az)-1 or j < len(bz)-1:
            va, vb = (*a, az[i]), (*b, bz[j])
            if j == len(bz)-1 or (i < len(az)-1 and az[i+1] < bz[j+1]):
                i += 1
                vc = (*a, az[i])
            else:
                j += 1
                vc = (*b, bz[j])
            result[n] = va, vb, vc
            n += 1
    return result


def build_mesh(indices: np.ndarray, metadata: dict, *, contours=None):
    """Triangulate terrace caps, the flat bottom, and each exposed interface once."""
    if contours is None:
        contours = extract_contours(indices, metadata)
    try:
        caps = _caps(contours)
        walls = _walls(contours.segments, len(caps))
    except GEOSException as exc:
        raise ValueError(f'Contour triangulation failed: {exc}') from exc
    coordinates, inverse = np.unique(np.concatenate((caps, walls)).reshape(-1, 3),
                                     axis=0, return_inverse=True)
    grid = metadata['grid']
    vertices = coordinates.astype(np.float64)
    vertices[:, :2] = coordinates[:, :2]*grid['mm_per_pixel'] + grid['origin_mm']
    heights = np.array([level['height_mm'] for level in metadata['levels']])
    vertices[:, 2] = heights[coordinates[:, 2]]
    return Mesh(vertices, inverse.reshape(-1, 3))


def export_stl(relief, output, metadata_path=None):
    """Read the saved pair, stage STL/report, reopen and verify, then install both.

    Hard-link installation is exclusive (including a concurrent destination
    creation). Neither an existing STL nor an existing sidecar is overwritten.
    The two links are not a filesystem transaction: a failed second link leaves
    the validated STL in place, rather than risking deletion of another writer's
    replacement during a check-then-unlink rollback.
    """
    output = Path(output)
    if output.suffix.lower() != '.stl':
        raise ValueError('Mesh output must have a .stl extension')
    report_path = output.with_suffix(output.suffix + '.json')
    if any(os.path.lexists(path) for path in (output, report_path)):
        raise ValueError(f'Output already exists: {output} or {report_path}; choose a new filename')
    started = time.perf_counter()
    indices, metadata = read_intermediate(relief, metadata_path)
    timings = {'read_intermediate': time.perf_counter()-started}
    mark = time.perf_counter()
    contours = extract_contours(indices, metadata)
    timings['extract_contours'] = time.perf_counter()-mark
    mark = time.perf_counter()
    mesh = build_mesh(indices, metadata, contours=contours)
    timings['triangulate'] = time.perf_counter()-mark
    mark = time.perf_counter()
    native = validate_relief_mesh(mesh, indices, metadata, contours)
    timings['validate_before_serialization'] = time.perf_counter()-mark
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.glowflake-mesh-', dir=output.parent) as temporary:
        staging = Path(temporary)
        staged_stl, staged_report = staging/'mesh.stl', staging/'mesh.json'
        mark = time.perf_counter()
        write_binary_stl(staged_stl, mesh)
        reopened = read_binary_stl(staged_stl)
        validation = validate_relief_mesh(reopened, indices, metadata, contours, serialized=True)
        timings['serialize_and_validate_readback'] = time.perf_counter()-mark
        config = metadata['configuration']
        printer = config['printer']
        report = {
            'schema': 'glowflake.mesh/1', 'units': 'mm',
            'generator': {'name': 'glowflake', 'version': __version__},
            'backend': 'shared cell-boundary arrangement; Shapely constrained Delaunay terraces',
            'dependencies': {'python': platform.python_version(), 'numpy': np.__version__,
                             'shapely': shapely.__version__, 'geos': shapely.geos_version_string},
            'source': {'relief': str(relief), 'gif_sha256': metadata['gif_sha256'],
                       'metadata_sha256': metadata['metadata_sha256'],
                       'configuration_sha256': metadata['configuration_sha256']},
            'configuration': config, 'grid': metadata['grid'], 'levels': metadata['levels'],
            'contours': {'segments': len(contours.segments), 'terrace_polygons': len(contours.terraces),
                         'simplification': 'exact collinear compression; no contour displacement',
                         'maximum_approximation_mm': 0.0,
                         'tolerance_mm': printer['contour_tolerance_mm']},
            'validation': validation,
            'volume_before_serialization_mm3': native['topology']['volume_mm3'],
            'print_settings': {'solid_fill': True, 'units': 'mm',
                               'first_layer_mm': printer['first_layer_mm'],
                               'layer_height_mm': printer['layer_height_mm'],
                               'extrusion_width_mm': printer['extrusion_width_mm'],
                               'orientation': 'flat back on bed at Z=0',
                               'material_reference': config['material']['print_settings']},
            'warnings': list(metadata.get('warnings', [])) + [
                'STL does not encode units or slicer settings: import in millimeters and use the recorded solid-fill layer schedule.',
                'Automated geometry validation does not replace slicer inspection and a representative physical print.'],
            'stl_sha256': hashlib.sha256(staged_stl.read_bytes()).hexdigest(),
            'timings_seconds': {name: round(value, 6) for name, value in timings.items()},
            'seconds': round(time.perf_counter()-started, 6),
        }
        report['report_sha256'] = digest(report)
        staged_report.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n')
        if json.loads(staged_report.read_text()) != report:
            raise ValueError('Mesh report failed readback verification')
        os.link(staged_stl, output)
        try:
            os.link(staged_report, report_path)
        except OSError as exc:
            raise OSError(f'STL was installed at {output}, but its report could not be installed: {exc}. '
                          'The STL destination has been left untouched; retry with a new output filename') from exc
    return report
