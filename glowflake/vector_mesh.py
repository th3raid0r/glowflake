"""Conforming binary STL terraces from nested polygonal superlevels in millimeters."""

import hashlib
import json
import os
import tempfile
import time
from itertools import pairwise
from numbers import Integral
from pathlib import Path

import numpy as np
import shapely

from .metadata import digest
from .stl import MAX_TRIANGLES, Mesh, read_binary_stl, validate_mesh, write_binary_stl


def _check_backend():
    if not hasattr(shapely, 'constrained_delaunay_triangles') or shapely.geos_version < (3, 12, 0):
        raise ValueError('Meshing requires Shapely >= 2.1 with GEOS >= 3.12; upgrade Shapely')


def _schedule(regions, levels):
    heights = {}
    for level in levels:
        count, z = level['layer_count'], level['height_mm']
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 0 or count in heights:
            raise ValueError('Expected unique nonnegative integer layer counts')
        heights[count] = float(z)
    if heights.pop(0, 0) != 0:
        raise ValueError('Layer zero must have zero height')
    if not regions or heights.keys() != regions.keys() or any(
            not isinstance(c, Integral) or isinstance(c, bool) for c in regions):
        raise ValueError('Superlevel regions must match the positive integer metadata levels')
    counts = sorted(regions)
    z = np.array([0.] + [heights[c] for c in counts])
    if not np.isfinite(z).all() or not (np.diff(z) > 0).all():
        raise ValueError('Superlevel heights must be finite and strictly increasing')
    polygons = [regions[c] for c in counts]
    for i, p in enumerate(polygons):
        if (not isinstance(p, (shapely.Polygon, shapely.MultiPolygon)) or p.is_empty
                or shapely.get_coordinate_dimension(p) != 2 or not p.is_valid
                or not np.isfinite(shapely.get_coordinates(p)).all()):
            raise ValueError(f'Layer {counts[i]} needs valid nonempty XY polygons')
        if i and not polygons[i-1].covers(p):
            raise ValueError(f'Superlevel at layer {counts[i]} is not nested')
    return polygons, z


def _build(polygons, z):
    lines = shapely.union_all(shapely.boundary(polygons))
    cells = shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
    points = shapely.point_on_surface(cells)
    labels = np.zeros(len(cells), dtype=int)
    for i, p in enumerate(polygons, 1):
        labels[shapely.covers(p, points)] = i
    cells = shapely.orient_polygons(cells[labels > 0])
    labels = labels[labels > 0]

    # With material on the left of each oriented ring, the reverse edge
    # identifies the neighboring cell (or air if absent).
    edges = {}
    for cell, label in zip(cells, labels):
        for ring in (cell.exterior, *cell.interiors):
            for a, b in pairwise(ring.coords):
                edges[a, b] = label
    cap_count = sum(len(p.exterior.coords)-3 + sum(len(r.coords)+1 for r in p.interiors)
                    for p in cells)
    walls = [(a, b, edges.get((b, a), 0), high) for (a, b), high in edges.items()
             if high > edges.get((b, a), 0)]
    wall_count = 2 * sum(int(high-low) for _, _, low, high in walls)
    if 2*cap_count + wall_count > MAX_TRIANGLES:
        raise ValueError(f'Vector mesh exceeds {MAX_TRIANGLES:,} triangles')

    caps, parents = shapely.get_parts(shapely.constrained_delaunay_triangles(cells), return_index=True)
    xy = shapely.get_coordinates(shapely.orient_polygons(caps)).reshape(-1, 4, 2)[:, :3]
    top = np.empty((len(caps), 3, 3))
    top[:, :, :2] = xy
    top[:, :, 2] = z[labels[parents], None]
    bottom = top[:, ::-1].copy()
    bottom[:, :, 2] = 0
    sides = np.empty((wall_count, 3, 3))
    n = 0
    for a, b, low, high in walls:
        # Split at every intervening schedule height, including on the outside
        # wall, so vertical edges also match at three-way terrace junctions.
        for lo, hi in pairwise(z[low:high+1]):
            sides[n] = (*a, lo), (*b, lo), (*b, hi)
            sides[n+1] = (*a, lo), (*b, hi), (*a, hi)
            n += 2
    vertices, faces = np.unique(np.concatenate((top, bottom, sides)).reshape(-1, 3),
                                axis=0, return_inverse=True)
    return Mesh(vertices, faces.reshape(-1, 3))


def _agreement(mesh, polygons, heights):
    topology = validate_mesh(mesh)
    triangles = mesh.vertices[mesh.faces]
    z = triangles[:, :, 2]
    stored = heights.astype(np.float32).astype(float)
    if not (np.diff(stored) > 0).all() or not np.isin(z, stored).all():
        raise ValueError('STL heights disagree with the layer schedule')
    flat = (z == z[:, :1]).all(axis=1)
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])[:, 2]
    if np.any(normals[~flat] != 0) or np.any((normals[flat] > 0) != (z[flat, 0] > 0)):
        raise ValueError('Expected vertical walls, upward tops and a downward bottom')
    projected = shapely.polygons(triangles[flat & (z[:, 0] > 0), :, :2])
    if not shapely.coverage_is_valid(projected):
        raise ValueError('Projected STL terraces overlap or have nonmatching edges')
    expected = [polygons[0], *(a.difference(b) for a, b in pairwise(polygons)), polygons[-1]]
    errors = []
    ulp = float(np.spacing(np.float32(max(abs(v) for v in polygons[0].bounds))))
    for h, region in zip(stored, expected):
        xy = triangles[flat & (z[:, 0] == h), :, :2]
        faces = shapely.polygons(xy)
        if len(faces) and not shapely.coverage_is_valid(faces):
            raise ValueError(f'Overlapping or nonconforming STL cap at Z={h:g}')
        actual = shapely.coverage_union_all(faces)
        error = region.symmetric_difference(actual).area
        # Float32 rounding displaces each edge by at most a coordinate ULP.

        if region.is_empty != actual.is_empty or error > 2*ulp*region.length:
            raise ValueError(f'STL cap at Z={h:g} disagrees with its source polygon')
        errors.append(error)
    volume = float(np.dot(shapely.area(polygons), np.diff(heights)))
    if not np.isclose(topology['volume_mm3'], volume, rtol=1e-5, atol=0):
        raise ValueError('STL volume disagrees with the integrated superlevels')
    return {'topology': topology,
            'agreement': {'expected_volume_mm3': volume,
                          'volume_error_mm3': abs(topology['volume_mm3'] - volume),
                          'cap_symmetric_difference_mm2': errors}}


def export_vector_stl(regions, metadata, output):
    """Stage and verify the mesh before exclusively installing output and output.json."""
    started = time.perf_counter()
    output = Path(output)
    sidecar = Path(str(output) + '.json')
    if output.suffix.lower() != '.stl':
        raise ValueError('Mesh output must have a .stl extension')
    if any(os.path.lexists(p) for p in (output, sidecar)):
        raise ValueError(f'Output already exists: {output} or {sidecar}')
    _check_backend()
    polygons, heights = _schedule(regions, metadata['levels'])
    try:
        mesh = _build(polygons, heights)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.glowflake-vector-', dir=output.parent) as tmp:
            stl, manifest = Path(tmp)/'mesh.stl', Path(tmp)/'mesh.json'
            write_binary_stl(stl, mesh)
            validation = _agreement(read_binary_stl(stl), polygons, heights)
            report = {'schema': 'glowflake.mesh/1', 'units': 'mm',
                      'backend': 'noded vector terraces; Shapely constrained Delaunay',
                      'source': {'svg_sha256': metadata['svg_sha256']},
                      'configuration': metadata['configuration'], 'levels': metadata['levels'],
                      'print_settings': metadata['print_settings'], 'validation': validation,
                      'warnings': list(metadata.get('warnings', [])),
                      'stl_sha256': hashlib.sha256(stl.read_bytes()).hexdigest(),
                      'seconds': round(time.perf_counter()-started, 6)}
            report['report_sha256'] = digest(report)
            manifest.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n')
            if json.loads(manifest.read_text()) != report:
                raise ValueError('Mesh report failed readback verification')
            os.link(stl, output)
            try:
                os.link(manifest, sidecar)
            except OSError as exc:
                raise OSError(f'Verified STL installed at {output}, but could not install {sidecar}: {exc}') from exc
    except shapely.errors.GEOSException as exc:
        raise ValueError(f'Vector mesh geometry failed: {exc}') from exc
    return report
