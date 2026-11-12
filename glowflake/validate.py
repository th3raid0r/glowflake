"""Independent certification of the canonical, axis-aligned 2.5D relief.

This is deliberately NOT a general triangle/triangle intersection engine. The
caller supplies a checked, fully noded pixel arrangement: terraces partition the
saved index map, bottom is its footprint, and directed segments give the material
index on their left/right. That construction must reject disconnected footprints
and alternating high/low diagonal contacts at every threshold. Here each mesh
triangle must lie on an allowed oriented cap or wall, and each planar triangle
coverage must be nonoverlapping, edge-matched, and exactly equal to that canonical
surface. Together with validate_mesh's closed, single-fan topology, equality to
this embedded height-field boundary excludes intersections between planes too.

Equality is geometric, not a prescribed choice of triangle diagonals. Neither
coordinates nor polygons are snapped, buffered, welded, or repaired. In serialized
mode the *expected* coordinates are rounded to float32, just as binary STL stores
them; the supplied mesh is never changed. Metadata's material/palette legality and
contours' index-map membership remain the intermediate reader/constructor's job.
"""

import math
from itertools import pairwise

import numpy as np
import shapely

from .stl import validate_mesh

_CHUNK = 65_536
_MAX_SYMMETRY_SAMPLES = 5_000_000
_EPS = float(np.finfo(np.float64).eps)


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be finite and positive")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _contract(indices, metadata):
    indices = np.asarray(indices)
    if (indices.ndim != 2 or not indices.size or
            not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0)):
        raise ValueError("Saved indices must be a nonempty 2D nonnegative integer array")
    grid = metadata['grid']
    depth, width = indices.shape
    if grid['width'] != width or grid['height'] != depth:
        raise ValueError("Saved indices disagree with grid dimensions")
    if (grid.get('origin_location', 'upper_left_cell_corner') != 'upper_left_cell_corner' or
            grid.get('column_axis', '+X') != '+X' or grid.get('row_axis', '-Y') != '-Y'):
        raise ValueError("Unsupported physical grid convention")
    pitch = _positive(grid['mm_per_pixel'], 'Grid pitch')
    origin = np.asarray(grid['origin_mm'], dtype=np.float64)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("Grid origin must contain two finite coordinates")
    printer = metadata['configuration']['printer']
    design = metadata['configuration']['design']
    limits = np.array([_positive(printer[f'build_{axis}_mm'], f'Build {axis}')
                       for axis in 'xyz'])
    limits[2] = min(limits[2], _positive(design['max_height_mm'], 'Maximum height'))
    tolerance = _positive(printer['contour_tolerance_mm'], 'Contour tolerance')
    first = _positive(printer['first_layer_mm'], 'First layer height')
    step = _positive(printer['layer_height_mm'], 'Layer height')
    levels = metadata['levels']
    if not 2 <= len(levels) <= 256:
        raise ValueError("Expected between 1 and 255 material levels")
    heights = np.empty(len(levels), dtype=np.float64)
    previous = -1
    for i, level in enumerate(levels):
        n = level['layer_count']
        if (type(level['index']) is not int or level['index'] != i or
                type(n) is not int or n <= previous or (i == 0 and n != 0)):
            raise ValueError("Levels must have ordered indices and increasing integral layer counts")
        h = float(level['height_mm'])
        scheduled = first + (n - 1)*step if n else 0.0
        if not math.isfinite(h) or abs(h - scheduled) > 1e-9 or (i == 0 and h != 0):
            raise ValueError("Level height disagrees with the global layer schedule")
        heights[i], previous = h, n
    if np.any(np.diff(heights) <= 0) or heights[-1] > limits[2] + 1e-9:
        raise ValueError("Level heights must increase and fit the printer/design maximum height")
    if np.any(indices >= len(levels)) or not np.any(indices):
        raise ValueError("Saved indices contain no material or an unmapped level")
    counts = np.bincount(indices.ravel().astype(np.int64), minlength=len(levels))
    # The reader checks the selected optical palette and structural/backing rules;
    # here the physical schedule and the authoritative mapped Z values are checked.
    return indices, pitch, origin, heights, counts, limits, tolerance


def _coordinates(shape, pitch, origin, heights, tolerance, serialized):
    depth, width = shape
    with np.errstate(over='ignore', invalid='ignore'):
        exact = [origin[0] + np.arange(width + 1)*pitch,
                 origin[1] + np.arange(-depth, 1)*pitch, heights]
        rounded = [a.astype(np.float32).astype(np.float64) for a in exact]
    if any(not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0) for a in exact):
        raise ValueError("Physical grid or levels collapse at float64 precision")
    if any(not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0) for a in rounded):
        raise ValueError("Float32 conversion collapses grid edges/levels or overflows")
    errors = np.array([np.max(np.abs(a - b)) for a, b in zip(exact, rounded)])
    xy_bound = float(np.hypot(errors[0], errors[1]))
    if xy_bound > tolerance or xy_bound >= pitch/8:
        raise ValueError("Float32 XY displacement exceeds contour tolerance or is not < pitch/8")
    z_limit = min(float(np.min(np.diff(heights)))/8,
                  max(1e-9, float(heights[-1])*float(np.finfo(np.float32).eps)))
    if errors[2] > z_limit:
        raise ValueError("Float32 Z displacement exceeds the numerical layer-height error limit")
    # This bound covers arithmetic in origin + pixel*pitch as well as STL rounding.
    arithmetic = 4*_EPS*(np.abs(origin) + np.array([width, depth])*pitch)
    applied_errors = errors if serialized else np.zeros(3)
    report = {
        'serialized': bool(serialized),
        'coordinate_equality': 'exact float32-rounded grid/levels' if serialized else 'exact float64 grid/levels',
        'coordinates_snapped': False,
        'float32_checked_before_export': True,
        'xy_displacement_bound_mm': xy_bound,
        'xy_axis_displacement_bounds_mm': errors[:2].tolist(),
        'contour_tolerance_mm': tolerance,
        'strict_xy_limit_mm': pitch/8,
        'z_displacement_mm': float(errors[2]),
        'z_numerical_limit_mm': z_limit,
        'bound_scope': 'conservative over all grid edges and mapped levels',
    }
    return rounded if serialized else exact, applied_errors[:2] + arithmetic, float(applied_errors[2]), report


def _lookup(values, allowed, name):
    positions = np.searchsorted(allowed, values)
    if np.any(positions == len(allowed)) or np.any(allowed[positions] != values):
        raise ValueError(f"Mesh has off-grid {name} coordinates; exact canonical values are required")
    return positions


def _groups(keys):
    """One vectorized sort, not a full triangle scan for each plane."""
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    offsets = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1, len(keys)]
    for start, end in pairwise(offsets):
        yield int(sorted_keys[start]), order[start:end]


def _polygon_coordinates(polygons, axes, shape):
    polygons = np.asarray(polygons, dtype=object)
    if (not len(polygons) or np.any(shapely.get_type_id(polygons) != 3) or
            np.any(shapely.is_empty(polygons)) or not np.all(shapely.is_valid(polygons))):
        raise ValueError("Contours must contain nonempty valid Polygons")
    coordinates = shapely.get_coordinates(polygons)
    depth, width = shape
    if (not np.all(np.isfinite(coordinates)) or
            np.any(coordinates != np.rint(coordinates)) or
            np.any(coordinates[:, 0] < 0) or np.any(coordinates[:, 0] > width) or
            np.any(coordinates[:, 1] < -depth) or np.any(coordinates[:, 1] > 0)):
        raise ValueError("Contour vertices must be integer pixel corners within the grid")
    pixels = coordinates.astype(np.int64)
    physical = np.column_stack((axes[0][pixels[:, 0]], axes[1][pixels[:, 1] + depth]))
    return shapely.set_coordinates(polygons.copy(), physical)


def _coverage(polygons, label):
    if not shapely.coverage_is_valid(polygons):
        raise ValueError(f"{label} coverage overlaps or has non-matching edges")
    combined = shapely.coverage_union_all(polygons)
    if not shapely.is_valid(combined):
        raise ValueError(f"{label} coverage does not have a valid polygonal union")
    return combined


def _expected(contours, axes, shape, offsets):
    depth, width = shape
    terraces = list(contours.terraces)
    bottom = list(contours.bottom)
    if not terraces or not bottom:
        raise ValueError("Contours must include terraces and a bottom footprint")
    indices = np.asarray([i for i, _ in terraces])
    if (not np.issubdtype(indices.dtype, np.integer) or
            np.any(indices <= 0) or np.any(indices >= len(axes[2]))):
        raise ValueError("Terrace contours must use mapped material indices")
    polygons = _polygon_coordinates([p for _, p in terraces] + bottom, axes, shape)
    top, base = polygons[:len(terraces)], polygons[len(terraces):]
    expected = {2*int(offsets[2]): _coverage(base, 'Expected bottom')}
    for index, members in _groups(indices):
        expected[2*(int(offsets[2]) + index) + 1] = _coverage(top[members], f'Expected top level {index}')
    represented_volume = math.fsum((shapely.area(top)*axes[2][indices]).tolist())

    segments = np.asarray(contours.segments)
    if (segments.ndim != 2 or segments.shape[1] != 6 or not len(segments) or
            not np.issubdtype(segments.dtype, np.integer)):
        raise ValueError("Contour segments must be a nonempty integer (M, 6) array")
    if (np.any(segments[:, [0, 2]] < 0) or np.any(segments[:, [0, 2]] > width) or
            np.any(segments[:, [1, 3]] < -depth) or np.any(segments[:, [1, 3]] > 0) or
            np.any(segments[:, 4:] < 0) or np.any(segments[:, 4:] >= len(axes[2]))):
        raise ValueError("Contour segment coordinates or material indices are out of bounds")
    segments = segments.astype(np.int64, copy=False)
    dx, dy = segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]
    left, right = segments[:, 4], segments[:, 5]
    if np.any((dx == 0) == (dy == 0)) or np.any(left == right):
        raise ValueError("Contour segments must be axis-aligned material transitions")
    axis = (dy == 0).astype(np.int64)  # X-normal walls project to YZ, Y-normal to XZ.
    high_on_left = np.sign(axes[2][left] - axes[2][right]).astype(np.int64)
    facing = np.where(axis == 0, np.sign(dy), -np.sign(dx))*high_on_left
    plane = np.where(axis == 0, segments[:, 0], segments[:, 1] + depth)
    keys = 2*(offsets[axis] + plane) + (facing > 0)
    u1 = np.where(axis == 0, axes[1][segments[:, 1] + depth], axes[0][segments[:, 0]])
    u2 = np.where(axis == 0, axes[1][segments[:, 3] + depth], axes[0][segments[:, 2]])
    low = axes[2][np.minimum(left, right)]
    high = axes[2][np.maximum(left, right)]
    rectangles = shapely.box(np.minimum(u1, u2), low, np.maximum(u1, u2), high)
    for key, members in _groups(keys):
        group = rectangles[members]
        # Adjacent expected rectangles may meet at different Z endpoints (a T).
        # Only these rectangles need overlay noding; triangle unions always use
        # validated coverage_union_all, including on very large cap groups.
        if shapely.coverage_is_valid(group):
            expected[key] = shapely.coverage_union_all(group)
        else:
            expected[key] = shapely.union_all(group)
    return expected, represented_volume, len(rectangles)


def _classify(vertices, faces, axes, offsets):
    grid = np.column_stack([_lookup(vertices[:, i], a, 'XYZ'[i]) for i, a in enumerate(axes)])
    keys = np.empty(len(faces), dtype=np.int64)
    areas = []
    for start in range(0, len(faces), _CHUNK):
        chunk = faces[start:start + _CHUNK]
        positions = grid[chunk]
        constant = np.all(positions == positions[:, :1], axis=1)
        if np.any(np.sum(constant, axis=1) != 1):
            raise ValueError("Sloped or unsupported triangle: expected a horizontal cap or an X/Y wall")
        axis = np.argmax(constant, axis=1)
        triangles = vertices[chunk]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal = cross[np.arange(len(chunk)), axis]
        plane = positions[np.arange(len(chunk)), 0, axis]
        if np.any((axis == 2) & ((normal > 0) != (plane > 0))):
            raise ValueError("Inverted cap: tops must face +Z and the bottom must face -Z")
        keys[start:start + len(chunk)] = 2*(offsets[axis] + plane) + (normal > 0)
        areas.append(float(np.sum(np.abs(normal)/2)))
    return keys, math.fsum(areas)


def _plane(key, offsets, axes):
    plane = key//2
    axis = int(np.searchsorted(offsets, plane, side='right') - 1)
    coordinate = float(axes[axis][plane - offsets[axis]])
    sign = '+' if key % 2 else '-'
    return axis, f"{'XYZ'[axis]}={coordinate:g}, facing {sign}{'XYZ'[axis]}"


def _symmetry(footprint, symmetry, pitch):
    if symmetry is None:
        return {'checked': False, 'reason': 'No symmetry contract in metadata'}
    if symmetry['rotation_deg'] != 60:
        raise ValueError("Only the stored 60-degree rotational symmetry contract is supported")
    tolerance = _positive(symmetry['tolerance_mm'], 'Symmetry tolerance')
    center = np.asarray(symmetry.get('center_mm', [0., 0.]), dtype=np.float64)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("Symmetry center must contain two finite coordinates")
    rings = shapely.get_rings(shapely.get_parts(footprint))
    coordinates, ring_ids = shapely.get_coordinates(rings, return_index=True)
    same_ring = ring_ids[1:] == ring_ids[:-1]
    starts, ends = coordinates[:-1][same_ring], coordinates[1:][same_ring]
    lengths = np.hypot.reduce(ends - starts, axis=1)
    nonzero = lengths > 0
    starts, ends, lengths = starts[nonzero], ends[nonzero], lengths[nonzero]
    # A full-pixel sampling interval can spend too much of a tight 2.5-pixel
    # allowance on the Lipschitz bound, falsely rejecting a valid saved outline.
    spacing = min(pitch, tolerance)/4
    counts_float = np.ceil(lengths/spacing)
    if np.sum(counts_float) > _MAX_SYMMETRY_SAMPLES:
        raise ValueError(f"Symmetry certification exceeds {_MAX_SYMMETRY_SAMPLES:,} boundary samples; "
                         "the stored tolerance/grid requires a finer, expensive check")
    counts = counts_float.astype(np.int64)
    cumulative = np.r_[0, np.cumsum(counts)]
    sample_count = int(cumulative[-1])
    max_spacing = float(np.max(lengths/counts))
    lines = np.asarray(shapely.linestrings(np.stack((starts, ends), axis=1)), dtype=object)
    tree = shapely.STRtree(lines)
    maxima = [0., 0.]
    for start in range(0, sample_count, _CHUNK):
        numbers = np.arange(start, min(start + _CHUNK, sample_count))
        segment = np.searchsorted(cumulative[1:], numbers, side='right')
        fraction = (numbers - cumulative[segment])/counts[segment]
        points = starts[segment] + fraction[:, None]*(ends[segment] - starts[segment]) - center
        for direction, sine in enumerate((math.sqrt(3)/2, -math.sqrt(3)/2)):
            rotated = np.column_stack((.5*points[:, 0] - sine*points[:, 1],
                                       sine*points[:, 0] + .5*points[:, 1])) + center
            _, distances = tree.query_nearest(shapely.points(rotated), all_matches=False,
                                             return_distance=True)
            maxima[direction] = max(maxima[direction], float(np.max(distances)))
    arithmetic = 64*_EPS*max(1., float(np.max(np.abs(coordinates))), float(np.max(np.abs(center))))
    # Distance to a closed set is 1-Lipschitz. Including every segment endpoint
    # makes every boundary point at most half an interval from a sample. Querying
    # both rotation directions bounds both directed Hausdorff distances.
    bound = max(maxima) + max_spacing/2 + arithmetic
    if bound > tolerance:
        raise ValueError(f"Final footprint 60-degree boundary symmetry bound {bound:g} mm "
                         f"exceeds stored tolerance {tolerance:g} mm")
    return {
        'checked': True, 'rotation_deg': 60, 'center_mm': center.tolist(),
        'method': 'bidirectional boundary samples to STRtree line segments, plus spacing/2',
        'includes_hole_boundaries': True, 'samples_per_direction': sample_count,
        'maximum_sample_spacing_mm': max_spacing,
        'directed_sample_maxima_mm': maxima,
        'numerical_allowance_mm': arithmetic,
        'boundary_displacement_bound_mm': bound, 'tolerance_mm': tolerance,
    }


def validate_relief_mesh(mesh, indices, metadata, contours, *, serialized=False):
    """Return JSON-safe evidence, or raise ValueError; never modify the inputs.

    ``contours.terraces`` contains ``(index, Polygon)`` pairs, ``bottom`` contains
    Polygons, and ``segments`` is an integer (M, 6) array of directed
    [x1, y1, x2, y2, left_index, right_index]. Pixel XY is (column, -row).
    Both modes preflight float32 representability; serialized=True additionally
    requires the mesh to contain exactly the expected float32 readback values.
    """
    if not hasattr(shapely, 'coverage_is_valid') or shapely.geos_version < (3, 12, 0):
        raise ValueError("Relief validation requires Shapely >=2.1 and GEOS >=3.12")
    try:
        indices, pitch, origin, heights, counts, limits, tolerance = _contract(indices, metadata)
        axes, xy_error, z_error, precision = _coordinates(
            indices.shape, pitch, origin, heights, tolerance, serialized)
        topology = validate_mesh(mesh)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        offsets = np.array([0, len(axes[0]), len(axes[0]) + len(axes[1])], dtype=np.int64)
        keys, surface_area = _classify(vertices, faces, axes, offsets)
        expected, represented_volume, rectangle_count = _expected(contours, axes, indices.shape, offsets)
        if set(np.unique(keys).tolist()) != set(expected):
            raise ValueError("Mesh has a missing/unexpected plane or inverted wall facing")
        horizontal_groups = wall_groups = largest_group = 0
        bottom_union = None
        for key, members in _groups(keys):
            axis, label = _plane(key, offsets, axes)
            projection = ((1, 2), (0, 2), (0, 1))[axis]
            triangles = vertices[faces[members]][:, :, projection]
            combined = _coverage(shapely.polygons(triangles), f'Mesh {label}')
            if not shapely.equals(combined, expected[key]):
                raise ValueError(f"Mesh {label} coverage differs from the canonical contours")
            largest_group = max(largest_group, len(members))
            if axis == 2:
                horizontal_groups += 1
                if key == 2*offsets[2]:
                    bottom_union = combined
            else:
                wall_groups += 1

        bounds = np.asarray(topology['bounds_mm'])
        spans = bounds[1] - bounds[0]
        bound_error = np.maximum(1e-9, 64*_EPS*limits)
        bound_error[2] += z_error
        if bounds[0, 2] != 0 or np.any(spans > limits + bound_error):
            raise ValueError("Final mesh exceeds printer bed width/depth or maximum height")
        # Also check the exact saved footprint, not just a possibly shrunken STL.
        rows = np.flatnonzero(np.any(indices, axis=1))
        cols = np.flatnonzero(np.any(indices, axis=0))
        exact_spans = np.array([(cols[-1] - cols[0] + 1)*pitch,
                                (rows[-1] - rows[0] + 1)*pitch, heights[-1]])
        if np.any(exact_spans > limits + 1e-9):
            raise ValueError("Saved relief exceeds printer bed width/depth or maximum height")
        expected_volume = math.fsum((counts[1:]*heights[1:]).tolist())*pitch**2
        numerical = 256*_EPS*max(expected_volume, represented_volume,
                                 surface_area*float(np.max(spans)))
        area_fraction = 2*(xy_error[0] + xy_error[1])/pitch + 4*xy_error[0]*xy_error[1]/pitch**2
        volume_bound = float(expected_volume*area_fraction +
                             int(counts[1:].sum())*pitch**2*(1 + area_fraction)*z_error + numerical)
        volume = topology['volume_mm3']
        if abs(volume - represented_volume) > numerical:
            raise ValueError("Mesh volume disagrees with the coordinate-converted canonical relief")
        if abs(volume - expected_volume) > volume_bound:
            raise ValueError("Mesh volume disagrees with saved pixel counts/heights beyond the precision bound")
        symmetry = _symmetry(bottom_union, metadata.get('symmetry'), pitch)
        return {
            'topology': topology,
            'agreement': {
                'exact_surface_coverage': True, 'top_caps': True, 'bottom_cap': True,
                'directed_walls': True, 'horizontal_groups': horizontal_groups,
                'wall_plane_facing_groups': wall_groups,
                'expected_wall_rectangles': rectangle_count,
                'triangles_checked': len(faces), 'largest_planar_group': largest_group,
                'occupied_pixels': int(counts[1:].sum()),
                'footprint_area_mm2': float(shapely.area(bottom_union)),
                'expected_volume_mm3': expected_volume,
                'coordinate_converted_volume_mm3': represented_volume,
                'volume_error_mm3': abs(volume - expected_volume),
                'volume_error_bound_mm3': volume_bound,
                'volume_numerical_allowance_mm3': numerical,
            },
            'self_intersections': {
                'checked': True, 'found': False,
                'method': 'oriented 2.5D planar coverage equality',
                'planar_coverages_valid': True,
                'cross_plane_evidence': 'equal to the embedded boundary of the checked noded height-field arrangement',
                'scope': 'axis-aligned relief only; not a general 3D intersection test',
                'arrangement_preconditions': 'index membership, noding, connected footprint and no alternating threshold contacts checked by constructor',
            },
            'precision': precision,
            'bounds': {'checked': True, 'size_mm': spans.tolist(),
                       'limits_mm': limits.tolist(), 'numerical_allowance_mm': bound_error.tolist()},
            'layers': {'checked': True, 'global_schedule': True, 'exact_mapped_z': True,
                       'mapped_material_levels': len(heights) - 1},
            'symmetry': symmetry,
        }
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError, shapely.errors.GEOSException) as exc:
        raise ValueError(f"Malformed or invalid relief validation input: {exc}") from exc
