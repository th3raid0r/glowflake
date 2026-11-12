"""Conservative raster feature screening and bounded pre-preview corrections.

Disk openings remove sub-width appendages at the footprint and upper levels.
Upper-relief openings and diagonal-contact lowering alternate until both are stable,
without changing structural floors.
This is a sampling-aware screen, not a substitute for a slicer or print test.
"""
import numpy as np
from scipy import ndimage as ndi

CONNECT = ndi.generate_binary_structure(2, 1)
# Bound both alternating correction cycles and cumulative topology sweeps.
_RELIEF_SCREENING_MAX_PASSES = 256
_RELIEF_TOPOLOGY_MAX_PASSES = 256


def components(mask):
    return int(ndi.label(mask, structure=CONNECT)[1])


def opening(mask, width_mm, pitch):
    radius = width_mm/(2*pitch)
    if not np.any(mask):
        return mask.copy()
    core = ndi.distance_transform_edt(mask) > radius
    if not np.any(core):
        return np.zeros_like(mask)
    # Discrete disk opening: both tests use the same radius.
    return (ndi.distance_transform_edt(~core) <= radius) & mask


def closing(mask, width_mm, pitch):
    radius = width_mm/(2*pitch)
    dilated = ndi.distance_transform_edt(~mask) <= radius
    return (ndi.distance_transform_edt(dilated) > radius) | mask


def displacement(before, after, pitch):
    changed = before ^ after
    if not np.any(changed):
        return 0.0
    if not np.any(after):
        return float('inf')
    removed, added = before & ~after, after & ~before
    worst = 0.0
    if np.any(removed):
        worst = float(ndi.distance_transform_edt(~after)[removed].max())
    if np.any(added):
        worst = max(worst, float(ndi.distance_transform_edt(~before)[added].max()))
    return worst*pitch


def clean_footprint(mask, width_mm, printer, design, name, preserve=None):
    if not np.any(mask):
        raise ValueError(f"{name} is empty")
    if components(mask) != 1:
        raise ValueError(f"{name} has disconnected islands or point-only contacts")
    filtered = opening(mask, width_mm, printer.raster_pitch_mm)
    filtered = closing(filtered, printer.min_gap_mm, printer.raster_pitch_mm)
    if preserve is not None:
        filtered |= preserve
    changed = int(np.count_nonzero(filtered ^ mask))
    fraction = changed/int(mask.sum())
    move = displacement(mask, filtered, printer.raster_pitch_mm)
    if fraction > design.max_footprint_change_fraction or move > design.max_footprint_displacement_mm:
        raise ValueError(f"{name} feature correction too large: {fraction:.2%} area, {move:.3f} mm displacement")
    if components(filtered) != 1:
        raise ValueError(f"{name} has a connection narrower than {width_mm:g} mm after feature screening")
    # A second opening must not disconnect the corrected region.
    if components(opening(filtered, width_mm, printer.raster_pitch_mm)) != 1:
        raise ValueError(f"{name} failed the minimum-neck-width screen")
    return filtered, {'changed_pixels': changed, 'changed_area_mm2': changed*printer.raster_pitch_mm**2,
                      'changed_fraction': fraction, 'max_displacement_mm': move,
                      'screen_width_mm': width_mm, 'connected_components': 1}


def _lower_diagonal_contacts(layers, floors, passes):
    """Return lowered heights, corrected corners, and cumulative corrective sweeps.

    Targets are existing neighbor heights, so no new layer values are introduced.
    Carry the sweep count across width-opening stages to bound total topology work.
    """
    padded = np.pad(layers, 1)
    flat = padded.ravel()
    floors = np.pad(floors, 1).ravel()
    corrected_corners = np.zeros((padded.shape[0]-1, padded.shape[1]-1), dtype=bool)
    a, b = padded[:-1, :-1], padded[:-1, 1:]
    c, d = padded[1:, :-1], padded[1:, 1:]
    while True:
        main = np.minimum(a, d) > np.maximum(b, c)
        other = np.minimum(b, c) > np.maximum(a, d)
        rows, cols = np.nonzero(main | other)
        if not len(rows):
            result = padded[1:-1, 1:-1].copy()
            return result, corrected_corners, passes
        if passes >= _RELIEF_TOPOLOGY_MAX_PASSES:
            raise ValueError(f"Upper-relief topology correction did not converge within {passes} passes; "
                             "generate a fresh preview with another seed or raster pitch")
        main = main[rows, cols]
        start = rows*padded.shape[1] + cols
        first = start + np.where(main, 0, 1)
        second = start + padded.shape[1] + np.where(main, 1, 0)
        target = np.maximum(flat[start + np.where(main, 1, 0)],
                            flat[start + padded.shape[1] + np.where(main, 0, 1)])
        safe_first, safe_second = floors[first] <= target, floors[second] <= target
        impossible = ~(safe_first | safe_second)
        if np.any(impossible):
            bad = np.flatnonzero(impossible)[0]
            raise ValueError(f"Upper-relief diagonal contact at grid corner ({cols[bad]}, {rows[bad]}) "
                             "cannot be removed without lowering a structural/backing floor "
                             f"(target {int(target[bad])}, floors {int(floors[first[bad]])}, "
                             f"{int(floors[second[bad]])} layers); "
                             "generate a fresh preview with another seed or raster pitch")
        lower_first = safe_first & (~safe_second | (flat[first] <= flat[second]))
        lower_second = safe_second & (~safe_first | (flat[second] <= flat[first]))
        # Decide from the same pre-pass heights; shared pixels take the lowest
        # requested target, never below their floor. Safe ties lower both highs.
        np.minimum.at(flat, first[lower_first], target[lower_first])
        np.minimum.at(flat, second[lower_second], target[lower_second])
        corrected_corners[rows, cols] = True
        passes += 1


def _open_relief(layers, snow, printer, minimum_n):
    """Apply nested width openings to the current, not the original, relief."""
    levels = np.unique(layers[snow])
    result = layers.copy()
    result[snow] = minimum_n
    for level in levels[levels > minimum_n]:
        region = (layers >= level) & snow
        # Work only within the occupied bounding box with a padded rim.
        rows, cols = np.nonzero(region)
        pad = int(np.ceil(printer.extrusion_width_mm/printer.raster_pitch_mm)) + 2
        rs = slice(max(0, rows.min()-pad), min(layers.shape[0], rows.max()+pad+1))
        cs = slice(max(0, cols.min()-pad), min(layers.shape[1], cols.max()+pad+1))
        kept = opening(region[rs, cs], printer.extrusion_width_mm, printer.raster_pitch_mm)
        result[rs, cs][kept] = level
    return result


def clean_relief(layers, snow, printer, design, minimum_n):
    """Alternate width openings and diagonal lowering until both are unchanged.

    Both stages only lower to existing heights (or the prescribed snow floor),
    retaining nested superlevels and exact structural/backing floors. All removal
    is charged against the original relief, never against an intermediate result.

    screening_passes includes the final unchanged verification cycle; topology
    passes and width correction_passes count only sweeps that remove material.
    Corrected corner/pixel counts are unique across all cycles, per method.
    Threshold counts describe the final superlevels relative to the input.
    """
    floors = np.where(snow, minimum_n, layers)
    original_volume = int(np.sum(layers, dtype=np.int64))
    relief = int(np.sum(layers[snow]-minimum_n, dtype=np.int64))
    result = layers.copy()
    screening_passes = width_passes = topology_passes = 0
    width_removed = topology_removed = 0
    width_pixels = np.zeros(layers.shape, dtype=bool)
    topology_pixels = np.zeros(layers.shape, dtype=bool)
    topology_corners = np.zeros((layers.shape[0]+1, layers.shape[1]+1), dtype=bool)
    while True:
        previous = result
        opened = _open_relief(previous, snow, printer, minimum_n)
        width_changed = opened != previous
        width_pixels |= width_changed
        width_passes += int(np.any(width_changed))
        opened_volume = int(np.sum(opened, dtype=np.int64))
        width_removed += int(np.sum(previous, dtype=np.int64))-opened_volume
        result, corners, topology_passes = _lower_diagonal_contacts(opened, floors, topology_passes)
        topology_corners |= corners
        topology_pixels |= result != opened
        volume = int(np.sum(result, dtype=np.int64))
        topology_removed += opened_volume-volume
        screening_passes += 1
        removed = original_volume-volume
        fraction = removed/relief if relief else 0.0
        if fraction > design.max_relief_removed_fraction:
            raise ValueError(f"Upper-feature pruning removes {fraction:.2%} of relief above its floor "
                             f"(including {topology_removed} layer-pixels of topology correction); "
                             "exceeds max_relief_removed_fraction")
        # Neither monotone stage can undo the other, so an unchanged complete
        # cycle proves both width and topology stability on the returned map.
        if np.array_equal(result, previous):
            break
        if screening_passes > _RELIEF_SCREENING_MAX_PASSES:
            raise ValueError("Upper-relief width/topology screening did not converge within "
                             f"{_RELIEF_SCREENING_MAX_PASSES} correction passes; "
                             "generate a fresh preview with another seed or raster pitch")
    per_level = []
    levels = np.unique(layers[snow])
    for level in levels[levels > minimum_n]:
        kept = (result >= level) & snow
        retained = int(np.count_nonzero(kept))
        per_level.append({'layer_count': int(level),
                          'removed_pixels': int(np.count_nonzero((layers >= level) & snow))-retained,
                          'retained_pixels': retained, 'retained_components': components(kept)})
    return result, {'changed_pixels': int(np.count_nonzero(result != layers)),
                    'removed_layer_pixels': removed, 'removed_relief_fraction': fraction,
                    'upper_feature_width_mm': printer.extrusion_width_mm, 'thresholds': per_level,
                    'method': 'alternating nested disk openings and diagonal-contact lowering until both stable; floors retained',
                    'screening_passes': screening_passes,
                    'width_opening': {'correction_passes': width_passes,
                                      'changed_pixels': int(np.count_nonzero(width_pixels)),
                                      'removed_layer_pixels': width_removed},
                    'topology': {
                        'method': 'monotone diagonal-contact lowering; smallest safe highs; both on ties; floors retained',
                        'corrected_corners': int(np.count_nonzero(topology_corners)),
                        'changed_pixels': int(np.count_nonzero(topology_pixels)),
                        'passes': topology_passes, 'removed_layer_pixels': topology_removed,
                    }}


def bed_fit(layers, grid, printer):
    rows, cols = np.nonzero(layers)
    if not len(rows):
        raise ValueError("Empty solid footprint")
    width = (cols.max()-cols.min()+1)*grid.pitch
    depth = (rows.max()-rows.min()+1)*grid.pitch
    if width > printer.build_x_mm+1e-9 or depth > printer.build_y_mm+1e-9:
        raise ValueError(f"Occupied cells {width:.3f} × {depth:.3f} mm exceed printer bed")
    return {'width_mm': width, 'depth_mm': depth,
            'bounds_mm': [float(grid.x[cols.min()]-grid.pitch/2), float(grid.y[rows.max()]-grid.pitch/2),
                          float(grid.x[cols.max()]+grid.pitch/2), float(grid.y[rows.min()]+grid.pitch/2)]}
