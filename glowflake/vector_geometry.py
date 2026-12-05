"""Vector superlevels in the primitive's centered, millimeter XY coordinates."""
import math
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from . import backing, primitives
from .quantize import height, legal_layers
from .response import forward


def _cut(facet, roof, ridge, tol):
    if facet.kind == 'plate':
        center, radius = facet.data
        return primitives.hexagon(center, radius * min(1., (1 - roof) / .55))

    a, b, w0, w1 = facet.data
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    stop = min(1., (1 - roof) / .18)

    def half(u):
        h = (w0 + (w1 - w0) * u) / 2
        crest = min(.8 * h, ridge / 2)
        return h - (h - crest) * roof / (1 - .18 * u)

    # Split at the crest-width kink. On either side the edge is a linear
    # term plus a reciprocal; adapt chords to its physical XY deviation.
    knots = [0., stop]
    if w0 != w1:
        kink = (ridge / .8 - w0) / (w1 - w0)
        if 0 < kink < stop:
            knots.insert(1, kink)
    samples = [0.]

    def trace(lo, hi):
        mid = (lo + hi) / 2
        if abs(half(mid) - (half(lo) + half(hi)) / 2) > tol / 2:
            trace(lo, mid)
            trace(mid, hi)
        else:
            samples.append(hi)

    for lo, hi in zip(knots, knots[1:]):
        trace(lo, hi)
    return Polygon([(a[0] + u * dx + sign * nx * half(u),
                     a[1] + u * dy + sign * ny * half(u))
                    for sign, us in ((1, samples), (-1, reversed(samples))) for u in us])


def _offset(poly, distance, printer):
    segments = backing.segments_for(abs(distance), printer.contour_tolerance_mm / 4)
    return poly.buffer(distance, quad_segs=segments)


def _finish(poly, grid, inside=None):
    # A common power-of-two lattice is exactly representable in both SVG
    # (round-trip decimal) and binary STL. Leave room for rounding at edges
    # shared by successive offsets instead of creating sub-ULP terrace strips.
    poly = poly.simplify(grid)
    if inside is not None:
        poly = poly.intersection(inside)
    # Reset GEOS's precision model, not the snapped coordinates: subsequent
    # overlays must behave exactly as they will after reading the SVG.
    return shapely.set_precision(shapely.set_precision(poly, grid), 0.)


def _footprint(original, width, printer, design, grid, preserve=None):
    r, gap = width / 2, printer.min_gap_mm / 2
    opened = _offset(_offset(original, -r, printer), r, printer)
    clean = _offset(_offset(opened, gap, printer), -gap, printer).union(opened)
    if preserve is not None:
        clean = clean.union(preserve.buffer(4*grid))
    clean = _finish(clean, grid)
    if clean.is_empty or not clean.is_valid or clean.geom_type != 'Polygon':
        raise ValueError('Footprint width correction lost connectivity')
    core = _offset(clean, -r, printer)
    if core.geom_type != 'Polygon' or core.is_empty:
        raise ValueError('Footprint failed minimum neck width')
    change = original.symmetric_difference(clean).area / original.area
    limit = design.max_footprint_displacement_mm
    if (change > design.max_footprint_change_fraction or
            not _offset(original, limit, printer).covers(clean) or
            not _offset(clean, limit, printer).covers(original)):
        raise ValueError('Footprint correction exceeds area or displacement budget')
    return clean


def _bed(poly, printer):
    x0, y0, x1, y1 = poly.bounds
    if x1 - x0 > printer.build_x_mm or y1 - y0 > printer.build_y_mm:
        raise ValueError('Footprint exceeds printer bed')


def generate(printer, material, design):
    """Map absolute layer counts to nonempty nested Polygon/MultiPolygon regions."""
    for key in ('first_layer_mm', 'layer_height_mm', 'extrusion_width_mm'):
        if material.print_settings.get(key, getattr(printer, key)) != getattr(printer, key):
            raise ValueError(f"Printer {key} differs from the material's reference print settings")
    legal, base = legal_layers(printer, material, design)
    values, indices = np.unique(forward(material, height(printer, legal)), return_index=True)
    legal = legal[indices]  # A brightness plateau needs only its lowest height.
    primitive = primitives.snowflake(printer, design)
    # Allocate at most 1/128 of the contour tolerance to a lattice step.
    grid = 2. ** math.floor(math.log2(printer.contour_tolerance_mm / 128))
    # Closing with zero margin can miss the source by a GEOS rounding sliver
    # at coincident edges. Use the same minimum clearance as the terraces.
    wrap = replace(design.backing, margin_mm=max(design.backing.margin_mm, 4*grid))
    outline = backing.footprint(primitive.polygon, wrap, printer.contour_tolerance_mm)
    _bed(outline, printer)
    width = printer.extrusion_width_mm
    if max(map(abs, outline.bounds)) / grid >= 2**24:
        raise ValueError('Contour tolerance is too small for float32 at this design size')
    snow = _footprint(primitive.polygon, width if base else printer.min_branch_width_mm,
                      printer, design, grid)
    levels = {}
    if base:
        levels[base] = _footprint(outline, width, printer, design, grid, preserve=snow)

        if not levels[base].covers(snow):
            raise ValueError('Corrected backing does not contain the snowflake')
    levels[int(legal[0])] = snow
    _bed(next(iter(levels.values())), printer)

    previous = snow
    removed = total = 0.
    for i in range(1, len(legal)):
        threshold = (values[i-1] + values[i] + 1e-12) / 2
        roof = (threshold - design.brightness_floor) / (design.brightness_peak - design.brightness_floor)
        if roof >= 1:
            break
        raw = snow if roof < 0 else unary_union([
            _cut(f, roof, primitive.parameters['minimum_ridge_width_mm'], printer.contour_tolerance_mm)
            for f in primitive.facets]).intersection(snow)
        candidate = raw.intersection(previous)
        kept = _offset(_offset(candidate, -width / 2, printer), width / 2, printer)
        if not kept.is_empty:
            kept = _finish(kept, grid, candidate.buffer(-4*grid))
        if not kept.is_empty:
            if (not kept.is_valid or kept.geom_type not in ('Polygon', 'MultiPolygon') or
                    not previous.covers(kept)):
                raise ValueError('Invalid or non-nested vector relief')
            levels[int(legal[i])] = kept
        step = int(legal[i] - legal[i-1])
        total += raw.area * step
        removed += max(0., raw.area - kept.area) * step
        previous = kept
    if removed > design.max_relief_removed_fraction * total:
        raise ValueError('Upper-feature pruning exceeds max_relief_removed_fraction')
    return levels
