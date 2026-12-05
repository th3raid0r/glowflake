"""Faceted polygons and a shared analytic branch motif, repeated six times."""
from dataclasses import dataclass
import math
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union


@dataclass
class Facet:
    polygon: Polygon
    kind: str
    data: tuple


@dataclass
class Primitive:
    polygon: Polygon
    facets: list
    parameters: dict


def hexagon(center, radius):
    cx, cy = center
    return Polygon([(cx + radius * math.cos(k * math.pi / 3),
                     cy + radius * math.sin(k * math.pi / 3)) for k in range(6)])


def snowflake(printer, design):
    rng = np.random.Generator(np.random.PCG64(design.seed))
    radius = design.diameter_mm / 2
    if design.diameter_mm < 24 * printer.min_branch_width_mm:
        raise ValueError("Diameter is too small for this motif and the minimum branch width")
    tip = (printer.min_branch_width_mm + 2 * printer.raster_pitch_mm) * 1.05
    trunk = max(tip * 1.9, radius * rng.uniform(0.045, 0.070))
    side_width = max(tip * 1.2, trunk * rng.uniform(0.50, 0.68))
    # Draw seeded choices even when overridden, keeping unrelated choices stable.
    count = int(rng.integers(3, 6))
    if design.branch_pairs is not None:
        count = design.branch_pairs
    central_radius = radius * rng.uniform(0.10, 0.18)
    positions = np.linspace(0.25, 0.79, count)
    lengths = radius * rng.uniform(0.19, 0.31) * (1.15 - positions * 0.65)
    secondary = bool(rng.integers(0, 2))
    terminal = bool(rng.integers(0, 2))
    if design.secondary_branches is not None:
        secondary = design.secondary_branches
    if design.terminal_plates is not None:
        terminal = design.terminal_plates
    motif = []

    def branch(start, end, w0, w1):
        a, b = np.array(start), np.array(end)
        direction = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-direction[1], direction[0]])
        polygon = Polygon([a + normal*w0/2, b + normal*w1/2,
                           b - normal*w1/2, a - normal*w0/2])
        motif.append(Facet(polygon, 'branch', (tuple(a), tuple(b), w0, w1)))

    branch((0, 0), (radius, 0), trunk, tip)
    for t, length in zip(positions, lengths):
        for sign in (-1, 1):
            start = np.array([radius*t, 0.0])
            direction = np.array([0.5, sign*math.sqrt(3)/2])
            end = start + length*direction
            branch(start, end, side_width, tip)
            if secondary and length > 7*tip:
                twig_start = start + length*0.58*direction
                twig_end = twig_start + np.array([length*0.32, 0])
                branch(twig_start, twig_end, tip*1.12, tip)
    facets = [Facet(hexagon((0, 0), central_radius), 'plate', ((0, 0), central_radius))]
    for k in range(6):
        angle = math.pi/2 + k*math.pi/3
        c, s = math.cos(angle), math.sin(angle)
        def turn(p):
            return (p[0]*c - p[1]*s, p[0]*s + p[1]*c)
        for facet in motif:
            a, b, w0, w1 = facet.data
            facets.append(Facet(affinity.rotate(facet.polygon, angle, origin=(0, 0), use_radians=True),
                                'branch', (turn(a), turn(b), w0, w1)))
        if terminal:
            center = turn((radius*0.91, 0))
            plate_r = max(tip, radius*0.033)
            facets.append(Facet(hexagon(center, plate_r), 'plate', (center, plate_r)))
    # Fit every vertex to the requested circumdiameter, including finite tips.
    extent = max(math.hypot(x, y) for f in facets for x, y in f.polygon.exterior.coords)
    scale = radius/extent
    for facet in facets:
        facet.polygon = affinity.scale(facet.polygon, xfact=scale, yfact=scale, origin=(0, 0))
        if facet.kind == 'branch':
            a, b, w0, w1 = facet.data
            facet.data = (tuple(np.array(a)*scale), tuple(np.array(b)*scale), w0*scale, w1*scale)
        else:
            center, r = facet.data
            facet.data = (tuple(np.array(center)*scale), r*scale)
    polygon = unary_union([f.polygon for f in facets])
    if not polygon.is_valid or polygon.geom_type != 'Polygon':
        raise ValueError("Primitive must produce one valid connected polygon")
    symmetry_error = polygon.symmetric_difference(affinity.rotate(polygon, 60, origin=(0, 0))).area
    if symmetry_error > polygon.area * 1e-9:
        raise ValueError("Analytic sixfold symmetry failed")
    return Primitive(polygon, facets, {
        'branch_pairs': count, 'secondary_branches': secondary, 'terminal_plates': terminal,
        'trunk_width_mm': trunk*scale, 'side_width_mm': side_width*scale,
        'tip_width_mm': tip*scale, 'central_radius_mm': central_radius*scale,
        'minimum_ridge_width_mm': printer.extrusion_width_mm + 2*printer.raster_pitch_mm,
        'side_positions': positions.tolist(), 'side_lengths_mm': (lengths*scale).tolist(),
        'analytic_symmetry_difference_mm2': symmetry_error,
        'rng': 'numpy.PCG64',
    })
