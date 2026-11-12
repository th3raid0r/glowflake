"""Faceted polygons and a shared analytic branch motif, repeated six times."""
from dataclasses import dataclass
import math
import numpy as np
import shapely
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
    count = int(rng.integers(3, 6))
    central_radius = radius * rng.uniform(0.10, 0.18)
    positions = np.linspace(0.25, 0.79, count)
    lengths = radius * rng.uniform(0.19, 0.31) * (1.15 - positions * 0.65)
    secondary = bool(rng.integers(0, 2))
    terminal = bool(rng.integers(0, 2))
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


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    pitch: float

    @property
    def shape(self):
        return (len(self.y), len(self.x))

    def metadata(self):
        return {'width': len(self.x), 'height': len(self.y), 'mm_per_pixel': self.pitch,
                'origin_mm': [float(self.x[0]-self.pitch/2), float(self.y[0]+self.pitch/2)],
                'origin_location': 'upper_left_cell_corner', 'column_axis': '+X', 'row_axis': '-Y',
                'cell_convention': 'half-open cells; centers at origin + ((column+0.5)*pitch, -(row+0.5)*pitch)',
                'sampling': 'polygon membership at cell center; no antialiasing'}


def make_grid(polygon, printer, design):
    bounds = polygon.bounds
    padding = printer.min_branch_width_mm + printer.raster_pitch_mm*3
    half = math.ceil((max(abs(v) for v in bounds) + padding) / printer.raster_pitch_mm)
    size = half*2+1
    if size*size > design.max_pixels:
        raise ValueError(f"Requested raster needs {size*size:,} pixels, above max_pixels={design.max_pixels:,}; use coarser pitch or explicitly raise the guard")
    x = np.arange(-half, half+1, dtype=np.float64)*printer.raster_pitch_mm
    return Grid(x, -x, printer.raster_pitch_mm)


def mask_for(polygon, grid):
    shapely.prepare(polygon)
    return shapely.intersects_xy(polygon, grid.x[None, :], grid.y[:, None])


def brightness_field(primitive, grid, design):
    field = np.zeros(grid.shape, dtype=np.float32)
    for facet in primitive.facets:
        xmin, ymin, xmax, ymax = facet.polygon.bounds
        cols = np.flatnonzero((grid.x >= xmin-1e-10) & (grid.x <= xmax+1e-10))
        rows = np.flatnonzero((grid.y >= ymin-1e-10) & (grid.y <= ymax+1e-10))
        if not len(cols) or not len(rows):
            continue
        cs, rs = slice(cols[0], cols[-1]+1), slice(rows[0], rows[-1]+1)
        x, y = grid.x[cs][None, :], grid.y[rs][:, None]
        inside = shapely.intersects_xy(facet.polygon, x, y)
        if facet.kind == 'branch':
            a, b, w0, w1 = facet.data
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = math.hypot(dx, dy)
            u = np.clip(((x-a[0])*dx + (y-a[1])*dy)/(length*length), 0, 1)
            v = np.abs(-(x-a[0])*dy + (y-a[1])*dx)/length
            half_width = (w0+(w1-w0)*u)/2
            crest = np.minimum(half_width*0.8, primitive.parameters['minimum_ridge_width_mm']/2)
            roof = np.clip(1 - np.maximum(0, v-crest)/(half_width-crest), 0, 1) * (1-0.18*u)
        else:
            center, radius = facet.data
            q = np.zeros(inside.shape)
            for k in range(6):
                angle = math.pi/6+k*math.pi/3
                q = np.maximum(q, ((x-center[0])*math.cos(angle)+(y-center[1])*math.sin(angle)) / (radius*math.sqrt(3)/2))
            roof = 1 - np.clip(q, 0, 1)*0.55
        value = np.where(inside, design.brightness_floor + (design.brightness_peak-design.brightness_floor)*roof, 0)
        np.maximum(field[rs, cs], value, out=field[rs, cs])
    return field
