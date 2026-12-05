"""Headless height previews for Glowflake's vector superlevels."""
from collections.abc import Mapping

import numpy as np
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Polygon

from .profiles import Design, Printer, integer
from .quantize import height


def render_ppm(regions: Mapping[int, Polygon | MultiPolygon], printer: Printer,
               design: Design, size: int = 640) -> bytes:
    """Render nested, nonempty superlevels keyed by absolute layer count as P6 RGB.

    The lowest level's bounds are centered, with 5% margins on the longer
    dimension and physical +Y up. Pixel centers on a boundary count as solid.
    Uncovered pixels are black; an empty mapping produces a blank preview.
    """
    integer(size, 'size', 1)
    header = f'P6\n{size} {size}\n255\n'.encode('ascii')
    if not regions:
        return header + bytes(size * size * 3)

    x0, y0, x1, y1 = regions[min(regions)].bounds
    pitch = max(x1 - x0, y1 - y0) / (0.9 * size)
    offsets = (np.arange(size) + 0.5 - size / 2) * pitch
    xs = (x0 + x1) / 2 + offsets
    ys = (y0 + y1) / 2 + offsets

    # Work bottom-up in physical coordinates; PPM rows are emitted top-first.
    pixels = np.zeros((size, size, 3), dtype=np.uint8)
    for layers, region in sorted(regions.items()):
        gray = max(1, min(255, round(float(height(printer, layers)) / design.max_height_mm * 255)))
        for polygon in region.geoms if isinstance(region, MultiPolygon) else (region,):
            left, bottom, right, top = polygon.bounds
            cols = slice(xs.searchsorted(left), xs.searchsorted(right, side='right'))
            rows = slice(ys.searchsorted(bottom), ys.searchsorted(top, side='right'))
            covered = intersects_xy(polygon, xs[None, cols], ys[rows, None])
            pixels[rows, cols][covered] = gray
    return header + pixels[::-1].tobytes()
