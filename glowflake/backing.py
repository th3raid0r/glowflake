"""Polygon closing with explicit containment, hole policy, and margin."""
import math
from shapely.geometry import Polygon
from shapely.ops import unary_union


def segments_for(radius, tolerance):
    if radius <= tolerance:
        return 4
    return max(4, math.ceil(math.pi/(4*math.acos(1-tolerance/radius))))


def footprint(snowflake, config, tolerance_mm):
    if not config.enabled:
        return snowflake
    wrapped = snowflake
    radius = config.wrap_radius_mm
    if radius:
        segments = segments_for(radius, tolerance_mm/4)
        wrapped = snowflake.buffer(radius, quad_segs=segments).buffer(-radius, quad_segs=segments)
        wrapped = unary_union([wrapped, snowflake])
    if config.fill_holes:
        parts = [wrapped] if wrapped.geom_type == 'Polygon' else list(wrapped.geoms)
        wrapped = unary_union([Polygon(part.exterior) for part in parts])
    if config.margin_mm:
        wrapped = wrapped.buffer(config.margin_mm, quad_segs=segments_for(config.margin_mm, tolerance_mm/4))
    wrapped = unary_union([wrapped, snowflake])
    if not wrapped.is_valid or wrapped.geom_type != 'Polygon' or not wrapped.covers(snowflake):
        raise ValueError("Backing construction must produce a valid containing polygon")
    return wrapped
