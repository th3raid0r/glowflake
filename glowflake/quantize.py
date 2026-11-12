"""Layer counts remain integral from generation through serialization."""
import math
import numpy as np
from .response import forward


def height(printer, layers):
    n = np.asarray(layers)
    return np.where(n > 0, printer.first_layer_mm + (n - 1) * printer.layer_height_mm, 0.0)


def layers_at_least(printer, mm):
    if mm <= 0:
        return 0
    return 1 + max(0, math.ceil((mm - printer.first_layer_mm) / printer.layer_height_mm - 1e-10))


def legal_layers(printer, material, design):
    maximum = min(design.max_height_mm, printer.build_z_mm)
    top = math.floor((maximum - printer.first_layer_mm) / printer.layer_height_mm + 1e-10) + 1
    backing_n = layers_at_least(printer, design.backing.thickness_mm) if design.backing.enabled else 0
    floor = max(layers_at_least(printer, printer.min_structural_mm),
                backing_n + design.backing.min_relief_layers if backing_n else 0)
    if top < floor:
        raise ValueError("Maximum height cannot satisfy the structural/backing relief minimum")
    if top > 1_000_000:
        raise ValueError("Layer schedule exceeds the implementation's one-million-layer resource guard")
    legal = np.arange(floor, top + 1, dtype=np.int32)
    budget = (design.max_levels or 255) - bool(backing_n)
    if budget < 1:
        raise ValueError("max_levels must allow the backing and at least one relief level")
    if len(legal) > budget:
        if design.max_levels is None:
            raise ValueError("Legal range exceeds GIF capacity; explicitly set --max-levels and generate a new preview")
        if budget == 1:
            legal = legal[:1]
        else:
            brightness = forward(material, height(printer, legal))
            targets = np.linspace(brightness[0], brightness[-1], budget)
            selected = nearest_indices(brightness, targets)
            # Keep the lowest representative of every equal-brightness plateau.
            legal = legal[np.unique(selected)]
    return legal, backing_n


def nearest_indices(values, targets):
    """Sorted values; brightness-error ties choose the lower height."""
    upper = np.clip(np.searchsorted(values, targets, side='left'), 0, len(values) - 1)
    lower = np.maximum(upper - 1, 0)
    return np.where(np.abs(targets - values[lower]) <= np.abs(values[upper] - targets) + 1e-12,
                    lower, upper)


def quantize(target, snow, footprint, printer, material, design):
    if target.shape != snow.shape or footprint.shape != snow.shape or not np.any(snow):
        raise ValueError("Quantization requires nonempty, equally sized arrays")
    if np.any(snow & ~footprint):
        raise ValueError("Footprint does not contain the snowflake")
    if not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
        raise ValueError("Target brightness must be finite within [0,1]")
    legal, backing_n = legal_layers(printer, material, design)
    values = forward(material, height(printer, legal))
    result = np.zeros(snow.shape, dtype=np.int32)
    result[footprint & ~snow] = backing_n
    requested = target[snow]
    result[snow] = legal[nearest_indices(values, requested)]
    actual = forward(material, height(printer, result[snow]))
    report = {
        'available_layers': legal.tolist(), 'backing_layers': backing_n,
        'actual_backing_thickness_mm': float(height(printer, backing_n)),
        'minimum_snowflake_layers': int(legal[0]),
        'minimum_snowflake_height_mm': float(height(printer, legal[0])),
        'lower_clipped_pixels': int(np.count_nonzero(requested < values[0] - 1e-12)),
        'upper_clipped_pixels': int(np.count_nonzero(requested > values[-1] + 1e-12)),
        'mean_absolute_brightness_error_before_feature_checks': float(np.mean(np.abs(actual - requested))),
    }
    for key in ('lower_clipped', 'upper_clipped'):
        report[key + '_area_mm2'] = report[key + '_pixels'] * printer.raster_pitch_mm ** 2
        report[key + '_fraction'] = report[key + '_pixels'] / len(requested)
    return result, report
