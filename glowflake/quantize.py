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
    if design.max_levels is None:
        return legal, backing_n
    budget = design.max_levels - bool(backing_n)
    if budget < 1:
        raise ValueError("max_levels must allow the backing and at least one relief level")
    if len(legal) > budget:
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
