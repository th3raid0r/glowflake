"""Effective perceived brightness, counted over total solid thickness."""
import numpy as np


def forward(material, height):
    h = np.asarray(height, dtype=np.float64)
    x = np.clip(h / material.glow_saturation_mm, 0, 1)
    if material.model == 'measured':
        pairs = np.asarray(material.samples)
        return np.interp(h, pairs[:, 0], pairs[:, 1], left=0, right=1)
    a = material.curvature if material.model == 'logarithmic' else 0
    return np.log1p(a * x) / np.log1p(a) if a else x


def inverse(material, brightness):
    b = np.clip(np.asarray(brightness, dtype=np.float64), 0, 1)
    if material.model == 'measured':
        pairs = np.asarray(material.samples)
        # searchsorted(left) selects the first height on an exact plateau.
        hi = np.clip(np.searchsorted(pairs[:, 1], b, side='left'), 1, len(pairs) - 1)
        lo = hi - 1
        span = pairs[hi, 1] - pairs[lo, 1]
        ratio = np.divide(b - pairs[lo, 1], span, out=np.zeros_like(b), where=span > 0)
        return pairs[lo, 0] + ratio * (pairs[hi, 0] - pairs[lo, 0])
    a = material.curvature if material.model == 'logarithmic' else 0
    x = np.expm1(b * np.log1p(a)) / a if a else b
    return x * material.glow_saturation_mm
