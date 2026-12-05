"""Generate and freeze a physically scaled vector relief."""
from time import perf_counter

from .vector_geometry import generate
from .vector_io import write_vector


def preview(printer, material, design, output):
    started = perf_counter()
    regions = generate(printer, material, design)
    saved = write_vector(output, regions, printer, material, design)
    return saved, round(perf_counter() - started, 6)
