"""Primitive -> bounded feature checks -> quantization -> frozen intermediate."""
import platform
import time
import numpy as np
import PIL
import scipy
import shapely
from scipy import ndimage as ndi
from . import __version__
from . import backing, manufacturing, primitives
from .gif_io import write_intermediate
from .profiles import config_dict
from .quantize import height, quantize
from .response import forward


def preview(printer, material, design, output):
    started = time.perf_counter()
    timings = {}
    mark = started
    def lap(name):
        nonlocal mark
        now = time.perf_counter()
        timings[name] = round(now-mark, 6)
        mark = now

    for key in ('first_layer_mm', 'layer_height_mm', 'extrusion_width_mm'):
        if key in material.print_settings and material.print_settings[key] != getattr(printer, key):
            raise ValueError(f"Printer {key} differs from the material's reference print settings")
    primitive = primitives.snowflake(printer, design)
    region = backing.footprint(primitive.polygon, design.backing, printer.contour_tolerance_mm)
    xmin, ymin, xmax, ymax = region.bounds
    if xmax-xmin > printer.build_x_mm or ymax-ymin > printer.build_y_mm:
        raise ValueError("Analytic outline including backing exceeds the printer bed")
    grid = primitives.make_grid(region, printer, design)
    lap('analytic_geometry')
    original_snow = primitives.mask_for(primitive.polygon, grid)
    footprint = primitives.mask_for(region, grid) if design.backing.enabled else original_snow
    target = primitives.brightness_field(primitive, grid, design)
    lap('raster_and_brightness')
    snow, snow_report = manufacturing.clean_footprint(
        original_snow, printer.extrusion_width_mm if design.backing.enabled else printer.min_branch_width_mm,
        printer, design, 'Snowflake')
    # Newly filled sub-gap cells get the prescribed field floor and are clipped
    # against the same material/structural minimum as all other snowflake cells.
    target[snow & ~original_snow] = design.brightness_floor
    if design.backing.enabled:
        footprint |= snow
        footprint, backing_report = manufacturing.clean_footprint(
            footprint, printer.extrusion_width_mm, printer, design, 'Backing', preserve=snow)
    else:
        footprint = snow
        backing_report = None
    del original_snow
    lap('footprint_feature_checks')
    layers, quantization = quantize(target, snow, footprint, printer, material, design)
    lap('material_quantization')
    layers, relief_report = manufacturing.clean_relief(
        layers, snow, printer, design, quantization['minimum_snowflake_layers'])
    lap('upper_feature_checks')
    bounds = manufacturing.bed_fit(layers, grid, printer)
    observed = forward(material, height(printer, layers[snow]))
    error = observed - target[snow]
    quantization['mean_absolute_brightness_error'] = float(np.mean(np.abs(error)))
    quantization['maximum_absolute_brightness_error'] = float(np.max(np.abs(error)))
    quantization['mean_signed_brightness_error'] = float(np.mean(error))
    quantization['at_or_above_glow_saturation_pixels'] = int(np.count_nonzero(height(printer, layers[snow]) >= material.glow_saturation_mm))
    del target, observed, error
    # Rotation is sampled by nearest cell; only a one-cell rim may disagree.
    # Compare the occupied footprint, not a visually rescaled image.
    rotated = ndi.rotate(footprint, 60, reshape=False, order=0, prefilter=False)
    mismatch = footprint ^ rotated
    boundary = footprint ^ ndi.binary_erosion(footprint, structure=np.ones((3,3)))
    distance = ndi.distance_transform_edt(~boundary)
    symmetry_displacement = float(distance[mismatch].max()*grid.pitch) if np.any(mismatch) else 0.0
    if symmetry_displacement > 2.5*grid.pitch:
        raise ValueError("Raster symmetry error exceeds 2.5 pixels")
    warnings = ['Raster feature checks require confirmation in a slicer and a representative solid-fill print.']
    if material.calibration_status == 'illustrative':
        warnings.append('Synthetic illustrative material; values are not a calibration of any real filament.')
    elif material.calibration_status == 'estimated':
        warnings.append('Estimated material response; optical predictions retain the supplied uncertainty.')
    if quantization['lower_clipped_pixels']:
        warnings.append('Some requested brightness lies below the structural/backing glow floor; see clipping report.')
    if quantization['upper_clipped_pixels']:
        warnings.append('Some requested brightness exceeds the legal height range; see clipping report.')
    lap('validation_and_statistics')
    metadata = {
        'generator': {'name': 'glowflake', 'version': __version__},
        'dependencies': {'python': platform.python_version(), 'numpy': np.__version__, 'pillow': PIL.__version__,
                         'scipy': scipy.__version__, 'shapely': shapely.__version__, 'geos': shapely.geos_version_string},
        'configuration': config_dict(printer, material, design), 'grid': grid.metadata(),
        'primitive': primitive.parameters, 'quantization': quantization,
        'manufacturing': {'snowflake': snow_report, 'backing': backing_report, 'relief': relief_report,
                          'occupied_bounds': bounds, 'connected_components': manufacturing.components(layers > 0)},
        'backing': {'enabled': design.backing.enabled, 'actual_layer_count': quantization['backing_layers'],
                    'actual_thickness_mm': quantization['actual_backing_thickness_mm'],
                    'backing_only_pixels': int(np.count_nonzero(footprint & ~snow)),
                    'footprint_rule': 'polygon closing, union original, optional fill enclosed holes, separate outward margin; bounded raster feature checks',
                    'first_layer_rule': 'single global layer schedule measured from bed'},
        'symmetry': {'rotation_deg': 60, 'raster_boundary_displacement_mm': symmetry_displacement,
                     'tolerance_mm': 2.5*grid.pitch, 'mismatch_pixels': int(mismatch.sum())},
        'statistics': {'snowflake_pixels': int(snow.sum()), 'occupied_pixels': int(footprint.sum()),
                       'occupied_area_mm2': float(footprint.sum()*grid.pitch**2),
                       'volume_mm3': float(np.sum(height(printer, layers[footprint]))*grid.pitch**2)},
        'print_settings': {'solid_fill': True, 'first_layer_mm': printer.first_layer_mm,
                           'layer_height_mm': printer.layer_height_mm, 'extrusion_width_mm': printer.extrusion_width_mm,
                           'orientation': 'flat back on bed at Z=0', 'units': 'mm'},
        'timings_seconds_before_serialization': timings, 'warnings': warnings,
    }
    saved = write_intermediate(output, layers, metadata)
    return saved, round(time.perf_counter()-started, 6)
