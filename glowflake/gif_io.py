"""Versioned, self-checking single-frame indexed GIF / JSON contract."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from PIL import Image
from .profiles import Design, Material, Printer, from_dict
from .quantize import height, legal_layers
from .response import forward

SCHEMA = 'glowflake.relief/1'
MAX_READ_PIXELS = 64_000_000


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def palette_for(levels, max_height_mm):
    palette = [0]*768
    for level in levels:
        index = level['index']
        if index:
            gray = max(1, min(255, round(level['height_mm']/max_height_mm*255)))
            palette[3*index:3*index+3] = [gray]*3
    return palette


def encode_layers(layers, printer, material):
    if not isinstance(layers, np.ndarray) or layers.ndim != 2 or not np.issubdtype(layers.dtype, np.integer) or np.any(layers < 0):
        raise ValueError("Height maps must be two-dimensional nonnegative integer layer counts")
    used = np.unique(layers[layers > 0])
    if not len(used) or len(used) > 255:
        raise ValueError("A GIF requires between 1 and 255 solid height levels")
    indices = np.zeros(layers.shape, dtype=np.uint8)
    solid = layers > 0
    indices[solid] = np.searchsorted(used, layers[solid])+1
    levels = [{'index': 0, 'layer_count': 0, 'height_mm': 0.0, 'predicted_brightness': 0.0, 'material': False}]
    for i, n in enumerate(used, 1):
        h = float(height(printer, int(n)))
        levels.append({'index': i, 'layer_count': int(n), 'height_mm': h,
                       'predicted_brightness': float(forward(material, h)), 'material': True})
    return indices, levels


def write_intermediate(output, layers, metadata):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    printer = from_dict(Printer, metadata['configuration']['printer'])
    material = from_dict(Material, metadata['configuration']['material'])
    indices, levels = encode_layers(layers, printer, material)
    metadata = dict(metadata, schema=SCHEMA, levels=levels)
    metadata['configuration_sha256'] = digest(metadata['configuration'])
    metadata['palette'] = {'mode': 'height_scaled_grayscale', 'maximum_height_mm': metadata['configuration']['design']['max_height_mm'],
                           'transparent_index': 0, 'optimization': False, 'dithering': False}
    staging = Path(tempfile.mkdtemp(prefix='.glowflake-', dir=output.parent))
    try:
        frame = Image.fromarray(indices)
        frame.putpalette(palette_for(levels, metadata['palette']['maximum_height_mm']))
        frame.save(staging/'relief.gif', format='GIF', optimize=False, transparency=0)
        metadata['gif_sha256'] = hashlib.sha256((staging/'relief.gif').read_bytes()).hexdigest()
        metadata['metadata_sha256'] = digest(metadata)
        (staging/'relief.json').write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)+'\n')
        reopened, _ = read_intermediate(staging)
        if not np.array_equal(reopened, indices):
            raise ValueError("GIF writer changed palette indices")
        # Installation only follows complete write + readback validation.
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return metadata


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate metadata key: {key}")
        result[key] = value
    return result


def read_intermediate(path, metadata_path=None, expected_configuration=None) -> tuple[np.ndarray, dict]:
    path = Path(path)
    gif = path/'relief.gif' if path.is_dir() else path
    meta_path = Path(metadata_path) if metadata_path else gif.with_suffix('.json')
    try:
        metadata = json.loads(meta_path.read_text(), object_pairs_hook=_unique_pairs,
                              parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Invalid JSON number {x}")))
        if metadata['schema'] != SCHEMA:
            raise ValueError("Unsupported intermediate schema")
        checksum = metadata['metadata_sha256']
        if checksum != digest({k:v for k,v in metadata.items() if k != 'metadata_sha256'}):
            raise ValueError("Metadata checksum mismatch")
        config = metadata['configuration']
        if digest(config) != metadata['configuration_sha256']:
            raise ValueError("Configuration hash mismatch")
        if expected_configuration is not None and digest(expected_configuration) != digest(config):
            raise ValueError("Configuration changed; generate and inspect a fresh preview")
        printer = from_dict(Printer, config['printer'])
        material = from_dict(Material, config['material'])
        design = from_dict(Design, config['design'])
        canonical(metadata)  # Also rejects overflowed/non-finite JSON numbers.
        grid = metadata['grid']
        width, depth = grid['width'], grid['height']
        if type(width) is not int or type(depth) is not int or min(width, depth) < 1 or width*depth > MAX_READ_PIXELS:
            raise ValueError("Invalid or excessive GIF dimensions")
        if grid['mm_per_pixel'] != printer.raster_pitch_mm or grid['origin_location'] != 'upper_left_cell_corner' or grid['column_axis'] != '+X' or grid['row_axis'] != '-Y':
            raise ValueError("Unsupported physical grid convention")
        if len(grid['origin_mm']) != 2 or not all(isinstance(v, (float,int)) and not isinstance(v,bool) and np.isfinite(v) for v in grid['origin_mm']):
            raise ValueError("Invalid grid origin")
        levels = metadata['levels']
        if not 2 <= len(levels) <= 256:
            raise ValueError("Invalid number of palette mappings")
        if levels[0] != {'index': 0, 'layer_count': 0, 'height_mm': 0.0, 'predicted_brightness': 0.0, 'material': False}:
            raise ValueError("Index 0 must be absent material")
        legal, backing_n = legal_layers(printer, material, design)
        allowed = set(legal.tolist()) | ({backing_n} if backing_n else set())
        previous = 0
        for i, level in enumerate(levels[1:], 1):
            n = level['layer_count']
            if type(level['index']) is not int or level['index'] != i or type(n) is not int or n <= previous or n not in allowed or level['material'] is not True:
                raise ValueError("Mappings must have ordered unique indices and legal increasing layer counts")
            if abs(level['height_mm'] - float(height(printer,n))) > 1e-9:
                raise ValueError("Mapped height disagrees with layer schedule")
            if abs(level['predicted_brightness'] - float(forward(material, level['height_mm']))) > 1e-9:
                raise ValueError("Mapped brightness disagrees with material response")
            previous = n
        expected_palette = {'mode': 'height_scaled_grayscale', 'maximum_height_mm': design.max_height_mm,
                            'transparent_index': 0, 'optimization': False, 'dithering': False}
        if metadata['palette'] != expected_palette:
            raise ValueError("Unsupported palette contract")
        if hashlib.sha256(gif.read_bytes()).hexdigest() != metadata['gif_sha256']:
            raise ValueError("GIF hash mismatch")
        with Image.open(gif) as image:
            if image.format != 'GIF' or image.n_frames != 1 or image.mode != 'P':
                raise ValueError("Expected a single-frame indexed GIF")
            if image.info.get('transparency') != 0:
                raise ValueError("GIF transparency must reserve index 0")
            if image.size != (width, depth):
                raise ValueError("GIF dimensions disagree with metadata")
            if image.getpalette() != palette_for(levels, design.max_height_mm):
                raise ValueError("GIF palette was changed or reordered")
            indices = np.array(image, dtype=np.uint8)
        if set(np.unique(indices)) != set(range(len(levels))):
            raise ValueError("Missing or unused index-to-height mappings")
        rows, cols = np.nonzero(indices)
        if (cols.max()-cols.min()+1)*grid['mm_per_pixel'] > printer.build_x_mm+1e-9 or (rows.max()-rows.min()+1)*grid['mm_per_pixel'] > printer.build_y_mm+1e-9:
            raise ValueError("Saved footprint exceeds the printer bed")
        return indices, metadata
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Malformed intermediate: {exc}") from exc


def decode_layers(indices, metadata):
    lookup = np.zeros(256, dtype=np.int32)
    for level in metadata['levels']:
        lookup[level['index']] = level['layer_count']
    return lookup[indices]
