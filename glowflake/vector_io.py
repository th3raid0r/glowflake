"""Lossless vector superlevels: one even-odd SVG path per polygon (shell then holes).

Path coordinates are millimeters, with physical Y negated for SVG's downward
axis. Solid paths use grayscale proportional to physical height relative to the
configured design maximum, not optical brightness. Background is implicit;
the sidecar numbers solid levels starting at 1.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

from shapely.geometry import MultiPolygon, Polygon

from .metadata import digest, unique_pairs
from .profiles import Design, Material, Printer, config_dict, from_dict
from .quantize import height, legal_layers
from .response import forward

SCHEMA = 'glowflake.vector/2'
_NS = 'http://www.w3.org/2000/svg'
_NUMBER = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')


def _parts(region):
    return region.geoms if isinstance(region, MultiPolygon) else (region,)


def _validate_regions(regions, printer):
    previous = None
    for n in sorted(regions):
        region = regions[n]
        if not isinstance(region, (Polygon, MultiPolygon)) or region.is_empty:
            raise ValueError('Expected nonempty polygonal superlevels')
        for poly in _parts(region):
            for ring in (poly.exterior, *poly.interiors):
                if any(len(p) != 2 or not all(map(math.isfinite, p)) for p in ring.coords):
                    raise ValueError('Expected finite XY coordinates')
        if not region.is_valid or not math.isfinite(region.area) or region.area <= 0:
            raise ValueError(f'Invalid polygonal geometry at layer count {n}')
        if previous is None:
            x0, y0, x1, y1 = region.bounds
            if x1-x0 > printer.build_x_mm or y1-y0 > printer.build_y_mm:
                raise ValueError('Vector footprint exceeds printer bed')
        elif not previous.covers(region):
            raise ValueError(f'Superlevel {n} is not contained in the preceding region')
        previous = region


def _levels(counts, printer, material, design):
    legal, backing = legal_layers(printer, material, design)
    allowed = set(legal.tolist())
    if backing:
        allowed.add(backing)
    if not counts or any(type(n) is not int or n not in allowed for n in counts):
        raise ValueError('Expected nonempty legal integer layer counts')
    result = []
    for i, n in enumerate(sorted(counts), 1):
        h = float(height(printer, n))
        result.append(dict(index=i, layer_count=n, height_mm=h,
                           predicted_brightness=float(forward(material, h))))
    return result


def _settings(printer, material):
    settings = dict(material.print_settings)
    for key in ('solid_fill', 'first_layer_mm', 'layer_height_mm', 'extrusion_width_mm'):
        value = getattr(printer, key)
        if key in settings and settings[key] != value:
            raise ValueError(f'Material reference settings disagree with printer {key}')
        settings[key] = value
    return dict(settings, units='mm', orientation='flat back on bed at Z=0')


def _viewport(footprint):
    x, y, right, top = footprint.bounds
    w, h = right-x, top-y
    return {'width': f'{w}mm', 'height': f'{h}mm', 'viewBox': f'{x} {-top} {w} {h}'}


def _fill(height_mm, maximum_mm):
    # Reserve zero for absent material.
    gray = max(1, min(255, round(height_mm / maximum_mm * 255)))
    return '#' + f'{gray:02x}' * 3


def _path(poly):
    commands = []
    for ring in (poly.exterior, *poly.interiors):
        for i, (x, y) in enumerate(ring.coords[:-1]):
            commands.append(f'{"L" if i else "M"} {x} {-y}')
        commands.append('Z')
    return ' '.join(commands)


def write_vector(output, regions, printer, material, design):
    """Validate, stage, reopen and publish a new relief.svg / relief.json pair."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError(f'Output already exists: {output}; choose a new directory')
    levels = _levels(list(regions), printer, material, design)
    _validate_regions(regions, printer)
    root = ET.Element('svg', xmlns=_NS, **_viewport(regions[min(regions)]))
    for level in levels:
        n = level['layer_count']
        fill = _fill(level['height_mm'], design.max_height_mm)
        for poly in _parts(regions[n]):
            ET.SubElement(root, 'path', {'data-layer-count': str(n), 'fill-rule': 'evenodd', 'fill': fill, 'd': _path(poly)})
    svg = ET.tostring(root, encoding='utf-8')
    config = config_dict(printer, material, design)
    warnings = ['Confirm feature sizes and printability in a slicer before printing.']
    if material.calibration_status != 'measured':
        warnings.append(f'Material brightness predictions are {material.calibration_status}, not measured.')
    meta = dict(schema=SCHEMA, configuration=config, configuration_sha256=digest(config), levels=levels,
                print_settings=_settings(printer, material), svg_sha256=hashlib.sha256(svg).hexdigest(), warnings=warnings)
    meta['metadata_sha256'] = digest(meta)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.glowflake-') as tmp:
        stage = Path(tmp) / 'vector'
        stage.mkdir()
        (stage/'relief.svg').write_bytes(svg)
        (stage/'relief.json').write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
        restored, saved = read_vector(stage)
        if any(not restored[n].equals(regions[n]) for n in regions):
            raise ValueError('SVG writer changed geometry')
        stage.rename(output)
    return saved


def _polygon(data):
    tokens = iter(data.split())
    rings = []
    points = None
    for command in tokens:
        if command == 'Z' and points is not None and len(points) >= 3:
            rings.append(points)
            points = None
            continue
        if command != ('M' if points is None else 'L'):
            raise ValueError('Expected closed absolute M/L/Z subpaths')
        x, y = next(tokens, ''), next(tokens, '')
        if not (_NUMBER.fullmatch(x) and _NUMBER.fullmatch(y)):
            raise ValueError('Invalid path coordinate')
        point = (float(x), -float(y))
        if not all(map(math.isfinite, point)):
            raise ValueError('Nonfinite path coordinate')
        if points is None:
            points = []
        points.append(point)
    if points is not None or not rings:
        raise ValueError('Empty or unclosed SVG path')
    return Polygon(rings[0], rings[1:])


def read_vector(path, metadata_path=None):
    """Read an artifact directory or SVG with an optional explicit sidecar."""
    svg = Path(path)
    if svg.is_dir():
        if not (svg/'relief.svg').exists() and (svg/'relief.gif').exists():
            raise ValueError('GIF reliefs are no longer supported; regenerate the preview from its seed and profiles')
        svg = svg/'relief.svg'
    elif svg.suffix.lower() != '.svg':
        raise ValueError('Expected a Glowflake SVG relief; GIF reliefs must be regenerated from their seed and profiles')
    sidecar = Path(metadata_path) if metadata_path is not None else svg.with_suffix('.json')
    try:
        meta = json.loads(sidecar.read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)
        if meta['schema'] != SCHEMA or meta['metadata_sha256'] != digest({k:v for k,v in meta.items() if k != 'metadata_sha256'}):
            raise ValueError('Unsupported vector schema or metadata checksum mismatch')
        config = meta['configuration']
        if digest(config) != meta['configuration_sha256']:
            raise ValueError('Configuration checksum mismatch')
        printer = from_dict(Printer, config['printer'])
        material = from_dict(Material, config['material'])
        design = from_dict(Design, config['design'])
        if digest(meta['print_settings']) != digest(_settings(printer, material)):
            raise ValueError('Inconsistent print settings')
        if not isinstance(meta['warnings'], list) or not all(isinstance(w, str) for w in meta['warnings']):
            raise ValueError('Invalid warnings')
        data = svg.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta['svg_sha256']:
            raise ValueError('SVG checksum mismatch')
        text = data.decode('utf-8')
        if any(marker in text for marker in ('<!', '<?', '&', '\x00')):
            raise ValueError('Declarations, entities and processing instructions are not supported')
        root = ET.fromstring(text)
        if root.tag != f'{{{_NS}}}svg' or (root.text or '').strip():
            raise ValueError('Expected a path-only SVG')
        polygons = {}
        previous = 0
        for node in root:
            if (node.tag != f'{{{_NS}}}path' or len(node) or (node.text or '').strip() or (node.tail or '').strip()
                    or set(node.attrib) != {'d', 'data-layer-count', 'fill-rule', 'fill'} or node.attrib['fill-rule'] != 'evenodd'):
                raise ValueError('Unsupported SVG element or attribute')
            label = node.attrib['data-layer-count']
            if not re.fullmatch('[1-9][0-9]*', label) or int(label) < previous:
                raise ValueError('Expected paths in increasing layer-count order')
            previous = int(label)
            if node.attrib['fill'] != _fill(float(height(printer, previous)), design.max_height_mm):
                raise ValueError('SVG fill disagrees with physical height')
            polygons.setdefault(previous, []).append(_polygon(node.attrib['d']))
        if digest(meta['levels']) != digest(_levels(list(polygons), printer, material, design)):
            raise ValueError('Level table disagrees with SVG or layer schedule')
        regions = {n: parts[0] if len(parts) == 1 else MultiPolygon(parts) for n, parts in polygons.items()}
        _validate_regions(regions, printer)
        if root.attrib != _viewport(regions[min(regions)]):
            raise ValueError('Unexpected SVG viewport or attributes')
        return regions, meta
    except (KeyError, IndexError, TypeError, OverflowError, ET.ParseError) as exc:
        raise ValueError(f'Malformed vector artifact: {exc}') from exc
