"""Noninteractive command-line interface."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .gif_io import read_intermediate
from .pipeline import preview
from .profiles import Design, Material, Printer, read_profile


def peak_memory_mib():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(value/(1024*1024 if sys.platform == 'darwin' else 1024),2)
    except (ImportError, AttributeError):
        return None


def parser():
    root = argparse.ArgumentParser(prog='glowflake', description='Generate validated snowflake height maps and contour-based STL reliefs.')
    root.add_argument('--version', action='version', version=__version__)
    commands = root.add_subparsers(dest='command', required=True)
    render = commands.add_parser('preview', help='Generate and verify a GIF/JSON relief pair')
    render.add_argument('primitive', choices=['snowflake'])
    render.add_argument('--filament', required=True, type=Path)
    render.add_argument('--printer', type=Path)
    render.add_argument('--design', type=Path)
    render.add_argument('--output', required=True, type=Path)
    render.add_argument('--seed', type=int)
    render.add_argument('--diameter-mm', type=float)
    render.add_argument('--max-height-mm', type=float)
    render.add_argument('--max-levels', type=int)
    render.add_argument('--pitch-mm', type=float, help='Override printer raster pitch')
    render.add_argument('--max-pixels', type=int)
    render.add_argument('--backing', action=argparse.BooleanOptionalAction, default=None)
    render.add_argument('--backing-thickness-mm', type=float)
    render.add_argument('--backing-wrap-radius-mm', type=float)
    render.add_argument('--backing-margin-mm', type=float)
    render.add_argument('--backing-fill-holes', action=argparse.BooleanOptionalAction, default=None)
    render.add_argument('--backing-min-relief-layers', type=int)
    render.add_argument('--json', action='store_true', help='Print a machine-readable completion summary')
    mesh = commands.add_parser('mesh', help='Export a saved GIF/JSON relief as a verified binary STL')
    mesh.add_argument('--relief', required=True, type=Path, help='Saved relief.gif or its directory')
    mesh.add_argument('--metadata', type=Path, help='Metadata JSON (defaults to the GIF sibling)')
    mesh.add_argument('--output', required=True, type=Path, help='New .stl file; also writes .stl.json')
    mesh.add_argument('--json', action='store_true', help='Print the complete mesh validation report')
    inspect = commands.add_parser('inspect', help='Validate a saved pair and print its explicit height scale')
    inspect.add_argument('path', type=Path)
    inspect.add_argument('--metadata', type=Path)
    inspect.add_argument('--filament', type=Path, help='Also require this exact material profile')
    inspect.add_argument('--printer', type=Path, help='Also require this exact printer profile')
    inspect.add_argument('--json', action='store_true', help='Print complete validated metadata')
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.command == 'preview':
            printer = read_profile(args.printer, Printer) if args.printer else Printer()
            material = read_profile(args.filament, Material)
            design = read_profile(args.design, Design) if args.design else Design()
            if args.pitch_mm is not None:
                printer = replace(printer, raster_pitch_mm=args.pitch_mm)
            overrides = {key:getattr(args,key) for key in ('seed','diameter_mm','max_height_mm','max_levels','max_pixels') if getattr(args,key) is not None}
            backing_overrides = {}
            for field in ('enabled','thickness_mm','wrap_radius_mm','margin_mm','fill_holes','min_relief_layers'):
                arg = 'backing' if field == 'enabled' else 'backing_'+field
                if getattr(args,arg) is not None:
                    backing_overrides[field] = getattr(args,arg)
            design = replace(design, **overrides, backing=replace(design.backing, **backing_overrides))
            if args.output.exists():
                raise ValueError(f"Output already exists: {args.output}; choose a new directory")
            metadata, seconds = preview(printer, material, design, args.output)
            summary = {'output': str(args.output.resolve()), 'seconds': seconds,
                       'peak_process_rss_mib': peak_memory_mib(),
                       'dimensions_px': [metadata['grid']['width'], metadata['grid']['height']],
                       'solid_levels': len(metadata['levels'])-1,
                       'configuration_sha256': metadata['configuration_sha256'], 'warnings': metadata['warnings']}
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(f"Verified {args.output}/relief.gif + relief.json ({summary['solid_levels']} solid levels, {seconds:.2f} s)")
                for warning in metadata['warnings']:
                    print(f"Note: {warning}")
        elif args.command == 'mesh':
            from .mesh import export_stl
            report = export_stl(args.relief, args.output, args.metadata)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                topology = report['validation']['topology']
                print(f"Verified {args.output} + {args.output}.json "
                      f"({topology['triangles']:,} triangles, {topology['volume_mm3']:.3f} mm³, "
                      f"{report['seconds']:.2f} s)")
                for warning in report['warnings']:
                    print(f"Note: {warning}")
        else:
            indices, metadata = read_intermediate(args.path, args.metadata)
            if args.filament or args.printer:
                from dataclasses import asdict
                expected = dict(metadata['configuration'])
                if args.filament:
                    expected['material'] = asdict(read_profile(args.filament, Material))
                if args.printer:
                    expected['printer'] = asdict(read_profile(args.printer, Printer))
                read_intermediate(args.path, args.metadata, expected_configuration=expected)
            if args.json:
                print(json.dumps(metadata, indent=2))
            else:
                grid = metadata['grid']
                print(f"Verified {grid['width']} × {grid['height']} px at {grid['mm_per_pixel']:g} mm/px; one frame; transparent outside index 0")
                print('Index  Layers  Height (mm)  Predicted brightness  Pixels')
                import numpy as np
                counts = np.bincount(indices.ravel(), minlength=256)
                for row in metadata['levels']:
                    print(f"{row['index']:5d}  {row['layer_count']:6d}  {row['height_mm']:11.5f}  {row['predicted_brightness']:20.6f}  {counts[row['index']]}")
                for warning in metadata['warnings']:
                    print(f"Note: {warning}")
        return 0
    except (ValueError, OSError, MemoryError) as exc:
        print(f"glowflake: {exc}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
