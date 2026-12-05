"""Exercise the saved SVG example and a fresh default preview through the CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    result = subprocess.run([sys.executable, '-B', '-m', 'glowflake', *args, '--json'],
                            cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(result.stdout)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(source, output):
    # Exercise both accepted path forms (file and directory) across the two cases.
    metadata = cli('inspect', source)
    report = cli('mesh', '--relief', source, '--output', output)
    svg = source/'relief.svg' if source.is_dir() else source
    if report != json.loads(output.with_suffix('.stl.json').read_text()):
        raise ValueError(f'{output}: installed report differs from CLI result')
    if not (sha256(svg) == metadata['svg_sha256'] == report['source']['svg_sha256']
            and sha256(output) == report['stl_sha256'] and metadata['levels'] == report['levels']):
        raise ValueError(f'{output}: source, height table or STL checksum mismatch')
    print(f"Verified {output}: {report['validation']['topology']['triangles']} triangles", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/vector-validation'),
                        help='New directory for generated artifacts (must not exist)')
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    validate(ROOT/'examples/vector-seed-42/relief.svg', output/'saved.stl')
    fresh = output/'fresh'
    cli('preview', 'snowflake', '--seed', '42', '--filament', 'profiles/illustrative-log.toml',
        '--printer', 'profiles/ad5m-ruby-04.toml', '--output', fresh)
    if not (fresh/'relief.svg').is_file() or (fresh/'relief.gif').exists():
        raise ValueError('Default preview must produce an SVG relief, not a GIF')
    validate(fresh, output/'fresh.stl')


if __name__ == '__main__':
    main()
