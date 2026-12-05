from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from glowflake.pipeline import preview
from glowflake.profiles import Backing, Design, Material, Printer
from glowflake.vector_io import read_vector


ROOT = Path(__file__).resolve().parents[1]


def volume(regions, metadata):
    # Each nested polygon contributes only the height above the preceding terrace.
    total = previous = 0.0
    for level in metadata['levels']:
        height = level['height_mm']
        total += regions[level['layer_count']].area * (height - previous)
        previous = height
    return total


class PipelineTests(unittest.TestCase):
    printer = Printer()
    design = Design(diameter_mm=50, seed=42, max_levels=4)
    linear = Material('linear', 'Synthetic linear', 3, 'linear', 'illustrative')
    log = Material('log', 'Synthetic log', 3, 'logarithmic', 'illustrative', curvature=8)

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        backing = Backing(enabled=True, wrap_radius_mm=2, margin_mm=.3)
        cls.results = {}
        for name, material, design in [('linear', cls.linear, cls.design), ('log', cls.log, cls.design),
                                       ('backed', cls.log, replace(cls.design, backing=backing)),
                                       ('other', cls.log, replace(cls.design, seed=7)), ('repeat', cls.log, cls.design)]:
            cls.results[name] = preview(cls.printer, material, design, cls.root / name)

    def read(self, name):
        metadata, seconds = self.results[name]
        regions, saved = read_vector(self.root / name)
        self.assertEqual(metadata, saved)
        self.assertGreaterEqual(seconds, 0)
        return regions, saved

    def test_materials_share_footprint_but_change_volume(self):
        log, lm = self.read('log')
        linear, lin = self.read('linear')
        footprint = log[min(log)]
        self.assertEqual(footprint.geom_type, 'Polygon')
        self.assertTrue(footprint.equals(linear[min(linear)]))
        self.assertLess(volume(log, lm), volume(linear, lin))

    def test_repeatability_and_seed_variation(self):
        _, original = self.read('log')
        _, repeat = self.read('repeat')
        _, other = self.read('other')
        for key in ('svg_sha256', 'configuration_sha256'):
            self.assertEqual(original[key], repeat[key])
            self.assertNotEqual(original[key], other[key])

    def test_backing_glow_and_global_floor(self):
        regions, metadata = self.read('backed')
        base, first, *_ = sorted(regions)
        self.assertEqual(base, 3)
        self.assertGreaterEqual(first, max(6, base + 2))
        self.assertTrue(regions[base].covers(regions[first]))
        self.assertGreater(regions[base].area, regions[first].area)
        self.assertGreater(metadata['levels'][0]['predicted_brightness'], 0)
        plain, _ = self.read('log')
        self.assertEqual(min(plain), 6)

    def test_invalid_profiles_leave_no_output(self):
        mismatch = replace(self.log, print_settings={'solid_fill': True, 'layer_height_mm': .2})
        for printer, material, error in [(replace(self.printer, build_x_mm=40), self.log, 'bed'),
                                         (self.printer, mismatch, 'reference print settings')]:
            with self.subTest(error=error):
                output = self.root / 'invalid'
                with self.assertRaisesRegex(ValueError, error):
                    preview(printer, material, self.design, output)
                self.assertFalse(output.exists())


class PipelineCLITests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args):
        return subprocess.run([sys.executable, '-m', 'glowflake', *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)

    def preview(self, output, *flags):
        return self.cli('preview', 'snowflake', '--filament', ROOT / 'profiles/illustrative-linear.toml',
                        '--max-levels', '4', '--output', output, '--json', *flags)

    def test_default_and_explicit_svg(self):
        for name, flags in [('default', []), ('explicit', ['--format', 'svg'])]:
            with self.subTest(name=name):
                output = self.root / name
                result = self.preview(output, *flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)['format'], 'svg')
                self.assertEqual({p.name for p in output.iterdir()}, {'relief.svg', 'relief.json'})
                read_vector(output)

    def test_gif_preview_rejected_without_output(self):
        result = self.preview(self.root / 'preview', '--format', 'gif')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--format', result.stderr)
        self.assertIn('gif', result.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_inspect_and_mesh_reject_legacy_file_and_directory(self):
        legacy = self.root / 'legacy'
        legacy.mkdir()
        gif = legacy / 'relief.gif'
        gif.write_bytes(b'GIF89a')
        for path in (gif, legacy):
            for args in [('inspect', path), ('mesh', '--relief', path, '--output', self.root / 'mesh.stl')]:
                with self.subTest(command=args[0], path=path.name):
                    result = self.cli(*args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('GIF', result.stderr)
                    self.assertEqual(set(self.root.rglob('*')), {legacy, gif})


if __name__ == '__main__':
    unittest.main()
