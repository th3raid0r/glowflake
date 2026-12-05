import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from shapely.geometry import MultiPolygon, Point, Polygon, box

from glowflake.metadata import digest
from glowflake.profiles import Design, Material, Printer
from glowflake.vector_io import read_vector, write_vector


class VectorContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'vector'
        self.svg = self.out / 'relief.svg'
        self.sidecar = self.out / 'relief.json'
        # Both levels saturate optically but must still render differently.
        self.profiles = Printer(), Material('test', 'Test', .5, 'linear', 'illustrative'), Design()
        self.regions = {9: MultiPolygon([box(-7, 1, -4, 2), box(3, 1, 6, 2)]),
                        6: box(-8, -3, 7, 5).difference(box(-2, -1, 2, 2))}
        self.meta = write_vector(self.out, self.regions, *self.profiles)

    def reseal(self, meta):
        meta = dict(meta)
        del meta['metadata_sha256']
        meta['metadata_sha256'] = digest(meta)
        self.sidecar.write_text(json.dumps(meta))

    def test_roundtrip(self):
        self.sidecar.rename(self.out / 'custom.json')
        regions, metadata = read_vector(self.svg, self.out / 'custom.json')
        self.assertEqual(metadata, self.meta)
        self.assertEqual(regions.keys(), self.regions.keys())
        for n, region in regions.items():
            self.assertTrue(region.equals_exact(self.regions[n], 0))

    def test_rendering_encodes_physical_height_and_xy(self):
        root = ET.parse(self.svg).getroot()
        self.assertEqual(root.attrib, {'width': '15.0mm', 'height': '8.0mm', 'viewBox': '-8.0 -5.0 15.0 8.0'})
        self.assertEqual([l['predicted_brightness'] for l in self.meta['levels']], [1, 1])
        # 0.80 mm and 1.16 mm on a 3 mm scale, lower levels painted first.
        self.assertEqual([(p.get('data-layer-count'), p.get('fill')) for p in root],
                         [('6', '#444444'), ('9', '#636363'), ('9', '#636363')])
        self.assertTrue(all(p.get('fill-rule') == 'evenodd' for p in root))
        self.assertEqual(root[0].get('d').split().count('Z'), 2)
        self.assertIn('-7.0 -2.0', root[1].get('d'))

    def test_resealed_svg_still_validated(self):
        original = self.svg.read_bytes()
        for change in ({'fill': '#444444'}, {'fill': '#ffffff'}, {'fill': '#636364'},
                       {'fill': 'rgb(99,99,99)'}, {'fill': None}, {'style': 'fill:black'},
                       {'d': 'm 0 0 L 1 0 L 1 1 Z'}, {'d': 'M 0 0 L 1 0 L 1e999 1 Z'}):
            with self.subTest(change=change):
                root = ET.fromstring(original)
                # Change only the last component of a multipart level.
                for key, value in change.items():
                    if value is None:
                        del root[-1].attrib[key]
                    else:
                        root[-1].set(key, value)
                data = ET.tostring(root)
                self.svg.write_bytes(data)
                self.reseal(dict(self.meta, svg_sha256=hashlib.sha256(data).hexdigest()))
                with self.assertRaises(ValueError):
                    read_vector(self.out)

    def test_checksums(self):
        self.svg.write_bytes(self.svg.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'SVG checksum'):
            read_vector(self.out)
        self.sidecar.write_text(json.dumps(dict(self.meta, warnings=[])))
        with self.assertRaisesRegex(ValueError, 'metadata checksum'):
            read_vector(self.out)

    def test_resealed_level_table_still_validated(self):
        for change in ({'height_mm': .81}, {'predicted_brightness': .1}, {'index': 0}, {'layer_count': 7}):
            with self.subTest(change=change):
                levels = [dict(self.meta['levels'][0], **change), self.meta['levels'][1]]
                self.reseal(dict(self.meta, levels=levels))
                with self.assertRaisesRegex(ValueError, 'Level table'):
                    read_vector(self.out)

    def test_bad_inputs_leave_no_artifact(self):
        bad = self.out.parent / 'bad'
        base = self.regions[6]
        for regions in ({}, {1: base}, {6.0: base}, {6: Point(0, 0)}, {6: Polygon()},
                        {6: Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])},
                        {6: box(0, 0, 221, 1)}, {6: base, 9: box(-1, 0, 1, 1)}):
            with self.subTest(regions=regions):
                with self.assertRaises(ValueError):
                    write_vector(bad, regions, *self.profiles)
                self.assertFalse(bad.exists())

    def test_no_overwrite(self):
        with self.assertRaisesRegex(ValueError, 'already exists'):
            write_vector(self.out, self.regions, *self.profiles)
        self.assertEqual(read_vector(self.out)[1], self.meta)
