from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from glowflake.gif_io import decode_layers, read_intermediate
from glowflake.pipeline import preview
from glowflake.profiles import Backing, Design, Material, Printer


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.p = Printer(raster_pitch_mm=.125)
        cls.d = Design(diameter_mm=50,seed=42)
        cls.linear = Material('linear','Synthetic linear',3,'linear','illustrative')
        cls.log = Material('log','Synthetic log',3,'logarithmic','illustrative',curvature=8)
        for name, m, d in [('linear',cls.linear,cls.d),('log',cls.log,cls.d),
                          ('backed',cls.log,replace(cls.d,backing=Backing(enabled=True,wrap_radius_mm=2,margin_mm=.3))),
                          ('other-seed',cls.log,replace(cls.d,seed=7)),('repeat',cls.log,cls.d)]:
            preview(cls.p,m,d,cls.root/name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def read(self,name):
        indices, metadata = read_intermediate(self.root/name)
        return decode_layers(indices,metadata),metadata

    def test_materials_share_footprint_but_change_heights(self):
        log,lm = self.read('log')
        linear, _ = self.read('linear')
        np.testing.assert_array_equal(log > 0,linear > 0)
        self.assertGreater(np.count_nonzero(log != linear),100)
        self.assertLess(log.sum(),linear.sum())
        self.assertEqual(lm['manufacturing']['connected_components'],1)

    def test_repeatability_and_variation(self):
        log,lm = self.read('log')
        repeat,rm = self.read('repeat')
        np.testing.assert_array_equal(log,repeat)
        self.assertEqual(lm['gif_sha256'],rm['gif_sha256'])
        self.assertEqual(lm['configuration_sha256'],rm['configuration_sha256'])
        _,other = self.read('other-seed')
        self.assertNotEqual(lm['gif_sha256'],other['gif_sha256'])

    def test_backing_glow_and_global_floor(self):
        layers,meta = self.read('backed')
        sheet = meta['backing']['actual_layer_count']
        self.assertEqual(sheet,3)
        self.assertGreater(meta['backing']['backing_only_pixels'],0)
        self.assertEqual(int((layers == sheet).sum()),meta['backing']['backing_only_pixels'])
        self.assertTrue(np.all(layers[layers > sheet] >= max(6,sheet+2)))
        self.assertGreater(meta['levels'][1]['predicted_brightness'],0)
        _,plain = self.read('log')
        self.assertEqual(plain['backing']['actual_layer_count'],0)
        self.assertEqual(plain['backing']['backing_only_pixels'],0)

    def test_bed_overflow_and_reference_settings_rejected(self):
        with self.assertRaisesRegex(ValueError,'bed'):
            preview(replace(self.p,build_x_mm=40),self.log,self.d,self.root/'bad-bed')
        m = replace(self.log,print_settings={'solid_fill':True,'layer_height_mm':.2})
        with self.assertRaisesRegex(ValueError,'reference print settings'):
            preview(self.p,m,self.d,self.root/'bad-reference')


if __name__ == '__main__':
    unittest.main()
