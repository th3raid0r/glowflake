from dataclasses import replace
import unittest
import numpy as np
from glowflake.profiles import Backing, Design, Material, Printer, from_dict
from glowflake.quantize import height, layers_at_least, legal_layers, nearest_indices, quantize
from glowflake.response import forward, inverse


def material(model='linear', **kwargs):
    return Material(id='test', name='Synthetic test', model=model, glow_saturation_mm=3,
                    calibration_status='illustrative', **kwargs)


class ResponseTests(unittest.TestCase):
    def test_linear_and_log_inversion(self):
        for m in (material(), material('logarithmic', curvature=8), material('logarithmic', curvature=1e-9)):
            heights = np.linspace(0, 3, 1001)
            brightness = forward(m, heights)
            self.assertTrue(np.all(np.diff(brightness) >= 0))
            np.testing.assert_allclose(inverse(m, brightness), heights, atol=1e-12)
            np.testing.assert_allclose(forward(m, [-1, 0, 3, 9]), [0,0,1,1])

    def test_measured_plateau_uses_first_height(self):
        m = material('measured', samples=[[0,0],[1,0.5],[2,0.5],[3,1]])
        np.testing.assert_allclose(inverse(m,[0,0.25,0.5,0.75,1]), [0,0.5,1,2.5,3])
        np.testing.assert_allclose(forward(m,[0.5,1.5,2.5]), [.25,.5,.75])

    def test_bad_measurements_rejected(self):
        for samples in ([[0,0],[1,.8],[2,.7],[3,1]], [[0,0],[1,.5],[1,.6],[3,1]], [[1,.1],[3,1]]):
            with self.assertRaises(ValueError):
                material('measured', samples=samples)

    def test_profile_typos_and_nonfinite_values(self):
        for data in ({'raster_pitch_m': .1}, {'layer_height_mm': float('nan')}, {'first_layer_mm': 0}, {'solid_fill': False}, {'raster_pitch_mm': .2}):
            with self.assertRaises(ValueError):
                from_dict(Printer, data)
        for data in ({'seed': True}, {'max_levels': 256}, {'max_height_mm': -1}, {'brightness_peak': 2}):
            with self.assertRaises(ValueError):
                from_dict(Design, data)
        with self.assertRaises(ValueError):
            material('logarithmic', curvature=-1)


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.p, self.m, self.d = Printer(), material(), Design()

    def test_global_layer_schedule(self):
        np.testing.assert_allclose(height(self.p, [0,1,2,3,6]), [0,.2,.32,.44,.8])
        self.assertEqual(layers_at_least(self.p,.8), 6)
        self.assertEqual(layers_at_least(self.p,.801), 7)
        d = replace(self.d, backing=Backing(enabled=True, thickness_mm=.81, min_relief_layers=2))
        legal, nb = legal_layers(self.p,self.m,d)
        self.assertEqual(nb, 7)
        self.assertEqual(legal[0], 9)
        self.assertAlmostEqual(float(height(self.p,legal[0])), 1.16)

    def test_brightness_error_and_tie_break(self):
        np.testing.assert_array_equal(nearest_indices(np.array([.2,.6,.9]), np.array([.4,.75,.8])), [0,1,2])
        # Logarithmic mapping's decision boundary is not at the height midpoint.
        m = material('logarithmic', curvature=8)
        values = forward(m, np.array([.8,1.4]))
        target = float(values.mean())
        self.assertLess(float(inverse(m,target)), 1.1)
        self.assertEqual(int(nearest_indices(values, target)), 0)

    def test_clipping_preserves_solid_and_counts_backing_glow(self):
        snow = np.array([[False,True,True,False]])
        footprint = np.array([[False,True,True,True]])
        d = replace(self.d, max_height_mm=1.4, backing=Backing(enabled=True))
        layers, report = quantize(np.array([[0,0,1,0.]]), snow, footprint, self.p,self.m,d)
        np.testing.assert_array_equal(layers, [[0,6,11,3]])
        self.assertEqual(report['lower_clipped_pixels'],1)
        self.assertEqual(report['upper_clipped_pixels'],1)
        self.assertGreater(float(forward(self.m,height(self.p,layers[0,3]))),0)

    def test_capacity_requires_explicit_reduction(self):
        p = replace(self.p, layer_height_mm=.001)
        with self.assertRaisesRegex(ValueError,'capacity'):
            legal_layers(p,self.m,self.d)
        legal, _ = legal_layers(p,self.m,replace(self.d,max_levels=20))
        self.assertLessEqual(len(legal),20)
        self.assertEqual(legal[0],layers_at_least(p,p.min_structural_mm))

    def test_impossible_range_and_empty_mask(self):
        with self.assertRaises(ValueError):
            legal_layers(self.p,self.m,replace(self.d,max_height_mm=.5))
        with self.assertRaises(ValueError):
            quantize(np.zeros((2,2)),np.zeros((2,2),bool),np.zeros((2,2),bool),self.p,self.m,self.d)
        with self.assertRaises(ValueError):
            legal_layers(self.p,self.m,replace(self.d,max_levels=1,backing=Backing(enabled=True)))


if __name__ == '__main__':
    unittest.main()
