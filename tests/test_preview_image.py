import unittest

import numpy as np
from shapely.geometry import MultiPolygon, box

from glowflake.preview_image import render_ppm
from glowflake.profiles import Design, Printer


class PreviewImageTests(unittest.TestCase):
    def test_layered_preview(self):
        # Offset, non-square footprint. One hole goes all the way through;
        # the other is only in the upper terrace and must reveal the base.
        base = box(10, 20, 28, 28).difference(box(11, 21, 13, 23))
        ring = box(15, 24, 21, 27).difference(box(17, 25, 19, 26))
        upper = MultiPolygon([ring, box(24, 21, 27, 23)])
        data = render_ppm({9: upper, 6: base}, Printer(), Design(), size=100)
        header = b'P6\n100 100\n255\n'
        self.assertIsInstance(data, bytes)
        self.assertTrue(data.startswith(header))
        pixels = np.frombuffer(data[len(header):], dtype=np.uint8).reshape(100, 100, 3)

        # 5 pixels/mm on both axes; top row is the physical +Y side.
        expected = np.zeros_like(pixels)
        expected[30:70, 5:95] = 68     # 0.80 mm on a 3 mm scale
        expected[55:65, 10:20] = 0
        expected[35:50, 30:60] = 99    # 1.16 mm
        expected[40:45, 40:50] = 68
        expected[55:65, 75:90] = 99
        np.testing.assert_array_equal(pixels, expected)

    def test_default_size_and_empty_preview(self):
        self.assertEqual(render_ppm({}, Printer(), Design()),
                         b'P6\n640 640\n255\n' + bytes(640 * 640 * 3))

    def test_size_must_be_positive_integer(self):
        for size in (0, -1, 4.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                render_ppm({}, Printer(), Design(), size)
