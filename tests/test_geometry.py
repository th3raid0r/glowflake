from dataclasses import replace
import unittest
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from glowflake.backing import footprint
from glowflake.primitives import snowflake
from glowflake.profiles import Backing, Design, Printer


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.p = Printer(raster_pitch_mm=.1)
        self.d = Design()

    def test_analytic_symmetry_and_determinism(self):
        first = snowflake(self.p,self.d)
        self.assertEqual(first.polygon.wkb, snowflake(self.p,self.d).polygon.wkb)
        self.assertNotEqual(first.polygon.wkb, snowflake(self.p,replace(self.d,seed=7)).polygon.wkb)
        for angle in (60,120,180):
            self.assertLess(first.polygon.symmetric_difference(affinity.rotate(first.polygon,angle,origin=(0,0))).area,1e-8)
        self.assertLessEqual(max(np.hypot(*p) for p in first.polygon.exterior.coords),50+1e-9)

    def test_backing_disabled_preserves_identity(self):
        poly = snowflake(self.p,self.d).polygon
        self.assertIs(footprint(poly,Backing(),.05),poly)

    def test_hole_policy(self):
        ring = Polygon([(0,0),(10,0),(10,10),(0,10)], holes=[[(3,3),(7,3),(7,7),(3,7)]])
        d = Backing(enabled=True,wrap_radius_mm=0,fill_holes=False)
        self.assertEqual(len(footprint(ring,d,.05).interiors),1)
        filled = footprint(ring,replace(d,fill_holes=True),.05)
        self.assertEqual(len(filled.interiors),0)
        self.assertTrue(filled.covers(ring))

    def test_wrapping_and_margin_are_separate(self):
        u = unary_union([box(0,0,2,10),box(4,0,6,10),box(0,0,6,2)])
        base = Backing(enabled=True,wrap_radius_mm=0,fill_holes=False)
        raw = footprint(u,base,.05)
        wrapped = footprint(u,replace(base,wrap_radius_mm=2),.05)
        margin = footprint(u,replace(base,margin_mm=1),.05)
        self.assertTrue(wrapped.covers(u))
        self.assertGreater(wrapped.area,raw.area)
        np.testing.assert_allclose(wrapped.bounds,u.bounds,atol=.05)
        np.testing.assert_allclose(margin.bounds,[-1,-1,7,11],atol=.05)


if __name__ == '__main__':
    unittest.main()
