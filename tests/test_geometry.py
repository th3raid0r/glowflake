from dataclasses import replace
import unittest
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from glowflake.backing import footprint
from glowflake.manufacturing import clean_footprint, components, opening
from glowflake.primitives import make_grid, mask_for, snowflake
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

    def test_narrow_neck_and_islands_rejected(self):
        mask = np.zeros((100,100),bool)
        mask[10:40,10:40] = True
        mask[60:90,60:90] = True
        with self.assertRaisesRegex(ValueError,'islands'):
            clean_footprint(mask,.9,self.p,self.d,'test')
        mask[25:75,25:28] = True
        mask[73:76,25:75] = True
        self.assertEqual(components(mask),1)
        with self.assertRaises(ValueError):
            clean_footprint(mask,.9,self.p,self.d,'test')

    def test_small_tip_removed_and_opening_is_nested(self):
        mask = np.zeros((100,100),bool)
        mask[20:80,20:80] = True
        mask[18:20,49:51] = True
        cleaned, report = clean_footprint(mask,.9,self.p,self.d,'test')
        self.assertFalse(cleaned[18,49])
        self.assertGreater(report['changed_pixels'],0)
        upper = np.zeros_like(mask)
        upper[30:70,30:70] = True
        self.assertFalse(np.any(opening(upper,.45,.1) & ~opening(mask,.45,.1)))

    def test_grid_physical_scale_and_resource_guard(self):
        polygon = box(-10,-10,10,10)
        grid = make_grid(polygon,self.p,self.d)
        meta = grid.metadata()
        self.assertAlmostEqual(meta['origin_mm'][0]+.5*grid.pitch,grid.x[0])
        self.assertAlmostEqual(meta['origin_mm'][1]-.5*grid.pitch,grid.y[0])
        mask = mask_for(polygon,grid)
        self.assertTrue(mask[len(grid.y)//2,len(grid.x)//2])
        with self.assertRaisesRegex(ValueError,'max_pixels'):
            make_grid(polygon,self.p,replace(self.d,max_pixels=100))


if __name__ == '__main__':
    unittest.main()
