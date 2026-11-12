from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from glowflake.gif_io import decode_layers, digest, encode_layers, read_intermediate, write_intermediate
from glowflake.primitives import Grid
from glowflake.profiles import Design, Material, Printer, config_dict


class GifContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)/'relief'
        p = Printer()
        m = Material('synthetic','Synthetic',3,'linear','illustrative')
        self.config = config_dict(p,m,Design())
        self.layers = np.zeros((12,15),np.int32)
        self.layers[2:10,2:7] = 6
        self.layers[3:9,7:12] = 9
        grid = Grid(np.arange(15)*.05,np.arange(12)*-.05,.05)
        write_intermediate(self.out,self.layers,{'configuration':self.config,'grid':grid.metadata()})

    def edit_meta(self, mutate, gif_changed=False):
        path = self.out/'relief.json'
        meta = json.loads(path.read_text())
        mutate(meta)
        if gif_changed:
            meta['gif_sha256'] = hashlib.sha256((self.out/'relief.gif').read_bytes()).hexdigest()
        meta['metadata_sha256'] = digest({k:v for k,v in meta.items() if k != 'metadata_sha256'})
        path.write_text(json.dumps(meta))

    def test_exact_index_and_height_round_trip(self):
        indices, meta = read_intermediate(self.out)
        np.testing.assert_array_equal(decode_layers(indices,meta),self.layers)
        self.assertEqual(set(np.unique(indices)),{0,1,2})
        with Image.open(self.out/'relief.gif') as image:
            self.assertEqual(image.n_frames,1)
            self.assertEqual(image.mode,'P')
            self.assertEqual(image.info['transparency'],0)

    def test_changed_configuration_rejected(self):
        config = dict(self.config,design=dict(self.config['design'],seed=7))
        with self.assertRaisesRegex(ValueError,'Configuration changed'):
            read_intermediate(self.out,expected_configuration=config)

    def test_checksum_changes_detected(self):
        path = self.out/'relief.gif'
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            read_intermediate(self.out)

    def test_missing_mapping_rejected(self):
        self.edit_meta(lambda m:m['levels'].pop())
        with self.assertRaises(ValueError):
            read_intermediate(self.out)

    def test_illegal_height_rejected(self):
        self.edit_meta(lambda m:m['levels'][1].update(height_mm=.81))
        with self.assertRaisesRegex(ValueError,'height'):
            read_intermediate(self.out)

    def test_dimensions_rejected(self):
        self.edit_meta(lambda m:m['grid'].update(width=16))
        with self.assertRaisesRegex(ValueError,'dimensions'):
            read_intermediate(self.out)

    def test_palette_reordering_rejected_even_with_new_file_hash(self):
        path = self.out/'relief.gif'
        with Image.open(path) as im:
            image = im.copy()
        palette = image.getpalette()
        palette[3:6],palette[6:9] = palette[6:9],palette[3:6]
        image.putpalette(palette)
        image.save(path,optimize=False,transparency=0)
        self.edit_meta(lambda m:None,True)
        with self.assertRaisesRegex(ValueError,'palette'):
            read_intermediate(self.out)

    def test_wrong_transparency_rejected(self):
        path = self.out/'relief.gif'
        with Image.open(path) as im:
            image = im.copy()
        image.save(path,optimize=False,transparency=1)
        self.edit_meta(lambda m:None,True)
        with self.assertRaisesRegex(ValueError,'transparency'):
            read_intermediate(self.out)

    def test_multiple_frames_rejected(self):
        path = self.out/'relief.gif'
        with Image.open(path) as im:
            image = im.copy()
        second = image.copy()
        second.putpixel((5,5),2)
        image.save(path,save_all=True,append_images=[second],optimize=False,transparency=0)
        self.edit_meta(lambda m:None,True)
        with self.assertRaisesRegex(ValueError,'single-frame'):
            read_intermediate(self.out)

    def test_no_overwrite(self):
        with self.assertRaisesRegex(ValueError,'already exists'):
            write_intermediate(self.out,self.layers,{'configuration':self.config,'grid':{}})

    def test_fractional_negative_empty_and_excess_levels_rejected(self):
        m = Material('test','Test',3,'linear','illustrative')
        for array in (np.array([[0.,6.5]]), np.array([[0,-1,6]]), np.zeros((3,3),dtype=int),
                      np.arange(257,dtype=int).reshape(1,257), np.array([0,6])):
            with self.assertRaises(ValueError):
                encode_layers(array,Printer(),m)


if __name__ == '__main__':
    unittest.main()
