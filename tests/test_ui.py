from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from glowflake.profiles import Backing, Design, Material, Printer, from_dict
from glowflake.vector_io import read_vector, write_vector

try:
    from glowflake import ui
except ImportError as exc:
    if exc.name not in ('tkinter', '_tkinter'):
        raise
    ui = None


@unittest.skipIf(ui is None, 'Tkinter not installed')
class ExplorerTests(unittest.TestCase):
    material = Material('synthetic', 'Linear', 3, 'linear', 'illustrative')

    def fields(self, design):
        return {key: ui.field_text(getattr(design, key), choices) for key, _, _, choices in ui._FIELDS}

    def test_editing_preserves_profile_and_validates_fields(self):
        design = Design(backing=Backing(enabled=True), max_levels=4, branch_pairs=1, terminal_plates=False)
        fields = self.fields(design)
        self.assertEqual(ui.edited_design(design, fields), design)
        edited = ui.edited_design(design, {**fields, 'max_levels': '', 'terminal_plates': 'Seeded',
                                           'secondary_branches': 'Off', 'branch_pairs': '8'})
        self.assertEqual(edited.backing, design.backing)
        self.assertEqual((edited.max_levels, edited.terminal_plates, edited.secondary_branches, edited.branch_pairs),
                         (None, None, False, 8))
        for key, value in [('seed', 'abc'), ('max_levels', '0'), ('brightness_floor', '1'), ('diameter_mm', 'nan')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                ui.edited_design(design, {**fields, key: value})

    def test_edited_preview_exports_exact_vector_regions(self):
        printer = Printer()
        design = Design(branch_pairs=2, terminal_plates=True, max_levels=3)
        regions, image = ui.build_preview(printer, self.material, design, 64)
        self.assertTrue(image.startswith(b'P6\n64 64\n255\n'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'favorite'
            write_vector(path, regions, printer, self.material, design)
            restored, metadata = read_vector(path)
            self.assertEqual(from_dict(Design, metadata['configuration']['design']), design)
            self.assertEqual(restored.keys(), regions.keys())
            self.assertTrue(all(regions[n].equals(restored[n]) for n in regions))

    def test_stl_export_matches_preview_without_saving_a_relief_first(self):
        printer = Printer()
        design = Design(branch_pairs=2, max_levels=3)
        regions, _ = ui.build_preview(printer, self.material, design, 64)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'favorite.stl'
            ui.export_preview_stl(path, regions, printer, self.material, design)
            report_path = folder / 'favorite.stl.json'
            self.assertEqual(set(folder.iterdir()), {path, report_path})
            report = json.loads(report_path.read_text())
            self.assertEqual(report['stl_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertGreater(report['validation']['topology']['triangles'], 0)
            source = write_vector(folder / 'source', regions, printer, self.material, design)
            self.assertEqual(report['source']['svg_sha256'], source['svg_sha256'])
            self.assertEqual(report['levels'], source['levels'])
            with self.assertRaisesRegex(ValueError, 'already exists'):
                ui.export_preview_stl(path, regions, printer, self.material, design)

    def test_window_iteration_and_save(self):
        try:
            root = ui.tk.Tk()
        except ui.tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        root.withdraw()

        def settle():
            deadline = time.monotonic() + 20
            while editor.busy and time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
            self.assertFalse(editor.busy)

        with ThreadPoolExecutor(max_workers=1) as pool, tempfile.TemporaryDirectory() as tmp:
            editor = ui.Explorer(root, pool, Printer(), self.material, Design(max_levels=3))
            settle()
            self.assertIsNotNone(editor.image, editor.status.get())
            with patch.object(ui, 'randbits', return_value=7):
                editor.roll()
            editor.fields['seed'].set('15')  # Edited while seed 7 is still rendering.
            settle()
            self.assertEqual(editor.shown.seed, 7)
            self.assertTrue(editor.save_button.instate(['disabled']))
            self.assertTrue(editor.stl_button.instate(['disabled']))
            editor.fields['seed'].set('7')
            self.assertFalse(editor.save_button.instate(['disabled']))
            self.assertFalse(editor.stl_button.instate(['disabled']))
            mesh = Path(tmp)/'favorite.stl'
            with patch.object(ui.filedialog, 'asksaveasfilename', return_value=str(mesh)):
                editor.stl_button.invoke()
            settle()
            self.assertTrue(mesh.is_file(), editor.status.get())
            path = Path(tmp)/'favorite'
            with patch.object(ui.filedialog, 'asksaveasfilename', return_value=str(path)):
                editor.save()
            settle()
            self.assertEqual(read_vector(path)[1]['configuration']['design']['seed'], 7)
