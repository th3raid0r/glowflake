"""Small Tk desktop editor for exploring designs before freezing a vector relief."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from secrets import randbits
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import filedialog, ttk

from .preview_image import render_ppm
from .profiles import Material, read_profile
from .vector_geometry import generate
from .vector_io import write_vector


# None means use the seed (motif choices) or the full layer schedule (max_levels).
_FIELDS = (
    ('seed', 'Seed', int, None),
    ('branch_pairs', 'Branch pairs per arm', int, ('Seeded', *map(str, range(1, 9)))),
    ('secondary_branches', 'Secondary twigs', bool, ('Seeded', 'On', 'Off')),
    ('terminal_plates', 'Tip plates', bool, ('Seeded', 'On', 'Off')),
    ('diameter_mm', 'Diameter (mm)', float, None),
    ('max_height_mm', 'Height limit (mm)', float, None),
    ('max_levels', 'Level limit (blank = all)', int, None),
    ('brightness_floor', 'Brightness floor (0–1)', float, None),
    ('brightness_peak', 'Brightness peak (0–1)', float, None),
)


def field_text(value, choices):
    if value is None:
        return 'Seeded' if choices else ''
    if isinstance(value, bool):
        return 'On' if value else 'Off'
    return str(value)


def edited_design(base, values):
    overrides = {}
    for key, label, kind, choices in _FIELDS:
        text = values[key].strip()
        if choices and text not in choices:
            raise ValueError(f'{label}: choose one of {", ".join(choices)}')
        if (choices and text == 'Seeded') or (key == 'max_levels' and not text):
            value = None
        elif kind is bool:
            value = text == 'On'
        else:
            try:
                value = kind(text)
            except ValueError as exc:
                raise ValueError(f'{label}: enter {"a whole number" if kind is int else "a number"}') from exc
        overrides[key] = value
    return replace(base, **overrides)


def build_preview(printer, material, design, size):
    regions = generate(printer, material, design)
    return regions, render_ppm(regions, printer, design, size)


def export_preview_stl(output, regions, printer, material, design):
    from .vector_mesh import export_vector_stl

    # Use the same verified height table and SVG hash as a saved relief,
    # without requiring the user to keep an intermediate directory.
    with TemporaryDirectory() as tmp:
        metadata = write_vector(Path(tmp) / 'relief', regions, printer, material, design)
    return export_vector_stl(regions, metadata, output)


class Explorer:
    def __init__(self, root, pool, printer, material, design):
        self.root, self.pool = root, pool
        self.printer, self.material, self.base = printer, material, design
        self.shown = self.regions = self.image = None
        self.busy = False
        self.fields = {}
        self.status = tk.StringVar()
        root.title('Glowflake · Snowflake explorer')
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill='both', expand=True)
        form = ttk.Frame(frame, padding=(0, 0, 16, 0))
        form.grid(row=0, column=0, sticky='nw')
        ttk.Label(form, text='Snowflake design', font='TkHeadingFont').grid(
            row=0, column=0, columnspan=2, sticky='w', pady=(0, 8))
        for row, (key, label, _, choices) in enumerate(_FIELDS, 1):
            var = tk.StringVar(value=field_text(getattr(design, key), choices))
            self.fields[key] = var
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=(0, 8), pady=3)
            if choices:
                widget = ttk.Combobox(form, textvariable=var, values=choices, state='readonly', width=10)
            else:
                widget = ttk.Entry(form, textvariable=var, width=12)
            widget.grid(row=row, column=1, sticky='ew')
            var.trace_add('write', self.edited)

        actions = ttk.Frame(form)
        actions.grid(row=len(_FIELDS)+1, columnspan=2, sticky='w', pady=(14, 4))
        self.preview_button = ttk.Button(actions, text='Preview', command=self.preview)
        self.preview_button.pack(side='left')
        self.roll_button = ttk.Button(actions, text='Random seed', command=self.roll)
        self.roll_button.pack(side='left', padx=5)
        self.save_button = ttk.Button(form, text='Save relief…', command=self.save, state='disabled')
        self.save_button.grid(row=len(_FIELDS)+2, column=0, sticky='w', pady=4)
        self.stl_button = ttk.Button(form, text='Export STL…', command=self.export_stl, state='disabled')
        self.stl_button.grid(row=len(_FIELDS)+2, column=1, sticky='w', pady=4)
        ttk.Label(form, text=f'{printer.id}\n{material.name} ({material.calibration_status})',
                  wraplength=230).grid(row=len(_FIELDS)+3, columnspan=2, sticky='w', pady=10)

        self.size = max(240, min(640, root.winfo_screenwidth()-340, root.winfo_screenheight()-150))
        self.canvas = tk.Canvas(frame, width=self.size, height=self.size, bg='black', highlightthickness=0)
        self.canvas.grid(row=0, column=1)
        self.picture = self.canvas.create_image(0, 0, anchor='nw')
        ttk.Label(frame, textvariable=self.status, wraplength=self.size+200).grid(
            row=1, column=0, columnspan=2, sticky='w', pady=(10, 0))
        root.bind('<Return>', lambda event: self.preview())
        self.preview()

    def design(self):
        return edited_design(self.base, {k: var.get() for k, var in self.fields.items()})

    def matches_preview(self):
        try:
            return self.shown is not None and self.design() == self.shown
        except ValueError:
            return False

    def set_output_buttons(self, enabled):
        for button in (self.save_button, self.stl_button):
            button.configure(state='normal' if enabled else 'disabled')

    def edited(self, *_):
        if not self.busy:
            matches = self.matches_preview()
            self.set_output_buttons(matches)
            self.status.set(self.caption() if matches else 'Settings changed. Press Preview or Enter to apply.')

    def caption(self):
        return f'Seed {self.shown.seed} · {len(self.regions)} height levels · lighter = taller'

    def roll(self):
        self.fields['seed'].set(str(randbits(32)))
        self.preview()

    def run_job(self, message, work, done, *args):
        self.busy = True
        self.set_output_buttons(False)
        for button in (self.preview_button, self.roll_button):
            button.configure(state='disabled')
        self.status.set(message)
        future = self.pool.submit(work, *args)

        # Workers never touch Tk, including during window shutdown.
        def poll():
            if not future.done():
                self.root.after(60, poll)
                return
            self.busy = False
            self.preview_button.configure(state='normal')
            self.roll_button.configure(state='normal')
            try:
                done(future.result())
            except Exception as exc:
                suffix = f' Still showing seed {self.shown.seed}.' if self.shown is not None else ''
                self.status.set(f'{exc}.{suffix}' if suffix else str(exc))
            self.set_output_buttons(self.matches_preview())
        self.root.after(60, poll)

    def preview(self):
        if self.busy:
            return
        try:
            design = self.design()
        except ValueError as exc:
            self.status.set(str(exc))
            return

        def display(result):
            regions, ppm = result
            self.image = tk.PhotoImage(data=ppm, format='PPM')
            self.canvas.itemconfigure(self.picture, image=self.image)
            self.shown, self.regions = design, regions
            self.status.set(self.caption() if self.matches_preview() else
                            f'Showing seed {design.seed}. Press Preview to apply your edits.')

        self.run_job('Generating preview…', build_preview, display,
                     self.printer, self.material, design, self.size)

    def save(self):
        if self.busy or not self.matches_preview():
            return
        path = filedialog.asksaveasfilename(parent=self.root, title='Save relief in a NEW folder named…',
                                           initialfile=f'flake-{self.shown.seed}', confirmoverwrite=False)
        if path:
            self.run_job('Saving relief…', write_vector, lambda _: self.status.set(f'Saved SVG + JSON in {path}'),
                         Path(path), self.regions, self.printer, self.material, self.shown)

    def export_stl(self):
        if self.busy or not self.matches_preview():
            return
        path = filedialog.asksaveasfilename(parent=self.root, title='Export to a new STL file',
                                           initialfile=f'flake-{self.shown.seed}.stl', defaultextension='.stl',
                                           filetypes=[('STL mesh', '*.stl')], confirmoverwrite=False)
        if path:
            self.run_job('Building and verifying STL…', export_preview_stl,
                         lambda _: self.status.set(f'Exported {path} and its .stl.json report'),
                         Path(path), self.regions, self.printer, self.material, self.shown)


def launch(printer, filament_path, design):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError(f'Cannot open the Tk desktop window (check your display): {exc}') from exc
    root.withdraw()
    try:
        if not filament_path:
            filament_path = filedialog.askopenfilename(parent=root, title='Choose a filament profile',
                                                       filetypes=[('TOML profiles', '*.toml'), ('All files', '*')])
            if not filament_path:
                return
        material = read_profile(filament_path, Material)
        with ThreadPoolExecutor(max_workers=1) as pool:
            Explorer(root, pool, printer, material, design)
            root.deiconify()
            root.mainloop()
    finally:
        try:
            root.destroy()
        except tk.TclError:  # Window already closed by the user.
            pass
