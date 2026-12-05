# Glowflake

Glowflake generates a physically scaled snowflake relief in two steps: **preview** freezes the design as `relief.svg` and `relief.json`; **mesh** exports a binary STL in millimeters from that saved pair. You can inspect the terraces before committing to a mesh. Preview does not create an STL.

## Try the saved example

From the repository root, with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
uv sync --locked
uv run --locked glowflake inspect examples/vector-seed-42
uv run --locked glowflake mesh --relief examples/vector-seed-42/relief.svg --output runs/vector-example.stl
```

`uv sync --locked` installs Glowflake and its locked dependencies into `.venv` and removes packages no longer needed. No activation is required. The checkout defaults to Python 3.13; the project supports Python 3.11 and newer. To choose a different interpreter, use `uv sync --locked --python /path/to/python`.

Open [the seed-42 SVG](examples/vector-seed-42/relief.svg) in a browser. Each path tagged `data-layer-count="6"`, for example, encloses material **at least six printer layers high**. Higher regions nest inside lower ones; holes and separate upper islands are allowed. Outside the footprint there is no material. The grayscale is for display: the companion JSON maps layer counts to heights and predicted brightness.

## Explore designs on the desktop

From the repository root:

```bash
uv run --locked glowflake ui --filament profiles/illustrative-log.toml
```

Omit `--filament` to pick a filament TOML in the window. The window uses Python’s Tkinter: no web server or extra Python package is needed. It needs a graphical session and a Python installation with working Tk support (on Debian/Ubuntu, `python3-tk` for the system interpreter). If using a different interpreter, pass the same `--python /path/to/python` to `uv run`. The other commands do not need Tk.

Click **Random seed** to try another motif without changing your other settings. To refine one, override the branch pairs, secondary twigs or tip plates, or change the diameter, height limit, number of levels and brightness range. **Seeded** leaves that choice to the generator. Press **Preview** or **Enter** to apply edits. The preview shows the generated terraces: black is empty and lighter material is taller, not necessarily brighter. Nothing is written while browsing.

Click **Export STL…** and choose a new `.stl` filename to export the displayed design directly. Glowflake writes a verified binary STL in millimeters and a `.stl.json` report beside it. Neither file is overwritten. You don’t have to save the SVG first. If you also want the source contours, **Save relief…** writes `relief.svg` and `relief.json` to a new folder.

To explore with other print or backing settings, pass `--printer` and/or `--design` TOML files at launch. A design TOML can also pin `branch_pairs` (1–8), `secondary_branches` and `terminal_plates` (booleans); omit them for the original seeded behavior.

## Generate a relief

```bash
uv run --locked glowflake preview snowflake --seed 42 --diameter-mm 100 \
  --filament profiles/illustrative-log.toml --printer profiles/ad5m-ruby-04.toml \
  --output runs/my-vector-flake

uv run --locked glowflake inspect runs/my-vector-flake/relief.svg
uv run --locked glowflake mesh --relief runs/my-vector-flake --output runs/my-vector-flake/snowflake.stl
```

SVG is the only supported intermediate; no format flag is needed. Existing SVG/JSON pairs still work. GIF inputs are no longer accepted: regenerate them from the original seed and profiles. Both `inspect` and `mesh --relief` accept the SVG or its directory and use the sibling JSON by default. These commands read Glowflake-generated pairs, not arbitrary SVG illustrations. Keep the two files together and unedited. Choose a **new directory** for each preview and unused filenames for the STL and its `.stl.json` report. `--json` provides machine-readable output on all three commands.

The generator cuts analytic facets at printable brightness transitions rather than tracing an image. Width and gap corrections operate on polygons; coordinates are snapped to a fine lattice before the SVG is frozen. Changing the material, printer, design or backing requires a new preview. Meshing uses the saved contours and height table, not a regenerated primitive. The exporter reopens the binary STL and checks topology, terrace coverage, heights and volume against the source. The `.stl.json` sidecar records the source SVG and STL hashes, layer table, print settings and validation results.

## Filament, backing and print settings

The supplied linear and logarithmic filament profiles are **synthetic software fixtures**, not measurements or estimates of real filament. `--filament` is required. For an estimate, copy a profile, set the material label and useful thickness, choose `linear` or `logarithmic`, and set `calibration_status = "estimated"`. A `measured` model accepts increasing thickness and nondecreasing brightness samples from `[0.0, 0.0]` to `[glow_saturation_mm, 1.0]`. Record known charging/viewing conditions under `[reference]` and slicer settings under `[print_settings]`.

`max_height_mm` is a design ceiling independent of filament saturation. With the supplied printer profile, the first layer is 0.20 mm and subsequent layers are 0.12 mm. The 0.80 mm structural floor is six layers; the optional 0.44 mm backing is three. To add a backing, include `--backing --backing-thickness-mm 0.44 --backing-wrap-radius-mm 3 --backing-margin-mm 0.6` in a new preview. `--design profiles/design.toml` loads design and backing settings; CLI overrides take precedence.

Import the STL in **millimeters**, flat at Z=0. Use solid fill and the recorded global layer schedule. Software validation does not establish printability: inspect the toolpaths for thin features and verify brightness on a physical print.

## Validate and reproduce

```bash
make ci
make validate-examples OUTPUT=runs/vector-validation
```

`make init` and `make deps-sync` both sync from `uv.lock`. Use `make reinit` if `.venv` needs to be rebuilt and `make help` for commands to add, remove, or deliberately upgrade dependencies. To use a non-default interpreter for Make targets, set `UV_PYTHON` to its path.

The validation script inspects and exports the shipped SVG, generates a fresh default preview, and inspects and exports that directory. It checks the installed reports, file hashes and height tables. Use a new output directory each time; it does not update the shipped example.

The [original design plan](docs/design-plan.md), [preview validation](docs/validation.md), and [STL validation and backend comparison](docs/stl-validation.md) are historical records. Raster previews, the overview image and benchmark reports under `examples/` are archives, not current inputs or performance claims. To revisit an old design, generate a new SVG from its seed and profiles rather than converting its image.
