# Glowflake

A Python CLI for deterministic, physically scaled snowflake reliefs. Generate and inspect an authoritative **single-frame indexed GIF plus JSON height table**, then export a verified **binary STL in millimeters** from that saved pair.

Version 0.2.0 adds shared-contour terrace meshing, strict STL readback, GIF-to-STL surface agreement, and pre-preview topology screening to the profile/response core, faceted snowflake generator, shrink-wrap backing, and quantization from [the design plan](docs/design-plan.md). Source, tests, synthetic profiles, six archived previews, and reproducible backend/export benchmarks are included.

## Run

Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .

glowflake preview snowflake \
  --filament profiles/illustrative-log.toml \
  --printer profiles/ad5m-ruby-04.toml \
  --seed 42 --diameter-mm 100 \
  --output runs/flake-42

glowflake inspect runs/flake-42

# After inspecting relief.gif and its height scale:
glowflake mesh --relief runs/flake-42/relief.gif \
  --metadata runs/flake-42/relief.json \
  --output runs/flake-42/snowflake.stl
```

From the project directory, `python -m glowflake` is equivalent to `glowflake`. Preview directories must be new; meshing requires unused STL and sidecar filenames. Commands return exit code 2 for invalid profiles, geometry, intermediate files, or export failures. Meshing requires Shapely ≥2.1 with GEOS ≥3.12; current Shapely wheels provide the required backend.

For faster iterations:

```bash
glowflake preview snowflake --seed 42 \
  --filament profiles/illustrative-log.toml \
  --pitch-mm 0.1 --output runs/flake-42-fast
```

For a backed version:

```bash
glowflake preview snowflake --seed 42 \
  --filament profiles/illustrative-log.toml \
  --backing --backing-thickness-mm 0.44 \
  --backing-wrap-radius-mm 3 --backing-margin-mm 0.6 \
  --output runs/flake-42-backed
```

Use `--design profiles/design.toml` for design and backing settings. CLI overrides take precedence. Boolean controls include `--no-backing` and `--no-backing-fill-holes`. `--json` produces script-readable output for `preview`, `inspect`, and `mesh`. `inspect --filament PATH --printer PATH` additionally requires the stored profiles to match those files exactly.

## Filament input

The two supplied material profiles are **synthetic software fixtures**. Their 3 mm saturation thickness and logarithmic curvature of 8 were chosen for comparison and are not measurements or estimates of any actual filament. There is no automatically selected material: `--filament` is required.

Copy a profile, enter a material label and your approximate useful thickness, choose `linear` or `logarithmic`, and set `calibration_status = "estimated"`. Curvature is nonnegative; zero gives the linear limit. Record any known charging/viewing conditions under `[reference]`, and slicer settings under `[print_settings]`. If reference layer heights or extrusion width are provided, the generator rejects a mismatched printer profile.

A `measured` model accepts `samples = [[0.0, 0.0], ...]`, ending at `[glow_saturation_mm, 1.0]`. Heights must strictly increase and brightness must be nondecreasing. Nonmonotone data is rejected for review. `inverse()` chooses the earliest height on a brightness plateau.

The physical height ceiling (`max_height_mm`) is a design setting independent of material saturation. The printer uses a single global layer schedule: 0.20 mm first layer, then 0.12 mm layers by default. The 0.80 mm structural floor is six layers. The optional 0.44 mm backing is three layers; relief layers continue the same schedule. These settings are starting assumptions to match to the slicer.

## What the intermediate means

Each output directory contains:

| File | Meaning |
| --- | --- |
| `relief.gif` | Authoritative, static indexed height map; index 0 is transparent absent material |
| `relief.json` | Physical grid, exact index/layer/height/brightness mappings, complete configuration, hashes, feature corrections, clipping, dependency versions, and timing breakdown |

Pixel cells have finite area. The upper-left cell corner is the grid origin; columns advance +X and rows advance −Y. Each index describes a solid column extending from the bed to its mapped top elevation. Membership is sampled at cell centers. Stored indices are neither dithered nor antialiased. Palette brightness encodes height relative to `max_height_mm`; predicted perceived glow is a separate metadata value.

The writer stages both files, reopens them, checks every pixel index, and installs the directory only after validation. The reader verifies the schema, GIF and metadata SHA-256 checksums, configuration hash, single frame, transparency, palette, dimensions, exact mapping coverage, legal layers, material response, and bed fit. Checksums detect accidental changes; they are not an authenticity signature. Changing the material, printer, or backing requires a new preview.

GIFs can represent up to 255 solid levels. If the legal range exceeds that capacity, the generator requires an explicit `--max-levels N`. That option chooses representatives across perceived brightness, reserving a level for enabled backing. Every resulting level remains on the printer's layer schedule.

## STL export

```bash
glowflake mesh --relief runs/flake-42 --output runs/flake-42/snowflake.stl --json
```

`--relief` accepts a directory or a GIF path. Metadata defaults to the GIF's sibling JSON; `--metadata` selects it explicitly. Export never reruns the primitive, changes material/backing settings, remaps palette brightness, or repairs the frozen relief.

The mesher extracts a shared polygon arrangement directly from finite pixel-cell boundaries. It removes only exactly collinear runs with identical neighboring levels, preserving holes and every terrace junction. Constrained Delaunay triangulation forms the roofs and flat bottom; conforming walls connect differing heights with no internal faces. A large flat rectangle still uses 12 triangles, independent of its pixel count. No voxel cubes, marching cubes, per-pixel top triangulation, or independent contour smoothing are used.

Both the in-memory mesh and reopened binary STL must pass:

- One closed, connected shell, two oppositely directed faces per edge, single-fan vertex links, nondegenerate faces, finite coordinates, outward winding, and positive volume.
- Exact oriented surface coverage of every terrace, the bottom, and every wall against the saved map's contours. This certifies the supported 2.5D relief against self-intersections; it is not a generic arbitrary-STL repair/intersection engine.
- Mapped Z levels, bed/height limits, volume agreement, and the stored 60-degree footprint-symmetry allowance.
- Float32 coordinate readback with bounded precision loss, no collapsed vertices/levels, and no contour changes beyond the declared tolerance. XY contours have **zero approximation error before serialization**.

`name.stl.json` accompanies `name.stl`. It records source hashes, the original configuration/grid/height table, STL hash, dependencies, validation evidence, precision bounds, timings, and required print settings. Import the STL in **millimeters**, flat at Z=0, and use **solid fill and the recorded global layer schedule**. STL itself cannot encode those settings.

Both files are staged and checked before exclusive installation; existing files and symlinks are never overwritten. Installing two files is not a filesystem transaction: if the STL installs but the report cannot, the command reports failure and leaves the STL destination untouched. Retry with a new filename. Validation/write failures before installation leave neither output.

The resource limits are 500,000 compressed contour segments and 2,000,000 triangles. Detailed exact contours can still produce large STLs; a coarser or reduced-level **new preview** is the explicit way to reduce complexity. There is no hidden simplification fallback. See [STL validation and performance](docs/stl-validation.md).

The archived v0.1 `examples/validated/seed-93-log` contains four diagonal-only terrace contacts and is deliberately rejected. Regenerate and inspect it with v0.2: bounded pre-preview pruning removes these contacts without changing the archived GIF. Disconnected solids or contacts that require changing structural/backing floors are rejected, not repaired during export.

## Geometry and feature checks

The generator constructs one tapered branch motif with mirrored side branches, optional secondary branches and terminal plates, then repeats it six times. Polygon union happens before sampling. Branch tips and ridge crests have finite widths. Seeded variation is shared across all six arms. Analytic rotational symmetry is checked before rasterization; the occupied raster is checked against a 60-degree rotation with a 2.5-pixel boundary allowance.

Backing uses polygon closing, containment of the original silhouette, an explicit enclosed-hole policy, and a separate outward margin. Closing can itself bridge narrow holes or concavities; disabling hole filling preserves holes that survive closing. The backing and the relief contribute to the same total-thickness optical response. Its footprint and actual layer count appear in the saved map.

Before the map is frozen:

- Raster disk openings remove thin footprint appendages and screen narrow necks; closings fill gaps below the configured threshold. Disconnected islands and point-only contacts are rejected.
- Footprint corrections have both area and displacement budgets. Defaults are 6% changed area and 0.60 mm displacement. The smaller 0.05 mm contour tolerance remains the later contour-approximation budget.
- Nested openings at the extrusion width lower thin raised features while preserving the structural/backing floor. Openings alternate with minimal monotone lowering of diagonal-only upper-terrace contacts until both screens are stable. Topology corrections, passes, and final per-threshold changes are reported; all removal shares the 15% budget for relief volume above its floor.
- Clipping against legal optical floors/ceilings is recorded as pixel counts, area, and fractions. Final brightness errors include feature corrections.

These are sampling-based manufacturing screens. Slicer toolpath inspection and physical prints will establish which widths and thresholds are reliable for the actual material and printer. Upper terraces may have multiple supported components; the full solid footprint must remain connected.

## Performance and reproducibility

The default 100 mm output is approximately 2043 × 2043 pixels. Field evaluation works within each facet's bounding box; upper-feature checks crop to occupied regions. The default resource guard is 16 million pixels, checked before allocation; `--max-pixels` provides an explicit override. The reader has a separate 64-million-pixel guard.

The included benchmark uses fresh subprocesses for separate peak-memory measurements. On this execution host, default 0.05 mm previews took about 7–9 seconds and 263–269 MiB peak RSS. A 0.1 mm preview took about 1.8 seconds and 105 MiB. See [the validation record](docs/validation.md) and `examples/validated/benchmark-summary.json` for exact results. Runtime depends on the machine and morphology.

Raster pitch also contributes to minimum tip and crest sampling allowances, so changing pitch deliberately refreshes the primitive and its configuration hash. Material-only comparisons use the same pitch and target field. The same seed/configuration/dependency stack reproduces the same GIF; metadata includes runtime measurements and therefore is not byte-identical across runs. Versions of Python, NumPy, Pillow, SciPy, Shapely, and GEOS are recorded in each output.

## Validate and reproduce examples

```bash
python -m unittest discover -s tests -v
python scripts/validate_examples.py --output runs/validation
python scripts/render_overview.py --input runs/validation --output runs/overview.png
python scripts/validate_mesh_examples.py --output runs/mesh-validation
```

All 153 tests pass on the recorded STL validation stack, including with Python warnings treated as errors. The suite covers curves and inversion, legal layers and clipping, backing contribution and hole policy, exact GIF round trips, corrupted mappings/palettes/frames, profile changes, seeded symmetry, physical scale, narrow necks, bed fit, and deterministic end-to-end generation. STL regressions include terrace junctions, shared bottom/wall segmentation, through holes, point contacts, vertex links, float32 collapse, incorrect normals/winding, surface agreement, no-overwrite behavior, concurrent output creation, and backed/unbacked preview-to-STL runs. The example export script expects the archived seed-93 rejection and also requires a regenerated seed 93 to export successfully.

## Module boundaries

| Module | Responsibility |
| --- | --- |
| `profiles` | Strict TOML/dataclass configuration and validation |
| `response` | Effective brightness curves and inverses |
| `primitives` | Analytic facets, seeded motif, physical sampling grid |
| `backing` | Polygon closing, hole policy, containment, margin |
| `quantize` | Legal layer schedule and nearest-brightness selection |
| `manufacturing` | Bounded footprint and upper-feature corrections |
| `gif_io` | Versioned, checked intermediate read/write and layer decoding |
| `pipeline` | Ordered generation and validation |
| `mesh` | Shared cell contours, conforming terraces, staged export/report |
| `stl` | Indexed topology checks and strict binary STL read/write |
| `validate` | Oriented relief surface agreement, precision, bounds, symmetry |
| `cli` | Noninteractive preview, inspection, and saved-relief meshing |

Remaining validation is inspection in the user's slicer and representative physical prints. A stepped calibration coupon through the same GIF-first pipeline remains an optional follow-up. The backend comparison and its limitations are documented in [STL validation](docs/stl-validation.md); STL generation remains the final stage, never a hidden part of `preview`.

## References

- [Pillow GIF format behavior](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif)
- [Shapely coordinate predicates](https://shapely.readthedocs.io/en/stable/reference/shapely.contains_xy.html)
- [Flashforge Adventurer 5M specifications](https://www.flashforge.com/products/adventurer-5m-3d-printer)
