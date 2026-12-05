# Glow snowflake CLI — proposed design

> **Historical record — raster workflow.** Commands, scripts, dependencies and results below describe the earlier GIF implementation, not the current SVG workflow. See the [README](../README.md) for current instructions.

Status: original planning draft, 7 November 2026. This records the intended design, requirements, and proposed defaults. **Implementation update:** v0.2.0 implements the separate saved-GIF-to-STL stage with a shared exact contour arrangement, conforming terrace triangulation, and binary STL readback certification. See [STL validation](stl-validation.md) for the backend comparison, benchmarks, and remaining slicer/print validation. Optional contour approximation and calibration coupons are not implemented.

## Goal and fixed requirements

Generate convincing, printable glow snowflakes with a Python command-line program. The optical response of each filament, the printer's usable dimensions, and clean geometry are first-class inputs. Render the quantized relief to GIF before generating any STL.

- Model solid glow materials with a configurable logarithmic response initially, and transparent sparkle materials with a response nearer linear, following the user's observations.
- Store the response curve and useful glow thickness separately for each filament. Do not invent measured values or reuse one material's calibration as another's.
- Default to the user's Flashforge Adventurer 5M with a 0.4 mm hardened/ruby nozzle. Treat this nozzle description as the user's configuration, not a claim about the factory-supplied nozzle.
- Constrain features and heights to the printing profile before previewing them.
- Favor connected, faceted snowflake geometry with controlled detail and a closed, manifold STL.
- Make the inspected GIF intermediate determine the exported relief, with an explicit index-to-height table.
- Use a static height-map GIF for inspection.
- Include an optional configurable shrink-wrap backing in the initial architecture and implementation; disable it by default.
- Start from the user's approximate filament thickness limits and curve behavior. Measured calibration provides an optional refinement.
- Provide a scriptable, noninteractive command-line interface.

## Proposed design

A single-material, freestanding, flat-backed snowflake cutout with a top relief, printed flat on the bed. Include a configurable shrink-wrap backing from the start, disabled by default. The silhouette, optional backing footprint, minimum structural thickness, and optical thickness are distinct concepts. Support a deterministic seed and physical diameter.

Separate primitive generation from relief processing. The snowflake primitive has a central hexagonal plate, six repeated branches, paired side branches, taper, and optional terminal plates. Variation comes from a small shared set of parameters, not independent surface noise.

## Optional shrink-wrap backing

Confirmed requirement: a configurable backing is available in the first version and defaults to off. Proposed interpretation of shrink-wrap: a thin sheet whose outline follows the snowflake, with adjustable filling of narrow concavities and gaps. The exact wrapping rule is a design proposal, not yet a user-specified algorithm.

Keep the backing in the shared relief pipeline so it appears in the inspected GIF, the optical calculation, and the final STL. Do not attach it only during export.

| Control | Meaning |
| --- | --- |
| `backing.enabled` | `false` by default |
| `backing.thickness_mm` | Requested sheet thickness; when enabled, round upward to a legal layer boundary and report the actual thickness |
| `backing.wrap_radius_mm` | Size of gaps and concavities that the wrapping operation can bridge; zero follows the original outline |
| `backing.margin_mm` | Additional outward margin around the wrapped outline; nonnegative |
| `backing.fill_holes` | Whether to fill enclosed holes; proposed enabled-mode default is `true`, independent of wrap radius |
| `backing.min_relief_layers` | Minimum number of layers the snowflake must rise above the backing |

One candidate construction is polygon morphological closing: offset the snowflake region outward by the wrap radius, then inward by the same radius. Preserve containment of the original snowflake, apply the chosen hole policy, then apply the separate outer margin. Use controlled polygon approximation and validate the result. Larger wrapping radii bridge broader concavities; this does not imply stretching a rectangular sheet across the build plate.

With backing disabled, output the original snowflake footprint with no surrounding material. With it enabled, use a flat bottom at Z=0, a uniform sheet thickness in backing-only regions, and the snowflake relief above it. The union must form one solid without internal faces, and bed-fit checks include the backing margin.

For a backing made from the same glow filament, its thickness contributes to brightness everywhere it is present. Backing-only regions therefore have a nonzero glow floor. Recompute total snowflake heights against the material response rather than adding backing thickness to an already calibrated model. Inside the snowflake, enforce both the normal structural minimum and a top surface at least `min_relief_layers` above the backing. If these constraints exceed a desired brightness, report the clipping.

Use one global layer schedule from the print bed: first-layer thickness is counted once. If the backing ends after `n_b` layers, a relief surface `m` layers above it lies at `h(n_b + m)`, not at `h(n_b) + h(m)`. All backing parameters and actual quantized thicknesses belong in the metadata.

## Filament response and quantization

Use an effective forward response `P(h)` mapping actual printed glow-material thickness in millimeters to normalized perceived brightness under a recorded reference condition. This deliberately includes material optics and perception in one empirically fitted response; do not apply a second automatic logarithm to an already perceptual curve.

Proposed profile fields:

- `id`, display name, manufacturer, color, and optional batch identifier.
- `glow_saturation_mm`: provisional interpretation of the user's maximum glow value in mm — thickness beyond which extra material yields little useful additional brightness.
- `model`: logarithmic, linear, or measured monotone lookup table.
- Model parameters or pairs of `(thickness_mm, perceived_brightness)`.
- Calibration status: illustrative, estimated, or measured.
- Reference charging source/duration, elapsed time after charging, viewing side, and ambient conditions when known.
- Associated printing settings, especially solid fill and layer height, because an air-filled thickness is not equivalent to a solid coupon.

The user has approximate thickness limits and curve behavior. Record the first supplied profiles as `estimated`, retaining their stated values without presenting them as measurements. Specific filament names, thickness limits, and curvature values have not yet been supplied in this conversation. Keep them configurable; do not invent branded defaults. A stepped coupon provides an optional way to refine the estimates.

Do not use `glow_saturation_mm` as a machine Z limit or as an unexamined structural maximum. Keep physical maximum thickness separate. The response model assumes a monotone response over the calibrated interval; a nonmonotone measurement must be flagged for review rather than silently rewritten.

For a normalized thickness `x = clamp(h / h_sat, 0, 1)`, one useful initial family is:

```text
P(h) = log1p(a * x) / log1p(a),  a > 0
P(h) = x,                       a = 0
```

Larger `a` gives more rapid initial gain and stronger diminishing returns. The linear case supplies the starting sparkle model; measured data can override either family. This is a design approximation based on the user's observations, not a universal material law.

The primitive supplies a silhouette mask and desired relative brightness `b(x, y)`. Convert brightness to printable height using the selected material. For constant layer height, represent the available surface elevations as integer layer counts:

```text
h(0) = 0
h(n) = first_layer_mm + (n - 1) * layer_height_mm, n >= 1
chosen_n = argmin over legal n of abs(P(h(n)) - target_brightness)
```

The legal set enforces minimum structural thickness, maximum physical height, and any requested limit on distinct levels. Break equal-error ties toward the smaller legal thickness. Comparing brightness errors directly avoids rounding to a physically nearby layer that is perceptually farther away.

Count the entire solid glow-material thickness, including the structural floor and any enabled backing, when evaluating `P`. Pixels inside the snowflake mask cannot disappear simply because the requested brightness is below the printable minimum. Clamp to the applicable structural and backing-relief minimum and report the affected area and brightness error. Likewise report upper saturation. Backing-only pixels have the fixed quantized sheet thickness. A transparent outside pixel is explicitly absent material, not a very dim solid pixel.

## Printer and manufacturing profile

Separate the nozzle bore from extrusion width, Z-layer thickness, raster resolution, and structural feature width. Do not snap all XY coordinates to multiples of 0.4 mm.

| Parameter | Proposed default | Status |
| --- | --- | --- |
| Printer | Flashforge Adventurer 5M | User requirement |
| Nozzle diameter | 0.4 mm | User requirement |
| Nozzle description | Hardened/ruby | User configuration |
| Build envelope | 220 × 220 × 220 mm | Manufacturer specification |
| Extrusion width | 0.45 mm | Starting assumption; match actual slicer profile |
| First layer | 0.20 mm | Starting assumption |
| Subsequent layer height | 0.12 mm | Starting assumption |
| Minimum structural thickness | 0.80 mm | Starting assumption; six layers with the above schedule |
| Minimum load-bearing branch width | 0.90 mm | Starting assumption; nominally two extrusion widths |
| Minimum gap | 0.45 mm | Starting assumption; requires a print test |
| Raster pitch | 0.05 mm/pixel | Internal sampling choice, not claimed printer accuracy |
| Maximum contour displacement | 0.05 mm | Initial simplification budget; must preserve topology |
| Snowflake diameter | 100 mm | Example/default candidate, freely configurable |

Validate bed fit including any configured backing and margin. Check narrow connections, tiny islands, holes, backing-only webs, and upper-layer features against the profile. Distinguish a load-bearing freestanding branch from a raised feature supported by a backing sheet, while enforcing printable extrusion widths in both cases. Apply bounded, reported widening or pruning before producing the GIF, or reject a design that would change too much. The physical outline should not acquire long unsupported or unprintable tips through mere mathematical tapering.

An STL describes geometry and cannot encode slicer line width, infill, or layer settings. Emit the required print settings alongside it and verify representative outputs in the user's slicer during development. Matching slice settings and solid fill are part of reproducing the optical calibration.

## The GIF contract

Use a single-frame indexed `relief.gif` as the authoritative static height map, accompanied by `relief.json`. The user will inspect this map before STL conversion. The map contains the complete printable relief, including any enabled backing.

The authoritative GIF uses a fixed palette, no dithering, no antialiasing of stored indices, and no palette optimization. Reserve index 0 for transparent outside material; up to 255 remaining indices identify solid height levels. Index identity, height in mm, and displayed color are separate. Use height-ordered grayscale for the static height-map view and provide the index-to-mm scale through the metadata and `inspect` command. Geometry comes from the explicit lookup table, never from RGB intensity or display gamma. Predicted perceived brightness is recorded separately so it cannot be confused with physical elevation.

Metadata records:

- Schema version, pixel dimensions, millimeters per pixel, origin, axis directions, and the pixel-cell boundary convention.
- Every used index's exact layer count, thickness, and predicted normalized brightness.
- The complete relevant printer and material settings, seed, generator version, and curve parameters.
- Backing configuration and actual layer thickness, plus rules for its footprint and the minimum raised relief.
- A hash of the GIF and relevant configuration, plus requested dimension and geometry tolerances.
- Any clipping, discarded detail, or estimated calibration assumptions.

Save, reopen, and check palette/index preservation before accepting the intermediate. Reject missing mappings, unexpected frame counts, invalid transparency, and mismatched dimensions. Never silently requantize if the requested range exceeds GIF's index capacity; require an explicit reduced-level choice and create a new preview.

A changed material, printer, or backing configuration requires a refreshed quantization and preview rather than a hidden remap during meshing.

## Clean geometry construction

1. Build an analytic branch graph and faceted 2D regions. Construct one branch motif, mirror its details, and repeat it six times. Union overlaps in 2D before sampling. If enabled, construct the shrink-wrap backing footprint from that geometry. Keep snowflake and backing masks distinct from the optical field.
2. Evaluate the desired brightness field on a physical grid. Apply the material mapping to total thickness, the optional backing floor and minimum raised relief, legal layer quantization, and manufacturing checks. Freeze and serialize the complete result to the static GIF and metadata.
3. Read the saved intermediate for meshing. Extract nested occupied regions at its used height thresholds. A threshold region contains all pixels at or above that height, so upper regions stay within the footprint below them.
4. Construct a consistent polygon arrangement for those regions; simplify with a bounded physical error and preserve holes, narrow connections, nesting, and common boundaries. Avoid independently smoothing levels into crossings or overhangs. Validate the resulting contours against the saved map.
5. Form the stepped solid using robust polygon extrusion and boolean union, or a conforming terrace triangulation with shared boundary segmentation. Benchmark these alternatives before selecting the backend. Emit only the external surface, with a flat bottom and side walls; remove internal coincident faces.
6. Check manifoldness, winding, finite coordinates, positive volume, self-intersections, connected components, thickness limits, and physical bounds before writing binary STL coordinates in millimeters. Record the unit convention because STL does not specify it.

The mesh must follow the GIF's elevations; XY contour approximation is permitted only within the declared tolerance. If approximation changes topology or exceeds the visual/physical error budget, retain more contour detail or fail. Do not hide a changed silhouette behind a mesh-repair operation.

Avoid one cube per pixel, default marching-cubes conversion of this 2.5D relief, triangle-per-pixel surfaces, and unrestricted subdivision. Triangle count should track contour complexity and relief levels rather than image area. Sixfold symmetry is exact in the analytic primitive and checked within sampling tolerance in the raster and final mesh.

## CLI and internal boundaries

Proposed command interface:

```bash
glowflake preview snowflake --seed 42 --diameter-mm 100 \
  --filament solid-green.toml --printer ad5m-ruby-04.toml \
  --output flake-0042/

glowflake mesh --relief flake-0042/relief.gif \
  --metadata flake-0042/relief.json --output flake-0042/snowflake.stl

glowflake inspect flake-0042/
glowflake calibration --filament solid-green.toml --output coupon/
```

`preview` stops after rendering and validation; `mesh` consumes that saved result. Both commands support noninteractive scripted execution. Successfully write and verify the GIF before generating the mesh.

Use TOML for user-maintained profiles and JSON for generated metadata. Put the early backing controls in a `[backing]` section of the design configuration, with `enabled = false` by default. Expose enabling/disabling and physical parameters through CLI overrides as well. Begin with Python, NumPy for fields, and Pillow for GIFs. Choose a polygon/solid backend after a small spike with narrow branches, holes, wrapped backing outlines, and stepped terraces. Keep its API behind a meshing module so primitive generation and calibration do not depend on a mesh library's data model.

Suggested modules: `profiles`, `response`, `primitives`, `backing`, `quantize`, `gif_io`, `manufacturing`, `mesh`, `validate`, and `cli`. Version the intermediate schema and record dependency versions needed for reproducibility. Do not promise byte-identical output across different backend versions.

## Implementation order and acceptance criteria

1. **Profile and response core.** Validate units and curves and accept the user's approximate material profiles as estimates. Establish legal layer heights and the static GIF schema.
2. **Snowflake, backing, and intermediate.** Produce a small set of visibly distinct, deterministic snowflakes, with backing disabled and enabled, plus material-dependent static height maps and printable-feature reports. Verify material changes alter heights for a common target brightness field and the backing contribution appears in both heights and predicted glow.
3. **Mesher prototype.** Compare contour-based constructions on representative and pathological inputs, including wrapped backing footprints. Select the simplest backend that meets geometry, error, and dependency constraints.
4. **End-to-end validation.** Read STL back, compare reconstructed heights to the GIF within the defined tolerances, and inspect in the chosen slicer. Print representative backed and unbacked snowflakes when ready. Offer a stepped coupon through the same GIF-first pipeline as an optional way to refine the existing estimates.

Meaningful automated tests cover curve inversion/monotonicity, legal-layer selection and clipping, exact GIF index round trips, physical scale, seeded symmetry, holes and narrow-neck topology, mesh closure/self-intersections, and GIF-to-STL height agreement. Backing cases verify that disabled means no added geometry, enabled footprints contain the snowflake, wrap and margin have separate effects, hole policy is obeyed, the first layer is counted once, and backing glow is included in the static map's associated prediction. Tests should include unsupported levels, empty masks, palette reordering, and changed profiles. A passed mesh check is not a substitute for the initial slicer and print validation.

## Confirmed choices and remaining inputs

- Confirmed: freestanding flat-backed cutout with an optional configurable shrink-wrap backing, disabled by default and integrated early.
- Confirmed: inspect a static height-map GIF.
- Confirmed: start from the available approximate filament thickness limits and curve behavior.
- Needed to populate the first real material profiles: filament names or labels, approximate useful maximum thickness in mm, and the approximate response shape. A curvature parameter may remain user-adjustable.
- Proposed backing semantics: adjustable gap wrapping, outward margin, hole filling, sheet thickness, and minimum raised relief. Numerical enabled-mode settings remain configurable rather than being inferred from the nozzle diameter.

## References

- [Flashforge Adventurer 5M product specifications](https://www.flashforge.com/products/adventurer-5m-3d-printer): build volume and supported nozzle diameters.
- [Flashforge Adventurer 5M manual](https://en.fss.flashforge.com/10000/software/b7d33c3374d4ac67fac5a50e9328c567.pdf): nominal 0.4 mm nozzle and published layer-height range. The proposed 0.12/0.20 mm schedule and 0.45 mm extrusion width are project assumptions, not manufacturer presets.
- [Pillow GIF documentation](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif): palettes, transparency, and optimization behavior.
- [Kaitai STL format description](https://formats.kaitai.io/stl/): triangle storage and absence of a unit field.

The filament curve families and intended nozzle material come from the user's requirements. All numerical calibration values remain unset until supplied or measured.
