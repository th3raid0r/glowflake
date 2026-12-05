# STL implementation and validation

> **Historical record — raster workflow.** Commands, scripts, dependencies and results below describe the earlier GIF implementation, not the current SVG workflow. See the [README](../README.md) for current instructions.

7 November 2026; Glowflake 0.2.0. STL generation is implemented as a separate, GIF-first command. Slicer inspection and physical print validation have **not** been performed.

## Architecture and backend decision

`mesh` reads the existing checked GIF/JSON pair. Heights come exclusively from the index table, not the display palette or a regenerated primitive. The intermediate schema remains `glowflake.relief/1`; the export sidecar uses `glowflake.mesh/1`.

The construction is a conforming terrace mesh:

1. Detect every material-index transition on finite pixel-cell edges, including grid edges. Reject empty/disconnected solids and alternating high/low diagonals at any height threshold.
2. Compress only straight runs whose two neighboring indices remain identical. Their endpoints include every arrangement junction. Polygonize the shared, already noded network; identify each terrace by a point in its interior and verify its area against exact pixel counts. The same exterior segments form the bottom, including holes and all shared junctions.
3. Triangulate the terrace roofs and bottom with Shapely/GEOS constrained Delaunay triangulation. Preserve collinear boundary constraints. Each height interface gets one wall, with a zipper triangulation using the incident levels at its endpoints, avoiding both internal faces and T-junctions.
4. Validate the complete exterior boundary, write a staged binary STL, reopen it with exact coordinate welding, and validate again. No repair, tolerance welding, smoothing, or post-preview height changes are allowed.

This arrangement of constant-height regions is equivalent to nested superlevel regions, but avoids repeated threshold unions. Only contour complexity and level interfaces drive triangles: rectangular test cases ranging from one cell to 24,000 cells all produce eight vertices and 12 triangles. Narrow diagonal terraces can nevertheless have substantial exact contour complexity.

### Prototype comparison

[`scripts/benchmark_mesh_backends.py`](../scripts/benchmark_mesh_backends.py) compared conforming CDT terraces with Manifold3D threshold-slab unions and overlapping full-height prism unions. The optional Manifold3D 3.5.4 installation was isolated under `/tmp`, not added to runtime dependencies. Inputs were small analytic polygons, **not** production-size snowflake rasters. The wrapped case uses the existing backing implementation on a synthetic U.

Selected medians, seven measured runs following two warmups:

| Fixture | CDT terraces, ms / triangles | Manifold threshold slabs, ms / triangles |
| --- | ---: | ---: |
| Rectangle | 1.06 / 12 | 0.10 / 12 |
| Narrow neck and two holes | 4.26 / 84 | 0.23 / 84 |
| Four terraces | 4.78 / 60 | 0.71 / 60 |
| Shared collinear interfaces | 3.22 / 50 | 0.58 / 40 |
| Sixteen shared-edge levels | 20.17 / 732 | 2.31 / 252 |
| Wrapped-backed U | 10.85 / 188 | 0.96 / 188 |

All nine regular fixtures passed all three constructions. Findings:

- CDT retains supplied collinear constraints, but separate surfaces still need shared noding. Omitting noding left 12 unmatched edges in the shared-interface fixture despite correct volume and sampled sections.
- Both constructions encounter geometrically singular vertical edges for diagonal-only upper contacts. Manifold can return native success with distinct vertex IDs at the same coordinates; exact STL coordinate welding reveals the nonmanifold contact. Native success alone is insufficient.
- Manifold's contour conversion is not coordinate-exact: an intentionally extreme `1e-9` bridge disappeared, and the wrapped contour moved by approximately `3.95e-9` coordinate units. CDT retained the bridge in float64, but float32 made triangles degenerate. Neither backend makes such a feature STL-safe.
- The CDT prototype over-propagates boundary nodes; its triangle counts are not lower bounds. Its Python assembly is also not a kernel-to-kernel performance comparison with compiled Manifold operations.

**Decision:** use the existing Shapely dependency, raised to ≥2.1, with GEOS ≥3.12 for constrained triangulation and coverage validation. This keeps exact-grid behavior auditable and avoids another runtime geometry dependency. Manifold's threshold-slab backend was faster in the spike and remains a plausible alternative if a future performance investigation justifies it.

Full inputs, fingerprints, results, and limitations: [`examples/mesh-backends-benchmark.json`](../examples/mesh-backends-benchmark.json). Run the spike without optional dependencies:

```bash
python scripts/benchmark_mesh_backends.py --repeats 7
```

Its module docstring gives the optional isolated Manifold comparison command.

## Validation evidence

`stl.validate_mesh` checks finite coordinates, valid indices, nondegenerate/unique triangles, two opposite half-edges per edge, one fan per vertex, one connected shell, outward winding, and positive signed volume. The binary reader checks exact byte count, zero attribute counts, finite float32 coordinates, and stored unit normals against computed normals. No topology is silently repaired.

`validate.validate_relief_mesh` additionally classifies every triangle onto an allowed oriented horizontal cap or vertical wall plane. Each planar coverage must be nonoverlapping, edge-matched, and geometrically equal to the corresponding saved-map contour surface. This is stronger than checking a finite sample of cell-center ray heights: roofs, holes, bottom, and walls must all agree.

The self-intersection certificate is **restricted to this axis-aligned 2.5D relief**. Equality to the checked, embedded height-field boundary plus manifold topology excludes crossing surfaces. It is not a general-purpose arbitrary-mesh intersection algorithm, and relies on the constructor's verified arrangement membership and contact rejection.

Additional checks include:

- Exact mapped heights on the global first/subsequent-layer schedule, flat Z=0 back, physical dimensions, and printer/design limits.
- Volume agreement with `sum(pixel_area × mapped_height)`, with a reported float32 precision bound.
- Exact float64 grid coordinates before serialization and exact expected float32 coordinates after reopening; no snapping of the supplied mesh. Collapsed grid edges, vertices, or levels fail export.
- Float32 XY error within the contour tolerance and strictly below one eighth of a pixel; a separately bounded numerical Z error.
- Final footprint symmetry, including hole boundaries: bidirectional 60-degree boundary samples to a segment spatial index plus half the sample spacing give a conservative continuous-boundary displacement bound. Sampling uses at most one quarter pixel spacing rather than spending most of the allowance on a coarse sampling bound.

Tests cover synthetic junctions, holes, thin connected necks, separated supported upper regions, negative origins, backing thickness, malformed inputs, geometry corruption, precision collapse, and backed/unbacked preview-to-STL generation. They also exercise output collision/race handling and resource guards.

### Pre-preview topology corrections

The v0.1 archived seed-93 map has four diagonal-only upper-terrace contacts. It remains readable as a GIF intermediate, but exact manifold export must reject it. It has not been rewritten.

Version 0.2 alternates nested width openings with minimal monotone lowering of diagonal contacts **before freezing a new GIF**, until both screens are stable. All corrections share the original 15% above-floor volume-removal budget. Neither structural floors nor backing-only heights are lowered. An impossible floor contact or failure to converge rejects the preview.

Width rescreening matters: clipping the touching corners off two printable small raised squares can make both remnants fail the same opening. A real-opening regression now rejects this case when fully resolving it would exceed the original removal budget.

Regenerating seed 93 with its archived configuration corrected four corners/four pixels by one layer each. Total width-plus-topology removal was 8,312 layer-pixels, or **0.27978%** of relief above its floor. Its new GIF must be inspected before use; old saved GIFs are never changed by `mesh`.

## Production-size export benchmark

Run all cases in isolated subprocesses:

```bash
python scripts/validate_mesh_examples.py --output runs/mesh-validation --timeout 180
```

The directory must be new. The script requires five archived successes, the precise legacy seed-93 rejection without installed artifacts, and a newly generated seed-93 success. It verifies all source hashes remain unchanged. Full STL files, sidecars, logs, and the fresh GIF stay under the output directory; only the compact summary is included in the repository.

The completed run used Python 3.14.8, NumPy 2.5.4, Pillow 13.0.0, SciPy 1.18.1, Shapely 2.2.0, and GEOS 3.14.1. See [`requirements-mesh-tested.txt`](../requirements-mesh-tested.txt). Times include fresh process startup, input checks, construction, both validation passes, binary readback, and report verification; they exclude fresh-preview generation. RSS is the peak for each separate process. These are execution-host measurements, not workstation guarantees.

| Case | Pitch, mm | Triangles | Seconds | Peak RSS, MiB | STL, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived seed-7-log | 0.05 | 915,716 | 58.12 | 657.84 | 43.66 |
| Archived seed-42-log | 0.05 | 838,308 | 50.80 | 611.57 | 39.97 |
| Archived seed-42-linear | 0.05 | 1,053,900 | 69.18 | 762.80 | 50.25 |
| Archived seed-42-backed | 0.05 | 876,364 | 76.84 | 611.93 | 41.79 |
| Archived seed-42-draft | 0.10 | 288,132 | 12.87 | 257.89 | 13.74 |
| Fresh seed-93-log | 0.05 | 807,908 | 49.82 | 597.37 | 38.52 |

All six exported STLs passed complete readback checks. Archived seed 93 was rejected in 0.40 seconds. All archived GIF and JSON hashes remained unchanged. In these outputs, the conservative float32 XY displacement bound was approximately `2.16e-6 mm`, and maximum mapped-height rounding was `1.15e-7 mm`. Footprint symmetry bounds stayed below the stored `0.125 mm` allowance (`0.25 mm` for the draft).

An initial benchmark correctly hit the provisional 250,000-segment guard on the linear case (285,590 segments). The final limit is **500,000 compressed contour segments**, still bounded by **2,000,000 triangles**. The entire example run was repeated successfully after that adjustment. Oversized inputs fail rather than silently smooth the inspected map. The final summary is [`examples/mesh-validation-summary.json`](../examples/mesh-validation-summary.json).

Exact cell contours are deliberately conservative and relatively large. A coarser or reduced-level new preview is the current supported size/performance control. Coordinated topology-preserving contour approximation within the physical tolerance remains a possible future optimization, not an implemented export option.

## Remaining real-world validation

- Import representative backed/unbacked STLs in the user's slicer in millimeters, flat on the bed. Check line widths, layer transitions, holes, thin branches, and solid-fill toolpaths.
- Print representative parts with the recorded first layer, subsequent layer height, and extrusion width.
- Replace synthetic material fixtures with supplied estimates or measured response data. A stepped calibration coupon through the same intermediate remains optional follow-up work.

No slicer approval, physical printability, or actual filament calibration is inferred from passing automated geometry checks.
