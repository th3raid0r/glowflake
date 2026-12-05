# First implementation validation

> **Historical record — raster workflow.** Commands, scripts, dependencies and results below describe the earlier GIF implementation, not the current SVG workflow. See the [README](../README.md) for current instructions.

This is the historical v0.1 preview validation record. For the v0.2 STL implementation, current export benchmarks, and the archived seed-93 topology finding, see [STL validation](stl-validation.md).

7 November 2026. Python 3.12.14; NumPy 2.3.5; Pillow 13.0.0; SciPy 1.17.0; Shapely 2.2.0. Results are from this execution host, not a workstation performance guarantee.

## Verification

- 31 automated tests pass using `python -m unittest discover -s tests -v`.
- The package installs successfully and its console entry point reports version 0.1.0.
- The installed `inspect` command accepts the seed-42 pair together with its exact material and printer profiles.
- All six benchmark previews passed write/reopen validation of the indexed GIF and metadata.
- The same seed and configuration reproduce identical GIF bytes on this dependency stack.
- Seed 42 with linear and logarithmic responses retains the same footprint and changes the layer heights.
- Backing is visible in the saved map at three layers / 0.44 mm, with a nonzero predicted glow.
- An additional audit of every used height threshold in the 0.05 mm seed-42 logarithmic example found rotational boundary displacement at most 0.11181 mm, below the 0.125 mm sampling allowance. The audit is saved alongside that example.

## Benchmark

| Case | Pitch, mm | Raster | Seconds | Peak RSS, MiB | Solid levels | Lower clipping | Relief removed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| seed-7-log | 0.05 | 2043 × 2043 | 6.862 | 263.13 | 17 | 26.52% | 0.49% |
| seed-42-log | 0.05 | 2043 × 2043 | 7.024 | 263.46 | 17 | 23.79% | 0.57% |
| seed-93-log | 0.05 | 2043 × 2043 | 6.916 | 263.34 | 17 | 26.81% | 0.28% |
| seed-42-linear | 0.05 | 2043 × 2043 | 7.837 | 265.01 | 18 | 6.04% | 0.24% |
| seed-42-backed | 0.05 | 2067 × 2067 | 9.223 | 269.00 | 18 | 24.00% | 0.67% |
| seed-42-draft | 0.10 | 1025 × 1025 | 1.780 | 104.82 | 17 | 22.40% | 0.49% |

Timings include generation, feature checks, serialization, and readback validation, and exclude interpreter startup. Peak RSS is the maximum for the entire subprocess. Measurements used fresh subprocesses; the early benchmark overlapped briefly with the small unit-test run.

## Findings

The first draft used sharp mathematical ridge peaks. Width screening removed too much of that relief, triggering the configured correction budget. Giving the ridge a printable crest width retained the faceted character and reduced final upper-feature pruning to well below 1% of relief volume in every shipped example. This is a geometry change before serialization, recorded in primitive parameters.

The 0.1 mm iteration setting used roughly one quarter as many pixels as 0.05 mm. It was about four times faster for seed 42 and used about 40% of the memory. The pipeline crops field evaluation and upper-feature checks to relevant bounds and rejects oversized allocations before creating full raster arrays.

The synthetic logarithmic material predicts 0.51979 normalized brightness at the 0.80 mm structural floor. Approximately 24% of seed 42’s desired brightness lies below that floor; those cells retain solid material. The mean absolute brightness error after quantization and feature checks is 0.04598. The synthetic linear comparison has a 0.26667 floor and 0.01258 mean absolute error. These values illustrate constraint behavior; they do not characterize a real filament.

## Next validation steps

Supply actual filament labels, approximate saturation thicknesses, and response shapes to replace the synthetic fixtures. Refine the primitive and brightness field using the static GIFs. A stepped coupon can use the same checked intermediate. The v0.2 mesh stage now consumes this frozen contract and adds manifoldness, contour/height agreement, and binary readback validation. Slicer inspection and physical prints remain outstanding; see the separate STL record.
