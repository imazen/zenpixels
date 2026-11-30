# Interleaved sample validation

The results are exploratory zenbench 0.1.11 means per image on a Ryzen 9
7900X with Rust 1.99.1 and the default release target settings. Each operation
had its own calibration and six measured rounds. The inputs were resident,
tightly packed 1920 × 1080 images with repeated RGB8 `[17, 85, 153]`, opaque
RGBA8 `[17, 85, 153, 255]`, and linear RGBF32 `[0.0625, 0.25, 0.5]` pixels.

| Format | Format bounds | Nominal bounds | Measure all facts |
|---|---:|---:|---:|
| Full-range RGB8 | 8.27 ns | 8.68 ns | 13.7 ms |
| Opaque RGBA8 | 102.6 µs | 102.4 µs | 54.8 ms |
| Linear RGBF32 | 448.0 µs | 434.3 µs | 6.9 ms |

The RGB8 bounds checks can decide from the format alone. The opaque RGBA8
checks scan stored alpha using SIMD. For the float image, both bounds checks
read the active samples. Measuring all facts also computes content predicates
such as grayscale, float flags, and exact code depth wherever supported.
`facts()` reads cached metadata in constant time and fell below the timing
resolution of this run.

The harness reported 65 noisy rounds across the suite and did not verify CPU
frequency. These figures describe the measured input and run, including its
data-dependent costs. The narrow packed and strided correctness controls live
in `zenpixels-convert/tests/sample_validation.rs`.

```sh
cargo bench --locked -p zenpixels-convert --bench bench_sample_validation
```

Run ID `18ecde5354c2bb76-8b6e7-2f5265a28592377c` was the interrupted
calibration attempt. Evidence for the completed run is
`18ecde90a745083d-8e9fa-80b8e809a2dd9909`.

## Verifying one claim

A resident 1920 × 1080 straight RGBA8 image filled with `[85, 85, 85, 255]`
satisfies both opacity and grayscale. The benchmark checks each claim
separately and measures all supported facts as a control. The input's
repeated values also admit a narrower exact code grid.

| Operation | Baseline at `3343c6ca` | Targeted grayscale check |
|---|---:|---:|
| Verify opacity | 70.3 µs | 71.6 µs |
| Verify grayscale | 82.0 ms | 104.7 µs |
| Measure all facts | 81.8 ms | 81.8 ms |

The grayscale check now runs the existing grayscale predicate directly.
The full measurement still checks exact depth and opacity. These are
exploratory per-image means from the same Ryzen 9 7900X with six rounds per
case. CPU frequency was unverified and zenbench reported six noisy rounds
for the baseline.

```sh
cargo bench --locked -p zenpixels-convert --bench bench_sample_validation -- --group=1080p_gray_rgba8
```

Completed run evidence IDs are `18ece16d7c3311ae-9f516-ac1380a5fbac9095`
for the baseline and `18ece17ffac846e2-9fb84-b97b7162e090b38f` for the
targeted grayscale check.

## SIMD full facts scan

A profile of the opaque grayscale fixture found the exact-depth candidate
loop at the top of the CPU samples. Exact-depth measurement now finds the
smallest candidate grids for a short prefix and checks those grids across
the image with vectorizable integer reductions. A rejected candidate
triggers an exhaustive search of the remaining grids. Full-range grids
that divide the carrier width use repeated-bit comparisons. Other rounded
grids use integer residue tests. Float facts use a mask reduction over
IEEE 754 bit patterns.

The following means use the same 1080p fixtures and Ryzen 9 7900X as above.
The new U16 fixture cycles through all 1024 codes rounded onto the full
U16 scale, with shifted and reversed color ramps and maximum alpha.
The U16 baseline uses the same benchmark built from `c4508b30`.
Disassembly of the default x86-64 release build showed packed SSE2
shifts and masks for repeated codes and `pmuludq` for the rounded U16 grid.

| Full `measure_facts()` fixture | Before | SIMD scan |
|---|---:|---:|
| Grayscale RGBA8 with opaque samples | 81.8 ms | 391.6 µs |
| Full-range RGB8 | 13.7 ms | 204.0 µs |
| Opaque RGBA8 | 54.8 ms | 373.2 µs |
| Rounded 10-bit RGBA16 | 91.2 ms | 3.6 ms |
| Linear RGBF32 | 6.9 ms | 3.3 ms |

The nominal diagnostic searches for a pixel only after the bounds check
has found a failing row. On valid images, the successful diagnostic call
and the row-only check timed similarly.

| Passing 1080p fixture | `validate_samples(Nominal)` | `check_pixels_nominal()` |
|---|---:|---:|
| Full-range RGB8 | 8.50 ns | 8.77 ns |
| Opaque RGBA8 | 107.0 µs | 105.6 µs |
| Linear RGBF32 | 425.1 µs | 426.1 µs |

These are exploratory means from six rounds per case with unverified CPU
frequency. Run evidence IDs are `18ece21d94b28ed5-a4b24-9fb9554fd5767219`
for the U16 baseline, `18ece2857add3fde-a9534-991b0681f176d0ee` for the
optimized facts scan, and `18ece269092b2788-a7826-ae1774f63e31c921` for the
nominal checks.

```sh
cargo bench --locked -p zenpixels-convert --bench bench_sample_validation -- --group=measure_facts
cargo bench --locked -p zenpixels-convert --bench bench_sample_validation -- --group=nominal
```
