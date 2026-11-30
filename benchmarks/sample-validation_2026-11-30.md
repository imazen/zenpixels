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
