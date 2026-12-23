# Performance

## Packed f32 RGBA to planar strips on AArch64

Zenbench on Apple M6, Rust 1.99.1, release defaults. The original NEON
strip unpacker from `ed72fc2` and the updated unpacker ran in the same
process for 12 rounds per case. Both wrote to a reused 64-pixel strip
buffer. Results are batch means. CPU placement was unverified.

| Input | Original | Checked loads and fresh tail |
| --- | ---: | ---: |
| 16 aligned 64-pixel strips | 285 ns | 250 ns |
| 16 aligned 63-pixel strips | 321 ns | 304 ns |
| 16 unaligned 64-pixel strips, offset 1 and stride 1028 bytes | 559 ns | 354 ns |
| 16 aligned 7-pixel strips | 107 ns | 106 ns |
| 4096 aligned 64-pixel strips | 71.6 µs | 67.7 µs |
| 4096 aligned 63-pixel strips | 79.9 µs | 77.2 µs |

A three-way comparison measured the loader choice with the same bounds
and tail handling. For 16 aligned 64-pixel strips, the existing SIMD
shuffle took 243 ns and explicit `LD4` took 267 ns. At 4096 strips both
took 68.0 µs. For the unaligned batch they took 355 ns and 351 ns,
respectively. The implementation keeps the existing shuffle.

For packed f32 RGB, replacing the existing loads and shuffles with
`LD3` took 346 ns versus 313 ns for 16 aligned 64-pixel strips, and
87.8 µs versus 79.3 µs for 4096 strips. The unaligned batch took
1015 ns versus 896 ns. The 7-pixel case tied at 168 ns. RGB and BGR
results matched the existing implementation bit for bit.

## Packed f32 RGB and u16 RGB/RGBA strip loads

Paired Zenbench runs on Apple M6, Rust 1.99.1, release defaults, comparing
against `1f133256` in the same process. These are batch means for 16
strips of 64 pixels each. Each unaligned input starts one byte past a
four-byte boundary. CPU placement was unverified.

| Input | Original | Fixed-size block reads |
| --- | ---: | ---: |
| f32 RGB, aligned | 308 ns | 241 ns |
| f32 RGB, unaligned | 908 ns | 239 ns |
| u16 RGB, aligned | 356 ns | 289 ns |
| u16 RGB, unaligned | 746 ns | 291 ns |
| u16 RGBA, aligned | 358 ns | 311 ns |
| u16 RGBA, unaligned | 805 ns | 311 ns |

Using a separate full-block loop and a tail handler was faster on some
full strips but raised the cost of seven-pixel strips in every format.
The single loop with fixed-size reads reduced the seven-pixel batch times
from 174 to 163 ns (f32 RGB), 160 to 149 ns (u16 RGB), and 108 to 96 ns
(u16 RGBA).

Repeating the paired benchmark on AMD Ryzen 9 7950X (AVX2, Rust 1.100.1)
gave the following full-strip batch means.

| Input | Original | Fixed-size block reads |
| --- | ---: | ---: |
| f32 RGB, aligned | 273 ns | 183 ns |
| f32 RGB, unaligned | 539 ns | 192 ns |
| u16 RGB, aligned | 320 ns | 241 ns |
| u16 RGB, unaligned | 529 ns | 248 ns |
| u16 RGBA, aligned | 468 ns | 410 ns |
| u16 RGBA, unaligned | 718 ns | 425 ns |

The two AVX2 runs disagreed for seven-pixel u16 RGB strips (197 to 205 ns
first, 238 to 225 ns on repeat). The effect at that size remains uncertain.
