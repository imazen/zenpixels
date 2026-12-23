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
