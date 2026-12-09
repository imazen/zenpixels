# zenpsy-api

Dependency-inversion contract crate for still-image perceptual quality metrics
(`Zensim-A`/`Zensim-B`, SSIMULACRA2, Butteraugli, CVVDP, no-reference metrics)
and stateful encoder RDO patch loops over [`zenpixels`](../README.md) 0.6.
Unpublished (`publish = false`), Rust 1.88, `no_std + alloc` by default,
`#![forbid(unsafe_code)]`.

`zenpsy-api` decouples image codecs (`zenjpeg`, `zenavif`, `jxl-encoder`,
`zenwebp`, `zenpng`, …) from metric implementations and release cycles: codecs
accept any `Metric` / `PrepareReference` / `PreparePatchSession` (or erased
`DynPrepareReference`) without depending on concrete metric crates.

## Frame & Map Views

- `FrameView::Packed(PixelView)` and `FrameView::Planar(PlanarView)` preserve
  native precision, color interpretation, subsampling phase, and independent
  row strides, with checked `FrameView::crop` and `FrameView::from(ImageSignalView)`.
- Checked entry points reject pending non-identity orientations; metrics refuse
  unsupported inputs explicitly without performing hidden color conversion.
- `MapView` carries borrowed spatial quality maps with `from_f32`,
  `from_f32_strided`, `with_grid`, and zero-copy `f32_grid()`.

## Core Traits

| Trait | Contract |
|---|---|
| `Metric` | Full-reference scoring (`score`) + pre-run `score_specs()`, `map_specs()`, `min_size()` |
| `NoReferenceMetric` | One-image scoring (`score_image`) + pre-run discovery; wrap in `PairedNoReference` for reference/candidate pairs |
| `PrepareReference` | `&self` factory returning an owned `'static` reference cache (`prepare_reference`) |
| `WarmReference` | Mutable candidate scoring, scratch release, and zero-copy lending (`with_evaluation`) |
| `PrepareRegion` | Borrowed parent-cache region evaluation without copying caller crops |
| `PreparePatchSession` / `PatchSession` | Stateful incremental full-frame RDO patch probing, commit, rollback, and transactional `try_patch` |
| `Evaluation` | Native named scalars (`ScoreSpec`) and borrowed maps via allocation-free visitors and exact-key access |
| `Erased<M, C>` / `DynPrepareReference` / `DynWarmReference` | Opt-in capability-preserving erasure (`.enable_region()`, `.enable_sync()`, `.enable_patch()`) with `supports_*` discovery |
| `ResultMetricExt` | Typed native errors wrapped in `whereat::At<MetricError>` |

## Zero-Alloc Fast Paths & Controls

- Non-reporting pulses (`NoPulse`, `StopOnly`) skip `how_far::Stages` while
  preserving all cancellation checkpoints; planar bindings inline up to 4 planes
  so checked scoring, reference/region prep, and patch sessions perform zero
  wrapper heap allocations.
- `EvalOpts` carries `how_far::Pulse`, map requests (`with_map(key)` /
  `with_native_map()`), pixel ceiling, and advisory `max_threads` ceiling.
- `ReferenceMemory` reports known cache/scratch estimates (`None` = unknown).
- The default-off `implementer-helpers` feature provides checked RGB admission,
  fallible owned extraction, and `Assessment`/`MapData` helpers for adapters.

## Conformance & Verification

[`zenpsy-testkit`](../zenpsy-testkit/README.md) is the opt-in dev-dependency
conformance harness verifying admission, score/map/prepared/region/patch-session
contracts, pre-run discovery declarations, and exhaustive `Pulse` cancellation
sweeps.

```sh
cargo test --locked --manifest-path zenpsy-api/Cargo.toml --no-default-features
cargo test --locked --manifest-path zenpsy-api/Cargo.toml --all-features
cargo clippy --locked --manifest-path zenpsy-api/Cargo.toml --all-targets --all-features -- -D warnings
```
