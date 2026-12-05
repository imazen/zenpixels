# zenpsy-api

Unpublished still-image quality contracts over zenpixels 0.6. Rust 1.88,
`no_std + alloc` by default, with unsafe code forbidden.

`FrameView::Packed(PixelView)` and `FrameView::Planar(PlanarView)` preserve native
precision, interpretation and independent row strides. `FrameView::try_from(RasterView)`
narrows a contiguous primary raster without converting pixels; cross-band inputs
must first be supplied as supported strips/regions. Checked calls reject all
pending nonidentity orientations. Metrics explicitly refuse unsupported inputs;
colour conversion, HDR rendering, codec-specific ingress and normalization stay
with their owners. Packed `PixelFormat` and planar formats/extents/subsampling
phase/color/matrix/range/alpha are bound at preparation. Other metadata required
by a particular metric remains that implementation's admission responsibility.

| Trait | Contract |
|---|---|
| `Evaluation` | Native named scalars and borrowed maps; allocation-free visitors and exact-key/headline access |
| `Metric` | Configured full-reference scoring; checked entry point `score` |
| `PrepareReference` | `&self` factory returning an owned `'static` cache; checked `prepare_reference` |
| `WarmReference` | Mutable candidate evaluation, scratch release and checked lending |
| `NoReferenceMetric` | One-image scoring through `score_image` |
| `PrepareRegion` | Borrowed parent-cache region, without caller crop pixels |
| `ResultMetricExt` | Typed native failures in the metric/whereat envelope |
| `DynPrepareReference` | Owned checked erased factories and optional sync output |
| `DynWarmReference` | Erased evaluation/lending and optional borrowed regions |

`PreparedReference::score` checks the candidate binding and complete native
output. `with_evaluation` checks exactly-once callback invocation, output/map
validity and cancellation, preserving consumer errors. Its default borrows a
local owned result; native overrides can lend actual reusable scratch. Commit
consumer side effects after success. Input and preparation controls are never
retained, and the factory can be dropped before using its cache.

`prepared.prepare_region(rect, opts)` validates nonempty bounds, coordinate
overflow, pixel admission and plane geometry/phase, then calls the native
`PrepareRegion` hook. The region borrows parent cached reference state. This is
an optional capability, not a whole-frame score-crop or finite-support promise.
Prepare fresh crops through the ordinary factory. There is no mandatory halo
or gradient interface, and no codec-specific variant in `FrameView`.

`EvalOpts` carries `how_far::Pulse`, named/native map requests, a pixel ceiling
and an advisory thread ceiling. Implementations honor or refuse requested
limits and own their child observation phases without completing the caller's
parent. `ReferenceMemory` reports known cache/scratch estimates; `None` is unknown.
Diagnostics default off. `with_map(key)` requires that exact returned common map.
`ScoreSpec` declares native direction, unit and optional perfect value; `loss`
requires finite operands and an explicit finite perfect value. Map placement
is independent of causal filter support, and undefined native map samples survive.

Typed caches/results need not be Send/Sync. Use `Erased::new(metric)` for
heterogeneous collections and native result downcasts. Select `.enable_region()`
and `.enable_sync()` explicitly, in either order; repeated selection never drops
a capability. Sync factory output requires the actual prepared cache to be
`Send + Sync`, even when the factory is thread-safe. Region objects retain their
borrow from the parent. Owned erasure and explicit erased iterators allocate;
visitors and lending avoid those iterator boxes. Output-key validation uses
repeated stable borrowed visits (O(n²)) and allocates no key storage; operation
observation and native work can allocate independently.

`PairedNoReference::new(metric)` cold-scores both inputs for any one-image metric.
Preparation additionally requires `Clone + 'static` and caches the reference
assessment once in an owned cloned scorer. Candidate keys stay unchanged;
reference keys append `_ref`, and only candidate diagnostics are requested.
Both original assessments remain accessible without diagnostic-array copies.

The default-off `implementer-helpers` feature adds borrowed RGB interpretation
admission, explicit fallible owned extraction with caller-specified minima,
private checked `Assessment`/`MapData`, exact allowed map-key admission and
trace-preserving error context. Helpers accept a deliberately narrow linear-sRGB
or encoded RGB8 subset; the core itself carries other native interpretations.
They add no metric dependency, retained-result stash or shared RGB→RGBA policy.

Run the manifest-scoped fmt, no-default/std/all-feature tests, strict all-target
Clippy and rustdoc gates. Cross-check installed no_std targets and Rust 1.88.
Contract fixtures qualify the API, not native metric arithmetic or performance.
Identity/error support originates in
[zenmetrics-abstractions at b50fea22](https://github.com/imazen/zenmetrics/tree/b50fea22/crates/zenmetrics-abstractions).


[`zenpsy-testkit`](../zenpsy-testkit/README.md) is the opt-in dev-dependency
conformance harness for adapter admission, score/map/prepared/region contracts
and exhaustive Pulse checkpoint sweeps with retained diagnostics. It does not
qualify native algorithm accuracy or performance.
