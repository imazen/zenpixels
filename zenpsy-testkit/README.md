# zenpsy-testkit

Unpublished, Rust 1.88 conformance helpers for `zenpsy-api` 0.1 and `zenpixels` 0.6.
Use as a dev-dependency. This crate uses `std` and `#![forbid(unsafe_code)]`.

Configure `MetricProfile` explicitly: supported SDR domains, native minima,
scalar keys, primary map, worker-limit support, determinism, sample dimensions
and aligned region rectangles. Defaults cover all three SDR RGB domains at
64×64, minimum 8×8, deterministic outputs and no declared common map. `None`
for worker support leaves that optional check disabled by caller choice.

- `check_metric(&mut metric, &profile)` checks identity, pre-run discovery
  (`score_specs()`, `map_specs()`, `min_size()` against emitted outputs and
  profile bounds), native orientation and nonfinite admission, size/resource
  refusals, poisoned padding, and score/maps.
- `check_prepared_reference(&metric, &profile)` checks source poison/drop,
  lending and consumer errors/traces, scratch release and memory declarations.
  `check_prepared(&mut metric, &profile)` adds actual one-shot parity. An immutable
  caller can use `check_prepared_reference_with_cold` with an identically configured
  cold-operation closure. These checks impose no Clone/Send/Sync factory bounds.
- `check_prepared_erased(&factory, &profile)` requires explicitly selected sync
  erasure and verifies both owned output forms; the factory need not be Send.
- `check_regions(&metric, &profile)` requires only the prepared cache to implement
  `PrepareRegion + Sync`. It checks concurrent borrowed regions after source
  poison/drop, bounds/overflow/minima, map grids and declared memory ratios.
  Region scores are not compared to freshly recomputed crop objectives.
- `check_patch_session(&metric, &profile)` verifies stateful `PreparePatchSession`
  / `PatchSession` RDO contracts: probe/commit/rollback isolation, `try_patch`
  transactional semantics, bounds/stride/poison admission, and parity against
  full-frame scoring.
- `check_no_reference` applies one-image admission, discovery, output, and map contracts.

Wrap a check result in `assert_conformance` for a named test failure. Detected
contract failures return `Failure`; metric panics remain test failures. Native
hooks are exercised directly where checked facades could mask a defect, notably
orientation and unknown-map admission. `with_native_map()` is the API's all-map
request; there is no separate `with_all_maps()` method.

`pulse::check_metric_pulse`, `check_prepare_and_score_pulse` and
`check_region_pulse` take a fresh factory closure, profile and `pulse::Limits`.
Each successful discovery determines an exhaustive, unsampled checkpoint sweep
for both stop reasons. Generic `check_checkpoints` exposes every completed trace
to an inspection callback. Workers must join before return. Limits bound discovery
checkpoints and retained evidence, not native runtime; apply an external timeout.
`require_progress` defaults true and requires positive completed leaf work on
successful discovery. Set it false explicitly for cancellation-only contracts.

Fixtures include tight and independently strided RGB8/linear packed/linear planar
pairs at standard or arbitrary positive sizes, checked crops, seven pending
orientations, active NaN/infinity and poisoned tail padding. Optional BT.2020
linear/PQ/scene-HLG and linear P3 fixtures describe signals without inferring HDR
rendering. Fixtures cap each buffer at 64M samples; comparison evidence caps scalar
sets at 4096, map sets at 1024 and active map bytes at 64 MiB per assessment.
Deterministic profiles require native scalar bits and active map bytes to match;
non-deterministic profiles retain structural checks without an exact repeat claim.

This is contract conformance, not metric calibration, a memory-allocation audit,
proof of native cache slicing, latency measurement or algorithm parity certification.
The self-validation mock actually borrows parent samples and emits counted Stages/
Paced progress. Negative controls demonstrate the requested failure detections.
Pulse machinery is adapted from `zencodec-testkit` in `imazen/zencodec`
(commit `0a95851e769464c309917a98a15455ade5f2066e`), with stricter diagnostic
and progress requirements. Run manifest-scoped fmt, locked tests/Clippy/docs and
Rust 1.88 checks; CI includes stable and MSRV gates.
