# zenpixels

## [0.5.0] - Unreleased

Greenfield 0.5 architecture unifying pixel layout, color authority, planar/banded
buffers, external owned storage, and portable hashing into a compact, zero-unsafe
core (`#![forbid(unsafe_code)]`, `no_std + alloc`, MSRV 1.85).

See [`docs/migration-0.2-to-0.5.md`](docs/migration-0.2-to-0.5.md) for the complete
0.2/0.4 -> 0.5 migration guide.

### Added

- `PixelFactsExt` measures fresh `SampleFacts` on `PixelBuf` and `PixelView`,
  verifies specific claims against storage, and validates format or nominal
  sample bounds. It ignores row and unused-channel padding.
- `check_pixels_nominal()` reports the pixel coordinates of a bounds failure
  and locates the pixel only after the ordinary nominal scan finds a failure.
- Use `diffuse_white` and `with_diffuse_white` for the luminance anchor.
  For RGB and gray, `PixelBuf::new_white` fills the format's top signal code.
- Duplicate free wrappers for conversions, encoder adaptation, compaction
  analysis, ICC header detection, and facts scanning forward to the associated
  or extension methods and are deprecated.

- Full-range `RGB8_DISPLAY_P3` and `RGB16_DISPLAY_P3` presets for owned formats,
  const capability tables, and allocation-free borrowed views. The matching
  `RGBA8_DISPLAY_P3` and `RGBA16_DISPLAY_P3` presets use straight alpha.
- `ColorOrigin::from_icc_cicp` preserves optional raw ICC and CICP declarations
  from a container and returns `None` when both are absent.

- Encoder capability tables use `&[PixelFormat]`. Build custom constant entries
  with `PixelFormat::new_const`. Use `ColorSpace::from_icc` to validate active ICC
  framing and infer the profile's channel count.

- **Unified descriptor & buffer model:**
  - `SampleLayout` (`SampleType`, `ChannelOrder`, `BitPacking`), `ColorSpace`
    (`Rgb`, `Gray`, `Oklab`, `Xyz`, `Perceptual`, `Icc`, `Cmyk`, `Untagged`),
    `ColorOrigin`, `PixelFormat` (full pixel format including `ColorSpace::Icc`,
    with `const` presets `PixelFormat::RGB8_SRGB`, `RGBA8_SRGB`, `RGB16_BT2100_PQ`,
    `RGBF32_LINEAR`, `'static` borrowed presets in `formats::*`,
    `from_layout_assuming_color`, plus `try_with_*` checked builders), `Copy + const + !Drop`
    `PlaneFormat`, and
    `FormatCow<'a>` for zero-`Arc`-bump borrowed views and crops.
  - Complete lossless ITU-T H.273 CICP: all 11 Table 2 primaries (with projective
    `y == 0` matrix solver for `Primaries::Xyz` and custom primaries, `Chromaticity::C`
    / `WhitePoint::C`, `same_chromaticity`), all 16 Table 3 transfers (`same_curve`),
    all 9 Table 4 NCL matrix codes (`YcbcrMatrix::to_cicp_code`, `same_coefficients`),
    ICC.1 `cicpType` 44-byte custom-primaries amendment (approved 2026-10-19:
    `CicpTag`, signed `s15Fixed16Number` helpers on `Chromaticity`/`CustomPrimaries`,
    `CustomPrimaries::ACES_CG`, `Primaries::to_custom`, Annex 1
    `to_icc_d50_matrix_f64`, `IccColorSpace::Ycbcr`, `ColorSpace::project_cicp_tag`,
    plus `compact` / `gainmap` / `Lcms` non-D65 white-point support),
    exact `0.0001 cd/m²` `ClliCodes`, and ISO 15076-1 structural ICC validation
    (`validate_icc_structure` / `IccValidationError`) wired into `PixelFormat::validate()`.
  - `PixelBuf` (with direct `row`/`row_mut`, fallible `into_tight_rows`, O(1)
    zero-copy `into_crop`, symmetric `crop_view`/`crop_view_mut`/`sub_rows`/
    `sub_rows_mut` with fallible CoW on mutable crops, `new_for_interop`, explicit
    `relabel_color`/`relabel_format`/`reinterpret_bytes`, `swizzle_in_place` /
    `drop_unused_lane_in_place`, and `assume_facts`),
    `PixelView`, `PixelViewMut`, `PixelCow`, `BandedBuf` (gigapixel row-banded
    storage with `BandSizing::{MaxBandBytes, RowsPerBand}` and `RowAlign`),
    `PlaneBuf`, `PlaneView`, `PlaneViewMut`, `PlanarBuf`,
    `PlanarView`, and `PlanarViewMut` (symmetric `crop_view`/`crop_view_mut`/
    `crop`/`crop_mut`/`into_crop`/`sub_rows*` across carriers) carrying pending
    `Orientation`, `HdrMetadata` (`Option<Arc<HdrMetadata>>`, zero-alloc when empty),
    `ColorOrigin` (`Option<Arc<ColorOrigin>>`, zero-alloc when assumed), `ChromaSiting`,
    `new_with_crop_origin`, and optional color interpretation (`color`, 1-byte
    lossless `MatrixCoefficients` via `matrix_coefficients`/`with_matrix_coefficients`,
    `range_override`/`effective_range`, `alpha_override`/`effective_alpha`). Compact
    stack footprints (`FormatCow`: 16 B, `PixelViewMut`: 64 B, `PixelView`: 80 B,
    `PlanarBuf`: 64 B, `BandedBuf`: 144 B, `PixelBuf`: 168 B), explicit `PixelRect`
    crops, `stride_bytes()` / `byte_offset()` / `height()` unit-explicit accessors,
    `BandRowLocation`, `InPlaceTransformInput` / `InPlaceTransformOutput` /
    `InPlaceTransformDecision`, `CompactOutcome`, `InterleavedCodeLayout`,
    fallible `Nits::new_positive` / `DiffuseWhite::new` /
    `GainMapMetadata::sdr_to_hdr_stops` (with const `*_or_panic`),
    `PixelBuf::try_image_srgb_default_color`, `try_cow_view_mut` / `try_cow_bytes_mut`,
    `Chromaticity::new_unbounded_primary` / `from_s15fixed16_unbounded_primary`,
    `ExactDepth::{new_opaque, intersect_same_buffer, union_disjoint_regions}`,
    `HlgRenderingParams`, `IccFingerprint`, `IccMatchTolerance::{StrictTrc, RelaxedTrc}`,
    `SynthesizedIcc::Unsupported`, `GainMapApplier::pending_orientation`,
    `HashInclusions::default() == PixelsAndColor`, `Bt2446APipelineManaged`,
    `LinearInputChannels`, descriptive
    `whereat::At` context on `BufferError::IncompatibleLayout` element mismatches,
    and top-level `zenpixels_convert::{Stop, StopReason, Unstoppable}` re-exports.
  - Sound `AlphaMode::Opaque` construction and fast fill-then-retag: `BufFill::{Black, White}`,
    `PixelBuf::new_white`, `PixelBuf::new_with_fill`, `PixelBuf::new_raw_zeroed` /
    `new_raw_zeroed_aligned` (refusing `AlphaMode::Opaque` on alpha-bearing layouts with
    `BufferError::UnverifiedOpaqueAlpha`), `into_opaque_verified`, `into_opaque_filled`,
    `assume_opaque`, and recovery constructors `from_bytes_recover` /
    `from_typed_recover` / `from_parts_recover`.
  - Seamless zero-copy planar codec API: tight 4-arg `Plane{View,ViewMut,Buf}::from_samples`,
    strided 5-arg `from_samples_strided` taking typed `SampleStride(n)`, `row_as` / `row_as_mut`,
    `PlaneView::code_u32`, `as_code_plane` / `into_code_plane_mut`, `plane_by_role`,
    `PlanarBuf::new_aligned`, `PlaneRole::{Depth, Matte, Thermal}`, and strict
    cross-family plane role set validation.
  - `SampleEncoding`, `CodePlane`, and `CodePlaneMut` (sub-byte / P010 / bit-packed
    component readers and writers, unconditional without a `planar` feature gate).
  - `SampleFacts` (`FloatFacts` + `ExactDepth` via unified `with_depth(impl Into<Option<ExactDepth>>)` + `all_opaque` + `all_grayscale`),
    `HdrMetadata`, `DiffuseWhite` / `Nits` / `Gamma` (`NonZeroU32` 4-byte niches),
    `SignedFraction` / `UnsignedFraction` (`numerator`/`denominator`),
    `HlgMode`, `HlgRendering`, `Orientation`, `GainMapMetadata` / `GainMapComponent` /
    `DualLayerHdrBuf` (`new_with_alternate_color`) / `DualLayerHdrView` /
    `DualLayerHdrBufParts` (with `BufferError::InvalidGainMapMetadata` and layer
    orientation consistency enforcement), and `PixelStorage::allocation_alignment`.
- **First-class external owned storage:**
  - `ByteStorage` / `ByteStorageMut`, `ExternalStorage` / `ExternalMutStorage`,
    `PixelBuf::from_external`, `PixelBuf::from_external_mut`,
    `PlaneBuf::from_external`, and `PlaneBuf::from_external_mut` allow codecs,
    FFI buffers, `Arc<[u8]>`, `Box<[T]>`, `Vec<T>`, `mmap` regions, and pooled
    arenas to move directly into `PixelBuf` / `PlaneBuf` with zero copies and
    fallible copy-on-write (`make_mut`, `try_make_view_mut`).
- **Symmetric zero-copy interop:**
  - `imgref` feature: `PixelView::as_imgref`, `PixelViewMut::as_imgref_mut`,
    `PixelBuf::from_imgvec` / `into_imgvec` / `into_imgvec_zero_copy`,
    `PixelView::from_imgref`, and `PixelViewMut::from_imgref_mut`.
  - `image` feature (`image 0.25`): `PixelBuf::from_dynamic_image` /
    `from_dynamic_image_with_color` / `from_image_buffer` /
    `from_rgb8_image_with_color` / `from_rgba8_image_with_color` /
    `into_dynamic_image` / `into_image_buffer`.
- **Portable content hashing (`hash` feature):**
  - Endian- and stride-independent XXH3-64 digests (`xxhash-rust`) on `PixelView`,
    `PixelBuf`, `BandedBuf`, `PlaneView`, `PlaneBuf`, `PlanarView`, `PlanarBuf`,
    and `CodePlane` with `HashInclusions` and `PixelHasher`.

### Breaking Changes (vs 0.2 / 0.4)

- Read attached sample claims with `attached_facts()` on `PixelBuf`,
  `PixelView`, and `BandedBuf`.
- Read recognized ICC information through `IccIdentification` getters. Read
  encoder pixels and signaling through `EncodeReady` and `ResolvedSignaling`
  accessors, or use `into_parts` to take ownership.
- Construct exact gain-map components with `GainMapComponent::new`. Checked
  updates to gain-map gamma, headrooms, and explicit direction return `Option`.
- Construct HDR metadata with `HdrMetadata::new` and gain-map configs with
  their builders. Matches on `StorageError` and `BandSizing` need a fallback.
- Replaces `PixelDescriptor` / layout-only `PixelFormat` / `ColorContext` with `PixelFormat` /
  `SampleLayout` / `ColorSpace` / `ColorOrigin`.
- Replaces `PixelBuffer<P, S>` / `PixelSlice` / `PixelSliceMut` with type-erased
  `PixelBuf` / `PixelView` / `PixelViewMut` plus `ByteStorage` external ownership.
- Removes the `planar` Cargo feature (planar, banded, and `CodePlane` types are now
  always compiled in `zenpixels`).
- Removes legacy `rgb-interop` / `perceptual` core feature aliases (use `rgb`,
  `imgref`, `image`, `icc`, `hash`, `std`).

## [Unreleased]

### Added

- Gate opt-in perceptual/cylindrical descriptor variants (`Oklch`, `OklchAlpha`,
  `Lch`, `LchAlpha`, `Jzazbz`, `JzazbzAlpha`, `Jzczhz`, `JzczhzAlpha`, `Hsl`,
  `HslAlpha`, `Hsv`, `HsvAlpha` on `ChannelLayout`, and `Oklch`, `Lch`, `Jzazbz`,
  `Jzczhz`, `Hsl`, `Hsv` on `ColorModel`) behind the default-off `perceptual`
  Cargo feature (automatically forwarded by `zenpixels-convert/perceptual`).
- Add `sample::{FloatFacts, FloatFactsError}` for tracking verified or trusted
  floating-point sample invariants (`NO_NAN`, `NO_INFINITE`, `NO_SUBNORMALS`,
  `NON_NEGATIVE`, `POSITIVE`, `AT_MOST_ONE`, with `NO_SUBNORMALS` orthogonal to
  positivity and no combo presets) across `PixelSlice`, `PixelBuffer`, and
  `BandedPixelBuffer`, sharing 2-byte internal `SampleEvidence` with
  `ExactDepth` so `PixelBuffer` stays 64 bytes and `PixelSlice` stays 48 bytes.

- Add bounded row-band allocations (`BandedPixelBuffer`, `BandedPlane`,
  `BandedPlanarBuffer`) for gigapixel (`> 10^9` px) packed and planar images with
  `u64` picture geometry, configurable `RowAlign`, `ExactDepth` preservation,
  address-space preflight on 32-bit targets, and band-independent sample hashes.
  Re-export `BandLayout`, `BandedPixelBuffer`, and `DEFAULT_MAX_BAND_BYTES` at
  the `zenpixels` crate root; axis-swapping banded orientation lives in
  `zenpixels-convert` (`orient_into` / `BandedPixelBufferConvertExt::oriented_into`)
  so scalar fallback cannot shadow cache-blocked SIMD transpose.

- Generalize planar ownership over `PlaneStorage` / `PlaneStorageMut`, preserving
  aligned, pooled and shared owners. Add recoverable planar parts transfer
  (`2ce00f93`).
- Unify `StorageSample` and `PlaneSample`: typed/aligned and runtime plane storage
  carry all ten native sample types, including signed/wide integers and F64.
  Numerical CodePlane support remains U8/U16. Wide/signed planar hashes mask
  unused payload bits while retaining existing portable goldens (`2ce00f93`).

- Owned `PlanarBuffer` / `AnyPlaneBuf` and writable `PlanarSliceMut` /
  `AnyPlaneMut` adopt or borrow independently strided planes. Shared layout,
  geometry and alpha checks; no allocation when adopting existing owners or
  borrowing views. Layout remains Vec-backed (`c8949ec2`).

### QUEUED BREAKING CHANGES

- Validate layout and color at `PixelFormat::new`. Add checked const
  constructors for `SampleLayout` and `PixelFormat` and checked packing
  for sample and plane layouts. Format changes that can violate compatibility
  return `Result`. Read descriptor fields and `ColorOrigin` through accessors.
  Raw color declarations remain available through `ColorOrigin` (`bf1d13be`).

- `PlanarBuffer<P>` and `PlanarSliceMut<'a, P>` carry concrete plane owner types;
  the latter replaces the initial two-lifetime-only review signature. Explicit
  empty owner lists need a sample/owner type annotation. `PlaneSample` becomes
  an alias of the shared `StorageSample` trait; plane enums gain native variants
  (`2ce00f93`).

- `PlanarSlice::planes()` returns an exact-size iterator of borrowed plane
  values instead of a descriptor slice, allowing allocation-free views of
  owned and writable storage. Use `plane(index)` for checked indexed access.
  Existing constructor and interpretation accessors are unchanged (`c8949ec2`).

# zenpixels-convert

## [0.5.0] - Unreleased

Greenfield 0.5 transfer-function-aware pixel converter, HDR tone mapper, ISO 21496-1
gain-map engine, orientation/transpose suite, codec negotiation, and pluggable CMS
adapter (`#![forbid(unsafe_code)]`, `no_std + alloc`, MSRV 1.89).

See [`docs/migration-0.2-to-0.5.md`](docs/migration-0.2-to-0.5.md) for the complete
0.2/0.4 -> 0.5 migration guide.

### Added

- `PixelFactsExt::measure_and_attach_facts` refreshes attached sample claims
  in one scan on a `PixelBuf` or `PixelView`.
- **Cohesive planning & execution:**
  - `ConvertPolicy` (`default() == lossless()`, `permissive()`, `working_linear()`,
    `display_sdr()`) with `DepthPolicy`, `AlphaPolicy`, `GamutPolicy`, `RangePolicy`,
    `LumaCoefficients`, `LumaDomain::{Encoded, LinearLight}`, `allow_icc_substitution`,
    `allow_approximate`, `with_cms()`, and `with_accelerators()`.
  - Stateless `Send + Sync` `RowPlan` (zero heap allocation per `convert_row` /
    `convert_row_at`, `source_format()` / `destination_format()`), whole-image
    `ImagePlan`, 3-arg `convert_to_buf`/`convert_into` (plus `*_with_peak`),
    `OutputPlan` (`OutputSignaling`, `ResolvedSignaling`, `source_format()` /
    `destination_format()`) + `adapt_for_encode`,
    `Negotiate` (over `&[PixelFormat]` capability tables), and
    ergonomic wrappers (`to_rgb8`, `to_rgba8`, `to_gray8`, `to_bgra8`). Planners
    accept `impl AsRef<PixelFormat>` (zero-clone `&PixelFormat` or owned
    `PixelFormat`) and exact math for all 16 H.273 Table 3 transfer functions with
    0-bit SCALAR/SIMD parity.
  - `compact`: free functions `analyze_compaction(&view)` → `CompactionReport`
    (`requires_alpha`, `requires_chroma`, `requires_u16_precision`, `candidate_format`),
    `compact_to_buf(&view)`, and zero-reallocation
    `compact_in_place(&mut buf, AlphaCompaction::{RetagOpaque, DropUnusedLanes})`.
- **Fast paths & SIMD acceleration:**
  - Hybrid zero-scratch scalar core + opt-in `accelerators::Accelerators` (`fast` feature,
    default-off for minimal library codegen).
  - Direct encoded `U8` RGB/BGR/RGBA/BGRA -> Gray8 SIMD fast path (`LumaDomain::Encoded`
    default, matching 0.2/0.4 semantics and neutral exactness at ~22 GiB/s on 4K).
  - Integer `u16x16` / `u16x8` SIMD `RGBA8`/`BGRA8` straight -> premul (0-bit exact
    in both `Round` and `Truncate` modes).
  - Opt-in (`allow_approximate`) 4096-LUT `Linear F32 -> sRGB U8` fast path
    (`<= 1 LSB` vs exact float, 0-bit identical across SIMD tiers) alongside 2×8
    unrolled exact SIMD.
- **HDR, Gain Maps, Orientation, Planar Reconstruction & Measurement:**
  - `gainmap` feature (namespaced under `zenpixels_convert::gainmap::*`): ISO 21496-1 /
    UltraHDR reconstruction, extraction, and resampling (`GainMapApplier`,
    `GainMapApplyConfig::{from_headroom_stops, from_display_boost_linear}`,
    `GainMapRowExtractor` with decoupled 1/3-ch image vs `Shared`/`PerChannel` metadata
    arity, `apply_gain_map_with`, `apply_gain_map_oriented` propagating `Passthrough`
    orientation onto the output `PixelBuf`, `extract_gain_map`, `extract_gain_map_only`,
    `bake_dual_layer_orientation`, `bake_dual_layer_orientation_after`).
  - `bt2446a` feature: `Bt2446A::pipeline_managed()` and explicit typed
    `Bt2446A::with_peaks(hdr_peak: Nits, sdr_peak: Nits)`.
  - `orient`: all 8 EXIF orientations (`apply_orientation`, `apply_orientation_into`,
    `apply_orientation_owned`, `apply_orientation_banded`, zero-alloc
    `apply_orientation_banded_into`, plus buffer-carried `bake_orientation`, zero-copy
    `bake_orientation_owned`, and `bake_orientation_banded`) with cache-blocked SIMD
    transpose (`fast-transpose`).
  - `measure`: `measure_content_light_level`, `measure_histogram`,
    `LightLevelHistogram::{new, bins, merge, quantile_nits, to_robust_content_light_level}`,
    and `measure_max_smoothed` (3-tap mirror-padded box filter).
  - `codes`: `CodeMap::{map_code, map_word}` and `unpack_code_planes_into`.
  - `planar` & `ycbcr`: lossless ITU-T H.273 Table 4 `YcbcrMatrix` (`Identity`,
    `Bt709`, `Fcc`, `Bt470Bg`, `Bt601`, `Smpte240M`, `YCgCo`, `Bt2020`,
    `ChromaDerivedNcl`), siting-exact `ChromaUpsample::{Nearest, Bilinear}` +
    `PlanarReconstructionOptions`, and unified `reconstruct_planar_to_buf`, zero-alloc
    `reconstruct_planar_into` (validating destination color compatibility), and
    `reconstruct_planar_f32` supporting YCbCr, GBR, planar RGB (`U8`/`U16`/`F32`),
    and monochrome targeting `U8`/`U16`/`F32` `RGB`/`RGBA`/`BGR`/`BGRA`/`RGBX`/`BGRX`/
    `Gray`/`GrayAlpha` with full `hdr`/`origin`/`orientation` propagation.
- **Pluggable CMS (`CmsBackend` / `CmsTransform`):**
  - `MoxCms` (`cms-moxcms`) with explicit refusal of `AbsoluteColorimetric`, float
    `D2B*`/`B2D*` MPE tags per active intent, and unequal adjacent RGB TRCs, plus
    `cicp`-cleared curve evaluation on both explicit ICC and synthetic Linear/Gamma22
    profiles.
  - `Lcms` / `LcmsUnoptimized` (`cms-lcms`) pure-Rust Little CMS adapter supporting
    float MPE, `AbsoluteColorimetric`, CMYK, and Lab/XYZ ICC profiles.

### Fixed

- Fixed SMPTE ST 428-1 (`Transfer::DciCinema`) OETF clamping before multiplying by
  `48.0 / 52.37` (and pre-OETF `[0, 1]` `ClampUnit` under `GamutPolicy::Clip`),
  which previously truncated projector peak white (`52.37 / 48.0`) to `63375` instead
  of `65535`.
- Fixed `OutputPlan` bypassing `AlphaMode::Opaque` canonicalization when alpha was
  unverified (stays zero-copy when `SampleFacts::all_opaque` is proven), and fixed
  `RowPlan` `src == dst` unverified `Opaque` canonicalization on packed-word layouts
  such as `RGB10A2`.
- Fixed `OutputPlan` silently stripping `HlgMode::Display` rendering parameters under
  `OutputSignaling::CicpOnly` and `OutputSignaling::Auto` (now returns
  `ConvertError::OutputSignalingUnavailable`).
- Fixed `OutputPlan` accepting `MetadataOnly` ICC profiles for structured RGB/Gray
  destinations (now requires `IdentificationUse::MatrixTrcSubstitution`).
- Fixed `MoxCms` vs `Lcms` colorimetry parity across U16, F32, and CMYK F32:
  - `MoxCms` now disables Q2.13 fixed-point quantization on `U16` (`prefer_fixed_point`
    on `U8` only), normalizes generated CICP RGB profiles to ICC PCS D50 white
    (`with_pcs_white`), and runs CMYK F32 -> sRGB through linear + BPC + exact
    `linear-srgb` encoding.
  - `Lcms` disables 16-bit CLUT pipeline resampling (`NO_OPTIMIZE`) for `U16`/`F16`/`F32`
    while retaining fast AVX2 optimization for `U8`.
  - `RowPlan` CMS routes now enforce `GamutPolicy::Clip` on non-HDR `F32` color channels
    (preserving alpha and leaving `GamutPolicy::PreserveExtended` unclipped).
- Fixed `Negotiate` skipping scene-linear HDR pre-checks when `tone_map_hdr_to_sdr`
  is enabled on unbounded float sources.

### Breaking Changes (vs 0.2 / 0.4)

- `PixelFactsExt::validate_samples` returns `PixelCheckError` with a
  view-relative pixel for either bounds policy. `verify_facts` returns
  `FactVerificationError` identifying the failed claim.
- Replaces `ConvertPlan` / `RowConverter` / `ConvertOptions` / `ConversionSpec` with
  `RowPlan` / `ImagePlan` / `ConvertPolicy`.
- Replaces `PluggableCms` / `RowTransform` / `RowTransformMut` with `CmsBackend` /
  `CmsTransform`.
- `icc-db` is now **default-off** (opt-in when CICP -> ICC synthesis beyond bundled
  compact profiles is required without a runtime CMS).
- Removes legacy Cargo features `planar`, `hdr-experimental`, `introspection`, and
  `zencms-lite` (use `oklab`, `hdr-transfers`, `gainmap`, `perceptual`, `bt2446a`,
  `icc-db`, `cms-moxcms`, `cms-lcms`, `fast`, `fast-transpose`).

## [Unreleased]

### Added

- Replace compile-time `caps` / `ConverterProfile<const CAPS: u64>` with a hybrid
  universal fast-FMA scalar core + opt-in SIMD accelerator architecture (`accel` module,
  `Accelerators` const struct, `ConversionSpec::fast`, `ConversionSpec::with_accelerators`,
  and opt-in default-off `fast` Cargo feature):
  - Every valid native pixel pair executes via a single-pass, zero-scratch fast-FMA
    scalar engine (`universal.rs`) that matches the x86-64/AArch64 SIMD kernels
    bit-for-bit (0-bit parity across the 1,000+ `row_partition` digest matrix; `+402 B`
    on `wasm32 -Oz +simd128` for `precise-portable`).
  - Unused SIMD kernels dead-strip cleanly (`0` SIMD conversion kernels linked by default;
    `-64%` on x86-64 `-Os`, `-65%` on x86-64 `-O3`, `-61%` on `wasm32 -Oz +simd128`
    compared to `enable_all()`).
  - Top-level binaries can enable full SIMD in one line via `accel::enable_all()`,
    `accel::enable_web_sdr()`, `ConversionSpec::fast(opts)`, or `features = ["fast"]`
    (kept default-off so library crates never pull SIMD bloat via feature unification).
- Bump `archmage` / `magetypes` to `0.9.33` and `magemath` to `0.1.1` (single-lane
  `ScalarToken` `Powf`/`Expf`/`Logf` with `Portability::BitExact`).
- Add `ConvertError::FeatureRequired { feature, from, to }` so builds with
  `perceptual`, `oklab`, or `hdr-transfers` disabled report the exact Cargo
  feature to enable (including cross-crate `zenpixels/perceptual` unification
  and same-transfer PQ/HLG gamut or matte compositing), and preserve typed
  `ConvertError` through `ZenCmsLite` instead of wrapping
  it as an opaque `CmsBackend` string.
- Add granular Cargo features (`oklab` default-on, `hdr-transfers` default-on, `perceptual`
  default-off forwarding `zenpixels/perceptual`, with `hdr-experimental` implying
  `oklab` + `hdr-transfers`) so SDR-only or custom-feature builds compile out unused
  color models and HDR transfer kernels (`0a238b57`).
- Add 129-path 4K UHD (`3840 × 2160`) conversion regression benchmark suite
  (`benches/bench_4k_paths.rs`) and baseline (`benchmarks/baseline_4k_2026-11-21.md`,
  `da787b7f`).

### Changed

- Eliminate scalar SIMD tail codegen via shared padded-chunk remainders across `float_simd`,
  Oklab, `gamut_matrix_f32_tier`, `multiply_color_channels_tier`, and `f16_alpha_chunked`,
  route `u16` luma through chunked `f32` SIMD (`7.3×` faster 4K `rgba8_to_graya8`), move
  scalar fallback tiers `#[cold] #[inline(never)]`, optimize `step_matte_srgb_u8` /
  `step_matte_f32` (`+13%` / `+75%` faster at 4K), and sync `linear-srgb` `ae83f194`
  (`5.8×` faster 4K PQ decode; `01cf0bed`).
- Replace `garb` floating-point depth and RGBA `f32` alpha kernels with `magetypes`
  SIMD kernels (`garb 0.2.9`, `default-features = false`, no `experimental` or
  `garb` float ops): 2-op 0-ULP binary geometric-series split for `u8 -> f32` and
  `u16 -> f32` (0-ULP exact without hardware division or FMA), 1-FMA magic-bias
  nearest half-up quantization (`12_582_912.0` / `0x4b40_0000`, 0 mismatches
  across all `1,065,353,217` `f32` values in `[0.0, 1.0]`) with three-tier
  `FloatFacts` clamp specialization (`UNIT_CLEAN` 0-op unclamped, `NO_NAN` 2-op
  `max_fast`/`min_fast`, untrusted 3-op `simd_ge + and + min_fast`), outer-loop
  WASM `relaxed-simd` sentinel FMA probe falling back to exact `f64x2` SIMD when
  unfused, `to_i32_fast()` SIMD `DepthPolicy::Truncate`, and 0-ULP RGBA `f32`
  premultiply/unpremultiply.
- Adopt `magetypes 0.9.32` `min_fast`/`max_fast`/`to_i32_fast` across `fast_gamut`
  and `hdr::measure` `NaN`-clean SIMD loops, and vectorize `PureGammaOutput` RGB/RGBA
  transforms via 8-wide `magemath 0.1.0` `Powf` dispatched once per buffer under
  `#[attune(dispatch)]` (`.caller()`, canonical bit-exact `highp`).
- Inline the 8 non-core `u8` layout, BT.709 fixed-point luma, `u8 -> u16` depth, and
  `u8` RGBA premultiply helpers directly into `zenpixels-convert` under
  `#[attune(dispatch)]` so `zenpixels-convert` depends only on core `garb::bytes`
  byte swizzles (`default-features = false`, zero `experimental` items).
- Eliminate `-4,749` instructions (`135,518 -> 130,769` on `x86-64-v3`) and `-254`
  `panic_bounds_check` / `-22` `slice_index_fail` sites across `fast_gamut`,
  `convert_kernels`, and `scan` via fixed-array `&mut [f32; 24]` / `&mut [f32; 32]` /
  `&[u8; 32]` `#[rite]` boundaries, nested `as_chunks::<CHANNELS>()` + `as_chunks::<8>()`
  `gamut_matrix_f32_tier` deinterleave/re-interleave, pre-sliced `as_chunks` layout/luma/
  alpha/Oklab loops, and fixed-window `first_chunk::<97>()` / `<49>()` / `<25>()` +
  chunk-zipped `512 B` block predicates in `scan`.
- Depend on published crates.io `archmage 0.9.32`, `magetypes 0.9.32`, and
  `magemath 0.1.0` (forwarding `std` and `avx512` to `archmage`/`magetypes`/`magemath`),
  sync `garb 0.2.9` (`457ff8b9`) and `linear-srgb 0.6.13` (`f2430c90`), and migrate
  all `linear_srgb::tf` callers to `linear_srgb::default`.
- Use the checked Magemath power profile for extended gamma.

### Added

- Add sealed `PackedSource` and `PackedSink` traits plus unified
  `RowConverter::convert`, `OutputPlan::convert_into`, and `orient_into` at
  `zenpixels_convert` root so `PixelSlice`, `PixelSliceMut`, `PixelBuffer`, and
  `BandedPixelBuffer` work uniformly without extension-trait imports or
  single-band overhead.

- Add `ConversionSpec::with_float_facts`, `input_float_facts`/`output_float_facts`
  on `ConvertPlan`, `RowConverter`, and `OutputPlan`,
  `ConvertError::FloatFactsUnsatisfied`, automatic step-by-step floating-point
  trust propagation, and bit-exact const-specialized Oklab, extended Gamma 2.2,
  PQ, tone-map, matte, truncation, and perceptual kernels.

- Add `BandedPixelBufferConvertExt` (`oriented_into` using cache-blocked SIMD
  transpose across band intersections, `scan_source_precision`, and
  `check_opaque`), `RowConverter::convert_bands` band zipper, typed
  `RowConverter::convert_rows` alongside `convert_raw_rows`, and fallible
  `LightLevelHistogram::try_merge`.

### QUEUED BREAKING CHANGES

- Read `NegotiatedFormat` and `CompactionReport` through accessors. The
  compaction report describes the pixels it was measured from (`bf1d13be`).

- Compile validated encodings with `ConvertPlan::build` or `select` (returning
  unified `At<ConvertError>`), steer selection with optional `ConvertIntent` and
  `Provenance`, prepare row workers via `ConvertPlan::prepare` or
  `prepare_shared`, and compose materialized boundaries with `then`.
- Use a fallible `PluggableCms` builder and row transform. Finalize through
  `OutputPlan::build` and `EncodeReady::copy_from` or `from_owned`.
- Choose a `GamutPolicy` and explicit permissions for unchecked alpha removal;
  unverified `Unknown` ↔ known transfer changes require an authoritative
  `ColorContext` or explicit `ConvertPlan::relabel_transfer`. Enable
  `introspection` for `PlannedStepInfo`, `AccuracyContract`, `SemanticEffects`,
  `KernelTier`, `ConversionCost`, and `LossBucket` diagnostics.

# zenpsy-api

## [Unreleased]

- zenpsy-api: borrow native map planes and grid/semantics through typed and erased
  assessments; add checked no-reference scoring and explicit paired/cached
  composition (`71ab39be`).

- Add stackable erased metric/results and an optional object-safe prepared-reference
  extension for heterogeneous collections without an orchestrator dependency.

- Simplify the unpublished IQA contract to typed native assessments, named score
  views, configured identity, classified errors and optional prepared references.
  Move runtime erasure, persistence policy and diagnostic processing to consumers.

### QUEUED BREAKING CHANGES

- Unpublished zenpsy-api metadata fields become private; use accessors/builders.
  MapGrid construction is checked. The GPU variant uses `Backend::gpu`
  (`e53e3ea1`).


- Remove the duplicate `PixelFormat::create_from` constructor; use `from_parts(sample, layout, None)`. Remove root `at` and `ResultAtExt` reexports; import those from `whereat`. Retain the public encoder adaptation module and its raw-row/Cow entry points for existing codec consumers.

This companion remains an unpublished review API; no release is authorized.

### Added

- Rework the planar IQA review on the unified main pixel interpretation contract
  (`591d87a6`): use existing native code/layout readers and unchanged authoritative
  color metadata; no normalization or inferred HLG rendering. Packed and planar
  operation admission now share request and resource checks.

- Optional standard planar ingress, owned reference preparation and checked
  lending of structured assessments, including stacked erasure and heterogeneous
  prepared collections (`e53e3ea1`, `20cbfe10`). Named map requests refuse missing
  outputs; erased validation visits outputs without boxed iterators.

- Still-image metric contracts with rich results, native plane validation,
  persistent identity, map geometry/folds, real reference reuse and conformance
  controls. No metric implementations or video session contracts are included.

### Changed

- Use a plain Vec for per-assessment borrowed output-key validation, retaining
  fallible growth and empty/duplicate-key errors. Keys remain
  owned by native descriptors; no static registry or copied name set is added.

- Name the unpublished shared contract `zenpsy-api`, with the Rust
  namespace `zenpsy_api`; retain `iqa` as a consumer-local alias.

### Fixed

- Refresh the explorer standalone lock after the converter's pastey migration;
  retain its locked WASM lint gate and expose `just explorer-boundary-check`.

## 0.3.1 cleanup — release reconciliation (2026-09-28)

### Fixed

- Restore efficient native-code hashing with contiguous reads and whole code
  block serialization; preserve component strides and portable digests (`6ce0d349`).

- Require normalized byte equality after paired-fingerprint filtering before
  replacing ICC bytes with a bundled canonical profile (#150).

- Reject Undefined interpretation for real planar Alpha roles; make current
  ColorContext predicates follow the selected profile authority (#150).

### QUEUED BREAKING CHANGES

- ICC `normalized_hash` returns `(u64, u32)`: retained FNV-1a64 plus full MurmurHash3_x86_32. Both components are required for recognition and known-profile normalization (`8e1d9e47`).

- Remove the unshipped speculative `NativeCodeSlice` / `NativeCodeError` and
  `codes::{native_to_u16, u16_to_native, NativeConversionError, NativePadding}`.
  Interleaved U8/U16 callers use `CodePlane::component` and `codes::to_canonical`;
  shared encoding descriptions and exact ST2086 carriage remain (`92ef77ae`).

- Unify native integer encoding in `SampleEncoding`; remove the unshipped
  duplicate `NativeEncoding` (`c4c3352d`).
- Remove infallible `RowConverter::clone`; use `try_clone` for workers that may
  refuse cloning (`6be5db6f`).
- Enforce alpha/layout consistency in every descriptor constructor (`9297c114`).
- Return descriptive `DescriptorError` results from `PixelDescriptor::try_new`
  and `try_new_full` instead of `Option` (`0cc49ab6`).

### Fixed

- Retain identification but remove CMS substitution permission for sRGB hash
  `6a669bf1e1bf97d6`: requalification exceeds the existing colorimetric
  tolerance. See [the retained-original audit](docs/icc-retention-audit.md).

- Validate in-place adaptation targets before rewriting pixels; invalid alpha
  descriptors return an error without changing storage. Apply one RGB/BGR-to-gray
  luma-policy check before built-in or CMS construction (`f8d05990`).

- Direct MoxCms HLG crossings decline instead of bypassing explicit display
  rendering; qualify authority and allocation/extraction contracts
  (`2cf54240`, `3b442ffd`).
- Compile public adapter examples and correct sample-stride, P3 export and
  typed-allocation guidance (`b64772c0`).
- Preserve distinct error origins instead of routing them through shared
  trace-producing closures. Inline error-mapping closures remain supported.
- Keep each conversion operation with its descriptors and scale; preserve
  policy across channel swizzles and compositing rewrites (`0e309692`).
- Resolve output white/context consistently across allocating, into, adaptation
  and finalization paths (`efe55343`).
- Handle cropped final-row splits, empty channel swaps and wide integer channel
  removal without assuming full padding or sixteen-byte pixels (`9297c114`).
- Preserve F16 alpha payloads and share histogram binning between bodies/tails;
  positive percentile ranks cannot select an empty bin (`e29bca51`).
- ICC generation refuses missing qualification and truncated curves, evaluates
  type-2 parametric curves and checks all RGB channel curves (`8309b21b`).


Includes all 0.2.17 behavior fixes and `SampleEncoding`, then removes:

- All estimation APIs and implementation, even with the compatibility feature.
- Core HDR measurement and its percentile policy; root HDR type aliases.
- Unwired `OutputMetadata::hdr`, legacy `HdrMetadata`, and naive global
  Reinhard/exposure helpers. HDR types live under `zenpixels::hdr`.
- Ambiguous `convert_to_sdr`; use `convert_to_sdr_measuring_peak` or supply a peak.
- Previously selected planar/packed adaptation/into_vec/requires_cms APIs.

Seal the concrete-type conversion extension traits and `CllMeasure`. Keep
`Pixel` and CMS plugin traits open. Preserve no-op compatibility feature names.
See `docs/finalization-release-contract.md` for semantics and release gates.

## Release reconciliation — 0.2.17 bridge (2026-09-28)

- Integrate checked native `sample::SampleEncoding` from #76.
- Finalization attaches matching current color context on identity and converted
  output; SameAsOrigin lowers original YUV signaling to full-range RGB output.
- ICC premultiplied conversion uses prepared F32 rows around the CMS, avoiding
  intermediate integer quantization. CMS paths cannot bypass HDR→SDR peak policy.
- Add explicit `OutputProfile::normalize_known_icc`, sharing core's normalized
  hash and recognizing exact bundled fingerprints only. No new dependencies.
- Estimation always warns, even with `estimation-experimental`; remove it in 0.3.
- Deprecate root HDR type aliases and core measurement percentile policy; use
  `zenpixels::hdr` and explicit conversion-crate measurement.
- Refuse SMPTE 240M TC7 as BT.709; retain unsupported CICP for a capable adapter.
- Record finalization/release expectations and add a local interactive sample,
  storage, color-authority and media scenario explorer.

# Changelog

## [Unreleased]

- Upgrade `archmage` and `magetypes` to `0.9.33` across workspace crates and
  active tools/benchmarks; migrate `tools/jzazbz-bench` `mul_add` calls to
  `mul_add_relaxed`. Remove banned Intel macOS runner from `icc-profiles`
  workflow and set `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined`
  on `i686` `cross` jobs.

- Add explicit HLG display rendering with validated peak, black and system gamma,
  an opt-in reference preset, coupled OOTF/inverse and shared row/buffer planning.
  HLG compositing now requires rendering conditions and a white anchor.
- Preserve unusable authoritative ICC declarations during grayscale reduction;
  companion CICP no longer replaces them. Exact alpha/depth reductions and
  qualified ICC gray replacement remain supported (`11266ff8`).
- Add strided native integer code views, explicit U16 canonicalization and
  encoding with padding policy, and exact raw ST2086 carriage. RGB565 requires
  unpacking; signed/wide numerical conversion remains unsupported.
- Use qualified compact P3/sRGB and P3/BT.709 exports without `icc-db`, preserving
  historical compatibility constants. Add native libultrahdr and C LCMS gates.

- Add checked plane byte-stride access and per-plane layout validation while
  preserving `PlanarLayout::new(Vec<PlaneSpec>)` and growable ownership.

- Integrate HDR luminance intent with one explicit-option/context/refusal rule.
  Keep shared precision facts in core and move selection policy and chain
  planning to `zenpixels-convert::precision`; the capacity predicate does not
  promise lossless pixels.

- Integrate the qualified CMS/export stack and ICC-authority guard. Run the
  six-platform CMS workflow on main, retain all historical failure receipts,
  and stop tracking Python bytecode (local caches remain intact).

- Regenerate corrected H.273 exports after independent color qualification:
  149 RGB and 164 gray mappings, explicit white/adaptation, accurate gamma,
  logarithmic inverse endpoint and ST428 luminance. PQ has bidirectional
  float and conventional pipelines with 10,000-nit luminance; targetless HLG
  refuses synthesis. Preserve all historical recognition keys; fresh bundle
  fingerprints remain metadata-only. Qualify the four-entry-only LCMS absolute-intent correction
  on a frozen-source descendant.


- Refuse HLG ICC export without a rendering target; keep native CICP where
  permitted. Stage explicit H.273/PCS-D50 export definitions and dense analytic
  controls. The final qualified bundle includes the subsequent PQ representation work;
  `7dcc7166` and `2024ced4` preserve the intermediate investigation.
- Keep historical bundle hashes as identification metadata, requiring a CMS
  until complete substitution is qualified; honor that permission in the sRGB
  shortcut. Decline unsupported float DToB/BToD ICC pipelines in MoxCMS so a
  configured capable backend can handle them (`48eb12ea`, `a9da5a59`).

- Add opt-in `cms-lcms` / `Lcms` alongside `MoxCms`, using the pinned pure-Rust LCMS port. Select either through `PluggableCms`; backend defaults are unchanged (`4b96fd7d`).

- Correct the standalone Rust-LCMS contract adapter to request relative
  colorimetric intent. Add a paper-white regression and exact Rust/C bundle
  and CMYK controls; product conversion defaults and bundled ICC bytes are
  unchanged (`9219c5de`).

- Require released archmage/magetypes 0.9.31 and moxcms 0.9.2 in active
  conversion tools. Retain the pure-gamma range/sign guards and existing
  numerical source patches. The separately reviewed RGB ICC bundle proposal
  records changed decoded color; no pixel threshold is relaxed.

- Regenerate the CICP ICC bundle with a D50 PCS header and four-byte-aligned tags. Preserve every tag payload and retain identification of older profile bytes while adding the new hashes. All 334 generated profiles pass independent libpng/Little CMS container checks.

- Preserve the standalone, unpublished moxcms gamma diagnostics and paired benches in `benchmarks/moxcms-gamma`, with pinned source reconstruction and hashes for all six original experiment arms.

### Added

- Opt-in `hash` feature: pixel/plane Hash and `hash_with(HashInclusions)`; see `docs/hashing.md` (`8e1d9e47`, `19077ac1`).

- `icc::normalized_eq` provides exact equality under the shared metadata-header
  normalization, used before canonical ICC replacement (`8e8c5c7c`).

- CMYK native-layout and multi-CMS qualification tools; see [coverage and limitations](docs/cmyk-cms-qualification.md). No backend default or pixel expectation changes.

### QUEUED BREAKING CHANGES

- Rename `ConvertError::HlgOotfNotImplemented` to `HlgRenderingRequired`; the
  implementation exists and callers must supply rendering conditions.

- HDR transfer conversion now requires explicit or context-supplied SDR white; buffers measure source peak by default for tone mapping, while row plans require an explicit peak. HLG light-domain conversion refuses until its display OOTF is implemented. Quantization retains actual source primaries.

See the 0.3.1 candidate entries below for the approved breaking release queue.

### Added

- `hdr::Nits`, `hdr::HdrPeak`, HDR intent on `ConvertOptions`, declared source peak on `ColorContext`, and `convert_to_with_options` on buffer/slice extension traits.

- Pixel Format Explorer on GitHub Pages, with a CI-built WASM converter, conversion plans and byte comparisons (`5a97b0dd`).

## [0.3.1] — unreleased candidate

- `zenpixels::precision`: the rule for what a chosen format may drop, in `docs/precision-policy-design.md`. `SourcePrecision` says what a source really carried, `ConversionPolicy` and `ConversionResolver` decide among `ConversionOffer`s, and `plan_chain` does so across a job's nodes. `PixelSliceConvertExt::scan_source_precision` measures what a decoder couldn't state, so `zenpixels-convert` now depends on `enough`.
- `adapt_for_encode` and `adapt_raw_rows_for_encode` pick a supported format that holds the source when one exists. RGB16 with `[RGB8, RGBF32]` on offer used to narrow to RGB8, because that's less work.

- `MoxCms` at F32 no longer returns unrelated values from pure-gamma curves: ProPhoto (0.5, 0.5, 0) into sRGB was (1, 1, 0) with clipping on, and black was about -2.1e9 without it. The adapter now applies a single-value `curv` itself on RGB and gray sources and on gray routes, and keeps a negative sample's sign from a table source. Values the backend's fast power can represent keep their bits. See `benchmarks/pure_gamma_f32_2026-11-05.md`.
- `MoxCms` 8-bit routes that go through F32 get the same fix: gray 1.8 of 0 into gray 2.2 was 255, and ProPhoto (128, 128, 0) into Adobe RGB was (255, 255, 0). Routes into sRGB's curve take the matrix kernels and don't change.

- New test: premultiplied ICC samples keep every bit through `OutputPlan::new_preserving_samples`, with no CMS.

- `Cmyk8` through `MoxCms` now gives `CmykF32`'s color, rounded, including its black-point compensation: on 49 real profiles to sRGB they differed by a mean of 17.8 codes. RGBA targets get the same transform as RGB. `Cmyk8` is 44% slower and `CmykF32` 6 times faster (`benchmarks/cmyk8_bpc_2026-11-05.md`).

- **Breaking:** views and buffers accept any stride that is at least `width * bytes_per_pixel` and a multiple of the sample size, so RGB8 rows 8 bytes apart and f32 RGB with 16 bytes of padding are borrowed as they are. A stride off a sample boundary now returns `AlignmentViolation`; constructors no longer return `StrideNotPixelAligned`. Code that divides `stride()` by the pixel size must stop: it misreads these rows silently. Issue #91.
- `PixelBuffer::try_as_imgref` and `try_as_imgref_mut` retain their `Option` signatures and return `None` for a stride that `imgref` cannot express or an incompatible descriptor. Failed mutable borrowing preserves exact-depth evidence. Typed `as_imgref` and `as_imgref_mut` reject an unrepresentable stride before reading anything.
- `try_typed` also requires the stride to suit the pixel type's alignment, which only a custom over-aligned `Pixel` notices.

- Docs: JPEG XL color authority cites ISO/IEC 18181-1, and AVIF lists its ICC encode.

- `gamut_clamping_scenarios` runs again, with a resampling filter in the test file that matches zenresize to 2.3e-4 on its image. It also checks that unclipped F32 keeps what a kernel's lobes produce through an sRGB round trip, and that `RowConverter`'s U8 output clamps them.

- README review callouts match the code: the authority rule, constructor geometry and in-place retag refusal exist, and output metadata no longer disagrees with pixels on the paths the review reproduced. The limits that remain true stay listed.

- Fallible pixel-buffer constructors request allocator-zeroed bytes directly, retaining allocation errors.

- **Breaking:** removed `cms::ColorManagement`, `finalize_for_output` and the colorant-based `identify_profile` with them. Use `PluggableCms` and `EncodeReady::finalize`; `zenpixels::icc::IccIdentification` identifies profiles. zenpipe's `IccTransformSource` and `job` need migrating at the pin bump. `builtin_profiles` stays: it's `pub(crate)`, and zenjpeg's XYB plan names it.

- `SynthesizedIcc::for_gray_cicp` gives the GRAY-class profile for a gray image.
- **Breaking:** `ColorPrimaries::white_point` returns `Option`, `None` for unknown primaries. `ColorAuthority` is `#[non_exhaustive]`. `PixelDescriptor::try_new` refuses a layout with alpha and no mode, or the reverse. Typed views of padding formats no longer read padding as alpha. `hdr::SoftCompress` needs `hdr-experimental`.
- **Breaking:** removed `PixelSliceMut::{upgrade_to_rgba, upgrade_to_bgra, matte_to_rgbx, matte_to_bgrx, strip_alpha_to_rgbx, strip_alpha_to_bgrx}`, which relabeled pixels as sRGB and double-multiplied premultiplied alpha. Nothing used them. `zenpixels_convert`'s `AlphaPolicy::CompositeOnto` composites.
- **Breaking:** removed the deprecated `ConvertOptions::forbid_lossy`. `retain_channels` has the same policy values; `new_preserving_samples` is the path that keeps samples exact.
- Moved the garb patch to a rev that accepts archmage 0.9.31 and brings garb 0.2.9's rounding fixes. F32 and F16 to U16 now round to nearest, so 336 of the 2,172 digest conversions change by at most one U16 code; `row_partition::EXPECTED_DIGEST` is updated.
- `RowConverter` implements `Debug`. `image_interop` maps `YCgCoRo`. `UnspecifiedMatrixError` implements `Error` without `std`. `GrayAlpha` pixel impls no longer need the `rgb` feature. `__trace_ops` is public only with its feature. Both crates package their license files.

- New feature `bt2446a`, which implies `hdr-experimental`, holds the BT.2446 Method A curve. **Breaking for `hdr-experimental` users:** `hdr::Bt2446A` needs it, and `new_with_hdr_config`, `convert_to_sdr` and friends return `NoPath` without it unless a `ToneMapper` is injected. At opt-level 3 it adds 63,696 B; the machinery alone adds 24,920 B.

- Fast U8 gamut kernels give each pixel the same result wherever it sits in a row. The tail used different arithmetic.
- `ConvertPlan`: cross-gamut U8 from an unknown transfer encodes as the target says, instead of always as sRGB.
- `PixelDescriptor::layout_compatible` separates `CmykF32` from `CmykF32Inverted`. `same_color` sees out-of-range channels. `try_as_imgref` no longer panics on empty buffers.

- `ConvertPlan`: conversions to and from Oklab pass through linear RGB. A non-linear source skipped its transfer function, float sRGB ran it after Oklab and clamped a and b, and cross-gamut sources multiplied Oklab by an RGB matrix.
- `ConvertPlan`: F16 cross-gamut conversion read samples as U8 and wrote half the row.
- `ConvertPlan::new_with_tone_mapper`: a premultiplied source keeps the injected mapper, and a mapper receives the working primaries it asks for.
- `hdr`: removed `LuminanceHistogram`, `ToneMapper::cost_ns_per_mp`, and the `log_avg_luminance` and `luminance_histogram` requests and context fields. Nothing used them, and the plan never supplied them. `ToneMapContext` no longer has a lifetime.
- `PixelSliceConvertExt::adapt_for_encode` honors a current ICC profile, as `convert_to` does, instead of converting by descriptor and relabeling the result.
- `PixelSliceConvertExt::convert_into` replaces the destination's color context. `oriented_into` refuses a destination of a different format with the same pixel size.
- `RowConverter`: with a CMS, a conversion across depths, into gray, or compositing onto a background now gives a result where it refused or dropped alpha. `MoxCms` declines depth pairs the plan can convert.
- `Color::try_new` refuses samples needing alignment above 4 bytes; `AnyColor` holds them. `adapt_raw_rows_for_encode` accepts a last row without padding, and returns an error for a short stride instead of panicking.

- `MoxCms` rounds 8-bit samples to nearest. The backend's 8-bit path comes out low: on Display P3 to sRGB, 40% of its samples miss nearest, for a mean of -0.40 of a code. moxcms 0.9.1's `make_gamma_table_impl` truncates integer gamma table entries for sRGB and BT.709 target curves; its master has the fix, unreleased. Matrix-and-curve profiles now take this crate's kernels with the profiles' own curve and colorants, and the rest take the backend's F32 path. This changes 8-bit output and costs speed: on Zen 4, 1.05 G px/s becomes 416 M on a matrix profile, 396 M becomes 116 M on an RGB table and 216 M becomes 88.5 M on CMYK.
- Fused U8 sRGB kernels round to nearest. A floor-indexed table with one threshold comparison replaces a 4096-entry table that was off by one on about 1.3% of inputs.
- `MoxCms` keeps white between ICC profiles and generated ones: 8-bit white into generated sRGB was (255, 255, 254). Generated colorants now sum to the ICC PCS white.
- `MoxCms` uses low barycentric weights at 16 bits. High weights turned every 16-bit pixel of a table profile into a constant.
- `MoxCms` keeps the sign of out-of-gamut samples on pure-gamma matrix targets. The backend's evaluator lost it: Display P3 into Adobe RGB came out a mean of +2.35 of an 8-bit code high across every 8-bit input, and up to 66 on samples that clip to 0.
- `MoxCms` ignores a CICP tag inside an explicitly requested ICC profile at 8 and 16 bits as it does at F32. The F32 route for 8-bit samples otherwise evaluated the tag's curves in place of the profile's.
- `MoxCms` row transforms honor `width`, and return an error for a row shorter than it. They used to convert the whole slice.
- `cms-contract/` runs each CMS backend through one behavioral contract and against the others: `just cms-contract`. It isn't a workspace member.

- `MoxCms` converts `CmykF32` and `CmykF32Inverted` sources with `build_source_transform`, by the route JPEG XL decoders take through lcms2. To sRGB that is relative colorimetric with black-point compensation. Conversion into F32 CMYK still refuses.
- `MoxCms` falls back to `A2B0` when a table-only profile has no `A2B1`, as ICC specifies. JPEG XL's PQ and HLG profiles need this, and they refused before. Such profiles also keep extended range. `benchmarks/jxl-cms-parity` measures all of this against lcms2 and `zenjxl-decoder`'s own wrapper.

- `hdr::ToneMapper`, a two-phase tone-mapping trait with `Requirements`, `ToneMapContext`, `PreparedMapper` and `StripMapper`, and `ConvertPlan::new_with_tone_mapper` to inject one. `Bt2446A` implements it and stays the one built-in algorithm.
- `Bt2446A` output no longer depends on where a row ends or splits: the tail ran exact `powf` while the lanes ran a polynomial. The lanes now use `pow_midp_unchecked`, so black is 0, not 5.88e-5, and the worst error falls from 49.8 16-bit codes to under 0.1. On 16,384-pixel rows, 70.5 µs becomes 75.1 µs on Zen 4.

- `Color::same_color` (on `ColorConvertExt`) asks whether two colors match whatever their formats, as `==` stays exact.
- BGR8 converts through RGB8, which every route to and from BGR8 used to refuse.

### Fixed: conversions that change primaries

- RGB into gray ran the gamut matrix on gray rows: P3 RGB8 `[200,100,50]` to Gray8 gave `117,117,117,128,0` instead of `114,114,114,114`, and GrayF32 panicked. RGB now changes primaries first. A gray source needs no matrix.
- RGBA into RGB ran the RGBA matrix on RGB rows.
- Across primaries, U16 rows other than PQ and HLG ran 8-bit steps, so RGBA16 P3 to sRGB gave garbage. U8 BT.709 used the sRGB curve, up to 3% off in the darks.
- Narrowing no longer precedes the matrix, so only the last step rounds.
- `ConvertScratch` could put its second half 2 bytes off a `u32` boundary, which panicked on F32 rows at odd widths.
- The matrix kernel's tail rounded unlike its lanes, so `f32` output depended on how a row was split, by up to 28 ULP. `tests/row_partition_parity.rs` and `tests/gamut_across_layouts.rs` cover these.

- API: free functions move onto the types that own them. See the table in
  `docs/public-api/ABLATION-zenpixels-convert.md` for each old and new path.
  - `PixelSliceConvertExt` (new): `convert_to`, `convert_into`, `adapt_for_encode`,
    `check_opaque`, `quantize_to`, `oriented`, `oriented_into`.
    `PixelBufferConvertExt::{into_oriented, try_adapt_in_place}`.
  - `ConvertIntent::{best_match, negotiate}`, `ConversionCost::{between,
    between_with_provenance}`, `EncodeReady::finalize`, `SynthesizedIcc::for_cicp`,
    `Cicp::from_icc`, `IccIdentification::{from_icc, is_common_srgb}`, `ColorModel::from_icc`.
  - `GamutMatrix` is a newtype with a private array, read through `rows()`, with `between`,
    `then`, `inverse`, `apply`, and in-place `apply_row_rgb` and `apply_row_rgba`. `OklabSpace` (new) replaces the free Oklab
    functions and holds both directions. `SoftCompress::new` takes it and can't panic.
- API: removed most of `pipeline` and its feature, `ideal_format`, `best_match_with`,
  `RenderingIntent`, `ColorPriority`, `GamutBoundaryLut`, `measure_exact_depth`,
  `icc_profile_for_primaries`, `display_p3_icc`, `adapt_for_encode_cow`,
  `adapt_for_encode_with_intent_cow`, and `CodesError::Unmeasurable`. `LossBucket` moves to
  the crate root with renamed variants, and `QualityThreshold` becomes
  `ConvertIntent::best_match_within`.
- API: `ConvertOptions::gamut_mapping` with `GamutMapping::{Clip, SoftCompress}`.
  `SoftCompress::compress_oklab_planes`. `AnyColor` for pixels wider than `Color` holds.
  `ColorConvertExt::map_to_gamut`, the CSS Color 4 algorithm, and
  `ColorConvertExt::parse_css`, checked against Color.js.
- Fix: `SoftCompress` solves the boundary directly, without its table. In-gamut colors
  below the knee stay bit-identical, and every SIMD tier gives identical bits.
  `adapt_for_encode_explicit_cow` is now `adapt_raw_rows_for_encode`.
- API: `crop_copy` and `compress_planes` return `Result`. Panicking accessors gain
  `try_` forms: `try_row`, `try_row_mut`, `try_row_with_stride`, `try_sub_rows`,
  `try_sub_rows_mut`, `try_rows`, `try_rows_mut`, `try_crop_view`, `try_with_descriptor`,
  `try_with_alpha_mode`, `try_contiguous_bytes`, `try_copy_to_contiguous_bytes`,
  `PixelDescriptor::{try_new, try_new_full}` and `DiffuseWhite::try_new`.
- Fix: the two encode adapters shared no conversion route. `adapt_raw_rows_for_encode`
  now always goes through `RowConverter::new_explicit`.
- Fix `GamutBoundaryLut::max_chroma` just below hue zero, where a rounded-up hue
  read the table with a blend weight of 256 and returned about a quarter of the
  true bound. `SoftCompress` and zenfilters' soft gamut mapping desaturated those
  colors too far, with a jump of up to 0.18 in OKLab chroma.

Built on the 0.2.17 bridge, with identical migrated signatures and feature names.

- Remove the deprecated legacy `planar` module/re-exports; retain `planar` as a
  no-op feature. Zenfilters carries its own filter-channel mask.
- Remove `requires_cms`, `Adapted` and the three packed `adapt_for_encode*`
  compatibility wrappers; use planning errors and stride-aware `*_cow` adapters.
- Remove `PixelBuffer::into_vec`; use `into_parts` to retain offset/stride/context.
- Remove ambiguous `ColorContext::from_icc_and_cicp`; select current authority
  explicitly. `ColorOrigin` may still retain both original metadata fields.
- Remove estimation APIs, including with `estimation-experimental` enabled;
  retain that feature name as a no-op compatibility flag.
- Seal concrete-type conversion extension traits and `CllMeasure`; keep `Pixel`
  and CMS plugin traits open. Legacy CMS methods/finalizer remain where migration
  is incomplete.
- Both converter versions accept core `>=0.2.17, <0.4.0`; a connected pipeline
  must resolve one core version. Candidate archives are tested before publishing.
- `sample::ChromaSubsampling` gains `Mono` and `chroma_size`; both enums gain
  `Hash`, and `ChromaSiting` defaults to `Unknown`. This is the single
  subsampling/siting vocabulary: `zencodec::frame` re-exports it instead of
  defining its own. `YcbcrToRgbF32` refuses `Mono` as unsupported chroma.
- Add `plane::AlignedSamples<T>` (a `Vec` of 64-byte aligned chunks: index 0 is always
  on 64 bytes, with no `unsafe` and no custom allocator), `plane::AlignedPlane<T>`,
  and `PixelBuffer::try_new_aligned`. `PlaneBuf::alloc` moves to `AlignedPlane::alloc`.
- Rename `PlaneBuf::into_vec` to `try_into_vec`.
- Add `ByteStorage` and `ByteStorageMut`, with `as_bytes` and `as_bytes_mut`, for any `SampleStorage` and `PixelStorage`.
- Rename `plane::PlaneStorage` and `PlaneStorageMut` to `SampleStorage` and
  `SampleStorageMut`.
- Add feature `allocator_api`: `Vec<T, A>` and `Box<S, A>` are sample storage on Rust
  1.100 or newer, gated with `rustversion`; no effect on older compilers.
- Add feature `image` (needs Rust 1.88): `TryFrom` conversions with `image` 0.25 for gray,
  gray-alpha, RGB and RGBA in `u8`, `u16`, `f32`, and every `DynamicImage` variant, without
  copying, plus `PixelFormat` with `ColorType` (10 of 10) and `ExtendedColorType` (14 of 29; `A8` fits as an alpha plane). Color travels with
  packed buffers, and a conversion that would relabel pixels refuses.
- `PixelBuffer<P, S = PixelStorage>`, `PixelBufferParts<S = PixelStorage>` and
  `FromPartsError<S = PixelStorage>`. `PixelStorage` holds a `Vec` of the format's sample
  type, so a decoder's `Vec<u16>` or `Vec<f32>` moves through type-erased carriers. Any
  `ByteStorage` also adopts through `try_from_parts`. `PixelBuffer` stays 72 bytes.
- **Breaking from 0.2:** `PixelBufferParts::data` is `PixelStorage`, not `Vec<u8>`. Use
  `try_into_vec::<u8>()`, or `PixelBuffer::try_into_tight_u8_vec`, which also checks the
  offset and stride. Neither copies.
- `from_vec` treats byte 0 as the first pixel. Before, a misaligned `Vec<u8>` holding wide
  samples failed with `InsufficientData` when exact-length and silently read every sample
  one byte late when longer. It now copies into typed storage in that case.
- `from_pixels` and `from_imgvec` move `u16` and `f32` pixels instead of copying. Add
  `TryFrom<PixelBuffer<P>> for ImgVec<P>`.
- Add `PixelFormat::Bgr8` and `Cmyk16`, `ChannelLayout::Bgr`, and `PixelDescriptor::BGR8` and
  `CMYK16`. They carry samples exactly; numeric conversion refuses with `NoPath`.
- A single `Alpha` plane is a valid `PlanarLayout`.
- Zeroed `PixelStorage` and `AlignedSamples` allocate through `alloc_zeroed`: at 64 MiB and up,
  allocation alone goes from 21 ms to near zero, and allocating then writing is about 10% faster.
- Add `PixelSlice::try_to_tight_buffer`, which copies rows into typed storage without zeroing first.
- Remove `new_simd_aligned` and `try_new_simd_aligned`; `try_new_aligned` allocates aligned
  storage. `offset` and `simd_aligned_stride` remain.
- `ColorAuthority` is no longer `#[non_exhaustive]`, and gains `select`, so readers can't
  disagree about which source wins.
- Add `plane`: `Plane<C>` (strided samples over any owner, with `PlaneRef`,
  `PlaneMut` and `PlaneBuf` aliases and `SampleStorage` for other owners),
  `AnyPlane`, `PlaneRole` (one role per plane; `CbCr`/`CrCb` for semi-planar
  chroma), per-plane `PlaneEncoding` (integer codes or scaled floats) and a
  validated `PlanarLayout`. `AlignedPlane::alloc` starts rows on 64 bytes and
  avoids strides on 4096 multiples. Design: `docs/planar-types.md`.
- `plane` zero-copy interop: `into_strided_samples` / `into_strided_samples_mut` keep the
  borrowed lifetime for adapters; with the `imgref` feature, `TryFrom` converts
  `ImgRef`/`ImgRefMut` and `PlaneRef`/`PlaneMut` both ways and adopts an `ImgVec`
  as a `PlaneBuf`, all without copying.
- `PlaneBuf::into_vec` and `TryFrom<PlaneBuf<T>> for ImgVec<T>` hand the `Vec` over when
  row 0 is at index 0, and return the plane unchanged otherwise.
- `SampleStorage`/`SampleStorageMut` are implemented for `[T]`, `Vec<T>`, and for `&S`,
  `&mut S` and `Box<S>` over any `S: ?Sized`, and stay dyn-compatible.
- `sample::CodePlane` reads codes from a `plane::AnyPlane`: `CodePlane::new` for one
  component per position, `CodePlane::component` for one of several interleaved
  components (NV12/P010 chroma, interleaved RGB). Removes `from_u8`, `from_u16`,
  `from_u8_interleaved`, `from_u16_interleaved` and `step_words`; geometry errors move
  to `plane::PlaneError`, leaving `CodePlaneError::{StorageMismatch, Components,
  OutsideActivePlane}`.

### Extensibility before the 0.3 freeze

- `ChannelType`, `ChannelLayout` and `PixelFormat` have no integer values: no
  `repr`, no explicit discriminants, and `as` casts no longer compile (a hidden
  uninhabited variant on the first two; `PixelFormat::Generic` on the third).
  Later minor releases can add data-carrying variants. `AlphaMode`,
  `TransferFunction`, `ColorPrimaries`, `SignalRange` and `ColorModel` get the
  same hidden variant, so casts on them stop compiling too; use
  `to_cicp`/`from_cicp` for numeric transfer and primaries codes, or a mapping
  of your own for stored values. Only `Orientation` keeps numeric values
  (`repr(u8)`, the EXIF codes). (2ab68259, df9a8ebd)
- Remove `ByteOrder` and `PixelFormat::byte_order` /
  `PixelDescriptor::byte_order`. They described RGB/BGR channel order, not
  sample endianness, and duplicated `ChannelLayout::Bgra`. Use
  `layout() == ChannelLayout::Bgra` or `PixelDescriptor::is_bgr()`; samples are
  always host-endian. No zen crate outside zenpixels used them. (5f626fb0)
- The 28 named native-sample formats (`RgbI8` … `GrayAF64`) become one
  `PixelFormat::Generic(GenericFormat)`, returned by `PixelFormat::from_parts`.
  `GenericFormat` has private fields and no public constructor; a combination
  with a named variant never resolves generically. Names, sizes, alpha defaults,
  carriage and conversion refusal are unchanged. Migrate `PixelFormat::RgbI16` to
  `PixelFormat::create_from(ChannelType::I16, ChannelLayout::Rgb)`. (2ab68259)
- `#[non_exhaustive]`: `ColorAuthority`, `ColorPriority`, `OpCategory`,
  `LossBucket`, `QualityThreshold`, `MasteringDisplay`, `ConversionCost`,
  `FormatOption`. Build the structs with their constructors. (2ab68259,
  bd6b75b5)
- Remove `adapt::convert_buffer` from the public API (use the `PixelBuffer`
  conversion methods), `icc_profiles::{ADOBE_RGB_V4, PROPHOTO_V4}`, and every
  public moxcms type: `cms_moxcms::{transform_opts, lut_transform_opts,
  cicp_transform_opts}`. `MoxCmsError`'s field is private. (6e4c7ede)
- archmage/magetypes requirements are `>=0.9.31-beta.2, <0.10.0`, for `#[attune]`. The
  workspace patches garb and linear-srgb to their `main`. Don't publish until archmage 0.9.31
  and those crates are released. Consumers capped at
  `<=0.9.31-beta.1` must raise the cap.
- Row kernels compile only for the tiers that pay for them. Stripped size added by
  `RowConverter` on x86-64, fat LTO: 522,784 to 350,096 bytes at opt-level 3, and 401 KB to
  198,920 at opt-level s. Default builds no longer have a v4 tier, so AVX-512 CPUs run some
  kernels up to 2.1x slower (`premul rgba u16`). The `avx512` feature restores that through
  `+v4x` on 12 kernels and linear-srgb's slices. Non-AVX2 x86-64 is up to 5.1x slower on the
  slices' scalar tiers, which run fused math (near-black PQ; other kernels at most 3x). `benchmarks/row_kernel_tiers_2026-11-04.md`.
- HLG, BT.709 and PQ rows use linear-srgb's slices, and PQ drops its vendored kernels. Output
  changes: HLG and BT.709 by rounding, PQ toward ST 2084 (wrong `u16` decode values from 10.7%
  to 1.1%, worst error from 4 codes to 1). PQ decode now has rare 1-code reversals, 5,185 of
  every f32 in `[0, 1]`, where it had none; encode's fell from 886,928 to 17,934.
- One matte kernel replaces the per-transfer copies, up to 32x faster at v3, though `matte f32
  linear` is 1.3x slower. sRGB U8 output is unchanged for every gray, alpha and matte value;
  other integer output stays within 1 code of the formula.
- **BREAKING:** `AlphaPolicy::CompositeOnto` gains `reference_white: Option<DiffuseWhite>`. On
  PQ and HLG sources the background sits there, not at the format's peak: white over PQ was
  10,000 cd/m² and is now 203 cd/m² by default. Set it to the content's reference white.
  `DiffuseWhite` gains `Hash`.
- **BREAKING:** `AlphaPolicy::CompositeOnto`'s `r`, `g`, `b` become `background: Color`, so a matte can be any color
  in any format. It is converted to the source's primaries before blending: sRGB red over a P3 source was read as P3's
  red. Unknown source primaries take the background unconverted. A background with alpha, or an HDR background on
  another transfer than the source, is refused at planning, as `ConvertError::NoPath`. Migrate with
  `background: Color::srgb8(r, g, b)`.
- New `zenpixels::Color`: one color with its `PixelDescriptor`, `Copy`, 24 bytes, holding up to 16 bytes of samples aligned for every sample type, so
  casting its bytes can't fail. Comparison is bitwise. `ColorConvertExt::try_convert_to` converts one without a
  one-pixel buffer, and keeps out-of-gamut values unless asked to clip. It refuses SDR to PQ or HLG, which would put white at the peak.
- **BREAKING:** Oklab uses CSS Color 4's matrices, so `LMS_FROM_XYZ`, `XYZ_FROM_LMS`, `OKLAB_FROM_LMS_CBRT` and `LMS_CBRT_FROM_OKLAB` change value. Neutrals lose
  their chroma, 1.25e-4 at white before. The largest move on a 52³ sRGB grid is 1.25e-4 ΔEOK, so expected values downstream may need refreshing.
- A pixel's output no longer depends on where it sits in a row. `tests/row_partition.rs` checks
  1792 conversions at every tier.
- Output no longer depends on the CPU: every native tier gives the same bytes, so bit-exact tests hold across machines. A digest
  test pins them. New feature `precise-portable` extends this to strict WASM, at up to about 18x cost there.
- Gray from F16 goes through the F16C slice converters and the f32 kernel: 4x faster on x86-64
  and 7x on aarch64. NaN stays NaN, but which input's payload survives can change.
- `rgb_to_oklab`, `oklab_to_rgb` and `fast_cbrt` are `#[inline]`: without LTO, Oklab encode ran
  6x slower and had no gain from any tier.
- The `zenpixels` requirement is now `0.3.1`: this source uses its new storage API.

## [0.2.17] — unreleased bridge

### Native codes and current-precision evidence

- Add `CodePlane::from_u8_interleaved` / `from_u16_interleaved`, `step_words` and
  `read_codes`: one borrowed view type for planar, semi-planar (P010/P012 chroma)
  and interleaved native codes, with checked geometry and row reads. New
  `CodePlaneError::{ZeroStep, OutsideActivePlane}` variants (non-exhaustive enum).
  (dfa3a2cd)
- Add `zenpixels_convert::codes`: `CodeMap` converts one component between sample
  encodings with role- and range-specific exact rules (nearest full scale for
  intensity/alpha, power-of-two anchors for narrow range, full-range chroma depth
  changes refused); `to_canonical` widens borrowed components into canonical
  strided U8/U16 rows without allocating.
  Exhaustive checks show full-range grids nest only when the depth divides (8-bit
  content at 10 bits changes 252 of 256 levels). (75d2321f)
- Add `sample::ExactDepth`, bounded evidence that current samples survive
  re-quantization to a stated depth, carried by `PixelBuffer`/`PixelSlice`. Every
  mutable accessor, in-place transform, range relabel and parts handoff ends it;
  views, crops, clones and compaction keep it. (68e463bd) `convert_to` keeps it
  through identity and sample-preserving conversions and orientation keeps it;
  other conversions drop it. (22ae2f33) See `docs/sample-precision-evidence.md`.
- Add `OutputPlan::output_color_context()`: the color context of the rows a plan
  produces, known before any row and attached as the same `Arc` to every batch.
  Rebuilding it from `metadata()` and the source's diffuse white is wrong for PQ
  to linear output. (59c7708e)
- Add `ExactDepth::measure`, the explicit scan (moved from the unreleased
  `codes::measure_exact_depth`, kept as a deprecated forwarding wrapper; the scan
  now skips RGBX/BGRX padding slots), and
  `ExactDepth::holds_for`, which checks stated evidence against rows written
  elsewhere, such as a row driver's strips. Both read only active samples and
  allocate nothing. (9b7e77ee)
- `convert_to` never carries `ExactDepth` across a narrow-range depth change or a
  range crossing; both are refused today, and a regression test on narrow
  descriptors pins that. (0d231160)

### Provenance and effective_bits documentation

- Document `Provenance` as ancestry, not current precision: it scores a return to
  the origin depth as free, which understates the rounding after a resize or
  filter. Document `effective_bits` for RGB rebuilt from 10-bit YCbCr as a cost
  estimate, not a 10-bit grid. Docs and test comments only; no behavior change.
  (ccf5fce8)

### Unclipped Gamma22 execution

- Honor `clip_out_of_gamut(false)` in F32 Gamma22 transfer steps. Preserve
  negative and above-white values using a reflected extension of the existing
  Adobe exponent. Default clipping and positive in-range results are unchanged;
  alpha bits and row padding remain exact. No calibration is invented for the
  new path; the retired estimator returns unknown.

### Conversion preset migration

- Deprecate `ConvertOptions::forbid_lossy()` immediately. Its replacement,
  `retain_channels()`, preserves every existing option value and promises only
  channel/depth restrictions. It still permits requested color arithmetic and
  float clipping; use explicit clipping policy for conversion, or the exact
  `new_preserving_samples` planners for reversible representation changes.

### Exact output planning

- Add `OutputPlan::new_preserving_samples`: require matching current/target
  profiles and a proven reversible representation change without consulting a
  CMS. Reuse checked strided execution and output signaling; reject color math,
  alpha reassociation, sample removal and depth reduction before execution.

### Borrowed native component conversion

- Add `sample::CodePlane`, checked native word/stride borrowing, and explicit
  chroma sampling/location facts. Add `ycbcr::YcbcrToRgbF32`, retaining those
  borrows through checked strided region conversion and reporting actual refusal
  facts. The first qualified route is unclipped BT.709/sRGB at 8/10/12 bits.
  Native AV1 validates exact crops/batches and independent numerical agreement;
  no new dependencies or features. See `docs/borrowed-ycbcr-contract.md`.

### zenpixels-convert — native output-plan integration

- Preserve sample bits when an unchanged current ICC supplies the unknown
  descriptor primaries/transfer. `OutputPlan` borrows or copies the same samples
  with the resolved output descriptor instead of invoking a same-profile CMS
  round trip. The native TIFF render integration exposed a one-bit U8 change.
  No public signature or dependency changes.

- Add `OutputPlan::new_with_descriptor` for required output association and
  interpretation. Return `OutputInterpretationMismatch` before CMS construction
  when the descriptor conflicts with the selected profile. Keep the format-only
  constructor's existing defaults and use one execution path. This addresses
  the premultiplied native-output request gap in #94.

- Keep the ICC generator buildable when workspace members enable additional
  CMS features; its strict comparison options retain bounded evaluation.

- Use float CMS arithmetic and available analytic ICC curves for F32 output.
  `clip_out_of_gamut` selects bounded versus extended output; bounded execution
  clamps color around the transform while retaining alpha bits. Explicit ICC
  requests retain their curve authority over embedded CICP. Refuse the backend's
  unqualified partially shared RGB curves before writes, preserving a concrete
  `MoxCmsError` through `whereat`; that error now implements `core::error::Error`.

- Preserve exact RGB/gray samples when adding opaque alpha under an unchanged
  current ICC, without requiring or invoking a CMS. The native JXL consumer
  exposed an unnecessary `NeedsCms` refusal. Changed profiles, depth policy,
  compositing and other color-model work retain their existing paths.

- Add `OutputPlan::borrow_rows` for checked identity execution over the original
  strided storage. Return `None` when sample conversion is required, and retain
  source-interpretation and prepared-width errors. This supports the native
  zencodec caller without another output allocation or owner type.

- Combine the output-plan and native sample review revisions. Qualify exact
  profile-aware F32 CMYK identity rows in both polarities, including strided
  padding and unusual float bits. No new conversion abstraction or arithmetic
  route is added; native/admitted destination validation continues in zencodec.

### zenpixels — native sample carriage

- Add conventional and explicitly inverted F32 CMYK storage for the selected
  JXL layer consumer. Existing
  strided buffers preserve every sample bit and source ICC context; no numeric
  conversion is implied. Both enum variants are appended after existing codes.

- Add I8, I16, U32, I32, U64, I64 and F64 channel storage with gray,
  gray-alpha, RGB and RGBA formats for native TIFF and IMIJ consumers (#83).
  Existing buffer, stride, crop and owned-handoff APIs preserve sample bytes.
  Released enum discriminants remain unchanged.
- Add `PixelBufferParts::new` so external codecs can describe their native
  strided allocation for checked adoption through `PixelBuffer::try_from_parts`.
  The TIFF consumer exposed the missing external construction path.

### zenpixels-convert — native sample refusal

- Refuse unqualified F32 CMYK in the legacy moxcms constructor before its
  unsupported-layout fallback can interpret four components as RGB. The
  pluggable interface continues to decline this unmapped format.

- Identity rows preserve signed and wide samples exactly. Built-in conversion,
  HDR mapping and moxcms refuse unsupported sample arithmetic instead of
  relabeling values or dispatching them through F32 kernels. The new types do
  not imply numerical conversion support.

### Dependency compatibility

- Admit archmage/magetypes 0.9.31-beta.1 alongside compatible stable versions; explicit-token aliases are used where needed. Formatting, strict library lint and library tests pass (`cdaa3939`).

### Added

- `zenpixels-convert::OutputPlan` prepares profile-aware row conversion and its
  output signaling before pixels arrive. It checks current source interpretation,
  explicit sample-change policy, geometry and destination descriptor; returned
  row views carry matching color context. `finalize_for_output_with` reuses the
  same implementation and retains its owned-output and lazy-backend behavior.

- `Cicp::resolve_matrix(hint)` and `UnspecifiedMatrixError`: resolve `matrix_coefficients`
  per H.273 V4 (07/2024) Table 4. Self-contained codes (0, 1, 4–11, 14–17) resolve as
  given; 12/13 need primaries with defined chromaticity; 2 and reserved codes take a
  valid hint or fail. `Cicp::matrix_coefficients_name` now names 15–17 (IPT-C2,
  YCgCo-Re, YCgCo-Ro). Resolving signalling does not imply the caller implements that
  matrix (#55).

### Checked CICP declarations

- Add `Cicp::try_to_descriptor` for already-RGB/gray samples. It rejects
  non-identity matrices, unrepresentable primaries/transfers, and CMYK/Oklab
  layouts without inspecting pixels or allocating. Raw `Cicp::new` remains
  permissive. Deprecate the lossy `to_descriptor` projection in 0.2.17.
- Finalization uses this shared check before conversion/output allocation and
  preserves `cicp::CicpDescriptorError` as `ConvertError::CicpDescriptor`, replacing
  generic `NoPath` for these declaration failures. This does not add matrix
  conversion, format precedence, or a generic CICP resolver.

### Fixed

- Prepared RGB gamut conversion warms kernels with one active pixel in each format, excluding alignment padding. Preparation no longer panics on the three-channel byte path; prepared and ordinary rows remain byte-identical with no row allocations in the regression matrix.
- Recognize "Display P3 Gamut with sRGB Transfer", the 520-byte v4.3 profile in
  Android phone screenshots (five in imazen-26). icc-gen's `--report` run gives
  normalized hash `0x2dc2d3340af4d7c8`: Display P3 with the sRGB curve, maximum
  u16 reference error 1, all rendering intents admitted, no Little CMS
  disagreement. No public signatures change.
- Gamut conversions from Gamma 2.2 (Adobe RGB) and BT.709-transfer U8/U16
  sources now apply the primaries matrix in linear light. The planner labelled
  the output of the naive U8/U16 → F32 depth steps as linear, so it inserted
  the matrix before the linearize step. Adobe RGB `(59, 106, 90)` → sRGB gave
  red 36 instead of 0; an Adobe RGB photo differed from LittleCMS by up to 36
  code values. sRGB- and PQ/HLG-encoded sources were unaffected.
- Recognize the Display P3/sRGB ICC profile carried by the Ultra HDR corpus's
  `rgba_uhdr.jpg`. The existing ICC generator identifies its normalized hash
  as `0x11c9534ccea885a0`, with maximum reference error 1 in u16 channel units
  and all rendering intents admitted. No public signatures change.

### Conversion follow-up

- Correct PQ source-peak normalization, honor explicit linear luminance anchors,
  and retain target luminance after HDR mapping. HLG display mapping refuses
  until an OOTF is supplied; a peak alone is insufficient.
- Retain all gamut tables across composed HDR rows after preparation; unassociate
  premultiplied HDR samples before nonlinear mapping and reassociate afterwards.
- Reject ambiguous current color signaling; replace stale current metadata after
  conversion, and retain raw PQ-decoded linear units explicitly.
- BGRA swaps stay at their U8 endpoints; Oklab remains F32 through model
  conversion. A 7,744-case format/transfer matrix exercises accepted plans.
- Initialize real alpha when converting padding formats; enforce alpha-loss
  policy for RGBX/BGRX targets and reject unproven Opaque declarations.
- Embedded ICC CICP alone no longer bypasses ICC TRCs/LUTs. Finalization emits
  only the chosen current/output authority and tags non-sRGB fallback output.

#### Changed (BREAKING, tolerated in 0.2.x)

- `ConvertError` retains original arbitrary CMS backend errors instead of reducing
  them to strings. Consequently it no longer promises `UnwindSafe` or
  `RefUnwindSafe`; `Send`, `Sync`, `Clone`, and `PartialEq` remain. This is the
  sole semver-check failure against post-#75 main, under the documented
  mechanical auto-trait-loss exception. Primary zenavif/zensim unwind callers
  already use `AssertUnwindSafe`; no observed caller required those error markers.
  The ordinary row success path has no added error allocation. `RowConverter`
  retains its published std `Send + Sync`, including prepared workers.

### zenpixels — added

- `sample::SampleEncoding` explicitly separates unsigned storage width, current
  code depth, and low padding bits. Checked constant construction describes
  native 10/12-bit U16 and shifted words without confusing packing with numerical
  normalization. It does not change existing RGB/gray U16 descriptors. The
  `zenmedia` native AV1 mapping is the current consumer; its 48-case lossless
  corpus covers exact 8/10/12-bit samples, range, chroma layouts and odd sizes.

- `PixelBuffer::into_contiguous()` packs rows in the existing allocation and
  returns the same buffer type, preserving its descriptor and color context.
  It never allocates or clones the context; padded rows move within the Vec,
  while already packed rows need no pixel moves. Pointer/capacity and the
  alignment offset are preserved; trailing storage is truncated from the length.
- `PixelBuffer::into_parts()` moves out a destructurable `PixelBufferParts`
  containing `data`, `offset`, `stride_bytes`, dimensions, descriptor and color
  context. It preserves allocation length/capacity without copying or compaction.
  Use `buffer.into_contiguous().into_parts()` for packed ownership handoff;
  pixels still begin at `data[offset]`.
- `PixelBuffer::try_from_parts()` validates and adopts strided storage without
  copying or allocating, preserving offset, capacity and color context. A failed
  adoption returns `FromPartsError` with the original parts; use `take_parts()`
  to recover them, or `.map_err(|e| e.without_buffer())` before boxing/storing
  the error when recovery is unnecessary.

### zenpixels — deprecated (0.2.17 bridge)

- The entire legacy `planar` module, including root/convert re-exports and inferred
  methods. Keep the feature and implementations available while a video-oriented
  replacement is designed. No replacement planar API is introduced in this batch.
  Zenfilters' current use is the `PlaneMask` type, including public ChannelAccess
  fields; its image planes use its own OklabPlanes representation.

### zenpixels — fixed

- Validate alpha declarations at buffer and conversion acceptance boundaries.
  Reinterpretation checks destination alignment; typed views require explicit
  erasure before changing physical layout. Empty views avoid unused offset
  arithmetic. Typed constructors check stride overflow and preserve alignment.
- Padded U8 typed exports compact in place and reuse compatible allocations;
  legacy owned-cow adapters move their storage instead of copying it.
- Named PQ/HLG RGB profiles emit identity-matrix CICP matching their resolution.

- Preserve ImgVec storage/stride, color semantics through RGB/BGR swaps, and
  format padding semantics through CICP descriptor construction. Empty-width
  crop rows return empty slices. Gamut containment uses actual supported
  containment relationships, not a scalar ranking (including P3 red outside
  BT.2020). Clarify the existing Adobe RGB gamma convention, 563/256.

### zenpixels-convert — added

- `RowConverter::{prepare, try_convert_row, try_clone, compose_preserving}`;
  `ConvertPlan::{compose_preserving, new_preserving_samples}`; explicit
  `adapt::check_opaque` preflight. Preparation moves scratch/LUT costs ahead of
  execution and sets a checked row-width capacity.
- Additive CMS `prepare` / `try_transform_row` hooks preserve existing trait
  implementations. Prepared mutable workers own independent state. `CmsBackend`
  errors preserve the concrete backend error chain, including without std.
- `convert_to_sdr_measuring_peak` names the extra measurement pass; the ambiguous
  `convert_to_sdr` spelling is deprecated. `PixelBuffer::into_vec` now warns;
  use `into_parts().data` for pool reuse or retain the full parts for pixel handoff.

### zenpixels-convert — fixed

- Refuse primaries-10 (CIE XYZ) RGB synthesis: the generated colorants were
  singular. Profile BT.709 primaries with BT.709 transfer (1,1) for RGB and
  gray instead of treating its curve as sRGB. Validate every generated RGB
  matrix against independent H.273 primaries adapted to D50; retain the
  valid equal-energy-white gray profiles (#88). (upstream commit: e3fab915)
- `synthesize_icc_for_cicp` returned a profile with a different tone curve
  for two pairs, and a Display P3 profile that libultrahdr does not
  recognise (#86, #87). (BT.2020, sRGB) got `REC2020_V4`, whose curve is
  BT.709's (13 code values apart at linear 0.18), and (Display P3, BT.709)
  got the sRGB-curve `DISPLAY_P3_V4`. The curated `DISPLAY_P3_V4` has no
  `cicp` tag and truncated red/blue Z, so libultrahdr's colorant matcher
  (0.001 tolerance) reported an unspecified gamut and decoded Display P3
  Ultra HDR bases as BT.709. With `icc-db` (default) synthesis now serves the
  generated, `cicp`-tagged profile for every pair; the curated constants are
  the fallback without `icc-db`, and only for the pair whose curve each
  carries exactly. The constants themselves are unchanged and still
  exported. Tests: every synthesized profile's `cicp` tag names the
  requested pair over the full grid; Display P3 colorants are within
  libultrahdr's tolerance. No public signatures change.

- Correct RGBA→GrayAlpha, matte-to-gray and source-domain unassociation before
  nonlinear transfer conversion. Preserve per-stage descriptors and PQ anchors
  through composition; ordinary composition still removes avoidable quantization.
- Explicit row planning rejects `DiscardIfOpaque` until the caller performs
  `adapt::check_opaque` and selects `DiscardUnchecked`. Existing whole-image
  explicit adaptation retains its opacity preflight. Floating opacity rejects
  NaN/infinity and out-of-range values.
- Reject missing layout/Oklab matrix routes and unsupported MoxCms cross-depth/F16
  pairs before execution. HDR→encoded-SDR requires peak policy regardless of features.
- Finalization converts SameAsOrigin correctly, includes alpha/range in identity,
  forwards actual ICC profiles, and propagates backend row errors. No_std cloning
  refuses uncloneable state instead of dropping its transform.
- Fuse explicit U16 opacity/chroma/replication analysis in a single traversal.
  The full-range narrowing kernel remains unchanged pending platform measurements.

- Reject narrow-range channel-type changes (including U8↔U16) with
  `ConvertError::NoPath` instead of using incorrect full-range scaling.
  For example, narrow white 235 must widen to 60160, not 60395; sixteen-bit
  white 60160 previously narrowed to 234 instead of 235. Validate range/depth
  before CMS dispatch as well as in ordinary/explicit and HDR plan construction.
- Keep narrow U16 at its original depth during allocating and in-place
  load-bearing reduction. `uses_low_bits` still reports byte replication;
  it cannot authorize narrow-range depth changes. Independently valid alpha
  and grayscale reductions remain available. Full-range conversion arithmetic
  is unchanged; these guards add no sample scan or conversion pass.

- Known-transfer encoding adapters execute the requested transfer conversion;
  strict in-place adaptation refuses unsupported color/range/association retags
  before mutation. Allocating orientation preserves attached color context.
- Scalar Gamma22 uses the existing Adobe gamma convention; F16 values below
  half the minimum subnormal round to signed zero.
- RowConverter composition refuses external CMS operations it cannot retain.
  Ordinary composition still optimizes away avoidable intermediate quantization;
  execute separate converters to retain intentional materialized stages.

### zenpixels — earlier fixes

- Owned buffer views and in-place transforms accept the minimum visible final-row
  extent instead of indexing nonexistent trailing padding. Existing full padding
  remains available when present; parts adoption uses the same view validation.

- `DiffuseWhite::new(nits)` now panics for zero (including negative zero),
  negative, NaN and infinite values, enforcing the finite positive anchor
  contract. Valid inputs retain their exact value, and the constructor remains
  `const`. Invalid constant construction fails at compile time. The existing
  constructor remains supported; no deprecation or new constructor is introduced.

### zenpixels-convert — deprecated (0.2.17 bridge)

- `requires_cms`: plan the conversion and handle `ConvertError::NeedsCms`
  instead. The old predicate only checks the color-model family and does not
  establish conversion support. Its signature and behavior are retained.
- Implicit resource-estimation exposure: enable the new, default-off
  `estimation-experimental` feature to keep using `estimate`, its four types,
  and `ConvertPlan::{estimate, estimate_in}` without deprecation warnings.
  Without the feature, the existing API still compiles and behaves identically
  in 0.2.x. The proposed 0.3.1 release requires the feature with the same opted-in
  signatures. The opt-in is not a change to estimator accuracy or semantics.
- `Adapted::as_pixel_slice` now explicitly warns, including calls on inferred
  receivers. Use the `*_cow` adapters and `PixelCow::as_slice`; the existing
  method is retained unchanged. Deprecating its containing type did not warn
  at these inferred call sites.

The three migrations are checked from an external consumer with default and
minimal features, with estimation opt-in both enabled and disabled. This batch
does not implement the broader proposed buffer/conversion contracts; see the
[README review](docs/readme-contract-review.md).

### Workspace — changed

- **`Cargo.lock` refreshed within the existing requirements — third-party crates only.** 39 registry packages moved (`bytemuck 1.25.0 -> 1.25.2`, `palette 0.7.6 -> 0.7.7`, `imgref 1.12.2 -> 1.12.3`, `lcms2 6.1.1 -> 6.2.0`, `libc 0.2.186 -> 0.2.189`, `serde 1.0.228 -> 1.0.229`, `getrandom 0.3.4 -> 0.4.3` among them). No manifest requirement changed. `magetypes` and `zenbench` both had newer releases available and were deliberately held: zen-family requirements are governed separately, so the lock diff contains no `zenpixels`/`archmage`/`magetypes`/`linear-srgb`/`garb`/`whereat`/`zenbench` line at all. `palette 0.7.7` swaps its sRGB backend from `fast-srgb8` to the new `palette_math` crate, and `palette` is the oracle for the perceptual-loss suite, so it was the change to watch — every test result is byte-for-byte identical to the pre-update baseline across `cargo test --workspace`, and the ICC-bundle goldens (`golden_blob_sha256_is_pinned`, `gray_blob_decodes_byte_identical_to_moxcms`, `every_group_decodes_to_its_declared_length`) still pass. Also verified green: `--features fast-transpose`, `--features __trace_ops --test plan_validation`, `--features __trace_ops --test transfer_alpha`, `--features hdr-experimental`, `--no-default-features --features rgb`, `clippy --workspace --all-targets -D warnings`, and `fmt --check`.

- **`[workspace.dependencies] zenpixels` now spans the published minor AND the
  next one**: `">=0.2.16, <0.4.0"` (was `"0.2.16"`). This is the requirement
  `zenpixels-convert` inherits via `workspace = true`, so it is what a *published*
  `zenpixels-convert` declares against `zenpixels`. For a `0.x` crate Cargo treats
  the minor as the major, so the plain requirement meant `^0.2.16` =
  `>=0.2.16, <0.3.0` and a `zenpixels 0.3.0` release would have been invisible to
  every consumer of a published `zenpixels-convert` until this line was
  hand-edited. The `path =` binding is unchanged, so in-workspace builds are
  unaffected and resolution is identical (`cargo metadata --all-features`
  resolves exactly one `zenpixels` and one `zenpixels-convert`; the tracked
  `Cargo.lock` is unchanged by this commit).

  This is one line of a workspace-wide sweep (2026-08-29) that widened the same
  four crates — `zencodec`, `zencodec-testkit`, `zenpixels`,
  `zenpixels-convert` — across 19 consumer repos in one pass. Widening must be
  uniform: if some consumers move and others do not, one dependency graph can
  resolve **two copies** of a `0.x` crate whose types then fail to unify (this
  workspace's own `[patch]` comments in zenpng and zentone document that exact
  failure). The standing rule — current-plus-next, re-derived at each release —
  is documented in the zencodec repo's `CLAUDE.md`.

### Workspace — CI

- **Pushes to `main` now cancel their superseded CI runs.** `ci.yml` keyed its
  concurrency group on `${{ github.head_ref || github.run_id }}`.
  `github.head_ref` is populated only for `pull_request` events, so on a push it
  was empty and the group fell through to `github.run_id` — unique per run, so no
  two pushes ever shared a group and `cancel-in-progress` could never fire. Every
  push started a full matrix that ran to completion even when several commits
  landed seconds apart. Now keyed on `${{ github.ref }}`, which is set for both
  event types (`refs/heads/main` on push, `refs/pull/N/merge` on a PR), so PR
  cancellation is unchanged and consecutive pushes supersede each other.
- CI now runs `cargo test -p zenpixels-convert --no-default-features --features rgb`
  — the exact configuration downstream no-`icc-db` consumers ship — so the
  no-db gray-collapse suppress path and the feature-gated test helpers stay
  green (the powerset job only `check`s). The other half of #40 was already
  true: the self dev-dependency's `cms-moxcms` feature unifies into default
  `cargo test` builds, so `gray_blob_decodes_byte_identical_to_moxcms` runs
  in the existing workspace test step (now documented on the dev-dependency).
  Fixes #40.

### zenpixels-convert — changed

- **`lz4_flex` 0.13.1 -> 0.14.0** in `zenpixels-convert` (the `icc-db` runtime decoder) and in `scripts/icc-gen` (the `cicp_bundle_gen` encoder), moved together so the compress and decompress sides of the committed CICP->ICC bundle stay one implementation. `lz4_flex` is internal — the only call site is `block::decompress_into` in `icc_profiles/cicp_bundle.rs` — so nothing in the public surface changes, and 0.14.0's MSRV (1.81) is well under this crate's 1.89. The bundle blob is a committed binary asset pinned by a sha256 golden, so the encoder side was verified explicitly rather than assumed: compressing every ICC profile under `zenpixels-convert/src/profiles/` (plus the 35,967-byte bundle blob itself) with both versions produces **byte-identical** output, and each version decodes the other's blocks byte-identically. A future `just`-driven blob regeneration therefore will not spuriously trip `golden_blob_sha256_is_pinned`. All 12 `cicp_bundle` goldens pass unchanged, including `blob_decodes_byte_identical_to_moxcms` and `gray_blob_decodes_byte_identical_to_moxcms`.
- `PixelBufferHdrConvertExt::convert_to_sdr` no longer materializes a full
  linear-F32 copy of the source (16 B/pixel — 4× an RGBA8 output) just to
  measure MaxCLL: the peak is measured row-by-row through one reused scratch
  row. Output is byte-identical (MaxCLL is a maximum, so per-row `measure_max`
  composes exactly); peak allocation drops to the output buffer + O(row).
  Gates: `tests/hdr_sdr_alloc.rs` (allocation ceiling via the dev-only
  `allocation-counter` crate + parity with the materialize-then-measure
  sequence it replaced). Partial for #69 — the consuming/borrowing
  `finalize_for_output_with` / `EncodeReady` design is a public-API addition
  and stays open; `finalize_for_output_with` now documents (in a new
  *Allocation* section) that its result always owns one full output buffer,
  no-conversion path included, so callers can budget for it.

### zenpixels-convert — fixed

- **Transfer functions no longer transform the alpha channel.** Every SDR
  transfer kernel computed `count = width * channels` and handed that flat
  span to a channel-agnostic EOTF/OETF, so on RGBA the alpha lane was pushed
  through the curve along with colour. `PixelBuffer::linearize()` on an
  `RGBA8_SRGB` buffer turned alpha 128 into 0.2158 instead of 0.502, and the
  error compounded on the blend path: with `ConvertIntent::Blend`
  `negotiate::ideal_format` asks for premultiplied, so the plan became
  `[SrgbU8ToLinearF32, StraightToPremul]` and the colour channels were then
  multiplied by the corrupted alpha, on top of a wrong stored alpha. The
  premultiplied colour came out too dark by `(a/255) / srgb_to_linear(a/255)`,
  which is 2.3× at alpha 128 but grows as alpha falls — 4.9× at alpha 64,
  12.9× at alpha 1 — so the worst error lands exactly on the soft edges and
  antialiased content that carry low alpha. `ConvertIntent::LinearLight` —
  resize and blur — took the same path. Fixed in all 14 affected kernels: sRGB
  (`u8↔linear f32`, `f32↔linear f32`, and both extended-range variants),
  BT.709, Gamma 2.2 (Adobe RGB), and HLG (`u16↔linear f32` and
  `f32↔linear f32`). Alpha is now carried linearly across the depth change
  (`v/255`, `v/65535`, `clamp(v)*255 + 0.5`, `clamp(v)*65535 + 0.5`) — the
  same scale factors the TF-free `garb` depth kernels use, so an alpha lane
  lands on exactly the byte a naive conversion would have produced. The four
  PQ kernels already restored alpha for RGBA/BGRA and are unchanged there;
  they now share the one helper, which also fixes them for `GrayAlpha` (see
  the next entry). Gate:
  `tests/transfer_alpha.rs` covers **every** transfer kernel, asserting the
  dispatched kernel by name under `__trace_ops`, at a width that is not a
  multiple of the vector width (7 px = 28 RGBA lanes, so the SIMD body and
  its scalar tail are both exercised) and with partially-transparent alpha
  (0 and 255 are fixed points of every TF and witness nothing — which is why
  the pre-existing `*_opaque_alpha_preserved` tests passed throughout).
- **`GrayAlpha` alpha is no longer PQ-transferred either.** The alpha-lane
  predicate is `ChannelLayout::has_alpha()`, not the PQ kernels' former
  `channels == 4`, which was imprecise in both directions: `GrayAlpha`
  carries alpha at index 1 of 2 and so was missed entirely, and `Cmyk` is
  four channels with *no* alpha, so its K lane would be wrongly skipped.
  The `GrayAlpha` half is a real behaviour change and is reachable —
  `f32_tf_pair_steps` picks the transfer step from the transfer function
  alone and never consults the layout, so `GrayAlphaF32 PQ → GrayAlphaF32
  Linear` dispatches `PqF32ToLinearF32` with `channels == 2` (pinned by
  `tests/transfer_alpha.rs::gray_alpha_pq_carries_alpha`). The `Cmyk` half is
  defensive only: CMYK is a non-native colour model, so `requires_cms`
  diverts it to the CMS path before the built-in planner runs.
- Two tests named for this property asserted nothing about it and are now
  real gates: `tests/transfer.rs::srgb_rgba_to_linear_preserves_alpha_semantics`
  (whose trailing comment had rationalised the bug as "technically correct
  for the raw conversion") and `ext.rs::linearize_preserves_alpha` (which
  checked only that the descriptor still had an alpha channel, never the
  alpha values).

- `U16ToU8` narrowing is now correctly rounded (`round(v / 257)`, i.e.
  `(v + 128) / 257`) instead of garb's `(v * 255 + 32768) >> 16`, which
  divides by 65536 and floored 127 of the 65536 inputs by 1 LSB (e.g.
  `33025 → 128`, exact `129`). The integer step and the f32 route
  (`v * 255 + 0.5`) now agree byte-for-byte on every input, so any
  conversion the planner reroutes between them is output-identical.
  Exhaustive gate: `tests/ulp_exhaustive.rs::ulp_u16_to_u8_integer_and_f32_routes_agree`.
  The replacement is a byte-lane formulation (`hi + [lo−hi ≥ 129] − [hi−lo ≥ 129]`)
  that auto-vectorises 16 lanes wide: measured 4.5× faster than the garb
  kernel it replaces (Apple M4 Pro, `benches/bench_u16_narrow.rs`,
  `benchmarks/u16_narrow_2026-08-27.{txt,meta}`). Fixes #72.
  The original fix is commit `1eb8c9b8`; the RGB16 rounding audit adds an
  exhaustive public-`RowConverter` regression gate for RGB, RGBA, gray,
  gray-alpha, straight/premultiplied alpha, three SDR transfers, and strides.
  Real Linear/BT.709/sRGB u16→u8 transfer changes now compose in f64 before
  one final quantisation, fixing 9–90 one-code errors per exhaustive pair;
  the audit and transfer correction are `d019ae98`. The follow-up
  `bc0e2467` caches each of the six f64 composites as a lazy 65,536-entry
  u8 table, avoiding per-sample `powf`; the contended four-size A/B and
  measured 4.0 GiB/s planner estimate are recorded in
  `benchmarks/rgb16_round_2026-09-23.md`.

## [0.2.16] - 2026-07-24

Publishes `zenpixels` 0.2.16 and `zenpixels-convert` 0.2.16 — the first
release since 0.2.14. The `[0.2.15] - 2026-06-23` section below documents
work that was prepared but never actually published to crates.io (Cargo.toml
was pre-bumped, `cargo publish` never ran); everything from that section and
everything below it in this 0.2.16 section ships together in this release.
`cargo semver-checks` against the published 0.2.14 baseline reports zero
breaking changes for both crates (196 checks, 196 pass).

### Pixel ownership and construction

- Added the generic `PixelCow<'a, P>` borrowed-or-owned pixel container and
  `adapt_for_encode_cow`, `adapt_for_encode_with_intent_cow`, and
  `adapt_for_encode_explicit_cow`. The `Adapted` type and original adaptation
  functions are retained as deprecated, behavior-compatible wrappers because
  that API is present in the published 0.2.14 crate.
- Added `InPlacePixels::try_new`, which validates size, stride, and alignment
  before construction. The existing `new` remains as its panicking convenience
  wrapper; `transform_in_place` uses a private constructor over its
  already-validated buffer state.
- Metadata `with_*` builders continue to replace only their named field and
  preserve every other descriptor and color-context field.

### zenpixels-convert — fixed (HDR correctness; all behind `hdr-experimental`, unreleased)

- **Tier-consistent NaN/negative fold in the SIMD CLL kernels (eea47c01).**
  The four `measure_max` / histogram SIMD kernels folded per-channel with a
  `max`-chain, but platform `max` NaN semantics diverge (x86 `maxps` returns
  the second operand; NEON/WASM propagate NaN), so a single `NaN` sample
  violated the documented "Negative/NaN clamps to 0" contract — zeroing
  MaxFALL and potentially underreporting MaxCLL, with **different results per
  architecture**. Now folds each channel with an ordered compare + blend
  (`v > 0`), matching the scalar tail exactly. Also flushes the f32 lane sums
  into the f64 total every 256 chunks so MaxFALL precision no longer depends
  on row width. The pre-existing NaN test used 2 pixels (scalar tail only);
  added wide-row NaN/negative tests across both kernel families × methods ×
  RGB/RGBA. Fixed the `measure_max` rustdoc (no `simd` feature exists; no
  `-C target-cpu` flag needed — runtime dispatch).
- **Reject degenerate `HdrConfig` peaks instead of emitting a black image
  (6013acc2).** `new_with_hdr_config` / `new_with_hdr_peak` now return
  `HdrSourceRequiresPeak` when `source_peak_nits` or `target_peak_nits` is
  non-finite or `<= 0` (including `HdrConfig::default()`'s unset `0.0`).
  Before, a degenerate peak flowed into the BT.2446-A constants
  (`1/ln(1) = inf`, `powf` of a negative → NaN) and the kernel's NaN scrub
  silently produced an **all-black image with no error**.

### zenpixels-convert — changed (API shape, unreleased surfaces)

- **`HdrConfig` is now `#[non_exhaustive]` with builders (6013acc2).**
  Added `HdrConfig::for_source_peak(nits)` + `with_target_peak_nits` +
  `with_gamut_knee`; fields stay `pub`. Prevents the frozen-public-fields
  defect `HdrMetadata` is deprecated for, caught while the surface is still
  unreleased (`hdr-experimental`, never on crates.io). All in-tree literals
  migrated to the builder.
- **`ConvertPlan::estimate(_in)` rounds wall-time up (816b9598).** Sub-
  millisecond plans (thumbnails) reported `wall_ms = Some(0)`,
  indistinguishable from zero work; now `ceil`/`div_ceil` so `Some(0)` means
  genuinely zero work. `SimdTier::Unknown` rustdoc corrected to state it maps
  to the AVX2 baseline (1.0) — there is no separate cross-tier model yet.

### zenpixels-convert — changed (no_std robustness / internal, unreleased)

- **`hdr/gamut_compress.rs` uses `libm::sqrtf`/`atan2f` explicitly (614a8e15),**
  consistent with the `bt2446a` / `measure` kernels, instead of the `f32`
  inherent methods (which resolve in no_std only via a transitive trait — the
  crate does still compile `--no-default-features --features hdr-experimental`
  today; this removes the fragile reliance). Output-neutral. Also documented
  the `SoftCompress::new` singular-matrix panic + `from_matrices`
  unchecked-pair contract, promoted the `compress_planes` plane-length
  `debug_assert` to a message-carrying `assert!`, documented the finite-input
  contract on `Bt2446A::{map_rgb,map_strip_simd}` / `apply_strip`, and removed
  a no-op `0.1_f32.max(0.0)` in the BT.2446-A scalar tail.

### zenpixels — changed (testing)

- **`tests/dep_guard.rs` now covers `[build-dependencies]` and
  `[target.'cfg(..)'.…]` dependency tables (556bf31c),** not just
  `[dependencies]` — a dep added via a build or target-scoped table would
  otherwise have slipped past the dependency-lean guard. `[dev-dependencies]`
  stays exempt. Added a synthetic-manifest unit test.

### zenpixels-convert — changed (deps)

- **`moxcms` now builds and tests against both 0.8.1 and 0.9.0; bound stays
  `">=0.8.1, <0.10"` (db2b0fc).** moxcms 0.9.0 renames the one symbol this crate
  touches that changed — the D50 white point — from the const `WHITE_POINT_D50`
  to the fn `white_point_d50()` (identical value:
  `white_point_from_temperature(5003)`). The `#[cfg(test)]` gray-ICC oracle now
  reconstructs that white through the stable `moxcms::XyY` API instead of naming
  either version-specific symbol, so a fresh resolution across the whole range
  compiles; `moxcms_d50_matches_upstream` pins it bit-identical (exact f32 bits).
  Verified against moxcms 0.9.0 master — the
  `gray_blob_decodes_byte_identical_to_moxcms` guard passes on both versions.
  Supersedes the transient 556bf31c `<0.9` tightening (net bound vs 0.2.14 is
  unchanged).

### Workspace — CI

- **CI gains a `cargo doc --no-deps` link-check step and a "Public API
  snapshots" job (zenpixels#bug-19).** Neither existed before, so a broken
  intra-doc link or a new `pub` item added without a `docs/public-api/`
  snapshot regen could land on `main` unaudited. The `clippy` job now also
  runs `cargo doc --workspace --no-deps --all-features` with
  `RUSTDOCFLAGS=-D warnings` (fails on unresolved intra-doc links), and a new
  `api-doc` job runs `ZEN_API_DOC=check cargo test --manifest-path
  apidoc/Cargo.toml` against a checked-out `imazen/zenutils` sibling (needed
  because `apidoc/Cargo.toml` currently path-depends on the unpublished
  `zenutils-apidoc` 0.1.2 builders — see that manifest's comment). Both
  steps pass cleanly against current `main`; this is a gate addition only,
  no source changes.

### zenpixels-convert — docs

- **Removed a false "trivial `From` conversion" claim from the `estimate`
  module doc comment.** The doc claimed the four local estimate types
  (`ResourceEstimate`, `ComputeEnvironment`, `ImageCharacteristics`,
  `SimdTier`) were "shape-compatible" with `zencodec::estimate::*` and
  wireable via "a trivial `From` conversion" — but no `From` impls exist
  (zenpixels-convert does not depend on zencodec, by design) and the shapes
  have since diverged further: `zencodec`'s `ResourceEstimate` additionally
  tracks `cpu_ms` / `peak_memory_bytes_max`, and its `ImageCharacteristics`
  tracks `frame_count`, none of which exist on the zenpixels-convert side.
  The doc now states plainly that bridging the two currently requires a
  manual field-by-field mapping. No public API change — comment-only.

### zenpixels — changed (serde soft-removal; tolerated in 0.2.x)

- **`serde` feature soft-removed — now an inert no-op stub.** Dropped the
  optional `serde` dependency and the 13 `#[cfg_attr(feature = "serde",
  derive(serde::Serialize, serde::Deserialize))]` attributes across
  `descriptor.rs` (9), `cicp.rs` (1), and `hdr.rs` (3). A 2026-07-02 sweep of
  every `Cargo.toml` (direct deps, target-specific deps, workspace deps, and
  `zenpixels/serde` feature-forwarding), CI workflow, justfile, and Rust
  source under `~/work` found **zero consumers**: nothing enables the feature
  and nothing serializes these types — the derives were speculative surface
  from the original `feat/serde` branch (357971e) with no adopter in the
  ecosystem (zenwasm, zensquoosh, imageflow, zencodec, zenpipe, zenmetrics,
  zenanalyze all checked). The feature name is kept as an empty stub so any
  external `features = ["serde"]` consumer of the published 0.2.14 still
  builds after updating; hard removal of the stub is queued for 0.3.0 (see
  QUEUED BREAKING CHANGES). Mirrors the zenpixels-convert 0.2.15 precedent
  (e5ac694). `tests/dep_guard.rs`'s frozen allowlist drops `serde`
  accordingly; README feature tables updated in both crates' READMEs.

### Workspace — docs

- **README overhaul + crates.io README split for both crates.** Each crate now
  ships a generated `README.crates.md` (badge-free, all links absolute) via
  `readme = "README.crates.md"` (`../README.crates.md` for `zenpixels`, whose
  README is the repo root); the GitHub `README.md` keeps the full badge row and
  the rendered crosslink footer. `zenpixels` README: added the `&label=CI` CI
  badge + an MSRV badge, fixed the license badge to the `#license` anchor,
  bumped the install snippet to current versions, refreshed the HDR section
  (native `ConvertPlan` HDR path + `CllMeasure`; legacy `reinhard_*` /
  `exposure_tonemap` now deprecated → `zentone`), added `fast-transpose` /
  `hdr-experimental` to the feature table, corrected the `serde` row (no-op stub
  since 0.2.15), and added a Resource-estimation summary. `zenpixels-convert`
  README: added an MSRV badge, fixed the license anchor, corrected the `serde`
  row, and added the crosslink footer.
- **Rustdoc link hygiene + docs.rs feature metadata** (258e9da8). All doc
  builds are now warning-free for both crates (default features, the docs.rs
  feature set, and `--all-features`). The 8 `zenpixels-convert` intra-doc
  links that pointed at feature-gated items (`ConvertPlan::new_with_hdr_peak`
  / `new_with_hdr_config`, `hdr::measure` and its `CllMeasure` /
  `LightLevelHistogram` / `LightLevelMethod`) are now plain code spans so the
  default-features build renders link-clean; a new
  `[package.metadata.docs.rs]` features list makes docs.rs document the gated
  surfaces. Also fixed the unresolved `with_subsampling` link in
  `zenpixels/src/planar.rs` (`planar` feature only).

### zenpixels — added (testing)

- **`tests/dep_guard.rs` dependency-lean guard** (675ed30b). Std-only test
  that parses `zenpixels/Cargo.toml` and fails if `[dependencies]` names
  anything outside the frozen allowlist (`bytemuck`, `rgb`, `imgref`,
  `whereat` — the published 0.2.14 set minus `serde`, whose optional dep was
  soft-removed in this unreleased line) — enforcing the rule that `zenpixels`
  never gains a dependency; measurement/SIMD machinery lives only in
  `zenpixels-convert`.

### zenpixels-convert — fixed (no-per-row-allocation contract)

- **HDR tone-map kernels no longer heap-allocate per row** (a1d8114c). The
  `hdr-experimental` BT.2446-A and `SoftCompressOklch` step kernels allocated
  a fresh `Vec<[f32; 3]>` RGB strip per RGBA row, and the SoftCompress kernel
  additionally rebuilt its gamut-boundary LUT (16 k bisection searches) every
  row. Both now use an `HdrKernelScratch` owned by `ConvertScratch`:
  allocated once per plan/strip run with grow-only strip reuse, and the
  compressor cached keyed on `(primaries, knee)`. Internal only — no
  public-surface change; `convert_row`'s one-off path stays allocation-free
  for identity and single-step plans.

### zenpixels-convert — changed (Tier 1 ablation: drop codec-only fields; add intermediate_buffer_count)

- **Trimmed the estimate-API surface to what `zenpixels-convert` actually
  models per-frame.** Animation frame counts and codec-flavored variance/CPU-
  vs-wall splits belong on `zencodec::estimate::*`, not on the per-conversion
  input/output. Removed 10 public items:
  - `ImageCharacteristics::frame_count` (field), `with_frame_count(u32) ->
    Self`, `frame_count() -> u32` — `zenpixels-convert` is per-frame; callers
    iterating animation invoke the plan once per frame.
  - `ImageCharacteristics::pixels() -> u64` (trivial `width × height` helper),
    `input_bytes() -> u64` (trivial `pixels × bytes_per_pixel` helper) —
    callers can compose these from `width()` / `height()` /
    `descriptor().bytes_per_pixel()` directly.
  - `ResourceEstimate::peak_memory_bytes_max` (field), `with_peak_max(u64) ->
    Self`, `peak_memory_bytes_max() -> Option<u64>` — the est/max split is
    meaningful for codecs (content-dependent variance) but the conversion
    plan's calibration is tight; the 1.3× margin was content-blind.
  - `ResourceEstimate::cpu_ms` (field), `with_cpu_ms(u64) -> Self`,
    `cpu_ms() -> Option<u64>` — CPU-vs-wall time matters for codec
    parallelism but not the conversion pipeline (every plan returns the
    same single-thread work measure as `wall_ms × cores`).
  - `ResourceEstimate::conservative(&ImageCharacteristics) -> Self` — the
    codec-blind fallback constructor is unused here; the convert planner
    always has a calibrated model for every plan it builds.
- **Added 3 public items on `ResourceEstimate` for paging-pressure-aware
  scheduling:** `intermediate_buffer_count: Option<u32>` (field),
  `with_intermediate_buffer_count(u32) -> Self`, `intermediate_buffer_count()
  -> Option<u32>`. The planner already iterates steps to compute peak memory
  — picking up the count is free. Reported as `Some(0)` for identity / single-
  step plans (src → dst direct) and `Some(2)` for multi-step plans (the two
  ping-pong scratch halves), so a scheduler can distinguish 1-giant-buffer
  plans from N-medium-buffer plans for paging-pressure / TLB-pressure
  decisions. `None` is reserved for plans whose buffer model isn't
  statically known.
- Net public-surface delta: **−7** items (10 removed, 3 added) on top of the
  prior ThreadingInformation removal. `cargo semver-checks
  --baseline-version 0.2.14` PASS 196/196 with `hdr-experimental` +
  `pipeline` + `cms-moxcms` + `rgb` features — the removed items were
  unreleased 0.2.15 additions; 0.2.14 never saw them.
- Tests: `tests/resource_estimate.rs` 12 → 12 (replaced
  `frame_count_scales_wall_and_peak_linearly` and
  `peak_max_is_set_and_above_peak_est` with
  `intermediate_buffer_count_zero_for_identity_plan` and
  `intermediate_buffer_count_increases_for_multi_step_plan`). README +
  `convert.rs` docstring + module body docs updated.

### zenpixels-convert — changed (drop ThreadingInformation; factor e2e crate)

- **`ThreadingInformation` removed from the public API; cores-vs-wall scaling
  is now inlined in `estimate_plan`.** The struct (private fields `parallel`
  + `max_efficient_threads`), its three constructors
  (`SERIAL` / `parallel(_)` / `parallel_unknown_knee()`), its three accessors
  (`is_parallel`, `max_efficient_threads`, `effective_threads`), the
  `ResourceEstimate::threading` field + `with_threading()` builder +
  `threading()` accessor, and `ResourceEstimate::at_cores()` are all
  removed. The wall-time-vs-cores model is unchanged in behavior: per-step
  parallel knee = `rows / 64` clamped to `[1, 16]`; the smallest knee across
  parallel steps caps the useful thread count; any SERIAL step disables the
  scaling — the math just lives inside `estimate_plan`'s `finalize()` now
  instead of being driven by a carried `ThreadingInformation`. Additive
  reduction of the unreleased 0.2.15 estimate surface (`cargo semver-checks
  --baseline-version 0.2.14` PASS 196/196 with `hdr-experimental` +
  `pipeline` + `cms-moxcms` + `rgb` features) — the four remaining estimate
  types (`ResourceEstimate`, `ComputeEnvironment`, `ImageCharacteristics`,
  `SimdTier`) still match the `zencodec::estimate::*` shape for the
  decode → convert → encode pipeline boundary. README + module docs +
  `convert.rs` docstring updated.
- **`zenpixels-convert-e2e` crate dropped entirely.** The single-sample
  producer-SDR ΔE2000 test (`hdr_producer_sdr_match`) was subsumed by
  zentone's audited 76-sample shootout (`zentone/examples/
  hdr_tone_map_shootout_audited.rs` + tracked CSV benchmarks). Plan-shape
  correctness for the HDR pipeline is covered by `tests/hdr_pipeline.rs`
  (15 tests) without needing a real decoder dep. Removed: the entire
  `zenpixels-convert-e2e/` workspace member, the matching member entry
  in the workspace `[workspace] members`, and the dep-graph-cycle
  commentary on the workspace `[patch.crates-io]` block — patches still
  apply when their crates appear in the graph but aren't needed by the
  workspace's default members anymore. Net workspace shrinks by one
  crate; the right layering reasserts itself (zenpixels-convert provides
  primitives; zentone runs the empirical sweeps that gate regressions).
- The main `zenpixels-convert/Cargo.toml` is now free of test-only
  optional deps; the only remaining optional deps are the production
  ones (`rgb`, `lz4_flex`, `moxcms` — `serde` was also on this list until
  its optional dep was soft-removed later in this unreleased line, e5ac694).

### zenpixels-convert — changed (foundation-crate layering restored)

- **`zencodec` dep dropped; the five estimate types are now defined LOCALLY
  in `zenpixels-convert::estimate`.** `ResourceEstimate` /
  `ComputeEnvironment` / `ImageCharacteristics` / `SimdTier` /
  `ThreadingInformation` are no longer re-exports of `zencodec::estimate::*`
  — they are local definitions whose shape matches `zencodec::estimate` by
  design (same field names, same builder method names, same accessor
  signatures, same `#[non_exhaustive]` discipline). Codec authors using the
  zencodec contract can wire `decode → convert → encode` estimates through
  the codec boundary with a trivial `From` conversion (a follow-up commit
  will add `From<zencodec::estimate::ResourceEstimate>` and siblings behind
  a feature flag). The architectural layering — `zenpixels` and
  `zenpixels-convert` are foundation crates and DO NOT depend on codec
  abstractions — is now restored, and the `no_std + alloc` build path
  regains the resource-estimate surface (the prior commit had gated it
  behind `std` because zencodec's manifest transitively pulled
  `zenpixels/std`; with the dep removed, the estimate module compiles
  cleanly under `--no-default-features`). The user-facing API on
  `ConvertPlan::estimate` / `estimate_in` is unchanged (the local types
  carry the same shape) so the public-API snapshot stays surface-stable
  modulo the path the types resolve to.

### zenpixels-convert — changed (pre-publish YAGNI cleanup)

- **`ResourceEstimate` / `StepEstimate` / `EstimateConfidence` removed; the
  `estimate_*` shadow methods on `PixelBufferConvertExt` /
  `PixelBufferConvertTypedExt` / `PixelBufferHdrConvertExt` removed.**
  Replaced by a single `ConvertPlan::estimate(w, h) -> (u64, f64)` method
  returning `(peak_memory_bytes, wall_time_ms)`. Pre-publish YAGNI
  cleanup — no public consumers existed (the surface was introduced in
  the 0.2.15 work branch but never shipped to crates.io). Internal
  calibration tables and the `estimate_plan` walker stay (now
  `pub(crate)`).
- **Adopted `zencodec::estimate::{ComputeEnvironment, ImageCharacteristics,
  ResourceEstimate, ThreadingInformation}` for resource projection.** The
  brief local `ResourceEstimate { peak_memory_bytes, wall_time_ms }` (the
  YAGNI-cleanup tuple-replacement that landed earlier in this 0.2.15 work
  branch) is replaced by the zencodec type so estimates compose with
  codec-side encode/decode estimates in multi-stage pipelines (every stage
  of `decode → convert → encode` returns the same `ResourceEstimate`
  shape). Added `ConvertPlan::estimate_in(&image, &compute) ->
  ResourceEstimate` for caller-controlled estimation against an
  `ImageCharacteristics` (now carries `frame_count`) + `ComputeEnvironment`
  (carries `available_cores`, optional `available_ram_bytes`, optional
  `SimdTier`). The simple `ConvertPlan::estimate(w, h) -> ResourceEstimate`
  shortcut stays as a convenience for callers that don't care about the
  compute environment — it delegates to `estimate_in` with a default-built
  environment. Wall-time projection now respects:
    - `compute.cores()` via `ResourceEstimate::at_cores` driven by a
      bottleneck `ThreadingInformation` (any SERIAL step forces the whole
      plan SERIAL; otherwise the smallest per-step knee — `rows / 64`
      clamped to ≤ 16 — wins).
    - `compute.simd_tier()` via a coarse per-tier multiplier (AVX-512
      0.85×, AVX2 baseline, scalar 2×, NEON 1×, WASM-128 1.3×, scalar
      WASM 2×; TODO per-tier calibration tables).
    - `image.frame_count()` — the per-frame work + per-frame destination
      buffer scale by the count.
  `peak_memory_bytes_max` is reported at `1.3 × peak_memory_bytes_est` to
  capture the ±30 % accuracy contract. The four zencodec types are
  re-exported at the crate root so users don't need to add `zencodec` as
  a direct dep. Pulled in along the **`std` feature** axis (zencodec's
  crates.io manifest depends on `zenpixels = "0.2.14"` with default
  features, transitively enabling `zenpixels/std`); the `no_std + alloc`
  build path stays free of the new dependency, but also loses the estimate
  surface until built with `std`.

### zenpixels — deprecated (removal queued for the next breaking release)

- **`ContentLightLevel::measure(px, white)` is `#[deprecated]` +
  `#[doc(hidden)]` but stays fully functional through 0.2.x** (6019aeef).
  The literal-maximum MaxCLL logic now has a maintained (SIMD) home in
  `zenpixels-convert` behind the `hdr-experimental` feature gate:
  `zenpixels_convert::hdr::measure::CllMeasure::measure_max` (literal max
  — the 2026-06-22 shootout winner for `pct_above_de5`) +
  `measure_percentile` / `measure_robust` for the defect-tolerant readouts.
  `ContentLightLevel::DEFAULT_PERCENTILE` (the `0.99999` constant) STAYS
  — it's data, not logic, and external callers building their own
  percentile policy refer to it.
  - **History.** An earlier pass on this unreleased line replaced the
    working 0.2.14 body with an `unimplemented!()` shim and narrated the
    removal as "shipped in 0.3.0" — but no 0.3.0 was ever released and
    the manifest queues 0.2.16, so the shim would have been a runtime
    panic inside the semver-stable 0.2.x line. 6019aeef restored the
    0.2.14 body verbatim (private `row_max_sum` + `nits_to_u16` helpers),
    kept the `#[deprecated]` attribute pointing at
    `CllMeasure::measure_max`, and re-queued the actual removal under
    QUEUED BREAKING CHANGES below.
  - **Removing it later still needs the leading-digit bump.** The method
    is a publicly-callable inherent method, so `cargo semver-checks`
    reports `inherent_method_missing` as a major-required break
    (semver-checks doesn't treat `#[doc(hidden)]` as exempt from
    removal-detection, correctly — downstream code may still depend on
    doc-hidden APIs at the source level). That's why the removal waits
    in the 0.3.0 queue instead of shipping in 0.2.16.
- **Tests.** The five 0.2.14 `ContentLightLevel::measure` behavior tests
  in `zenpixels/src/hdr.rs` are restored alongside the body, and a new
  cross-crate parity gate
  (`zenpixels-convert/tests/deprecated_measure_parity.rs`, 6 tests,
  `required-features = ["hdr-experimental"]`) pins that the deprecated
  method returns readings identical to `CllMeasure::measure_max` with
  `LightLevelMethod::MaxRgb` and rejects the same inputs. CI gained a
  `--features hdr-experimental` test step so the gated measurement
  suites (including the previously never-run-in-CI
  `tests/cll_measure.rs`) actually execute (6019aeef).

### zenpixels-convert — added (testing)

- **`zenpixels-convert/tests/hdr_pipeline.rs`** (new). 15 unconditional
  tests + 6 `__trace_ops`-gated plan-shape tests covering the
  `ConvertPlan::new_with_hdr_peak` / `new_with_hdr_config` HDR pipeline
  (`52fd949` / `e712f84` / `f68b759` / `505d02e8` / `0897f17` / `e1ebf76`).
  Pins: BT.2446-A monotonicity + zero-input + near-peak behaviour;
  SoftCompress chroma clamping + LUT-accessor stability + planar
  `compress_planes` semantics; `HdrConfig::default { source_peak_nits=0,
  target_peak_nits=100, gamut_knee=0.96 }` invariant; `SoftCompress::DEFAULT_KNEE
  = 0.96 == HdrConfig::default().gamut_knee`; `new_with_hdr_peak` delegates
  to `new_with_hdr_config`; end-to-end neutral-gray PQ→sRGB lands mid-SDR.
  The `plan_shape` submodule (gated on `__trace_ops`) asserts the canonical
  PQ-BT.2020 → sRGB BT.709 pipeline emits ToneMapBt2446A + SoftCompressOklch
  in order, that BT.2020 → BT.2020 targets skip SoftCompressOklch
  (wide-gamut mode), and that HLG + RGBA sources walk the same shape.
- **`zenpixels-convert/tests/cll_measure.rs`** (new). 11 tests covering
  the `CllMeasure` extension trait at the published-crate boundary:
  uniform-buffer correctness, strided-row contract, DiffuseWhite anchor
  honouring (203 vs 100 cd/m²), the `LightLevelMethod::MaxRgb` /
  `LuminanceBt2020` discriminants, `DEFAULT_PERCENTILE` pin, and the
  rejection-path contracts (non-linear transfer + integer pixel formats).
- **`zenpixels-convert/tests/serde_feature.rs`** (added then removed within
  this unreleased line). 5 tests gated on `serde,hdr-experimental` pinning
  JSON round-trip semantics for `LightLevelMethod` / `ContentLightLevel` /
  `DiffuseWhite`. Deleted together with its `serde_json` dev-dep when the
  `zenpixels-convert` `serde` feature was soft-removed to an inert stub
  (e5ac694) — there are no derives left to pin. Never shipped in a release.
- **`zenpixels-convert/tests/fused_variants.rs`** (new). 7 tests gated on
  `__trace_ops` covering the `ConvertStep::Fused { kind: FusedKind, matrix:
  [f32; 9] }` merge (commit `03c63b5c`). Pins the historical per-kind
  trace-name mapping (`"FusedSrgbU8GamutRgb"`, etc.) via planner traces
  for the 5 `FusedKind` shapes, and asserts the U8 sRGB gamut path
  exercises the peephole (no decomposition into the unfused 3-step
  pair).
- **`zenpixels-convert/tests/resource_estimate.rs`** (extended then
  trimmed). The 0.2.15 work originally added 6 tests on top of 23
  existing for the elaborated `ResourceEstimate` surface; that surface
  was YAGNI-trimmed pre-publish (see "changed" entry above) and the
  test file collapsed to 7 tests covering the surviving
  `ConvertPlan::estimate(w, h) -> (u64, f64)` shape: identity-memcpy
  sizing, zero-pixel guard, bench-anchored sRGB-encode timing,
  BT.2446-A HDR pipeline within 30 % of the tone-map cell, peak-memory
  floor, no-panic sweep across reasonable (w, h), and monotonicity in
  pixel count.

### zenpixels-convert — added (API)

- **`pub const SoftCompress::DEFAULT_KNEE: f32 = 0.96`.** The empirically
  calibrated default — matches `HdrConfig::default().gamut_knee`
  byte-for-byte. Surfaced so test fixtures and external callers can refer
  to the same anchor as the `HdrConfig` field, instead of carrying a
  magic-number `0.96` in their own code. Additive — `cargo semver-checks`
  clean.

### zenpixels-convert — added

- **`ConvertError::NeedsCms { from, to }` variant** for conversions whose
  `(from, to)` pair has a structurally valid path but needs CMS dispatch
  (currently CMYK; in the future Lab / XYZ / spot inks). Distinct from
  `NoPath` (no architecturally possible conversion). Replaces the
  pre-0.2.16 `assert_not_cmyk` panic the public-API entry points used to
  fire BEFORE the CMS plugin was consulted — so the documented
  `RowConverter::new_explicit_with_cms(_, _, _, Some(&MoxCms))` escape
  hatch is now actually reachable. Additive (`ConvertError` is
  `#[non_exhaustive]`) — `cargo semver-checks` confirmed clean (196
  pass, 0 fail).
- **`pub fn requires_cms(from: &PixelDescriptor, to: &PixelDescriptor) -> bool`**
  predicate. Schedulers can probe per source/target pair before deciding
  whether to attach a plugin to a batch. Today returns true iff either
  side's `ColorModel` is outside the native `{Gray, Rgb, Oklab}` set;
  future non-native models plug in via the `native_color_model` helper
  with no API change.
- **End-to-end CMYK ↔ RGB conversion via `MoxCms`** now works. New
  `impl PluggableCms for MoxCms` advertises CMYK / Lab / XYZ formats to
  the dispatch chain in `RowConverter::new_explicit_with_cms` and
  builds moxcms `TransformExecutor`s at the source's native bit depth.
  Callers must supply a real CMYK ICC via `ColorProfileSource::Icc(...)`
  on the CMYK side — moxcms has no synthesizable default for
  device-dependent ink. A `PrimariesTransferPair` for a CMYK descriptor
  is declined (`None`) rather than failed, so the caller learns to
  attach an ICC. New `MoxRowTransformMut` wrapper + tests at
  `tests/cmyk_cms_roundtrip.rs` (6 cases) + `RowConverter` unit test
  pin the migration.

### zenpixels-convert — changed

- **Replaced the `assert_not_cmyk` process-aborting guard** (6 entry
  points × 2 `assert_not_cmyk` calls each = 12 individual call lines
  across `convert.rs` and `ext.rs`) with graceful
  `Err(ConvertError::NeedsCms { from, to })` returns. `ConvertPlan::new`,
  `ConvertPlan::new_explicit`, `ConvertPlan::new_with_hdr_config`,
  `PixelBufferConvertExt::convert_to`, `PixelBufferHdrConvertExt::convert_to_sdr`,
  and `convert_to_with_hdr_config` all answer the typed error now. The
  `assert_not_cmyk` function itself was `pub(crate)` and is removed. The
  existing `#[should_panic]`-shaped CMYK guard tests in
  `src/converter.rs`, `src/ext.rs` (and `tests/adapt.rs` via the same
  migration in #44) migrate to `matches!(*err.error(), NeedsCms { .. })`
  asserts.
- **`ZenCmsLite::build_source_transform` now declines (returns `None`)
  for non-native color models** instead of forwarding to its plan
  builder (which would synthesize a `Some(Err(NeedsCms))` and stop the
  dispatch chain). This is what lets a user-supplied `MoxCms` actually
  get consulted for CMYK conversions.
- **`RowConverter::new_explicit_with_cms` widens its CMS-dispatch
  trigger** from `primaries_differ` only to `primaries_differ ||
  requires_cms(&from, &to)`. CMYK descriptors carry default `Bt709`
  primaries so the trigger missed them entirely pre-fix.

### zenpixels-convert — refactored (audit dedup)

- **`ConvertStep`'s 5 fused-sRGB-gamut variants collapsed into one
  `Fused { kind: FusedKind, matrix: [f32; 9] }` variant.** Previously
  `FusedSrgbU8GamutRgb`, `FusedSrgbU8GamutRgba`, `FusedSrgbU16GamutRgb`,
  `FusedSrgbU8ToLinearF32Rgb`, and `FusedLinearF32ToSrgbU8Rgb` each
  carried only `[f32; 9]` — same payload, five tags. The new
  `FusedKind` enum carries the discriminant separately; dispatch in
  `convert_kernels.rs` is a small inner match, and the per-variant cost
  table in `estimate.rs` is a similarly tight inner match. Net: the
  `intermediate_desc`, fuse-peephole, debug, trace, and cost code
  paths each shrink by ~4 arms. `ConvertStep` stays `pub(crate)`, so
  no semver surface motion. Variant `__trace_ops` names preserved
  (`"FusedSrgbU8GamutRgb"` etc.) via `FusedKind::variant_name` so the
  trace-format tests still match `s.contains("FusedSrgb")`.
- **`ConvertStep`'s hand-rolled `Debug` impl replaced with
  `#[derive(Debug)]`** — the ~93 LOC manual `match` was byte-identical
  to the derive output for every variant *except* the freshly-merged
  `Fused` shape (now `Fused { kind: …, matrix: […] }` rather than five
  per-variant tuple structs). No existing tests assert on the Fused
  Debug text — verified by grep against `tests/`; the `__trace_ops`
  recorder uses `variant_name` (not `Debug`).
- **`estimate::step_name` + `__trace_ops::step_name` now share one
  source of truth via `ConvertStep::variant_name` (`const fn`).** The
  three independent 60-arm matches mirroring the enum verbatim
  (convert.rs Debug, estimate.rs, __trace_ops.rs) collapse to one
  exhaustive-match definition on `ConvertStep`; the other two sites
  delegate. ~120 LOC saved with zero new deps — `strum` was an option
  but the explicit `const fn` is one source of truth without proc-macro
  weight.
- **`RowConverter::clone` now preserves `ExternalTransform::Owned`
  (CMS RowTransformMut)** rather than silently dropping it. Pre-fix:
  cloning a converter built around a `PluggableCms`'s `Owned`
  transform fell through to the built-in plan; cloned bytes silently
  differed from source-converter bytes. Carrier is now
  `Arc<Mutex<dyn RowTransformMut>>` (std-only — no_std fallback keeps
  the historical drop-on-clone, since `RowTransformMut::transform_row`
  is `&mut self` and can't be shared behind a bare `Arc` without
  interior mutability). New regression test
  `pluggable_cms_owned_path_survives_clone` pins the share-on-clone
  contract.

### zenpixels-convert — optimized

- **`GamutMatrixRgbF32` / `GamutMatrixRgbaF32` kernels now dispatch
  through `archmage::magetypes` + `incant!`** (AVX-512 / AVX2 / NEON /
  WASM-SIMD128 / Scalar) instead of the prior hand-written scalar
  loop. The kernel deinterleaves 8 pixels' worth of R/G/B lanes per
  chunk, applies the 3×3 matrix as three FMA-chained
  `magetypes::f32x8` rows, and re-interleaves; alpha (RGBA) is copied
  through unmodified. Tail pixels (1..LANES) go through scalar
  `mul_add`. Same `magetypes(define(f32x8), v4(cfg(avx512)), v3, neon,
  wasm128, scalar)` shape as every other SIMD kernel in
  `convert_kernels.rs`. **Output is bit-identical to the scalar
  version** (FMA-determined 3×3 matmul). The audit projected a 2–4×
  AVX2 speedup; on Zen 4 the scalar pattern was already
  LLVM-autovectorizing well, so the measured uplift at small sizes
  (256-pixel rows, 15.55 GiB/s vs prior 15.6 GiB/s) is within noise.
  The architectural value of the change stands: explicit, predictable
  five-tier dispatch (no LLVM-autovec dependency), per-tier validation
  via `incant!`, and identical-shape kernels to the rest of the file.
  On aarch64 NEON and `wasm32-simd128` — where x86_64-specific
  autovec heuristics don't help — the explicit `f32x8` path is the
  difference between SIMD and scalar.

### zenpixels-convert — tuned

- **`HdrConfig::default().gamut_knee`** bumped from `0.9` → `0.96` based on an
  empirical sweep of 76 imazen-26 gain-mapped HDR samples against 13 knee
  values (0.50–1.00) on 2026-06-23. `0.96` is the largest knee value (i.e.
  the LEAST chroma compression / desaturation) where the corpus-p90 fraction
  of pre-clamp pixels overshooting `[0, 1]` in linear BT.709 stays under 0.1 %.
  Moving from `0.9` → `0.96` reduces the mean OKLch chroma compression by
  ~26 % (0.22 % → 0.16 %) and the mean Lab D65 ΔE2000 vs. no-rolloff baseline
  by ~28 % (0.028 → 0.020), while corpus-p90 clipping stays under the safety
  threshold. The current `0.9` was a hand-picked guess that was never
  empirically calibrated; `0.96` is data-driven (per-content-class
  recommendations: nature 0.96, interiors 0.96, general 0.98, food 0.98 — the
  corpus-wide `0.96` is the tightest constraint, set by saturated nature
  content). Driver: `zentone/examples/softcompress_knee_sweep.rs`; findings:
  `zentone/benchmarks/softcompress_knee_findings_2026-06-23.md`. Internal
  test fixtures pinning `gamut_knee: 0.9` migrate to `0.96` so tests exercise
  the new production default. Callers who explicitly set `HdrConfig.gamut_knee`
  to `0.9` are unaffected; callers using `HdrConfig::default()` or
  `ConvertPlan::new_with_hdr_peak()` pick up the new default automatically.

### QUEUED BREAKING CHANGES

<!-- Breaking changes that will ship together in the next major (or minor for
     0.x) release. Add items here as you discover them. Do NOT ship these
     piecemeal — batch them. -->

#### Complete public-API removal inventory for 0.3.0

**Correction (2026-09-27):** this historical checklist was copied from PR #63,
which merged into an already-merged base branch rather than main. Resource
estimation and `requires_cms` **did ship publicly in 0.2.16**, without the
planned experimental gate/demotion. Several replacement methods named below
did not ship either. These entries are not evidence of available replacements
or completed deprecations. See the [published-release review](docs/release-0.2.16-accidental-api-review.md)
and [current 0.2 bridge → 0.3.1 proposal](docs/api-contract-proposal-0.2-and-0.3.1.md)
for the corrected disposition. The historical rationale follows.

**`zenpixels`:**

- Delete the inert `serde` Cargo feature name.
- Remove `ContentLightLevel::measure`; use
  `zenpixels_convert::hdr::measure::CllMeasure`.
- Remove `ColorContext::from_icc_and_cicp`; construct from the authoritative
  ICC or CICP source and retain round-trip metadata in `ColorOrigin`.
- Demote the unadopted registry lookup API to `pub(crate)`:
  `KnownColorSpace`, `REGISTRY`, `find_by_cicp`,
  `find_by_primaries_transfer`, and `find_by_named`.
- Remove the legacy planar `Plane`; use `PlaneLayout` and the separate
  `PixelBuffer`s carried by `MultiPlaneImage`.

**`zenpixels-convert`:**

- Delete the inert `serde` Cargo feature name.
- Remove the packed `Adapted` compatibility type and the deprecated
  `adapt_for_encode`, `adapt_for_encode_with_intent`, and
  `adapt_for_encode_explicit` wrappers; use the corresponding `_cow`
  functions returning `PixelCow`.
- Remove `adapt::convert_buffer`; use `PixelBuffer` with `convert_to`,
  `convert_into`, or `convert_in_place`.
- Remove `RowConverter::convert_rows`; use the slice-typed
  `convert_slice_into`.
- Remove `hdr::HdrMetadata` and its root re-export.
- Remove the deprecated `OutputMetadata::hdr` field; HDR content metadata
  remains on the codec-boundary metadata carrier rather than this color-output
  structure.
- Remove `hdr::reinhard_tonemap`, `hdr::reinhard_inverse`, and
  `hdr::exposure_tonemap`; use `zentone`.
- Remove the `ColorManagement` trait; use `PluggableCms`.
- Remove the generic `finalize_for_output<C: ColorManagement>` overload; use
  `finalize_for_output_with`.
- Remove `ZenCmsLite::extended` and `ZenCmsLite::extended()`; control clipping
  through `ConvertOptions`.
- Remove `cms_moxcms::lut_transform_opts` and
  `cms_moxcms::cicp_transform_opts`; use `transform_opts` with explicit
  priority and rendering intent.
- Remove `icc_profiles::ADOBE_RGB_V4`; use `ADOBE_RGB`.
- Remove `icc_profiles::PROPHOTO_V4`; no canonical bundled ProPhoto profile
  replaces it.
- Remove `icc_profiles::icc_profile_for_primaries`; use
  `synthesize_icc_for_cicp` or an explicit bundled profile.

`new_packed` is deliberately absent: the alias was removed before publication
in favor of the single canonical `new_contiguous` spelling, so it is not a
future compatibility break.

- **Delete the inert `serde` feature stubs from BOTH crates.** `zenpixels`
  (soft-removed 0.2.16) and `zenpixels-convert` (soft-removed 0.2.15,
  e5ac694) each keep an empty `serde = []` feature so consumers who wrote
  `features = ["serde"]` still build; 0.3.0 removes the stub feature names
  outright. Workspace-wide sweeps found zero consumers of either.
- **Remove `zenpixels-convert::hdr::HdrMetadata`** (struct + methods) and its
  re-export — deprecated in 0.2.14; superseded by carrying `ContentLightLevel`
  / `MasteringDisplay` directly (or `zencodec::Metadata` at the codec layer).
- **Remove `zenpixels-convert::hdr::{reinhard_tonemap, reinhard_inverse,
  exposure_tonemap}`** and their re-exports — naive global Reinhard + a bare
  `v · 2^stops` clamp, neither display-adaptive (no diffuse-white anchor, no
  peak luminance, no chroma correction); same outlier-driven failure mode that
  got `ContentLightLevel::measure` deprecated in 0.2.15. `#[deprecated]` +
  `#[doc(hidden)]` in this release; production HDR→SDR mapping lives in the
  `zentone` crate (`zentone::Bt2446A` for ITU-R BT.2446 Method A,
  `Bt2408Tonemapper`, ACES, AgX, filmic-spline, gain-map, plus SIMD strip
  processing).
- **Remove the deprecated `ContentLightLevel::measure`** — still queued;
  NOT shipped (an earlier pass on this unreleased line mislabeled it
  "shipped in 0.3.0", but no 0.3.0 exists — main queues 0.2.16, and
  6019aeef restored the working body; see `### zenpixels — deprecated`
  above). The literal-maximum MaxCLL is outlier-sensitive; replacement is
  `zenpixels_convert::hdr::measure::CllMeasure::measure_max` (literal max,
  spec-strict / sparse-bright) + `measure_percentile` (defect-tolerant
  via `DEFAULT_PERCENTILE`). Remove the restored body, its five in-crate
  behavior tests, and the `deprecated_measure_parity.rs` gate together
  when this ships. **Known migration victim (2026-07-14 sweep):**
  `zenpipe/zencodecs/src/gainmap.rs:108` calls the deprecated 2-arg form
  at runtime (resolves against git-`main` `zenpixels` via zenpipe's
  `[patch.crates-io]`), so it must migrate to `CllMeasure::measure_max`
  in the same change that removes the body — otherwise gain-map decoding
  breaks. (This is also why the brief `unimplemented!()` shim on this
  unreleased line, since reverted in 6019aeef, would have panicked
  production gain-map code.)
- **Rename `CllMeasure::measure_robust(px, white, method)` →
  `CllMeasure::measure(px, white, method)`** in `zenpixels-convert` at the
  same release that deletes the deprecated 2-arg `zenpixels::ContentLightLevel::measure`.
  The 0.2.x `measure_robust` slot is defect-tolerant via
  [`ContentLightLevel::DEFAULT_PERCENTILE`] (0.99999) — the industry-default
  reading every production HDR tool already uses. Promoting it to the
  obvious `measure` name in 0.3.0 makes the "I don't know which to pick"
  entry point give the production-correct answer. Keep `measure_robust`
  as a `#[deprecated]` alias for one release to ease migration.
- **Demote the unadopted registry *lookup* surface to `pub(crate)`** —
  `zenpixels::registry::{KnownColorSpace, REGISTRY, find_by_cicp,
  find_by_primaries_transfer, find_by_named}` are `#[allow(dead_code)]`
  groundwork (added 0.2.7, #8) for a `from_cicp`/`to_cicp` derivation that never
  landed — those mappings are still hardcoded `match`es in `color.rs`, and the
  lookup surface has zero consumers. `#[doc(hidden)]`'d in 0.2.14. **Disposition:
  demote to `pub(crate)`** (keep the groundwork for the eventual derivation
  refactor), *not* delete — it is unadopted, not replaced. NB the
  matrix-computation half of the same module (`gamut_matrix`, `rgb_to_xyz`,
  Bradford) **is** adopted (`descriptor.rs`) and stays `pub`.
- **Remove the legacy `zenpixels::planar::Plane`** — superseded by `PlaneLayout`
  + separate `PixelBuffer`s (what `MultiPlaneImage` actually holds); zero
  consumers anywhere. `#[doc(hidden)]`'d in 0.2.14; delete here.
- **Drop `OutputMetadata::hdr`** — remove the unwired `Option<HdrMetadata>`
  field; **nothing replaces it.** `OutputMetadata { icc, cicp }` is correct by
  design: it is the lowering target of a codec's *color* plan
  (`zencodec::ColorEmitPlan` is itself `{ cicp, icc }`) and mirrors that shape.
  The HDR content descriptors — content light level, mastering display, and the
  `diffuse_white` anchor — are not color-profile data; they ride the
  codec-boundary carrier `zencodec::Metadata`, which already carries all three
  as sibling fields. (`HdrMetadata`'s zero consumers across `~/work`, and
  zencodec routing around it from the start, confirm it was never on that path.)
- **`zenpixels::ColorAuthority`: add `#[non_exhaustive]`.** The `Cicp`/`Icc`
  authority set can plausibly grow (gain-map / embedded-HDR / merged authority),
  so it shouldn't be a hard exhaustive match. Unlike the struct seals and
  `ConvertError` (both cargo-copter-verified 0-victim and shipped in 0.2.14),
  sealing `ColorAuthority` has **2** measured exhaustive-match victims —
  `zenanalyze` (its own `match`) and `zenfilters` (via
  `zenpixels-convert::output`'s match) — so it batches here, and the `_ =>`
  migrations (`zenanalyze`, `zenpixels-convert::output`) land together at 0.3.0.
- **`zenpixels-convert`: make `fast-transpose` default-on.** It costs ~0 compile
  time (archmage/magetypes are already unconditional deps) + ~36 KB code for a
  1.1–4.7× faster transpose, output bit-identical
  (`benchmarks/orient_fast_transpose_2026-06-18.md`). Flipping a default feature
  batches here; size-sensitive builds opt out via `default-features = false`.
- **`zenpixels-convert::cms::RowTransform` / `RowTransformMut`: make
  `transform_row` return `Result`.** Both trait methods currently return
  `()`, so the moxcms wrapper (`MoxRowTransformMut`) has to `.expect()` on a
  transform failure (buffer-size mismatch, moxcms internal error) — a panic
  on a public row-conversion path. A `Result<(), CmsError>` return lets the
  converter surface the failure typed. Signature change on a public trait →
  breaking; batch here. (Considered but rejected for 0.2.x: a panic on a
  size mismatch that the plan layer already validates is not reachable in
  practice, so this is a robustness upgrade, not a live bug fix.)

## [0.2.15] - 2026-06-23 (authored; NOT yet published)

> **Publication status (2026-07-14):** crates.io latest is **0.2.14** for
> both crates — neither `zenpixels-convert` 0.2.15 nor `zenpixels` 0.2.16 has
> shipped, and there is no `v0.2.15` / `v0.2.16` tag. The date above is the
> authoring date, not a release date; the entries here stage the next
> `zenpixels-convert` publish. `zenpixels` itself goes **0.2.14 → 0.2.16**
> (the 0.2.15 slot was consumed mid-cycle and renumbered), so the two crates
> publish at different numbers from the same unreleased `main`. Everything in
> this section plus the [Unreleased] section above ships together at that
> publish. Move these under a real dated release header only when the tag and
> crates.io upload actually happen.

### zenpixels-convert — fixed (publish-prep audit)

- **`serde` feature now compiles with `hdr-experimental`.** The
  `serde` Cargo feature previously only forwarded to `zenpixels/serde`
  while `hdr::measure::LightLevelMethod` used
  `#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]`
  — building with `--features serde,hdr-experimental` failed with
  `E0433: cannot find module or crate \`serde\`` because zenpixels-convert
  itself had no `serde` dep. Added `serde = { version = "1.0",
  default-features = false, optional = true, features = ["derive"] }` and
  changed the `serde` feature to `["dep:serde", "zenpixels/serde"]`. Caught
  by `cargo semver-checks` during the 0.2.15 publish audit.
- **`PixelBufferConvertExt::estimate_*` family ships with default impls.** The
  six estimator methods added in 0.2.15 (`estimate_convert_to`,
  `estimate_try_add_alpha`, `estimate_try_widen_to_u16`,
  `estimate_try_narrow_to_u8`, `estimate_linearize`, `estimate_delinearize`)
  were initially trait-required-with-no-default, which `cargo semver-checks`
  caught as a major break (`trait_method_added`) — downstream impls of the
  trait predating 0.2.15 would fail to compile. Each method now has a default
  that returns `ResourceEstimate::zero(EstimateConfidence::Unknown)`; the
  crate's own `PixelBuffer` impl overrides with the real plan-walking
  estimator. Downstream code that already implements `PixelBufferConvertExt`
  for a custom type keeps building unchanged.
- **Workspace `zenpixels` dep bumped to `0.2.15`.** `zenpixels-convert`'s
  `hdr-experimental` surface uses `ContentLightLevel::DEFAULT_PERCENTILE`
  (new in `zenpixels` 0.2.15). The published `zenpixels-convert` 0.2.15
  thus requires `zenpixels ^0.2.15` — publishing must wait until
  `zenpixels` 0.2.15 is on crates.io.
- **All 43 rustdoc warnings cleared.** Escaped `[0,1]` interval notation as
  code spans (~20 sites), unlinked or redirected references to private items
  (`ConvertStep::ExternalTransform`, `ToneMapBt2446A`, `SoftCompressOklch`),
  qualified ambiguous links (`negotiate` was both a function and a module),
  fixed redundant explicit link targets in `hdr/` and `output.rs`, removed
  the stale `PixelSliceMutLoadBearingExt` reference in `load_bearing.rs`.
  `cargo doc --no-deps --document-private-items
  --features hdr-experimental,pipeline,cms-moxcms,rgb` now reports 0
  warnings.

### Workspace — deps

- **Migrate to published `zencodec 0.1.24`; drop the git-rev/path patch.**
  Removed the `[patch.crates-io] zencodec = { path = "../zencodec" }` entry now
  that `zencodec 0.1.24` is on crates.io. The patch only affected the
  `__hdr-e2e-test` transitive graph (no zencodec dep in default builds);
  that graph now resolves zencodec from the registry. `ultrahdr-core` stays
  patched to the imazen git main (still unpublished). No code changes — no
  member implements or reads the `estimate` / `ResourceEstimate` API.

### zenpixels — added

- **`ContentLightLevel::DEFAULT_PERCENTILE = 0.99999`** — public constant for
  the industry-default percentile used by `CllMeasure::measure_robust` in
  `zenpixels-convert`. Surfaced on the type itself (not the trait) so any
  caller — including ones that don't pull `zenpixels-convert` — can refer
  to the same anchor.

### zenpixels — changed

- **HDR measurement (the `measure_*` API surface, `LightLevelHistogram`,
  `LightLevelMethod`, and the SIMD scan kernel) moves to `zenpixels-convert`**
  as the new `measure` module + [`CllMeasure`] extension trait. `zenpixels`
  is now structural-only HDR: `DiffuseWhite`, `ContentLightLevel` (struct +
  `new` + `DEFAULT_PERCENTILE` + the deprecated 2-arg `measure(px, white)`),
  `MasteringDisplay`. Knock-on effects:
  - **`simd` and `avx512` Cargo features removed** from `zenpixels`. The
    `archmage` and `magetypes` optional deps are gone. `cargo tree -p
    zenpixels` shows zero SIMD-runtime dependencies in any configuration.
  - **Migration**: callers using `ContentLightLevel::measure_max(...)` /
    `measure_robust(...)` / `measure_max_smoothed(...)` / `measure_percentile(...)`
    / `measure_histogram(...)` now `use zenpixels_convert::hdr::CllMeasure;` and
    keep the same call syntax (the extension trait preserves
    `ContentLightLevel::measure_*(...)` ergonomics). `LightLevelHistogram`
    and `LightLevelMethod` re-export from `zenpixels_convert::hdr` (also
    gated on `hdr-experimental`).
  - **Rationale**: the SIMD kernels (V3 / NEON / WASM128 / scalar tiers via
    `archmage::magetypes`) and the histogram + percentile logic are pixel-
    iteration code; that lives in `zenpixels-convert` alongside the gamut /
    f16 / orientation kernels that already use the same SIMD machinery.
    `zenpixels` remains a structural interchange crate, which keeps every
    codec consumer (zenjpeg / zenpng / zenavif / zenjxl / zenwebp /
    zentiff / zengif / zencodec) free of optional-feature surfaces and
    SIMD deps for the metadata-pass-through path.

- **`LightLevelHistogram::percentile` interpolates within the bin** (now in
  `zenpixels-convert::measure`) — previously returned the lower edge of the
  bin where the cumulative CDF first crossed the threshold (~0.02 stops /
  ~2 % below the true percentile, ~13 nits at 1015 cd/m²). Now does linear
  interpolation in log2 space within that bin: `fraction = (threshold −
  count_before) / count_in_bin`, `value = 2^(log2_lower + fraction ·
  log2_step)`. Capped at `literal_max_nits` so f32 rounding in the interp
  can never overshoot the spec-literal max by one u16-nits code. On dense
  bright content (1 MP solid) the `measure_percentile` readout now lands
  within ~1 nit of the literal max instead of ~13 nits below.

### zenpixels-convert — added

- **`ConvertPlan::estimate_resources(width, height) -> ResourceEstimate`** —
  predict peak working-set memory + median wall-clock time for a plan
  before running it. Returns
  `ResourceEstimate { peak_memory_bytes, wall_time_ms, breakdown, confidence }`
  where `breakdown` is per-`ConvertStep` (`StepEstimate { name, memory_bytes,
  time_ms }`) and `confidence` is `EstimateConfidence::{Calibrated,
  Heuristic, Unknown}`. Cheap to call (no allocation, no row work — just
  walks the planned steps). Calibration drives from the
  `zenpixels/benchmarks/{t1_layout, t2_depth, t3_tf_fused, t4_tf_f32,
  t5_alpha, t6_oklab, t7_gamut}_2026-04-23_baseline.txt` suite (steady-state
  4096-pixel-row throughput on AMD Ryzen 9 7950X, AVX2/V3 tier) plus the
  zentone `bt2446a_throughput_2026-06-20.md` cell for `ToneMapBt2446A`
  (~250 Mpix/s). Memory model: destination buffer always counted; multi-step
  plans add two row-sized scratch halves sized to the widest intermediate
  bpp; identity plans count the memcpy. Documented tolerance is **±30 %**
  vs the underlying bench numbers — wider on hosts with a different SIMD
  tier, very small images (per-call overhead dominates), or thermal-
  throttled environments. Companion shortcut: **`PixelBufferConvertExt::
  estimate_convert_to(&target) -> ResourceEstimate`** on `PixelBuffer`.
  Steps with no exact bench (BT.709 / Gamma22 F32 OETF/EOTF, premul on F16,
  fused gamut variants without a calibration row) flip the plan's
  `confidence` to `Heuristic` so callers can detect lower-precision cells.
  New public surface (`estimate` module + `ResourceEstimate` /
  `StepEstimate` / `EstimateConfidence` re-exported at crate root) gated
  on neither `hdr-experimental` nor any other feature: ships with default
  features.
- **`ConvertPlan::new_with_hdr_peak(from, to, source_peak_nits)` +
  `ConvertPlan::new_with_hdr_config(from, to, HdrConfig)`** — HDR→SDR
  conversions are now native steps in the standard `ConvertPlan`
  infrastructure (new `ConvertStep::ToneMapBt2446A` and
  `ConvertStep::SoftCompressOklch` variants), composed alongside the
  existing transfer / depth / gamut steps. The plan still runs through the
  same `RowConverter` / `convert_row` pipeline as every other conversion
  in the crate — no parallel API surface. **`HdrConfig { source_peak_nits,
  target_peak_nits: 100, gamut_knee: 0.9 }`** carries the BT.2446-A and
  soft-compress knobs. Wide-gamut output mode (target primaries = BT.2020)
  skips the post-curve gamut matrix and the OKLch compress step
  automatically. The end-to-end producer-SDR ΔE2000 against the imazen-26
  UltraHDR sample is **3.16** (matches the deleted `HdrToSdr` pipeline).
  Gated behind the existing `hdr-experimental` feature.
- **`PixelBufferHdrConvertExt`** — extension trait on `PixelBuffer` with
  `convert_to_sdr(target)` (auto-measures source peak via
  `CllMeasure::measure_robust`) and `convert_to_with_hdr_config(target,
  HdrConfig)` (explicit knobs). Both route through the new
  `ConvertPlan::new_with_hdr_config` path. Gated behind `hdr-experimental`.
- **Eleven new `estimate_*` companions on the convert extension traits.**
  Each of the previously-allocating public methods now has a non-allocating
  estimator that returns a [`ResourceEstimate`] sharing the same ±30 %
  design tolerance and confidence semantics as the
  [`ConvertPlan::estimate_resources`] primitive shipped in commit
  `183af66`. On `PixelBufferConvertExt`: `estimate_try_add_alpha`,
  `estimate_try_widen_to_u16` (same-channel-type → identity-memcpy fast
  path), `estimate_try_narrow_to_u8` (same fast path), `estimate_linearize`,
  `estimate_delinearize(transfer)`. On `PixelBufferConvertTypedExt`
  (`rgb` feature): `estimate_to_rgb8`, `estimate_to_rgba8`,
  `estimate_to_gray8`, `estimate_to_bgra8` — each estimates the underlying
  type-erased `convert_to(&PixelDescriptor::*)` call (the typed wrapper
  itself is a zero-cost cast). On `PixelBufferHdrConvertExt`
  (`hdr-experimental`): `estimate_convert_to_with_hdr_config` (delegates to
  [`ConvertPlan::new_with_hdr_config`]) and `estimate_convert_to_sdr` —
  the latter accounts for **all three legs** of `convert_to_sdr`: source
  linearization, the
  [`CllMeasure::measure_max`](crate::hdr::CllMeasure::measure_max) scan
  (new calibration constant from `benchmarks/measure_max_throughput_2026-06-19.md`,
  default-build SIMD column at 2048² = **2735 Mpix/s** on Ryzen 9 7950X
  AVX2), and the downstream HDR plan. The estimator sums wall-clock
  across legs, takes `max(peak_memory_bytes)` (linear scratch frees
  before the HDR plan allocates), concatenates breakdowns with a new
  `"MeasureMaxCll"` step, and reports the most-conservative confidence
  tier across legs. Non-HDR sources short-circuit to plain
  `estimate_convert_to(target)`, matching the runtime path. Tests cover
  delegation equivalence (peak_memory exact, wall_time within 1 %) plus
  the measure_max-scan accounting on a 4 MP buffer.

### zenpixels-convert — removed

- **`zenpixels_convert::hdr::HdrToSdr`** and its `buffer_dispatch.rs` glue
  — ~2,400 LOC of parallel API surface folded into the standard
  `ConvertPlan` infrastructure (above). Net deletion: ~1,300 LOC. The
  underlying math primitives (`Bt2446A`, `SoftCompress`,
  `GamutBoundaryLut`) stay public for advanced callers who want to drive
  the curves directly.

### zenpixels-convert — changed (BREAKING, gated by `hdr-experimental`)

- **`ConvertPlan::new` now refuses HDR-encoded → SDR-encoded conversions**
  (`Pq` / `Hlg` source → `Srgb` / `Bt709` / `Gamma22` target) with a new
  `ConvertError::HdrSourceRequiresPeak` variant, and points the caller at
  `ConvertPlan::new_with_hdr_peak`. Pre-refactor the plain plan silently
  routed those through a linear intermediate with no tone-mapping,
  saturating every HDR sample above SDR diffuse-white to peak. HDR→Linear
  paths (lossless transfer decode) stay allowed via the regular `new`
  entry. Only fires under `hdr-experimental`; without the feature the
  historic pass-through behavior is preserved.

- **`HdrToSdr::convert_buffer` / `convert_into`** — buffer-level dispatch
  wrappers around the existing linear-light `apply_strip` primitive. The
  buffer methods auto-handle transfer (Linear / sRGB / BT.709 / PQ / HLG /
  Gamma22), channel format (u8 / u16 / f16 / f32 × RGB | RGBA), alpha mode
  (Straight / Premultiplied / None with α==0 short-circuited to RGB=0),
  signal range (Full / Narrow, linear-space approximation), and source
  diffuse-white anchor (buffer's `ColorContext::diffuse_white` wins over the
  struct's stored value via the new `HdrToSdr::with_source_diffuse_white_nits`
  setter). Wraps `RowConverter` for transfer + format + alpha + primaries;
  signal-range handling is approximate in linear space (no Narrow↔Full
  kernels exist in zenpixels-convert yet) and will tighten when those land.
  The strip-level `apply_strip` math is unchanged — only the byte-format
  dispatch around it is new. End-to-end producer-SDR match against a real
  UltraHDR sample still lands at ΔE2000 = 3.16 (≤ 5.0 budget). Gated behind
  the existing `hdr-experimental` feature.
- **`zenpixels_convert::hdr::Bt2446A`**, **`HdrToSdr`**, **`SoftCompress`**,
  and **`GamutBoundaryLut`** — gated behind the existing `hdr-experimental`
  Cargo feature. Extracted into a single home so the canonical HDR → SDR
  pipeline lives next to the CLL measurement primitives that feed it:
  `HdrToSdr::new(source_peak_nits)` composes a BT.2020 → BT.709 matrix step,
  the BT.2446 Method A tone curve, and an OKLch soft chroma-compression
  knee into one strip API. `Bt2446A` and the SIMD strip kernel `bt2446a_tier`
  (degree-7 monomial BT.1886 EOTF approximation, Estrin's-method evaluation)
  moved from `zentone::Bt2446A`. `SoftCompress` and `GamutBoundaryLut` moved
  from `zenfilters::gamut_lut::GamutBoundaryLut`. Both upstream copies are
  removed; this crate is the single source of truth.
  trait, gated behind the new **`hdr-experimental`** Cargo feature (default-
  off). The new home for HDR content-light-level measurement, with the
  `LightLevelHistogram` and `LightLevelMethod` types alongside. Implementing
  `CllMeasure` for `zenpixels::ContentLightLevel` means callers write
  `use zenpixels_convert::hdr::CllMeasure; ContentLightLevel::measure_robust(...)`
  — the same call signature the methods had on `ContentLightLevel` directly
  in pre-publication 0.2.15 main. The feature flag covers expected pre-0.3.0
  shape churn (the queued `measure_robust` → `measure` rename when the
  deprecated 2-arg `measure(px, white)` ships its 0.3.0 removal, plus
  potential trait-vs-free-fn restructuring); the scan kernels and accuracy
  contracts underneath are stable.

  Full surface ([#54](https://github.com/imazen/zenpixels/issues/54)):

  - **`CllMeasure::measure_max(px, white, method)`** — CTA-861.3 spec-strict
    (literal MaxCLL + arithmetic mean). The hot path for delivery-mandate
    HDR metadata; runs at **2.5-3.4 Gpix/s** with the V3 / AVX2 tier of the
    `archmage::magetypes` SIMD kernel on a Ryzen 9 7950X, **above libplacebo**.
    Three accuracy tests pin against an independent f64
    Psychtoolbox-3 / x265 / libplacebo / Dolby Vision L1 / libultrahdr
    oracle. Reproducer + full table in
    [`benchmarks/measure_max_throughput_2026-06-19.md`](benchmarks/measure_max_throughput_2026-06-19.md).

  - **`CllMeasure::measure_robust(px, white, method)`** — the recommended-
    default reader, equivalent to `measure_percentile(_, _,
    ContentLightLevel::DEFAULT_PERCENTILE, _)` with `DEFAULT_PERCENTILE` =
    0.99999. Drops the top 0.001 % of pixels as the outlier budget — the
    production-correct answer for content with possible defect-driven hot
    pixels (sensor noise, stuck pixels, specular blowouts). Matches what
    libplacebo (`pl_color_space_infer`), DaVinci Resolve, x265's
    `--master-display` helpers, and most HDR10+ mastering tools do.
    Tests cover the alias contract (bit-exact vs explicit
    `measure_percentile`), the defect-rejection path on 100k pixels with
    one stuck pixel, and the sparse-bright cliff (1-in-100 bright pixel
    dropped at small sizes — astrophotography should pick `measure_max`).

  - **`CllMeasure::measure_max_smoothed(px, white, method)`** — MaxCLL via
    a 3×1 horizontal box-filtered max. Robust against single-pixel defects
    and math-weird outliers without committing to an explicit percentile;
    closer in shape to Dolby Vision L1's per-block analysis. A single
    stuck pixel at 10 000 cd/m² in a 0.005 cd/m² background reads as ~3 333
    after the box filter; clusters of ≥3 pixels preserve at full magnitude.
    MaxFALL stays the literal arithmetic mean (linearity of expectation;
    CTA-861.3 unchanged). Single-pass streaming scan auto-vectorises to
    ~1.0-1.3 Gpix/s on Zen 4 (2-3× faster than the histogram path).
    Reproducer + table in
    [`benchmarks/measure_max_smoothed_throughput_2026-06-19.md`](benchmarks/measure_max_smoothed_throughput_2026-06-19.md).

  - **`CllMeasure::measure_percentile(px, white, percentile, method)`** —
    explicit-percentile convenience. No default — caller commits per
    content policy (sparse-bright legitimate content like astrophotography
    / fireworks / candle-in-dark-room has opposite needs from defect
    rejection). Issue #54's docstring spells out the trade-off.

  - **`CllMeasure::measure_histogram(px, white, method)`** — builds a
    [`LightLevelHistogram`] in a single SIMD-friendly pass via a tiered
    `#[archmage::magetypes]` kernel (V3 / NEON / WASM128 / scalar) with
    `f32x8::log2_midp` for the per-pixel log2, eight per-lane sub-histograms
    (32 KiB total L1-resident) to side-step the cross-lane scatter
    conflict, and SIMD `reduce_max` / `reduce_add` for the running max +
    f64 sum at end-of-row. ~470-490 Mpix/s on Zen 4. The histogram is the
    primitive — callers can derive `max()`, `mean()`, `percentile(p)`, and
    arbitrary CDF readouts after one scan. Reproducer +
    perf-bottleneck notes in
    [`benchmarks/measure_histogram_throughput_2026-06-19.md`](benchmarks/measure_histogram_throughput_2026-06-19.md).

  - **[`LightLevelHistogram`]** — log-scale histogram of per-pixel light
    levels over `[0.005, 10000]` cd/m² across 1024 bins (~0.02 stops/bin,
    well below the cone JND; 4 KiB cache-resident state). Exposes `max()`,
    `mean()`, `percentile(p)` (with linear interpolation in log2 space —
    see the `zenpixels — changed` note above), `method()`, `total_pixels()`,
    `bins()` for custom CDF walks.

  - **[`LightLevelMethod`]** enum (`MaxRgb` default, `LuminanceBt2020`) —
    explicit per-pixel reduction choice. CTA-861-G Annex P leaves this
    normatively open; `MaxRgb` matches x265 / DaVinci / Dolby Vision L1 /
    Psychtoolbox, `LuminanceBt2020` matches some Netflix / Apple TV+
    pipelines. `#[non_exhaustive]`.

  Tests cover: defect-spike (lone outlier → p99 drops it, spec-literal
  keeps it); astrophotography night-stars (1100 px with 100 stars →
  spec-literal & p99.99 keep them); BT.2020 vs MaxRgb method divergence on
  saturated red; percentile boundary handling (0, 1, NaN, out-of-range);
  bin interpolation precision (1 MP solid → within ~1 nit of literal max);
  bin interpolation cap (no overshoot of literal max under f32 rounding);
  3×1 box-filter suppression / cluster preservation / mirror-pad edge /
  degenerate widths; `DEFAULT_PERCENTILE` constant pin; input rejection
  contract.

### zenpixels — fixed

- **`PlaneDescriptor::plane_width` / `plane_height` no longer panic with
  divide-by-zero on `h_subsample == 0` / `v_subsample == 0`** (`planar.rs`,
  [#43](https://github.com/imazen/zenpixels/issues/43) item 1). The
  subsample fields are public, so any code path that struct-literals a
  `PlaneDescriptor` or maps an out-of-range codec subsampling code to
  factor 0 could set them to 0 — the next `plane_width` call then
  panicked in release. Now `0` is treated as `1` (full resolution) at the
  use-site, so production servers never see the abort. The
  [`with_subsampling`](https://docs.rs/zenpixels/0.2/zenpixels/struct.PlaneDescriptor.html#method.with_subsampling)
  builder's `debug_assert!` still catches the misuse in dev / test.
  Non-breaking; signature unchanged.
- **`PixelDescriptor::aligned_stride` / `simd_aligned_stride` overflow-safe
  on 32-bit targets (i686, wasm32)** (`descriptor.rs`,
  [#43](https://github.com/imazen/zenpixels/issues/43) item 2). The plain
  `width as usize * bpp` multiply could wrap silently on 32-bit `usize` —
  producing a small stride that passed the subsequent `checked_mul(height)`
  guard and yielded an under-sized allocation paired with the full-size
  `width` field (silent buffer corruption / deferred OOB, instead of the
  documented `InvalidDimensions` typed error). Both methods now use
  `saturating_mul`, and the `align_up_general` helper saturates too so
  the upstream guard isn't undone by a wrap in `value + (align − rem)`.
  Strides saturate to `usize::MAX`, which downstream `checked_mul` then
  surfaces as `InvalidDimensions`. Matches the `PixelBuffer::from_pixels`
  guard that already had this treatment. Non-breaking.

### zenpixels-convert — fixed

- **`hdr::HdrToSdr` pipeline order — corrected.** The shipped pipeline
  applied the BT.2020 → BT.709 gamut matrix *before* the BT.2446 Method A
  tone-map. That was wrong: ITU-R BT.2446-1 specifies the curve in
  BT.2020 R'G'B' / Y'Cb'Cr', so its luma weights
  (`0.2627 / 0.6780 / 0.0593`) and YCbCr↔RGB coefficients are BT.2020-
  specific. Feeding the curve BT.709 RGB produced a systematic hue shift
  on saturated content. The new order is **`(source → BT.2020 if needed)
  → Bt2446A → BT.2020 → BT.709 matrix → SoftCompress (BT.709 OKLch)`**:
  the curve sees the BT.2020 input it was derived against, then the
  gamut step projects into the BT.709 working space, and soft chroma
  compression keeps the final pixels hue-preserved in unit cube. Verified
  on a 12 MP imazen-26 UltraHDR sample: mean ΔE2000 = **3.16** against
  producer SDR — matches zentone's published BT.2446-A median of 3.17.
- **`hdr::HdrToSdr` accepts arbitrary source primaries** via the new
  `with_source_primaries(source_peak_nits, source_primaries)` and
  `with_params(source_peak_nits, source_primaries, target_peak_nits,
  gamut_knee)` constructors. When `source_primaries != ColorPrimaries::Bt2020`
  the pipeline inserts a `source → BT.2020` matrix step (cached at
  construction) before the BT.2446 curve so the curve still sees the
  BT.2020 RGB it was designed for. `HdrToSdr::new(...)` keeps the
  BT.2020-source default. Supports Display P3 HDR (e.g. Apple ProRAW)
  and BT.709 HDR (UltraHDR JPEG / HEIC gain-map reconstruction outputs)
  without distorting the curve.
- **New color-space verification tests in
  `src/hdr/hdr_to_sdr.rs::tests`** pin the math against the pipeline-
  order regression: `neutral_grey_stays_neutral`,
  `hdr_diffuse_white_maps_to_sdr_diffuse_white`,
  `saturated_bt2020_{red,green,blue}_lands_*_dominant_in_bt709`,
  `p3_source_pipeline_produces_neutral_grey_from_p3_grey`,
  `bt709_source_is_identity_matrix_to_bt2020`,
  `pipeline_order_regression_test` (compares OLD vs NEW order — they
  must differ measurably), and the SIMD parity property test was
  extended to run under each of BT.2020 / BT.709 / Display P3 source
  primaries.
- **New `__hdr-e2e-test` Cargo feature** gates an end-to-end producer-
  SDR ΔE2000 regression test
  (`tests/hdr_producer_sdr_match.rs`) that decodes a known imazen-26
  UltraHDR sample, runs HDR through the pipeline, and pins mean ΔE2000
  < 5.0 against the producer's SDR base. The feature pulls `zenjpeg` +
  `anyhow` as test-only deps via the workspace's `[patch.crates-io]`
  table (which routes `ultrahdr-core` to the imazen git main; `zencodec`
  resolves from crates.io now that 0.1.24 is published). The test
  silently skips when the imazen-26
  corpus is absent (CI), and MUST be run on `lilith`'s machine before
  merging any pipeline-touching change. Invocation:
  `cargo test -p zenpixels-convert@0.2.15 --features __hdr-e2e-test
  --test hdr_producer_sdr_match -- --nocapture`.

### zenpixels-convert — changed

- **`hdr::HdrToSdr` now takes `PixelDescriptor` for source and target**
  (replacing the previous `ColorPrimaries` parameters). `PixelDescriptor`
  carries primaries, transfer function, format, alpha mode, and signal
  range — the descriptors are the single source of truth for buffer color
  metadata. Required transfer is `Linear` for both ends (validated at
  construction); encoding the output to BT.1886/sRGB/PQ/HLG remains the
  caller's job for now. This is a breaking change inside the
  `hdr-experimental` gate. New surface:
  ```
  HdrToSdr::new(source, target, source_peak_nits)
  HdrToSdr::with_params(source, target, source_peak_nits, target_peak_nits, gamut_knee)
  ```

### Earlier 0.2.15 prep (2026-06-18 commit batch)

The items below were the initial cut of 0.2.15 prepared on 2026-06-18; they ship
in the same 0.2.15 release as the larger blocks above.

#### zenpixels — added

- **Buffer-level colour-relabel builders** on `PixelSlice` / `PixelSliceMut` /
  `PixelBuffer`: `with_diffuse_white(DiffuseWhite)`, `with_cicp(Cicp)`,
  `with_icc(impl Into<Arc<[u8]>>)`. **Reinterpretation only** — pixels untouched;
  each clones any existing `ColorContext`, overrides the one field, and
  re-attaches, matching the existing `with_transfer` / `with_primaries` pattern
  so the anchor (and CICP/ICC) is reframed as ergonomically as the transfer.
  Plus `ColorContext::with_cicp` / `with_icc` to match `with_diffuse_white`.

#### zenpixels — deprecated

- **`ContentLightLevel::measure` is deprecated and `#[doc(hidden)]`.** It computes
  the *literal* CTA-861.3 MaxCLL — the absolute maximum over all pixels of
  `max(R, G, B)` — which is outlier-sensitive: a single specular highlight or
  noise/stuck pixel inflates MaxCLL, and displays then over-tone-map (dimming the
  image). Production HDR-metadata generators use a high percentile (~99.99th)
  instead. A percentile-aware replacement is tracked in
  [#54](https://github.com/imazen/zenpixels/issues/54); the literal-max method is
  queued for removal in 0.3.0. MaxFALL (the mean) was never affected, and there
  were no consumers — nothing breaks.

#### zenpixels-convert — deprecated

- **`hdr::{reinhard_tonemap, reinhard_inverse, exposure_tonemap}` are deprecated
  and `#[doc(hidden)]`.** Naive global Reinhard `v / (1 + v)` and a bare
  `v · 2^stops` clamp; neither uses a diffuse-white anchor, peak-luminance
  metadata, or chroma correction. On a 1000-nit HDR pixel Reinhard returns
  ~1.0, which writes out as full-scale SDR — same outlier-driven failure mode
  that got `ContentLightLevel::measure` deprecated. Use the `zentone` crate
  (`zentone::Bt2446A` for the ITU-R BT.2446 Method A display mapping;
  `Bt2408Tonemapper`, ACES, AgX, filmic-spline, gain-map curves, plus SIMD
  strip processing) for production HDR→SDR work. Removal queued for 0.3.0.

#### zenpixels-convert — internal

- **`orient`: fixed public-doc links + corrected the `fast-transpose` comment.**
  The module-level docs linked private `transpose_*` fns (dead links on docs.rs)
  → converted to code spans. The `fast-transpose` comment falsely claimed it
  "pulls archmage/magetypes" — those are unconditional deps, so the feature is
  ~free to compile (+36 KB code) for a 1.1–4.7× faster transpose; see
  `benchmarks/orient_fast_transpose_2026-06-18.md`.
- **`bench_orient`: decoupled `__bench_orient` from `fast-transpose`** so it A/Bs
  the scalar tiled gather vs the SIMD kernels (`--features __bench_orient` vs
  `,fast-transpose`); the staged shim + its parity test now require both features.

## [0.2.14] - 2026-06-18

### zenpixels — docs

- **`docs(readme)`: document the `from_vec` raw-bytes+stride codec-interop
  path.** An insulated external-developer usability test (README only) found
  the #1 codec constructor — `PixelBuffer::from_vec` wrapping a decoded
  `Vec<u8>` without copying — was named in prose but never shown, and the
  stride **unit** (bytes, not pixels/elements) was unstated anywhere. Added a
  worked `from_vec` example (tight stride) plus the explicit-stride
  `PixelSlice::new` borrow path, tabulated every predefined constant's full
  descriptor (notably the **alpha mode** column — `None` vs straight vs the
  `X`-format `Undefined` padding lane), added the canonical crate-root `use`
  block for the `PixelDescriptor` field types, and documented the `width()` /
  `height()` / `stride()` accessors and the `descriptor()` by-value return /
  `At<BufferError>` error type.

### zenpixels-convert — docs

- **`docs(readme)`: add a crate-local `README.md`.** The crate previously set
  `readme = "../README.md"` (the combined workspace README), but that file
  lives outside the package root and so was never packaged — crates.io showed
  no README for `zenpixels-convert`. Added a focused conversion-API README,
  pointed `readme = "README.md"`, and added `/README.md` to `include` so it
  ships with the crate.

### zenpixels — added

- **`hdr::DiffuseWhite`** — a typed absolute-luminance anchor: the cd/m²
  (nits) that relative-linear `1.0` represents (OpenEXR `whiteLuminance` /
  JPEG XL `intensity_target` / libheif `ndwt` / libplacebo SDR-white). Newtype
  on purpose — HDR mixes nits, PQ-encoded `[0,1]`, log2 gain, and headroom
  ratios. `DiffuseWhite::BT2408` (203, the cross-vendor default) is the
  `Default`.
- **`ContentLightLevel::measure(PixelSlice, DiffuseWhite) -> Option<Self>`** —
  MaxCLL/MaxFALL (CTA-861.3-A stills) from relative-linear RGB(A) f32, a
  constructor on the type it returns (replacing the withdrawn
  `zenpixels-convert::hdr::compute_content_light_level` free function).
  Negative/NaN clamp to 0, alpha ignored, strided rows handled; `None` for
  non-`RgbF32`/`RgbaF32` or non-`Linear` input.
- **`ColorContext::diffuse_white` field + `with_diffuse_white` builder, and
  `DiffuseWhite` re-exported at the crate root** — the absolute-luminance
  anchor now travels on the existing `PixelBuffer.color: Arc<ColorContext>`
  sidecar (propagated by every clone / `with_descriptor` at no per-strip cost),
  so the HDR converter can map relative-linear light to absolute luminance for
  PQ/HLG encode and tone-mapping. `None` = unsignaled (consumers default to
  `DiffuseWhite::BT2408`, 203). First slice of the M×N HDR pipeline (#45).

### zenpixels — fixed

- **`no_std` build of `ContentLightLevel::measure`** — `nits_to_u16` called
  `f64::round`, which lives in `std` (libm); the crate is `no_std`, so
  `--no-default-features` failed to compile (`E0599`). Replaced with a
  saturating round-half-up on the non-negative nits domain — byte-identical
  output, no libm. Caught by the feature-powerset CI job before release.

#### Changed (BREAKING, tolerated in 0.2.x)

- **`ColorContext` is now `#[non_exhaustive]`** (`PartialEq` **and `Eq` both
  retained**). `#[non_exhaustive]` lets the next HDR carrier fields (mastering
  display, content light level) extend it without another break. **`Eq` is
  preserved**: `DiffuseWhite` wraps `f32` but implements a bit-exact `Eq` (a
  luminance anchor is never `NaN`/`-0.0`, so a bitwise compare is reflexive and
  consistent), so adding the `diffuse_white` field did not cost `ColorContext`
  its `Eq` — avoiding a removed-trait break vs 0.2.13. Tolerated per the 0.2.x
  policy: the only external struct-literal constructor is `zencodec`, which
  builds via `ColorContext::from_cicp`/`from_icc` (not a literal), so sealing it
  is harmless, and no in-tree `Eq`/`Hash` use depends on `ColorContext`
  (verified). `cargo semver-checks` now reports a single remaining major item
  (`struct_marked_non_exhaustive`) — a tolerated-bucket item; the `Eq`-removal
  failure is gone.
- **Three more types are now `#[non_exhaustive]`: `planar::MultiPlaneImage`,
  `planar::PlaneLayout`, and `buffer::InPlacePixels`** (the last gains
  `InPlacePixels::new`) — only the genuinely-extensible ones (planar geometry /
  YUV layouts grow; the transform bundle accretes fields). Each keeps its valid
  `Eq`/`Hash`; construction via `::new`/builders. **cargo-copter (all 21
  published reverse-deps): 0 victims** — nobody downstream struct-literals or
  exhaustively-matches them; `InPlacePixels` is transform-internal (no published
  constructor).
- **The fixed-spec data bags stay open** — `hdr::ContentLightLevel`
  (CTA-861.3), `hdr::MasteringDisplay` (SMPTE ST 2086), `planar::PlaneDescriptor`,
  `planar::PlaneMask`, and the POD pixel types `Bgrx`/`Rgbx`/`GrayAlpha*`.
  Struct-literal is their natural interface and the field sets are standardized
  /won't grow, so sealing would be breakage risk for ~zero future-proofing (the
  `Rect`/`Size` carve-out). `registry::KnownColorSpace` (+ `REGISTRY`,
  `find_by_*`) and the legacy `planar::Plane` are now `#[doc(hidden)]` — dead /
  positioned-for-future public API with no consumers, pending 0.3.0 removal (see
  QUEUED). `ColorAuthority` is likewise deferred to 0.3.0.
- **`zenpixels-convert::ConvertError` is now `#[non_exhaustive]`, with a new
  `Buffer(zenpixels::BufferError)` variant + `From<BufferError>`** — promoted
  from the 0.3.0 queue on cargo-copter evidence: sealing it produced **0
  `E0004` regressions** across zpc's published reverse-deps (a `non_exhaustive`
  enum only breaks exhaustive `match`es lacking a `_` arm, and nobody matches
  `ConvertError` that way). The seal being free, the `Buffer` variant rides
  along (adding a variant to an already-sealed enum is not a break). The 8
  `PixelBuffer::{try_new,from_vec}` construction sites now
  `map_err_at(ConvertError::from)`, so a `StrideTooSmall` / `InvalidDimensions`
  layout error keeps its real cause instead of being mislabeled
  `AllocationFailed` (OOM) — the *classification* half of #52 (the
  trace-preservation half landed earlier).

### Workspace — build

- Public-API snapshots migrated to the `zenutils-apidoc` 0.1.0 runner package
  at `apidoc/` (workspace-excluded, CI-free): three snapshot files per crate
  under `docs/public-api/`, regenerated via `just api-doc`. Replaces the
  in-crate `zenpixels/tests/public_api_doc.rs` copy, its `serde_json` dev-dep,
  and every `ZEN_API_DOC` / cargo-public-api trace in CI.

### zenpixels-convert — performance

- **The SIMD transpose kernels are now behind an opt-in `fast-transpose`
  Cargo feature** (default-off). Without it, `apply_orientation*` use the
  portable scalar tiled/blocked paths (correct, slower); enabling
  `fast-transpose` pulls in the x86-64 AVX2 and aarch64 NEON kernels. The
  ~3k lines of kernels were split out of `orient.rs` into
  `orient/{pxn_x86,pxn_neon,rgb3_x86}.rs` (feature- and arch-gated);
  `orient/mod.rs` keeps the public API, dispatch, and always-on scalar
  core. The corruption gate (`orient/tests.rs`) now validates both the
  scalar default path and the SIMD path. The `transpose-shootout`
  measurement crate moved to `benchmarks/transpose-shootout/`
  (workspace-excluded, dev-box only).

- **NEON transpose kernels for all eight pixel widths + 12/16-byte
  maximization on both architectures** (zenjpeg#150, continued): aarch64
  tiers (vzip cascades, tbl expand/compress, tuple/block-move kernels —
  all `forbid(unsafe_code)`) developed and hardware-validated on a
  Neoverse-N1 Hetzner box; they **beat or tie the C++ Simd library's NEON
  tier at every width it supports** at 12MP (Rotate90 4ch +43%, 3ch +25%,
  1ch +14%). x86 RGBF32 gains a 3-store intra-run-slop path (+34% over
  fast_transpose, was +17%); RGBAF32 goes all-32-byte loads/stores
  (−7% vs fast_transpose's raw-pointer loops — the documented residual).
  Remaining ARM gaps vs fast_transpose's unsafe NEON kernels (1/4/6-16
  bpp, 8–35%) are recorded with next designs in
  `docs/transpose-research-2026-06-11.md`; records in
  `benchmarks/transpose_shootout_{x86_final,arm_r1,arm_final}_2026-06-12.*`.

- **x86-64 SIMD transpose kernels for 1/2/3/4-byte pixels — up to 9.5×
  over the tiled gather, matching the C++ Simd library at 12MP in most
  cells** (zenjpeg#150 follow-through; all `#![forbid(unsafe_code)]` via
  archmage value-mode intrinsics + safe_unaligned_simd reference wrappers,
  x86-64-v3/AVX2 baseline with scalar/NEON-magetypes fallbacks unchanged):
  gray8 16×16 SSSE3 cascade with full-width row-band sweep; 2-byte 8×8
  cascade; RGB8 AVX2 8-row expand 3→4 / dword-transpose / compress with
  contiguous 24-byte stores (the only SIMD RGB24 transpose in the Rust
  ecosystem); 4-byte AVX2 8×8; column-stripe macro-blocking (64 dst rows
  written to completion) on the 2/3/4-byte kernels; per-kernel measured
  band/stripe iteration order under reflections. 12MP Rotate90 RGB8:
  87.2 → 9.2 ms across the two sessions; Transpose gray8 9.2 → 4.4 ms
  (ties zune-imageprocs, the prior fastest Rust impl). Full cross-library
  shootout records in `benchmarks/transpose_shootout_*_2026-06-12.*`;
  measurement harness in `transpose-shootout/` (workspace-excluded).
  Remaining known gaps vs the C++ reference, with designs noted in
  `docs/transpose-research-2026-06-11.md`: gray8 ~2× (their AVX2 16×16),
  Rotate90 1/2/3ch −14…−37%, and ~2× at L2-resident sizes (per-tile
  overhead); non-temporal stores blocked on a safe archmage wrapper.

- **Transposing orientations (`apply_orientation*`) are ~1.8–7× faster for
  every non-4-byte pixel size** (zenjpeg#150 part a): 1/2/3/6/8/12/16-byte
  pixels now route through a monomorphised cache-blocked gather
  (`transpose_tiled::<BPP>`) that precomputes the orientation's separable
  inverse map per destination row — sequential destination writes, ±stride
  source stepping, one fixed-size copy per pixel — replacing the per-element
  `forward_map` + `row_mut` + variable-length copy. RGB8 Rotate90 12MP:
  87.2 → 48.1 ms (now also ~1.5× faster than zenjpeg's internal naive
  gather, unblocking full delegation); RGB8 Transpose 1024²: 4.36 → 0.85 ms
  (Ryzen 9 7950X, `benchmarks/orient_tiled_gather_2026-06-11.txt`). 4-byte
  pixels keep the SIMD register transpose; the `forward_map` scatter remains
  the parity oracle (new gate:
  `tiled_transpose_matches_blocked_reference_across_bpp`) and the fallback
  for future `#[non_exhaustive]` orientation variants.

### zenpixels-convert — changed

- **The absolute-luminance anchor now threads through the PQ `ConvertStep`s
  themselves (#45 S2).** The PQ kernels (u16 + f32, encode + decode) take a
  `diffuse_white / 10000` scale carried on the plan and apply it to the **RGB
  lanes only**: encode multiplies relative-linear into PQ-absolute before the
  OETF, decode divides after the EOTF, so a relative-linear buffer maps to PQ at
  the right brightness with no caller pre-scale. The unsignaled default is `1.0`
  — "linear is already PQ-absolute (1.0 = 10000 cd/m²)", the exact prior
  behavior. HLG is intentionally excluded (scene-referred anchoring differs).

- **The PQ kernels (u16 + f32, encode + decode) now use a vendored *precise*
  SIMD exact-ST 2084 transfer**, alpha-preserving. `pq_eotf_slice` /
  `pq_oetf_slice` evaluate the exact SMPTE ST 2084 formula in SIMD via magetypes'
  `pow_midp_precise`. This replaces **both** the prior scalar u16 path **and** the
  `linear_srgb::default` rational-poly slice: that fit is only valid above
  v≈0.02 and, applied as a slice (no exact-below-threshold branch), extrapolated
  to black and drifted the tight u16 → f32 → u16 round-trip up to **256 codes**.
  The vendored kernel is precise across the full range (round-trip **≤1**, ST
  2084 oracle **±1**) and stays SIMD. u16↔f32 depth scaling uses the SIMD
  `garb::bytes` primitives; the EOTF/OETF run over every lane and the alpha lane
  is then restored linearly (never transferred or anchored). The RGB-only anchor
  multiply is `multiply_color_channels`, a generic `#[magetypes]` `f32x16` method
  (with-alpha `[f,f,f,1]` pattern / without-alpha uniform).

- **The no-allocation convert path honors a strided destination.**
  `convert_into_with_anchor` (and `quantize_into`) take a `dst_stride`, writing
  each row at the caller's stride instead of assuming packed output — so the
  result can land in a sub-region of a larger buffer, and the `BufferSize` check
  validates `dst_stride ≥ row` + `(rows-1)·dst_stride + row` bytes.

- **`quantize_to` no longer repacks; it honors strides and preserves alpha.**
  It hands the (possibly strided, possibly RGBA) source straight to the anchored
  pipeline — no caller-side pre-scale or contiguous repack. Alpha follows the
  **target**: an RGB PQ target drops it (as before), an RGBA PQ target
  (`RGBA16.with_transfer(Pq)…`) preserves it linearly. Codes still match the f64
  ST 2084 oracle within ±1. Internally `convert_buffer_with_anchor` is now
  strided and split over a `convert_into_with_anchor` primitive; a `pub(crate)`
  `quantize_into` (no-allocation — writes into a caller buffer) is staged behind
  it, ready to promote when a concrete consumer or the §3.2 public HDR-convert
  surface lands.

- **`quantize_to` now carries the diffuse-white anchor onto its output.** The
  result `PixelBuffer` gets a `ColorContext` with the applied `diffuse_white`
  (the `ndwt` a downstream encoder signals) plus the target's CICP, instead of a
  context-less buffer — the anchor is a *reference* that survives the encode, so
  the output self-describes it rather than silently dropping it. (`quantize_into`
  writes raw bytes, so its caller owns the envelope.)

- **HLG↔PQ now refuses at plan time (`ConvertError::NoPath`)** instead of
  emitting wrong pixels. The HLG kernels carry only the scene-referred OETF (no
  OOTF, no `Lw`), while PQ is absolute display light — routing one to the other
  through the shared linear intermediate conflates the two luminance domains
  (deterministic but photometrically wrong brightness). `ConvertPlan::new` (and
  everything above it) refuses the cross, the same posture as the signal-range
  refusal; HLG↔SDR/linear and PQ↔SDR/linear are unaffected. Correct HLG↔PQ needs
  the OOTF + `(diffuse_white, Lw)` threading (#45 S2). Uses the existing `NoPath`
  variant — no new public API, no semver break.

- **Signal-range crossings now refuse at plan time instead of mislabeling.**
  `ConvertPlan::new` (and everything above it: `new_explicit`,
  `RowConverter`, `convert_buffer`, `adapt_for_encode*`) returns
  `ConvertError::NoPath` when source and target
  `SignalRange` differ. No Narrow↔Full expand/contract kernels exist, and
  the previous behavior planned the *other* descriptor differences and
  emitted the source's range-coded values under the target's range label —
  mislabeled pixels (lifted blacks narrow→full, crush on the way back),
  not a conversion. Same-range plans, including Narrow→Narrow
  value-preserving steps, are unaffected; narrow data still zero-copies to
  same-range targets. The `NoPath` display names the range crossing so the
  refusal isn't two identical-looking descriptors. (Real expand/contract
  kernels remain future work, tracked as zencodec's cross-repo
  Known-Issue 3.)

- **Tone-map helpers gained explicit out-of-domain contracts** (zenpixels#39
  Rung 1): `reinhard_tonemap` and `reinhard_inverse` clamp negative and NaN
  inputs to 0.0, and `reinhard_tonemap(+∞)` returns 1.0 (the limit).
  Previously `reinhard_tonemap(-1.0)` → `-inf` and `(-2.0)` → `+2.0` —
  silently outside the documented range, and reachable because linear HDR
  buffers can carry small negatives from gamut-mapping ringing.
  `exposure_tonemap` now maps NaN to 0.0 for consistency. Only
  out-of-contract inputs change; in-domain values are bit-identical.

### zenpixels-convert — added

- **`hdr::quantize_to(PixelSlice, target: PixelDescriptor) -> Result<PixelBuffer>`**
  — anchor-aware linear→PQ16 quantizer, the canonical successor to the
  withdrawn `encode_pq16`. Reads the absolute-luminance anchor from the
  source's `ColorContext::diffuse_white` (S1a; default `DiffuseWhite::BT2408`
  = 203), pre-scales by `anchor / 10000`, then reuses `convert_buffer` for the
  linear→PQ + f32→u16 quantization. PQ codes match the f64 ST 2084 oracle
  within ±1; CLL is decoupled (`ContentLightLevel::measure`). Real consumer:
  `~/work/hdr-corpus-convert` (M×N HDR epic #45, slice S2).
- Property/oracle tests for the tone-map helpers (output range,
  monotonicity, f64-oracle agreement, round-trip relative-error bound) and
  a pipeline pin in `tests/output_finalize.rs` that a PQ source finalized
  `SameAsOrigin` passes origin CICP through while `OutputMetadata::hdr`
  stays `None` — the documented not-yet-wired contract
  (`output.rs` `TODO(0.3.0)`; wiring it must consciously update the pin).

### zenpixels-convert — deprecated

- **`hdr::HdrMetadata`** (struct + `is_hdr`/`is_sdr`/`hdr10`/`hlg`) and the
  **`OutputMetadata::hdr` field** are deprecated. `HdrMetadata` is a
  redundant, weaker, frozen-shape duplicate of the codec-layer carrier
  `zencodec::Metadata` (which the codecs actually populate): it bundles
  `transfer` with CLL/mastering — which all surveyed prior art (libavif,
  libheif, libjxl, FFmpeg, libplacebo, ICC, CSS, Chrome, …) keeps separate —
  and its public, non-`#[non_exhaustive]` fields can't grow the
  absolute-luminance anchor or gain-map data HDR needs. `hdr10()` also
  synthesizes a placeholder ST 2086 mastering volume that was never measured.
  Carry [`ContentLightLevel`] / [`MasteringDisplay`] directly. Removal +
  the `OutputMetadata::hdr` retype to sibling optional fields are queued for
  0.3.0 (see QUEUED BREAKING CHANGES). Design rationale:
  `docs/hdr-design-survey-2026-06-13.md`.

  (The in-development `hdr::compute_content_light_level` / `encode_pq16` /
  `REFERENCE_DIFFUSE_WHITE_NITS` — never released — were withdrawn and
  replaced: the bare-`f32` anchor the prior art uniformly rejects became the
  typed public `DiffuseWhite` + the `ContentLightLevel::measure` constructor,
  and the encode is the anchor-aware `hdr::quantize_to` above, which reads its
  anchor from `ColorContext` (S1a) rather than a hand-passed arg. The real
  consumer — missed in the first `~/work/zen/`-only audit — is
  `~/work/hdr-corpus-convert` (its own repo one level up), which encodes
  gain-map sources to 16-bit PQ PNG. The longer-term move (thread the anchor
  into the PQ/HLG `ConvertStep`s so the encode collapses fully into
  `convert_buffer`) is tracked in epic #45; see
  `docs/hdr-design-survey-2026-06-13.md`.)

## [0.2.13] - 2026-06-11

Both crates release as 0.2.13 (zenpixels skips 0.2.12 to keep the pair in lockstep).

### Workspace — added

- Versioned public-API surface snapshots at `docs/public-api/{zenpixels,zenpixels-convert}.txt` (389420b), regenerated by `zenpixels/tests/public_api_doc.rs` on every `cargo test` (`ZEN_API_DOC=check` verifies in CI's clippy job, `=off` skips; `just api-doc` / `just api-doc-check` locally).

### zenpixels — added

- **`PixelDescriptor::RGB16_BT2100_PQ` / `RGB16_BT2100_HLG` presets + `new`↔`new_full` doc cross-references** (#28, cce44476) — BT.2100 HDR descriptors (BT.2020 primaries, PQ/HLG transfer, full range — CICP `(9, 16|18, 0, full)`) without spelling out the enums, and `# See also` sections so `new`'s docs surface `new_full` for non-default primaries (and vice versa).
- **`PixelDescriptor::bytes_per_channel()`** (#29, cce44476) — per-sample byte width (`channel_type().byte_size()` shorthand); the usual high-bit-depth gate is `bytes_per_channel() > 1`.
- **Endianness contract documented on `PixelSlice::new` / `PixelSliceMut::new`** (#29, cce44476) — multi-byte samples (U16/F16/F32) are interpreted in native byte order; `ByteOrder` is *channel* order (BGR vs RGB), not byte order within a sample, so decoders reading big-endian container data must swap before wrapping. (Issue #29's constructor-validation option targets an endianness tag that doesn't exist on `PixelDescriptor`; adding one is spec work, tracked with the #36 cluster.)
- **`PixelBuffer::transform_in_place(FnOnce(InPlacePixels) -> PixelSliceMut)` + `InPlacePixels`** — the one atomic primitive for layout-changing in-place transforms: hands the transform the backing bytes plus the current description, validates the returned view (same aligned base, fits the allocation), and adopts width/height/stride/descriptor/color **in the same call** — a buffer whose descriptor disagrees with its bytes is unrepresentable. Deliberately the *only* in-place entry: the slice-level escape hatch (`into_strided_bytes`, briefly on this branch) was removed because a re-described view leaves a borrowing `PixelBuffer` stale. `InPlacePixels` is a plain constructible parameter bag so transforms stay unit-testable at arbitrary strides. (be75ee22)

### zenpixels — changed

- **`SignalRange` semantics fully specified in docs** — the enum now pins the
  ITU "limited/studio swing" definition: anchors scale by `×2^(N−8)` (8-bit
  16–235 / 16–240, 10-bit 64–940 / 64–960, 12-bit 256–3760 / 256–3840), the
  luma span applies to every RGB/gray channel, excursions (sub-blacks,
  super-whites, xvYCC) are legal and an eventual expand kernel must choose
  clamp-vs-preserve, the 1:1 mapping to CICP `video_full_range_flag` / AV1
  `color_range`, and the no-relabeling rule (`with_signal_range` describes,
  never rescales). Also documents the cross-depth caveat: full-scale depth
  rescaling preserves ITU anchors only approximately (8-bit 235 → 60 395 vs
  the ITU 16-bit anchor 60 160). Docs only; no behavior change in zenpixels.
- **ICC identification tables regenerated to include the workspace's own committed CICP-bundle profiles** (855d8e48) — `icc-gen` now decodes `zenpixels-convert`'s `cicp_bundle.lz4` (both the RGB and GRAY locator tables) and feeds every unique profile through the same classification pipeline as the on-disk corpus. +28 live RGB rows and +40 live gray rows (every white point of gray transfers 1/4/6/8/11/12/13/14/15/16); 40 enum-unrepresentable RGB gamuts emitted as `[primaries deferred]` comments; pure additions, no existing corpus entries changed. Profiles this workspace embeds in encoded output are now hash-recognizable on the way back in.

### zenpixels — fixed

- 32-bit overflow safety in `PixelBuffer` constructors and `crop_copy` — checked arithmetic guards `width × height × bytes_per_pixel` from wrapping on 32-bit targets. (#31, 4ebad3e)

### zenpixels-convert — added

- `orient::apply_orientation(PixelSlice, Orientation) -> PixelBuffer` — physically bakes any of the eight EXIF orientations into a fresh buffer (rotate/flip). Descriptor-, channel-, and bit-depth-agnostic (moves whole `bpp`-sized pixels); strided input handled. Flips are row memcpy / element-reverse; the four transposing orientations use a cache-blocked (loop-tiled) transpose with the reflection folded into the destination address. For 4-byte pixels the per-tile transpose is SIMD on x86 (SSE), aarch64 (NEON), and wasm (SIMD128) — magetypes `f32x4::transpose_4x4` generated once from a single body via `#[magetypes(v3, neon, wasm128, scalar)]` and dispatched by `incant!` (scalar tier when no SIMD is present); each pixel rides as one f32 lane (bit-exact — the kernel only shuffles whole 32-bit lanes). Edges / other element widths stay on the cache-blocked scalar path, which is also the parity oracle. This is the buffer-baking half of the zen orientation model — codecs that decode to a raster buffer call it when `OrientationHint::bakes()` is true (the coordinate math stays in `zenpixels::Orientation`).
- `orient::apply_orientation_into(PixelSlice, Orientation, PixelSliceMut) -> Result<(), ConvertError>` — the no-allocation variant: writes into a caller-provided target (must already have the oriented geometry + matching bytes-per-pixel, else `ConvertError::BufferSize`), so callers can reuse / pool the buffer across many calls (a codec `decode_into`, an image proxy on same-size images). `apply_orientation` is now a thin allocating wrapper over it — matching the crate's caller-provides-`dst` convention (`convert_row`).
- `orient::apply_orientation_in_place(&mut PixelBuffer, Orientation) -> Result<(), ConvertError>` — bakes orientation **reusing the buffer's own allocation**, no second pixel buffer (the transposing orientations would otherwise hold a 2× transient). Square transpose = diagonal swap; non-square = cycle-following with an `n`-element visited scratch; flips = row/element swaps; padded input is compacted to tight first. The buffer's dims/stride/descriptor update atomically via `PixelBuffer::transform_in_place`, and the color context is carried through. Trade-off: non-square transpose is cache-hostile (no SIMD) — choose it when peak memory matters more than speed; `bpp > 16` returns `ConvertError::BufferSize`. Parity-gated against the out-of-place path across square/non-square × tight/padded × 5 formats × all 8 orientations. (34a50bd1, reworked be75ee22)
- **`adapt::try_adapt_in_place(&mut PixelBuffer, PixelDescriptor) -> Result<(), At<ConvertError>>`** (#11, cce44476 + 9fc66112; re-targeted to `PixelBuffer` in be75ee22) — allocation-free format adaptation: metadata-only re-tags move zero bytes; `Rgba8`↔`Bgra8` (X-padding forms included) runs garb's SIMD strided B↔R swap in the existing buffer; contract-exact alpha-lane drops (RGBA→RGB, BGRA→RGB with the B↔R reorder, GrayAlpha→Gray at U8/U16/F32) when the alpha mode is `Undefined`/`Opaque`, with the stride rounded down to a whole number of target pixels (rows stay at their own bases when it already divides evenly). `Err(NoPath)` leaves the buffer **untouched** for the allocating `adapt_for_encode` fallback; live `Straight`/`Premultiplied` alpha always errs (matting is `adapt_for_encode`'s job; measured-opaque drops are `reduce_to_load_bearing_format_in_place`'s). Eliminates the full-frame allocation for BGRA-native pipelines (imageflow) feeding RGBA-preferring encoders.
- **`load_bearing` module — bit-exact descriptor narrowing analysis** (#30, 288a6833). `PixelSliceLoadBearingExt` (sealed, on `PixelSlice`) answers "which parts of this buffer's declared descriptor actually carry information?": `determine_load_bearing() -> LoadBearingReport` (`uses_alpha` / `uses_chroma` / `uses_low_bits` — each field validated against a concrete consumer site in zenwebp/zenavif/zenjxl/zentiff via per-encoder audit), `LoadBearingReport::apply_to` (descriptor combiner), and `try_reduce_to_load_bearing_format() -> Option<PixelBuffer>` (rows written in place into one fallible zeroed allocation; alpha drop, gray collapse, bit-replicated U16→U8, Bgra→Rgb with channel reorder — the two RGBA-family drops delegate to garb's SIMD swizzles). Backed by a crate-private `scan` module of magetypes SIMD predicates on 256-bit types over the crate's standard v3/neon/wasm128/scalar tier set — no `w512` feature, no 512-bit types (single-pass fused RGBA8/BGRA8 kernel with blocked deferred reduction; strided rows supported per-row at no cost to the contiguous path). `AlphaMode::Undefined`/`Opaque` answer the alpha question from the descriptor without scanning. Every reduction is bit-exact invertible — primaries/gamut narrowing is deliberately excluded (it re-encodes pixel values; a future explicit opt-in conversion API owns that), and `alpha_is_binary`/`uses_gray_bit_depth` were dropped pre-merge after the audit found no encoder consumer (recoverable from PR history if one materializes).
- **`PixelBufferLoadBearingExt::reduce_to_load_bearing_format_in_place(&mut self, force_alpha_restructuring)`** (#30, 288a6833; re-targeted to `PixelBuffer` in be75ee22) — allocation-free sibling of `try_reduce_to_load_bearing_format`: compacts rows forward into the buffer's own bytes (overlap-safe by construction; the few overlapping prefix rows stage per-pixel, all later rows reuse the allocating path's garb/shuffle row kernels via `split_at_mut`) and adopts the narrowed descriptor + tight stride atomically. `force_alpha_restructuring=false` keeps the alpha lane and re-tags scanned-opaque `Straight`/`Premultiplied` buffers `AlphaMode::Opaque` (tag-only, zero data movement; `Undefined` padding stays untouched); `true` physically drops the lane for packed-form consumers (TIFF/JXL-style writers).
- **`ColorContext` propagation through both reduce variants** (#30, 288a6833) — previously the reduced `PixelBuffer` silently dropped the source's ICC/CICP context. It now carries over for class-preserving reductions (alpha drop, U16→U8, Bgra reorder) and for CICP-only contexts through gray collapse (H.273 primaries/transfer stay meaningful for gray; matrix coefficients don't apply to single-channel data). The report itself always measures chroma truthfully. ICC-bearing sources are handled by the gray-class swap below.
- **`icc_profiles::synthesize_gray_icc_for_cicp(Cicp) -> SynthesizedIcc`** (75eb953e) — GRAY-class sibling of `synthesize_icc_for_cicp`, for single-channel (Gray/GrayAlpha) output: `kTRC` = the CICP transfer's tone curve (byte-identical to the RGB synthesis' curve for the same transfer, PQ/HLG `curv` LUTs included), media white point = the primaries' H.273 white (the only thing primaries contribute to gray — D65/C/E/DCI per Rec. ITU-T H.273 Table 2), and a per-white Bradford white→D50 `chad` (computed per white, not moxcms's scaffold cone matrix). Served from the **same** build-time bundle as the RGB profiles (64 unique gray profiles after white-point dedup cover all 174 grid combos, packed gray-first into the shared per-transfer LZ4 groups so the gray `kTRC` payload — byte-identical to the RGB TRC for the same transfer — compresses away; the whole gray side adds ~7.6 KB to `cicp_bundle.lz4` (28.4 → 36.0 KB) where a separately-compressed gray blob measured 24.4 KB. Gray-first ordering matters: lz4_flex's fast-mode match finder loses distant positions, so RGB-first compressed the gray section at standalone ratio. Same lazy per-group decode + one shared cache, golden-sha256-pinned, `cms-moxcms`-gated byte-roundtrip vs fresh moxcms, content-pinned cross-arch in icc-gen with the byte-pin x86_64-only per the lz4 arch-stability lesson). sRGB default → `NotNeeded` (gray viewers assume sRGB gamma; PNG carries `gAMA`/`sRGB`); off-grid code points → `CmsUnsupported` in every build.
- **Gray collapse now proceeds for ICC-bearing sources when a GRAY-class swap is derivable** (75eb953e) — completes the follow-up queued in the entry above: when the load-bearing rewrite collapses chroma and ICC bytes are attached, the reduce variants derive the profile's CICP description (explicit `ColorContext::cicp` field → embedded `cICP` tag via `zenpixels::icc::extract_cicp` → well-known-profile identification via `zenpixels::icc::identify_common`, worst accepted TRC deviation ±56/65535 — sub-step at 8-bit) and swap in `synthesize_gray_icc_for_cicp`'s GRAY-class profile, keeping the source `cicp` alongside; an sRGB-described ICC drops to CICP/descriptor-only signaling. Unidentifiable profiles — and colors with no CICP code points (Adobe RGB) — still suppress the collapse, and a swap never applies when chroma turns out load-bearing.

### zenpixels-convert — changed

- **`synthesize_icc_for_cicp` now gives full CICP→ICC coverage from a bundled compressed blob — no CMS required.** A default (no-feature) build resolves a profile for the entire assigned ITU-T H.273 grid (11 primaries × 16 transfers = 174 profile-yielding combos, the 2 sRGB-default pairs excluded as `NotNeeded`), where it previously returned `NeedsCms` for anything outside the 4 `&'static` consts. The profiles are bundled as one transfer-grouped LZ4 asset (`src/profiles/cicp_bundle.lz4`, ~28 KB; 596 KB raw → 21.5×) generated build-time by the `icc-gen` `cicp_bundle_gen` tool from moxcms; the runtime decodes only the touched transfer group (lazily, once, into a per-group cache via the existing `once_cell::race::OnceBox`) and slices the profile out as a zero-copy `Cow::Borrowed`. Both the build-time compress and the runtime decode use pure-Rust `lz4_flex` (`no_std` `safe-decode` at runtime) — no C dependency, and `#![forbid(unsafe_code)]` holds. This makes moxcms a **build-time generator only**: `cms-moxcms` is no longer involved in synthesis at all — the feature remains for the separate `MoxCms` *transform* engine that applies profiles to pixels. Internal implementation detail — `synthesize_icc_for_cicp`'s signature and the `SynthesizedIcc` enum are unchanged. `synthesize_icc_for_cicp` is now feature-independent: a CICP outside the assigned grid (e.g. a reserved code point) returns `CmsUnsupported` in every build (a no-CMS build previously returned `NeedsCms`); there is no moxcms synthesis fallback, and the `NeedsCms` variant is retained only for API stability. The committed blob is reproducible (deterministic regen; ICC creation-timestamp zeroed) and pinned by a golden sha256 test; a `cms-moxcms`-gated test asserts every bundled profile is byte-identical to a fresh moxcms generation. The grid includes HDR PQ and HLG: HLG round-trips cleanly through a CMS, while the PQ / P3-PQ profiles (ICC `curv`-LUT encodings) are faithful above ~10 nits but soften in the deep toe (≈8% relative at ~1 nit) — prefer CICP-native PQ/HLG signalling where the container carries it (see the `synthesize_icc_for_cicp` HDR caveat). (87153e1, fca0c87, c0e2607, 02362f3)

### zenpixels-convert — tests

- **Recognition round-trip guards on the embedded profiles** (855d8e48) — `every_bundled_profile_roundtrips_through_extract_cicp` pins: every RGB bundle profile's `cICP` tag recovers its exact code points; every GRAY profile has **no** cicp tag (ICC.1 restricts the tag to RGB/YCbCr/XYZ data colour spaces — the timeless reason; attempting one additionally tripped a moxcms 0.8.1 tag-count/emission mismatch that corrupted the tag table, since fixed upstream in [moxcms#182](https://github.com/awxkee/moxcms/issues/182), which now strips cicp from gray on encode) and is hash-identified exactly per pinned transfer sets (recognized: 1/4/6/8/11/12/13/14/15/16; gaps: 5/7/9/10/17/18 — HLG's curv-LUT exceeds the ±56/65535 identification tolerance). Both directions pinned, so any profile regeneration that gains or loses recognition fails loudly. `bundled_consts_are_hash_identified` guards the four curated `&'static` profiles the same way.

### zenpixels-convert — changed (features)

- **`icc-db` feature (default ON)** gates `lz4_flex` and the committed CICP→ICC bundle (~36 KB asset + lazy per-group decode). `default-features = false` builds drop the asset; `synthesize_icc_for_cicp` / `synthesize_gray_icc_for_cicp` answer `NeedsCms` past the sRGB default and the four bundled consts, and the load-bearing gray-ICC swap degrades to suppressing the collapse for ICC-bearing sources. (be75ee22)

### zenpixels-convert — docs

- **U16 widening reality survey** (#30, 288a6833, `benchmarks/u16_widening_survey_2026-06-10.md`) — measured/source-verified what "secretly 8-bit" 16-bit data looks like: libpng `expand_16`, ImageMagick `-depth 16`, and Rust `image` all emit exact `v*257` byte replication (65535 = 255×257 — correct scaling *is* replication), while `v<<8`, ffmpeg's near-shift-with-YUV-noise, and raw-8-bit-in-16 (`astype`) forms exist in the wild but are value-rescaling, not bit-exact. `bit_replication_lossless_u16` therefore stays `lo == hi` only; a new test pins rejection of all three wild patterns at every dispatch tier.

## [0.2.12] - 2026-06-10

### zenpixels-convert — added

- **`icc_profiles::synthesize_icc_for_cicp(Cicp) -> SynthesizedIcc`** — transfer-aware ICC synthesis for a full CICP, with a typed `SynthesizedIcc` outcome (`#[non_exhaustive]`: `Profile(Cow)` / `NotNeeded` / `NeedsCms` / `CmsUnsupported`) that distinguishes "got bytes" from "needs a CMS", "CMS couldn't", and "sRGB default, none needed". The verb name reflects that it *creates* a profile (bundled fast-path, else generated via the `cms-moxcms` feature). Unlike `icc_profile_for_primaries` (primaries-only, which would hand a BT.2020-**PQ** source the SDR-TRC Rec.2020 profile) it matches the TRC and never mis-tags: the `cms-moxcms` path gates on a populated `red_trc` so a `Reserved`/`Unspecified` code yields `CmsUnsupported` rather than a degenerate profile. (#37)

### zenpixels-convert — deprecated

- **`icc_profiles::icc_profile_for_primaries`** — transfer-blind (returns a gamut's bundled SDR profile regardless of the actual TRC, so it can mis-tag an HDR source). Use `synthesize_icc_for_cicp` for transfer-aware synthesis, or embed a bundled const (`DISPLAY_P3_V4` / `REC2020_V4` / `ADOBE_RGB`) directly. (#37)

### zenpixels-convert — performance

- **garb chunk SIMD for `invert_8px` deinterleave** — the 8-pixel kernel of the inverse-XYB → sRGB u8 pipeline now uses `garb::deinterleave::rgb24_chunk8_to_planes_tokenless_v3` (`_mm_shuffle_epi8`-based) for the u8 stride-3 deinterleave that LLVM autovec wouldn't emit a precomputed-mask shuffle for. (#32, aa570b5)
- **Hardware f16 conversion via magetypes `F16Convert`** — f16↔f32 slice converters use native F16C (x86-64-v3) and NEON-fp16 (aarch64), replacing the prior x86-only F16C dispatch that fell back to scalar on aarch64. (1d45ba4)
- **Optional `avx512` feature** (off by default) — bumps archmage/magetypes to 0.9.26; when enabled and AVX-512F is proven at runtime, f16 conversion runs 16-wide `_mm512_cvt{ph_ps,ps_ph}` (8-wide F16C otherwise). (a128c29)

### zenpixels-convert — changed

- Exclude `tests/` from the published package (540 KB of integration tests); benches remain (required by declared `[[bench]]` targets). (b60bf694)

### zenpixels-convert — docs

- Refresh README for the current zenpixels API. (c1d9787)

## [0.2.11] - 2026-04-25

### zenpixels — added

- **`LumaCoefficients::DisplayP3` variant.** Adds the DisplayP3 luma recipe
  (`0.2289746R + 0.6917385G + 0.0792869B`), derived from the DCI-P3 primaries
  with a D65 whitepoint (the middle row of the DisplayP3→XYZ matrix).
  Unlike BT.709/BT.2020 there is no ITU recommendation prescribing these —
  they match what libultrahdr (`gainmapmath.cpp:162`) and other HDR tooling
  use for RGB→luma on DisplayP3 content. Verified against zenpixels' own
  `rgb_to_xyz(DisplayP3)` Y row within 1 f32 ULP. Non-breaking: new variant
  on `#[non_exhaustive]` enum, new arm on `coefficients()`.

- **`LumaCoefficients::Bt2020` variant and `coefficients()` accessor.**
  Adds the UHDTV BT.2020 luma recipe (`0.2627R + 0.6780G + 0.0593B`, same
  primaries as BT.2100 — the HDR case shares this variant). The new
  `pub const fn coefficients(self) -> [f32; 3]` returns the `[R, G, B]`
  weights for any variant so downstream crates can pull numeric values
  directly instead of maintaining their own tables. Motivated by
  ultrahdr-core's `luma_coefficients()` table, which duplicates this data
  for its BT.2100 HDR base-image path — this landing lets ultrahdr-core
  delete its copy and pass the enum through instead. Non-breaking: new
  variant on `#[non_exhaustive]` enum, new inherent method. `ConvertStep`
  RGB→Gray kernels still hardcode BT.709 internally; wiring `options.luma`
  through the planner is a separate follow-up (7562dd0).

- **F16 (IEEE 754 half-precision) pixel format variants.**
  `PixelFormat::RgbF16`, `RgbaF16`, `GrayF16`, `GrayAF16` on the
  `#[non_exhaustive]` enum. Construct via `PixelDescriptor::new()` —
  preset constants stay `pub(crate)` per YAGNI until an external codec
  consumer requires them. Descriptor-level only — no new `Pixel` trait
  impls, no `half` crate dependency in zenpixels core. Typed
  `impl Pixel for Rgb<f16>` etc. will land when Rust stable ships the
  native `f16` primitive (tracked in #23). Non-breaking: new variants on
  `#[non_exhaustive]`. (#23)

### zenpixels-convert — added

- **`__trace_ops` internal feature flag** (gated module
  `pub mod __trace_ops` with `#[doc(hidden)]`). Runtime op tracer for
  in-repo plan validation tests. With the feature on, every
  `ConvertStep` dispatched through the kernel is recorded by name to a
  thread-local `Vec<&'static str>`. With the feature off (default),
  `record_step` is an `#[inline(always)]` empty function — call sites
  lower to no instructions, production builds pay literally nothing.
  Surface (`start_recording`, `stop_recording`) is internal-only; the
  `__` prefix and `#[doc(hidden)]` follow the same convention as
  `__bench_u16_hybrids`. Tests in `tests/plan_validation.rs` use this
  to lock plan shape for representative `(from, to, options)` tuples
  (no waste, no skips). CI runs the trace-gated tests on each platform
  via `cargo test -p zenpixels-convert --features __trace_ops --test plan_validation`.
  Feature requires `std`.

- **`icc_profiles::icc_profile_for(primaries, transfer)` accessor**
  (`pub(crate)` — internal, currently consumed only by unit tests; will
  be promoted to `pub` when an external codec consumer such as
  ultrahdr-rs lands). Companion to the primaries-only
  `icc_profile_for_primaries`; matches a `(ColorPrimaries, TransferFunction)`
  pair against the bundled profile set and returns `None` if nothing
  matches the requested TRC exactly. Currently routes:
  `(DisplayP3, Srgb|Bt709)` → `DISPLAY_P3_V4`,
  `(Bt2020, Bt709|Srgb)` → `REC2020_V4`,
  `(AdobeRgb, Gamma22)` → `ADOBE_RGB`. HDR transfers (`Pq`, `Hlg`) and
  `Linear` return `None` on every primaries set — no PQ/HLG ICC profiles
  are bundled, and those workflows should signal color via CICP or
  generate the profile through a CMS. (47eb81e)

- **F16 conversion kernels.** `ConvertStep::F16ToF32` / `F32ToF16`
  (private enum variants) with scalar implementations. Planner routes
  F16 ↔ F32, F16 ↔ U8, F16 ↔ U16, and same-F16-TF-change paths through
  F32 linear intermediate — never passes F16 bytes through unchanged on
  TF changes. F16 arms added to all layout/swizzle kernels
  (`swizzle_bgra_rgba`, `rgb_to_bgra`, `add_alpha`, `drop_alpha`,
  `matte_composite`, `gray_to_rgb`, `gray_to_rgba`, `gray_alpha_to_rgba`,
  `gray_alpha_to_rgb`, `gray_to_gray_alpha`, `gray_alpha_to_gray`,
  `straight_to_premul`, `premul_to_straight`). SIMD dispatch for
  F16C / AVX-512 FP16 / ARMv8.2 FP16 is a deferred optimization.
  5 round-trip tests in `tests/roundtrip.rs`. (#23)

- **Local scalar f16 conversion (`src/f16_scalar.rs`, `pub(crate)`).**
  Two functions, `f16_bits_to_f32` and `f32_to_f16_bits`, cover every
  production call site that previously used `half::f16`. Correct IEEE
  754 binary16 semantics: zero, subnormals, normals, infinity, NaN,
  overflow, underflow, round-to-nearest-even. Cross-validated against
  the `half` crate exhaustively for all 65,536 f16 bit patterns
  (f16→f32 is bit-exact) and sampled broadly for f32→f16 rounding.
  The `half` crate is no longer a production dependency — demoted to
  `[dev-dependencies]` for cross-validation and the perceptual-loss
  suite only. (#23)

### zenpixels-convert — performance

- **Fused sRGB U16 RGB gamut conversion now uses LUT-decode + SIMD
  polynomial encode** (was LUT-decode + linear-indexed LUT-encode).
  +17% throughput at 1080p in T7 gamut benchmarks, and 100% bit-exact
  u16 roundtrip (was ~71% ±6 with the old 128 KB encode LUT — see
  `benchmarks/u16_hybrid_matrix_2026-04-23.txt`). Unblocked by
  `linear-srgb` 0.6.12 shipping the SIMD `linear_to_srgb_u16_v3` rite.
  `ConvertStep::FusedSrgbU16GamutRgb` now dispatches through
  `convert_u16_rgb_simd_lutdec_polyenc`. Bumped `linear-srgb` minimum
  to 0.6.12.

### zenpixels-convert — fixed

- **MatteComposite integer (U8/U16) arms now honor the source TF.**
  Pre-fix the U8 and U16 `matte_composite` kernel arms always linearized
  via `srgb_u8_to_linear` / `srgb_u16_to_linear` regardless of the
  descriptor's transfer function — silently wrong for every non-sRGB TF,
  including `Linear` (sRGB EOTF applied to already-linear data). The
  `MatteTf` trait gained `eotf_u8`/`oetf_u8`/`eotf_u16`/`oetf_u16` default
  methods (route through f32 EOTF/OETF); `SrgbTf` overrides them with the
  LUT-based fast path so the dominant case keeps its speed. New
  `dispatch_matte_u8_rgba` / `dispatch_matte_u16_rgba` mirror the float
  side. Tests in `matte_composite_linearize.rs` exercise sRGB, Linear,
  and BT.709 on both U8 and U16, with the Linear u8 case hard-rejecting
  the pre-fix buggy output. (d7965b1)

- **`ConvertOptions::luma` is now actually honored in `RgbToGray` /
  `RgbaToGray`.** Pre-fix the kernels hardcoded BT.709 via garb regardless
  of the user's coefficient choice — DisplayP3, BT.601, BT.2020 silently
  ignored. Additionally the U8-only kernel ran on cast bytes for
  U16/F32/F16 inputs, producing garbage. Now: `ConvertStep::RgbToGray` and
  `RgbaToGray` carry resolved `LumaCoefficients`; `ConvertPlan::new_explicit`
  walks the plan after build and substitutes the user's choice. New per-
  channel-type kernels (`rgb/rgba_to_gray_{u8_generic, u16, f32, f16}`)
  apply the configured coefficients. BT.709 u8 keeps garb's fixed-point
  fast path; other coefficients on u8 + all U16/F32/F16 use the generic
  f32 path. Y' (encoded luma) semantic preserved — round-trip identity
  invariant tested in `ulp_exhaustive.rs:561-564` still holds. New
  `tests/luma_coefficients.rs` (8 cases) verifies each coefficient
  produces distinct output. `ConvertStep` is `pub(crate)` so the variant
  shape change is internal only. (d8c28fc)

- **MatteComposite now linearizes non-Linear F32/F16 pixel data
  correctly** (fixes #25). Previously the F32 and F16 kernel arms
  assumed pixel color channels were already in linear light — true
  when the planner inserted a linearize step before the kernel, but
  false for same-TF same-depth float plans (e.g. F32 sRGB RGBA →
  F32 sRGB RGB with `AlphaPolicy::CompositeOnto`), where the plan
  degenerated to `[MatteComposite]`. Error on mid-gray sRGB pixels
  over a grey matte was up to ~12% of the normalized range. The
  kernel now reads the source descriptor's `TransferFunction` and
  linearizes only the RGB channels inline (alpha stays linear as it
  always was), mirroring the pattern the U8/U16 arms already use for
  sRGB. Integer arms continue to hardcode sRGB EOTF/OETF — correct
  for the common sRGB case, latently wrong for BT.709 u8 / PQ u16 /
  HLG u16; extending the integer arms is a separate follow-up (also
  tracked under #25). 5 regression tests in
  `tests/matte_composite_linearize.rs`.

- **Depth-reduction policy now catches U16 → F16.** Previous gate used
  `ChannelType::byte_size()`, which misses U16 → F16 since both are 2
  bytes — but U16 carries 16 bits of precision in [0,1] vs F16's ~11,
  so U16 → F16 is a precision reduction. Switched to
  `channel_bits()` (already used by the cost model in `negotiate.rs`)
  so `DepthPolicy::Forbid` correctly rejects U16 → F16 and U16 → F16
  inside RGBA → RGBA plans. No API change.

## [0.2.10] - 2026-04-20

### zenpixels — docs

- **Clarified `PixelDescriptor::with_transfer` / `with_primaries` /
  `with_alpha` as relabel-only operations** (docs-only). Previously the
  doc comments said "return a copy with a different X" — literally true
  but understated that no pixel math happens. Updated to explicitly call
  out that these are metadata-only operations and that the way to
  actually re-encode pixels is to pass the new descriptor as the
  destination to `RowConverter::new`. Also notes that built-in premul
  kernels operate in encoded byte space (Canvas 2D semantics), not
  linear light. (#21, da5ba60)

### zenpixels-convert — fixed

- **`AlphaPolicy::CompositeOnto` now produces correct pixels for
  premultiplied source** (fixes issue [#19][] [F]). The `matte_composite`
  kernel uses the straight-alpha over operator `fg*a + bg*(1-a)` after
  decoding to linear light. If the source descriptor declared
  `AlphaMode::Premultiplied`, feeding its bytes into the straight kernel
  multiplied by `a` a second time, producing
  `straight*a² + bg*(1-a)` — silently wrong by up to ~24 u8 codes at
  a ≈ 0.25. Fix: planner inserts `PremulToStraight` before
  `MatteComposite` when the source alpha mode is `Premultiplied`,
  recovering straight sRGB bytes (in our library's encoded-space premul
  convention) that the kernel handles correctly. No API change; kernel
  unchanged. Straight-source path unaffected. 6 regression tests in
  `tests/matte_composite_premul.rs`. (#22, ae0ebd8)

- **Planner no longer silently passes bytes through on TF changes** (fixes
  issue [#19][] [A] and [B]). Previously, several descriptor pairs emitted
  `[Identity]` or a naked depth-scale step labeled with the target TF but
  applying no EOTF/OETF — producing wrong pixels with no error. Affected:
  - Same-depth integer TF changes (U8 / U16): `Gamma22 → Srgb`, `Srgb →
    Bt709`, `Pq → Srgb`, every other cross-TF pair. Now routes through an
    F32 linear intermediate.
  - Integer↔F32 cross-TF combinations without a fused kernel: `U8 Gamma22
    → F32 Linear`, `U8 Bt709 → F32 Linear`, `U16 Gamma22 → F32 Linear`,
    etc. Now composes `NaiveU8ToF32 / U16ToF32` with the appropriate F32
    EOTF/OETF steps. Mid-gray error was up to 55× off for PQ inputs.
  - `U8 Bt709 → F32 Linear` and `F32 Linear → U8 Bt709` previously used
    the sRGB-specific fused kernel (`SrgbU8ToLinearF32` /
    `LinearF32ToSrgbU8`), producing ~17% linear-light error vs the correct
    BT.709 EOTF. Fused path now narrowed to sRGB; BT.709 composes through
    the correct step.
  - U16↔U8 and U8↔U16 cross-depth cross-TF combinations now compose
    through F32 linear when a fused kernel doesn't exist.
  Unknown TF on either side continues to pass bytes through as before (the
  explicit-intent API is tracked in #19 [C]/[D] for deprecate-and-add).
  Adds 54 regression tests in `tests/planner_silent_passthrough.rs`
  covering every TF × depth combination, HDR (PQ/HLG), extended-range
  out-of-gamut (`with_clip_out_of_gamut(false)`), and cross-primaries
  crossings. (#20, a9cb1c3)

### zenpixels-convert — added

- **First-class Gamma 2.2 (Adobe RGB 1998) transfer in the fast path.** New
  `ConvertStep::Gamma22F32ToLinearF32` / `LinearF32ToGamma22F32` variants plus
  `depth_steps` arms for Gamma22 ↔ {Linear, sRGB, BT.709, PQ, HLG} same-depth
  F32. The primaries-conversion injection now routes Gamma22 through the
  correct EOTF/OETF instead of falling through to the sRGB approximation.
  Lets AdobeRGB ↔ PQ / HLG / BT.2020 / Linear compose in the built-in planner
  without hitting the moxcms CMS fallback. SIMD via
  `linear_srgb::default::{gamma_to_linear,linear_to_gamma}_slice` with
  `ADOBE_GAMMA = 563/256 ≈ 2.19921875`. `ConvertStep` is `pub(crate)`;
  no public API change. (#18, 2238309)

### zenpixels — internal

- Regenerated ICC hash tables with 23 new canonical/test profile entries
  (jpegli/libjxl testdata V4 canonicals, Rec2020 PQ CICP, RawTherapee
  working spaces, misc test profiles). RGB table: 209 → 240 lines;
  gray table: 31 → 34 lines. No existing entries removed or modified.
  Three skcms iccMAX (ICC v5) sRGB profiles were evaluated but deferred:
  moxcms rejects them with `InvalidProfile`, and the
  `imazen/moxcms#permissive-flagged-profiles` branch that attempts to
  parse them has a mpet matrix-shaper miscalibration producing ~13% FSR
  channel imbalance — see imazen/moxcms#2. Hard-rejection at the CMS
  layer is strictly safer than fast-path misrendering. (#17, c876b94)

[#19]: https://github.com/imazen/zenpixels/issues/19

## [0.2.9] - 2026-04-16

### zenpixels-convert — internal

- **`builtin_profiles` module (internal, `pub(crate)`)** — hand-coded XYB ICC
  inverse for jpegli's 720-byte profile. SIMD-accelerated via magetypes on
  x86_64. Internal only — no external consumers yet per YAGNI policy. (a5fdf9f, a3d924f)

### zenpixels-convert — performance

- **Fused `RgbToBgra` conversion step** — planner now emits a single
  `ConvertStep::RgbToBgra` for `(Rgb → Bgra)` u8 conversions instead of the
  two-pass `[AddAlpha, SwizzleBgraRgba]` sequence. Delegates to
  `garb::bytes::rgb_to_bgra` (8 px/iter AVX2 with R/B swap and `alpha=255`
  in one pass), halving destination-buffer write traffic for u8. u16/f32
  continue to use the existing two-step scalar path. (baa6214)

### zenpixels-convert — fixes

- **Raise `linear-srgb` minimum version to `0.6.10`** (was `0.6.7`).
  `srgb_to_linear_extended_slice` / `linear_to_srgb_extended_slice` were
  added in `linear-srgb` 0.6.10; downstream builds resolving to 0.6.7 (e.g.,
  zenpng fuzz targets) failed to compile. The workspace lockfile already
  resolved to 0.6.10 — this codifies the actual minimum. (9c53fe0)

### Docs & internal

- Fix 12 `cargo doc` warnings across `zenpixels`, `zenpixels-convert`, and
  `scripts/icc-gen`: fully qualified intra-doc links for cross-module
  references (`ColorModel`, `ColorProfileSource`, `ConvertPlan`,
  `RowConverter::new_explicit_with_cms`, `PluggableCms`), corrected
  `identify → identify_common` reference in the `icc` module preamble,
  dropped intra-doc links to private items (`Tolerance`, `ZenCmsLite`),
  fixed `Self::IccOnly` mislabel in `ColorPriority` docs, and escaped
  `<icc-cache-dir>` placeholders in `icc-gen` module docs. `cargo doc
  --no-deps` is now warning-free. Also bumps `[workspace.package]` version
  `0.2.2 → 0.2.8` to match the member crates. (b58212a)

## zenpixels 0.2.8 + zenpixels-convert 0.2.8 (2026-04-15)

Ships `PluggableCms`, `RowTransformMut`, fused matlut kernels,
`ConvertOptions::clip_out_of_gamut`, and `ZenCmsLite` as the default
CMS backend. Carries a set of **tolerated technical breaks** (see
[`CLAUDE.md`](CLAUDE.md) §0.2.x versioning policy) that
`cargo semver-checks` flags as major but which have no known external
impact. A 0.3.0 bump for these alone was judged too disruptive to the
`zen*` sibling dependency graph.

### zenpixels

#### Added

- **`ConvertOptions::clip_out_of_gamut: bool`** field (default `true`)
  plus `with_clip_out_of_gamut(bool)` builder. Set to `false` to emit
  sign-preserving extended-range f32 sRGB transfers — preserves
  negative and supernormal values for HDR / wide-gamut pipelines that
  defer tone or gamut mapping to a later stage.
- **`ConvertOptions::forbid_lossy()`** / **`::permissive()`** presets
  plus `with_alpha_policy`, `with_depth_policy`, `with_gray_expand`,
  `with_luma`, `with_clip_out_of_gamut` builders. Required since
  `ConvertOptions` became `#[non_exhaustive]`.

#### Changed (tolerated technical breaks)

- **`ConvertOptions` → `#[non_exhaustive]`**. External struct-literal
  construction breaks; in-tree callers migrated to builder pattern.
  Audited: no external struct-literal users across `~/work/zen/`.

### zenpixels-convert

#### Added

- **`PluggableCms` trait** with `build_source_transform` (owned
  `Box<dyn RowTransformMut>`) and `build_shared_source_transform`
  (shared `Arc<dyn RowTransform>`, default `None`). Dyn-compatible,
  accepts `ColorProfileSource` (ICC / CICP / Named / PrimariesTransferPair),
  carries `&ConvertOptions`.
- **`CmsPluginError`** — type-erased error wrapper for plugins, wraps
  any `core::error::Error + Send + Sync`. Plugin methods return
  `Option<Result<T, whereat::At<CmsPluginError>>>`: `None` = declined
  (chain tries next plugin), `Some(Ok)` = accepted, `Some(Err)` =
  tried-and-failed (error propagates immediately — the chain does not
  continue past a failed plugin to avoid silently substituting different
  color math). The `At<_>` envelope records the plugin's internal
  failure point via `whereat::at!` / `ResultAtExt::at()`; the receive
  site in `RowConverter::new_explicit_with_cms` adds a second stamp when
  wrapping into `ConvertError::CmsError`.
- **`RowTransformMut` trait** (`&mut self`, `Send`) for owned, stateful
  transforms that need scratch buffers without interior mutability.
  `RowTransform` (`&self`, `Send + Sync`) remains for stateless/shareable
  transforms (e.g., moxcms `TransformExecutor`).
- **`RowConverter::new_explicit_with_cms`** with ordered dispatch:
  user-supplied plugin first, then `ZenCmsLite` default (named-profile
  matlut fast path). Integer profile matches use fused SIMD kernels.
- **`finalize_for_output_with(...)`** — dyn-safe replacement for
  `finalize_for_output<C>`. Takes `Option<&dyn PluggableCms>` and routes
  through `RowConverter::new_explicit_with_cms` so the CMS dispatch
  chain is honored.
- **`SourceColor::to_color_context()`** (zencodec) — drops the
  non-authoritative color field based on `color_authority` so
  `ColorContext::as_profile_source()` naturally returns the
  authoritative source without a separate parameter.
- **Fused u8/u16 matlut SIMD kernels** on `RowConverter`'s default
  path. u8 sRGB: ~3× speedup vs prior; u16 sRGB: ~49× speedup.

#### Changed (tolerated technical breaks)

- **`RowTransform: Send + Sync`** (was `Send`-only). In-tree impls
  (`MoxRowTransform`, `LiteTransform`) already satisfy `Sync` because
  their inner state does. External impls that were intentionally
  `!Sync` would break; none are known.
- **`RowConverter` is no longer `Sync` / `UnwindSafe` /
  `RefUnwindSafe`**. Mechanical consequence of the new
  `external: Option<Box<dyn RowTransformMut: Send>>` field.
  `convert_row` takes `&mut self`, so cross-thread shared-reference
  use was never useful.
- **`RowConverter` no longer derives `Debug`**. Plan contents and
  external transform have no meaningful `Debug` representation.
- **Feature `zencms-lite` removed**. Functionality became unconditional
  — LUTs use `OnceBox` for no_std compatibility without a feature gate.

#### Deprecated

- **`ColorManagement` trait** — use `PluggableCms` instead.
  `ColorManagement` is non-dyn-safe (generic `type Error`), takes raw
  ICC byte pairs, and has no options channel. Existing impls
  (`MoxCms`, `ZenCmsLite`) are preserved and still work; they gain
  `#[allow(deprecated)]` on the impl block.
- **`finalize_for_output<C: ColorManagement>`** — use
  `finalize_for_output_with(..., cms: Option<&dyn PluggableCms>)`.

---

## Queued breaking changes (for 0.3.0)

Non-tolerated breaks (see [`CLAUDE.md`](CLAUDE.md) §0.2.x versioning
policy) — these require a proper 0.3.0 bump. This section accumulates
across 0.2.N patches and only clears when the 0.3.0 release cuts.

### zenpixels

- **`repr(u8)` removal** from `ColorPrimaries` and `TransferFunction`.
- **`ColorContext` → `#[non_exhaustive]`**. Construct via
  `from_icc()` / `from_cicp()` + builders. Direct struct literal
  construction is already discouraged (fields are `Option` with no
  authority signal); non-exhaustive makes it enforceable.
- **Remove `ColorContext::from_icc_and_cicp()`** (deprecated since 0.2.6).
  Use `from_icc()` or `from_cicp()` — codecs should populate only the
  authoritative field via `SourceColor::to_color_context()`.
- **Remove `ColorPrimaries` / `TransferFunction` commented-out variants**
  (deferred AppleRgb, Smpte170m, Bt470Bg, WideGamut, ColorMatch,
  EciRgbV2, DciP3, Gamma18, Gamma24, Gamma28) — clean up after the
  `repr(u8)` removal frees discriminant assignment.

### zenpixels-convert

- **`ConvertError` → `#[non_exhaustive]`** + new
  `HdrTransferRequiresToneMapping` variant. See imazen/zenpixels#10 for
  HDR provenance plan.
- **Remove `ColorManagement` trait** (deprecated in 0.2.8). Callers
  migrate to `PluggableCms`.
- **Remove `finalize_for_output<C: ColorManagement>`** (deprecated in
  0.2.8). Callers migrate to `finalize_for_output_with(..., cms:
  Option<&dyn PluggableCms>)`.
- **Remove `ZenCmsLite::extended` field and `::extended()` constructor**
  (deprecated; use `ConvertOptions::clip_out_of_gamut` via
  `RowConverter` instead).
- **Remove `lut_transform_opts()` and `cicp_transform_opts()`** in
  `cms_moxcms` (deprecated since 0.2.3; use `transform_opts()` with
  explicit `ColorPriority` + `RenderingIntent`).
- **Remove `ADOBE_RGB_COMPAT` and `PROPHOTO_RGB`** ICC profile constants
  in `icc_profiles` (deprecated since 0.2.4).

---

## zenpixels 0.2.7 (2026-04-14)

### Additions

- **`ColorPrimaries::AdobeRgb`** and **`TransferFunction::Gamma22`** enum
  variants for Adobe RGB (1998) identification and conversion.
- **`icc` module** — lightweight ICC profile identification (~100ns):
  - `identify_common(icc_bytes)` — hash-based lookup against 163 known RGB
    + 18 grayscale profiles from a corpus of 1,065 real-world ICC profiles.
  - `is_common_srgb(icc_bytes)` — convenience sRGB check.
  - `extract_cicp(data)` — read CICP tag from ICC v4.4+ profiles.
  - `IccIdentification` struct with `primaries`, `transfer`, `valid_use`.
  - `IdentificationUse` enum: `MetadataOnly` vs `MatrixTrcSubstitution` —
    tells callers whether matrix+TRC math is safe or a full CMS is needed.
- **`ColorPrimaries` methods**: `chromaticity()`, `white_point()`,
  `gamut_matrix_to()` (const-computed 3×3 Bradford-adapted gamut matrices),
  `WHITE_D65` constant.
- **`ColorProfileSource::PrimariesTransferPair`** variant +
  `from_primaries_transfer()`, `primaries_transfer()`, `resolve()`.
- **`NamedProfile`**: `from_primaries_transfer()`, `to_primaries_transfer()`.
- **`PixelDescriptor::color_profile_source()`**.
- **`ColorAuthority`** enum (`Icc` | `Cicp`) on `ColorContext` / `ColorOrigin`.
- **`NamedProfile::Bt2020Hlg`** + `TransferFunction::Hlg` CICP 18 round-trip.

### Behavior changes

- **`ColorContext::as_profile_source()`** now respects `color_authority` instead
  of hardcoding CICP preference.
- Enum variants trimmed to those with backing conversion math. Removed variants
  preserved as comments in `descriptor.rs` with chromaticities and rationale.

### Internal (not public API)

- `scripts/icc-gen` crate for regenerating ICC hash tables with empirical
  CMS validation via moxcms + lcms2 cross-check.
- `Safe::AnyIntent` / `Safe::IdOnly` named constants replace magic bitfields
  in `.inc` table files.
- `ProfileFeatures`, `inspect_profile()`, `CoalesceForUse`,
  `identify_common_for()` — kept `pub(crate)` for future use.
- Color registry with const-computed gamut matrices.

## zenpixels-convert 0.2.7 (2026-04-14)

### Additions

- **`icc_profiles::ADOBE_RGB`** — bundled CC0 Adobe RGB (1998) ICC profile
  (v2, pure gamma 2.19921875, matching ~85% of real-world profiles).
- **`ADOBE_RGB_V4`** deprecated alias → `ADOBE_RGB`.
- **`PROPHOTO_V4`** deprecated (returns empty bytes — ProPhoto not bundled
  due to TRC fragmentation).

### Behavior changes

- **`finalize_for_output()` respects `ColorAuthority`** on the `ColorOrigin`.
- **`SameAsOrigin` no longer invokes the CMS.** Only pixel format changes
  are applied. Previously built a wasteful same-profile-to-same-profile
  CMS transform.
- **`conversion_matrix()` returns `Option<GamutMatrix>`** (owned) instead of
  `Option<&'static GamutMatrix>`. `GamutMatrix` is `Copy` — callers drop
  the `&`.

### Internal (not public API)

- `ZenCmsLite` + `fast_gamut` — fused SIMD gamut conversion kernels
  (sRGB ↔ Display P3 ↔ BT.2020 ↔ Adobe RGB). Kept `pub(crate)` pending
  aarch64 SIMD and benchmarking against moxcms.
- Bundled Adobe RGB profile switched from v4 paraType-3 to v2 pure-gamma
  form (matches the spec and ecosystem majority).

## 0.2.3

### zenpixels-convert — additions

- **`RenderingIntent`** enum — `Perceptual`, `RelativeColorimetric` (default),
  `Saturation`, `AbsoluteColorimetric`. Backend-agnostic ICC rendering intent
  with thorough documentation of LUT fallback behavior, profile compatibility,
  and the moxcms/lcms2 perceptual intent mismatch.
- **`ColorPriority`** enum — `PreferIcc` (default), `PreferCicp`. Controls
  whether the CMS trusts ICC `curv`/`para` TRCs or CICP transfer characteristics.
  Documented: precision tradeoffs, advisory vs. authoritative semantics, and
  when each setting is correct.
- **`transform_opts(priority, intent)`** — single entry point for building
  moxcms `TransformOptions`. Replaces `lut_transform_opts()` and
  `cicp_transform_opts()` with explicit control over rendering intent.

### zenpixels-convert — breaking behavior change

- **Default rendering intent is now `RelativeColorimetric`**, not `Perceptual`.
  The previous default inherited moxcms's `Perceptual`, but moxcms's perceptual
  intent does not match lcms2 and may produce inaccurate results. Most display
  profiles only ship a relative colorimetric LUT, making the two intents
  identical in practice — but for profiles that do have perceptual tables, this
  is a visible change.

### zenpixels-convert — deprecations

- **`lut_transform_opts()`** — use `transform_opts(ColorPriority::PreferIcc, intent)`.
- **`cicp_transform_opts()`** — use `transform_opts(ColorPriority::PreferCicp, intent)`.

## 0.2.2

### zenpixels-convert — additions

- **`lut_transform_opts()`** (public) — canonical moxcms `TransformOptions` for
  standard ICC LUT transforms: `allow_use_cicp_transfer: false`,
  `BarycentricWeightScale::High`, `InterpolationMethod::Tetrahedral`.
- **`cicp_transform_opts()`** — same quality settings as `lut_transform_opts` but
  `allow_use_cicp_transfer: true` for CICP-native source formats (JXL, HEIF).

### zenpixels-convert — improvements

- **`InterpolationMethod::Tetrahedral`** added to the internal `lut_transform_opts`
  used by `MoxCms::build_transform_for_format`. Improves accuracy of 3D CLUT
  transforms over the previous trilinear default.
- **`BarycentricWeightScale::High`** was already set; now documented in the public
  function with the rationale (max LUT interpolation error ≤2 vs ≤14, no perf cost).

## 0.2.1

### zenpixels — additions

- **`serde` feature** — optional `Serialize`/`Deserialize` derives on all core
  types: `PixelDescriptor`, `PixelFormat`, `ChannelType`, `ChannelLayout`,
  `AlphaMode`, `TransferFunction`, `ColorPrimaries`, `SignalRange`, `ColorModel`,
  `ByteOrder`, `Cicp`, `ContentLightLevel`, and `MasteringDisplay`. Off by default.

### zenpixels-convert — additions

- **Gamut matrix in `RowConverter`** — primaries conversion (e.g., BT.709 ↔
  Display P3 ↔ BT.2020) is now automatic. `RowConverter` injects a 3×3 matrix
  step in linear f32 space when source and destination primaries differ.
  Previously callers had to apply gamut matrices manually.
- **Embedded ICC profiles** — CC0-licensed ICC profiles for Display P3, AdobeRGB,
  Rec2020, and ProPhoto are now bundled. `icc_profile_for_primaries()` returns
  the appropriate profile bytes for a given `ColorPrimaries` value.
- **`serde` feature** — forwards to `zenpixels/serde`.

### Bug fixes

- **Display P3 TRC correction** — `identify_by_colorants` now correctly maps
  Display P3 to sRGB transfer characteristic (code 13) instead of BT.709 (code 1).
- **`allow_use_cicp_transfer` disabled** in the moxcms CMS path. CICP transfer
  function override is for applications, not CMMs. The zen conversion pipeline
  handles transfer functions explicitly via `RowConverter`, so the CMS should
  only apply the ICC profile's gamut mapping. Matches the moxcms v2 path fix.
- **Linear-space matte compositing** — `matte_composite` now blends in linear
  light instead of gamma-encoded space, fixing visible darkening artifacts at
  semi-transparent edges.

## 0.2.0

This is a **breaking release** — see "Breaking changes" below.

### zenpixels — breaking changes

- **Removed `buffer` feature.** Its functionality (`rgb` + `imgref`) is now always
  available via the `imgref` feature, which implies `rgb`.
- **Error types now wrapped in `At<>`** (from `whereat` crate). All public functions
  returning `Result<T, BufferError>` now return `Result<T, At<BufferError>>`.
  Call `.error()` to inspect, `.into_inner()` to unwrap, or use `whereat::ResultAtExt`
  for ergonomic chaining. Affected: `PixelSlice::new`, `PixelSliceMut::new`,
  `PixelBuffer::try_new`, `from_vec`, `from_pixels`, `reinterpret`, and all
  `_typed` constructors.

### zenpixels — additions

- **`Orientation` enum** — canonical EXIF orientation type (D4 dihedral group).
  `#[repr(u8)]` with EXIF values 1-8. Includes D4 group algebra (`compose`,
  `inverse`, `then`), geometry helpers (`output_dimensions`, `forward_map`,
  `swaps_axes`, `is_row_local`), and EXIF conversion (`from_exif`, `to_exif`).
  All core methods are `const`. Re-exported at crate root.
- `PixelSlice::as_strided_bytes()` — zero-copy access to raw backing bytes including
  inter-row stride padding. For GPU uploads, codec writers, and other buffer+stride APIs.
- `PixelSliceMut::as_strided_bytes()` / `as_strided_bytes_mut()` — return the full
  backing `&[u8]` / `&mut [u8]` including any trailing bytes beyond the image extent.
- `PixelSliceMut::as_pixel_slice()` and `From<PixelSliceMut> for PixelSlice` —
  zero-copy immutable borrow/move from a mutable slice.
- `ContentLightLevel` and `MasteringDisplay` moved here from `zenpixels-convert::hdr`.
  Re-exported at crate root.
- `MasteringDisplay::HDR10_REFERENCE` and `DISPLAY_P3_1000` — predefined constants
  for common mastering display configurations.
- `Cicp::from_descriptor()`, `Cicp::to_descriptor()` — round-trip between CICP codes
  and `PixelDescriptor`.
- `NamedProfile::from_cicp()` — identify named profiles from CICP codes.
- `TransferFunction::to_cicp()`, `ColorPrimaries::to_cicp()` — convert enum variants
  to CICP code points.
- `ConvertOptions` convenience constructors: `forbid_lossy()`, `permissive()`,
  plus `with_alpha_policy()`, `with_depth_policy()`, `with_gray_expand()`,
  `with_luma()` builders.
- `#[track_caller]` on all fallible constructors for better error diagnostics.
- `whereat::At`, `ResultAtExt`, and `at` re-exported at crate root.

### zenpixels-convert — breaking changes

- **`RowConverter::convert_row()` and `convert_rows()` changed from `&self` to
  `&mut self`**. This enables internal scratch buffer reuse (no per-row heap allocation).
  Callers must use `let mut converter`.
- **`RowConverter` no longer auto-derives `Clone`.** A manual `Clone` impl creates
  fresh (empty) scratch buffers. Behavior is unchanged but the clone is not a
  bitwise copy.
- **`RowTransform` trait now requires `Send`.** Non-`Send` implementors will no longer
  compile.
- **`PixelBufferConvertExt` trait split.** `to_rgb8()`, `to_rgba8()`, `to_gray8()`,
  `to_bgra8()` moved to new `PixelBufferConvertTypedExt` trait (requires `rgb` feature).
  `linearize()` and `delinearize()` added to `PixelBufferConvertExt` (always available).
- **Error types now wrapped in `At<>`** (from `whereat` crate). All public functions
  returning `Result<T, ConvertError>` now return `Result<T, At<ConvertError>>`.
  Affected: `RowConverter::new`, `new_explicit`, `convert_rows`,
  `adapt_for_encode`, `adapt_for_encode_explicit`, `convert_buffer`,
  `PixelBufferConvertExt` methods.
- **`codec` feature renamed to `pipeline`.** `CodecFormats`, `FormatEntry`,
  `ConversionPath`, `PathEntry`, etc. moved from root to `pipeline::` submodule.
  Import paths changed from `zenpixels_convert::registry::*` to
  `zenpixels_convert::pipeline::*`.
- **`Cicp::SRGB.matrix_coefficients` changed from `6` to `0`** (correct per ITU-T H.273
  — sRGB is an RGB color space, not YCbCr, so Identity matrix is correct).

### zenpixels-convert — additions

- **Streaming perf: zero per-row allocation.** `ConvertScratch` ping-pong buffers
  replace heap allocation in multi-step row conversions.
- `ConvertPlan::compose()` and `RowConverter::compose()` — chain two converters.
  Peephole optimization cancels inverse pairs (e.g., premultiply + unpremultiply).
- `RowConverter::new_explicit()` — explicit conversion plan with `ConvertOptions`
  policy validation before creating the plan.
- `MatteComposite` conversion step — flatten alpha against a matte color
  (used by `AlphaPolicy::CompositeOnto`).
- `linearize()` / `delinearize()` on `PixelBufferConvertExt` — buffer-level
  transfer function conversion.
- F32-to-F32 transfer function kernels: `SrgbF32ToLinearF32`, `LinearF32ToSrgbF32`,
  `Bt709F32ToLinearF32`, `LinearF32ToBt709F32`. Previously only u8/u16↔f32 TF
  conversions existed; these enable f32→f32 re-encoding without a depth roundtrip.
  PQ and HLG f32↔f32 kernels also added. All SIMD-dispatched via `linear-srgb`.
- **moxcms CMS backend** (behind `cms-moxcms` feature). `MoxCms` implements
  `ColorManagement` for ICC profile transforms via the `moxcms` crate. Supports
  u8, u16, and f32 transforms. F16 input routes to the f32 path.
- `garb` 0.2 for SIMD-accelerated pixel swizzle, layout conversions, depth scaling,
  and BT.709 luma.
- Public Oklab constants and functions: `LMS_FROM_XYZ`, `XYZ_FROM_LMS`,
  `OKLAB_FROM_LMS_CBRT`, `LMS_CBRT_FROM_OKLAB`, `rgb_to_oklab()`, `oklab_to_rgb()`,
  `fast_cbrt()`.

### Bug fixes

- F16 data no longer incorrectly routed to u16 CMS transform path. F16 now uses
  the f32 transform (IEEE 754 half-floats are not integer-encoded).
- Fixed ICC profile identification to use D50-adapted PCS colorants.

## 0.1.0

Initial release.

### zenpixels (interchange types)

**Pixel format description:**
- `PixelFormat` flat enum: `Rgb8`, `Rgba8`, `Rgb16`, `Rgba16`, `RgbF32`, `RgbaF32`, `Gray8`, `Gray16`, `GrayF32`, `GrayA8`, `GrayA16`, `GrayAF32`, `Bgra8`, `Rgbx8`, `Bgrx8`, `OklabF32`, `OklabaF32`
- `PixelDescriptor` with transfer function, alpha mode, color primaries, signal range
- 40+ predefined descriptor constants (`RGB8_SRGB`, `RGBAF32_LINEAR`, `BGRA8_SRGB`, etc.)
- `ChannelType`, `ChannelLayout`, `TransferFunction`, `ColorPrimaries`, `AlphaMode`, `SignalRange` enums
- `Cicp` struct with ITU-T H.273 code points and human-readable name lookups

**Pixel buffers:**
- `PixelBuffer<P>` (owned), `PixelSlice<'a, P>` (borrowed), `PixelSliceMut<'a, P>` (mutable borrowed)
- Phantom-typed `P: Pixel` for compile-time format safety, zero-cost `.erase()` / `.try_typed::<Q>()`
- SIMD-aligned allocation via `try_new_simd_aligned()`
- Row access: `row()`, `row_mut()`, `row_with_stride()`
- Contiguous access: `as_contiguous_bytes()`, `contiguous_bytes()` (Cow)
- Zero-copy views: `sub_rows()`, `crop_view()`, `crop_copy()`
- `Rgbx` and `Bgrx` 32-bit SIMD-friendly padded pixel types
- `GrayAlpha8`, `GrayAlpha16`, `GrayAlphaF32` pixel types

**Color metadata:**
- `ColorContext` (ICC + CICP, `Arc`-shared)
- `ColorOrigin`, `ColorProvenance`, `ColorProfileSource`, `NamedProfile`

**Conversion policies:**
- `ConvertOptions` with `AlphaPolicy`, `DepthPolicy`, `LumaCoefficients`, `GrayExpand`

**Multi-plane images** (behind `planar` feature):
- `PlaneLayout`, `PlaneDescriptor`, `PlaneSemantic`, `Subsampling`, `YuvMatrix`
- `MultiPlaneImage` container with per-plane `PixelBuffer`s
- YCbCr 4:2:0/4:2:2/4:4:4, Oklab planes, gain maps, separate alpha planes

**Interop** (behind feature gates):
- `rgb` feature: `Pixel` impls for `rgb` crate types
- `imgref` feature: `From<ImgRef>` / `From<ImgVec>` conversions, `as_imgref()` / `try_as_imgref::<P>()`

### zenpixels-convert (pixel math)

**Row conversion:**
- `RowConverter` with pre-computed conversion plan, no per-row allocation
- Three-tier dispatch: direct SIMD kernels, composed multi-step plans, hub path through linear sRGB f32
- Transfer function kernels: sRGB, BT.709, PQ (HDR10), HLG
- Depth scaling (u8/u16/f32), alpha mode changes, byte swizzle

**Format negotiation:**
- Two-axis cost model (effort vs. loss) with `ConvertIntent` weighting
- `best_match()`, `best_match_with()`, `negotiate()` entry points
- `Provenance` tracking for lossless round-trip detection
- `ideal_format()` for operation-aware format selection

**Gamut mapping:**
- 3x3 row-major f32 gamut matrices between BT.709, Display P3, BT.2020
- `conversion_matrix()`, `apply_matrix_row_f32()`, `apply_matrix_row_rgba_f32()`

**Oklab:**
- Primaries-aware `rgb_to_lms_matrix()` / `lms_to_rgb_matrix()`

**HDR:**
- Reinhard and exposure tone mapping
- `ContentLightLevel`, `MasteringDisplay`, `HdrMetadata`

**Codec integration:**
- `CodecFormats` registry with `FormatEntry` (effective bits, overshoot flag)
- `finalize_for_output()` for atomic pixel + metadata assembly
- `adapt_for_encode_explicit()` for policy-validated conversion
- `ConvertError` with specific variants (`NoMatch`, `NoPath`, `AlphaNotOpaque`, `DepthReductionForbidden`, `CmsError`)
- `ColorManagement` and `RowTransform` traits for external CMS backends

**Operation format requirements:**
- `OpCategory` and `OpRequirement` for operation-specific format suitability
- Conversion path analysis: `ConversionPath`, `LossBucket`, `generate_path_matrix()`
