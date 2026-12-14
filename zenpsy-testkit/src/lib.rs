//! Ready-made conformance test suite for crates implementing [`zenpsy_api`]
//! image quality metrics.
//!
//! Add `zenpsy-testkit` as a dev-dependency to test that your metric handles
//! image dimensions, unapplied EXIF rotations, `NaN`/infinite pixels, unused
//! row padding, heatmaps, reference caching, regions, patch sessions, and
//! cancellation properly.
//!
//! These checks verify **API contracts and edge cases**, not perceptual
//! accuracy, runtime speed, or memory-allocation budgets.
//!
//! # Quick start
//!
//! ```no_run
//! use zenpsy_testkit::{MetricProfile, assert_conformance, check_metric};
//!
//! # fn run(mut metric: impl zenpsy_api::Metric) {
//! let profile = MetricProfile::new()
//!     .with_min_size((1, 1))
//!     .with_inputs(
//!         /* srgb_packed */ true,
//!         /* linear_packed */ false,
//!         /* linear_planar */ false,
//!     )
//!     .with_scalar_keys(&["mad"]);
//!
//! assert_conformance(check_metric(&mut metric, &profile));
//! # }
//! ```
//!
//! Start with [`check_metric`] (or [`check_no_reference`] for single-image
//! metrics), then add [`check_prepared`], [`check_regions`],
//! [`check_patch_session`], or [`pulse::check_metric_pulse`] for any optional
//! traits your metric implements.
#![forbid(unsafe_code)]
#![warn(missing_docs)]
pub mod calibration;
mod checks;
pub mod fixtures;
mod prepared;
pub mod pulse;
pub mod resource;
pub use checks::{
    check_cue_model, check_identity_and_scores, check_input_admission, check_map_semantics,
    check_maps_and_score_only, check_metric, check_no_reference,
};
pub use prepared::{
    check_patch_session, check_prepare_region, check_prepared, check_prepared_erased,
    check_prepared_reference, check_prepared_reference_with_cold, check_regions,
};
pub use resource::{
    check_erased_resource_plan, check_patch_resource_plan, check_prepared_resource_plan,
    check_region_resource_plan, check_resource_plan,
};
use zenpixels::PixelRect;
/// A named conformance failure describing which check failed and which test
/// case triggered it.
#[derive(Debug, Clone)]
pub struct Failure {
    /// Stable check identifier (for example `"input_admission"`).
    pub check: &'static str,
    /// Test image, operation, and observed vs. expected details.
    pub detail: String,
}
impl core::fmt::Display for Failure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "[{}] {}", self.check, self.detail)
    }
}
impl std::error::Error for Failure {}
/// Result of one conformance check.
pub type Conformance = Result<(), Failure>;
pub(crate) fn fail(check: &'static str, detail: impl Into<String>) -> Failure {
    Failure {
        check,
        detail: detail.into(),
    }
}
/// Panic with the original named failure, for use in metric integration tests.
#[track_caller]
pub fn assert_conformance(r: Conformance) {
    if let Err(e) = r {
        panic!("{e}")
    }
}
/// Describes what your metric supports so `zenpsy-testkit` knows which inputs
/// and outputs to expect.
///
/// `MetricProfile::new()` defaults to:
/// - sRGB RGB8 packed, linear RGB f32 packed, and linear RGB f32 planar inputs
/// - `8×8` minimum image size and `64×64` test fixtures
/// - deterministic scores, any valid scalar keys, and no declared heatmap
///
/// Use the `.with_*` builder methods to match your metric.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MetricProfile {
    pub(crate) min_size: (u32, u32),
    pub(crate) supports_srgb_packed: bool,
    pub(crate) supports_linear_packed: bool,
    pub(crate) supports_linear_planar: bool,
    pub(crate) expected_primary_map: Option<&'static str>,
    pub(crate) expected_scalar_keys: &'static [&'static str],
    pub(crate) supports_max_threads: Option<bool>,
    pub(crate) is_deterministic: bool,
    pub(crate) sample_size: (u32, u32),
    pub(crate) region_rects: Vec<PixelRect>,
    pub(crate) invalid_region_rects: Vec<PixelRect>,
}
impl Default for MetricProfile {
    fn default() -> Self {
        Self {
            min_size: (8, 8),
            supports_srgb_packed: true,
            supports_linear_packed: true,
            supports_linear_planar: true,
            expected_primary_map: None,
            expected_scalar_keys: &[],
            supports_max_threads: None,
            is_deterministic: true,
            sample_size: (64, 64),
            region_rects: Vec::new(),
            invalid_region_rects: Vec::new(),
        }
    }
}
impl MetricProfile {
    /// Default SDR contract profile.
    pub fn new() -> Self {
        Self::default()
    }
    /// Metric-specific positive minimum dimensions.
    pub fn with_min_size(mut self, size: (u32, u32)) -> Self {
        self.min_size = size;
        self
    }
    /// Set which RGB formats your metric natively accepts:
    /// `(srgb_packed, linear_packed, linear_planar)`.
    ///
    /// Formats set to `false` are tested to ensure your metric rejects them
    /// cleanly with [`zenpsy_api::ErrorKind::UnsupportedInput`].
    pub fn with_inputs(mut self, srgb: bool, linear: bool, planar: bool) -> Self {
        self.supports_srgb_packed = srgb;
        self.supports_linear_packed = linear;
        self.supports_linear_planar = planar;
        self
    }
    /// Set the primary heatmap key your metric emits when maps are requested,
    /// or `None` if your metric is score-only.
    pub fn with_primary_map(mut self, key: Option<&'static str>) -> Self {
        self.expected_primary_map = key;
        self
    }
    /// Assert the exact scalar score keys in emission order. An empty slice
    /// (the default) accepts any valid non-empty set of unique keys.
    pub fn with_scalar_keys(mut self, keys: &'static [&'static str]) -> Self {
        self.expected_scalar_keys = keys;
        self
    }
    /// Control whether `EvalOpts::with_max_threads` is tested:
    /// - `Some(true)`: passing 1 worker thread must succeed.
    /// - `Some(false)`: passing a thread limit must fail with `UnsupportedRequest`.
    /// - `None` (default): skip this optional check.
    pub fn with_max_threads(mut self, support: Option<bool>) -> Self {
        self.supports_max_threads = support;
        self
    }
    /// When `true` (default), repeated calls, padded rows, and prepared caches
    /// must return bit-identical scores. Set `false` for intentionally
    /// nondeterministic metrics to keep structural checks only.
    pub fn with_deterministic(mut self, value: bool) -> Self {
        self.is_deterministic = value;
        self
    }
    /// Dimensions of the synthetic test images (must be at least `min_size`).
    pub fn with_sample_size(mut self, size: (u32, u32)) -> Self {
        self.sample_size = size;
        self
    }
    /// Custom valid rectangles to test in [`check_regions`] (replaces the
    /// default full-frame and corner tiles). Useful if your metric requires
    /// block-aligned regions (for example multiples of 8 pixels).
    pub fn with_regions(mut self, rects: Vec<PixelRect>) -> Self {
        self.region_rects = rects;
        self
    }
    /// Extra rectangles that your metric should reject in [`check_regions`]
    /// (in addition to out-of-bounds, overflow, and below-minimum rectangles).
    pub fn with_invalid_regions(mut self, rects: Vec<PixelRect>) -> Self {
        self.invalid_region_rects = rects;
        self
    }
}
pub(crate) fn profile(p: &MetricProfile) -> Conformance {
    if p.min_size.0 == 0
        || p.min_size.1 == 0
        || p.sample_size.0 < p.min_size.0
        || p.sample_size.1 < p.min_size.1
    {
        return Err(fail("profile", "sample size must meet a positive minimum"));
    }
    if !p.supports_srgb_packed && !p.supports_linear_packed && !p.supports_linear_planar {
        return Err(fail("profile", "at least one supported domain is required"));
    }
    if p.expected_primary_map == Some("")
        || p.expected_scalar_keys
            .iter()
            .enumerate()
            .any(|(i, k)| k.is_empty() || p.expected_scalar_keys[..i].contains(k))
    {
        return Err(fail("profile", "empty/duplicate declared output keys"));
    }
    Ok(())
}
