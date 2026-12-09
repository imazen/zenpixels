//! Opt-in, profile-driven still-image metric conformance. Fixtures and checks
//! verify API contracts, not algorithm accuracy, throughput or production certification.
#![forbid(unsafe_code)]
#![warn(missing_docs)]
mod checks;
pub mod fixtures;
mod prepared;
pub mod pulse;
pub use checks::{
    check_identity_and_scores, check_input_admission, check_maps_and_score_only, check_metric,
    check_no_reference,
};
pub use prepared::{
    check_patch_session, check_prepare_region, check_prepared, check_prepared_erased,
    check_prepared_reference, check_prepared_reference_with_cold, check_regions,
};
use zenpixels::PixelRect;
/// A named conformance failure with enough context to reproduce the witness.
#[derive(Debug, Clone)]
pub struct Failure {
    /// Stable check identifier.
    pub check: &'static str,
    /// Fixture, operation and observed/expected details.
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
/// Explicit native capabilities and witness bounds. Defaults cover all three SDR
/// RGB domains at 64×64, minimum 8×8, deterministic scores and no declared map.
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
    /// Declare native encoded packed, linear packed and linear planar support.
    pub fn with_inputs(mut self, srgb: bool, linear: bool, planar: bool) -> Self {
        self.supports_srgb_packed = srgb;
        self.supports_linear_packed = linear;
        self.supports_linear_planar = planar;
        self
    }
    /// Declare the exact common headline map key, or no map capability.
    pub fn with_primary_map(mut self, key: Option<&'static str>) -> Self {
        self.expected_primary_map = key;
        self
    }
    /// Exact scalar keys in native order; an empty slice allows any valid set.
    pub fn with_scalar_keys(mut self, keys: &'static [&'static str]) -> Self {
        self.expected_scalar_keys = keys;
        self
    }
    /// Some(true): one worker must succeed; Some(false): UnsupportedRequest;
    /// None: caller explicitly leaves this optional check disabled.
    pub fn with_max_threads(mut self, support: Option<bool>) -> Self {
        self.supports_max_threads = support;
        self
    }
    /// Require bit-identical repeat/stride/prepared results when true. False
    /// retains structural/value checks without asserting numerical determinism.
    pub fn with_deterministic(mut self, value: bool) -> Self {
        self.is_deterministic = value;
        self
    }
    /// Primary sample dimensions, at least the declared minimum.
    pub fn with_sample_size(mut self, size: (u32, u32)) -> Self {
        self.sample_size = size;
        self
    }
    /// Replace default corner/full-frame regions with native aligned witnesses.
    pub fn with_regions(mut self, rects: Vec<PixelRect>) -> Self {
        self.region_rects = rects;
        self
    }
    /// Extra invalid native region requests beyond bounds/overflow/subminimum cases.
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
