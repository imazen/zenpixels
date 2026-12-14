//! Visual-importance cues (saliency, person/subject mattes, text masks, feature
//! energy) and semantic regions (faces, text, subjects) over [`zenpixels`].
//!
//! `zenpsy_api::cues` decouples single-frame attention and semantic detectors
//! from both full-reference IQA metrics and codec rate-distortion loops:
//!
//! - Cue models implement [`CueModel`] (and optionally [`PrepareCueModel`] for
//!   shared immutable weights across worker threads) and emit [`CueEvaluation`].
//! - Callers invoke [`analyze_cues`] for checked frame admission, minimum-size
//!   enforcement, cancellation, and output validation.
//! - Precomputed cues from external pipelines (for example Python/PyTorch via
//!   PyO3, a subprocess worker, or cached sidecars) cross the boundary cleanly
//!   through [`PrecomputedCues`], which implements [`CueEvaluation`],
//!   [`CueModel`], and [`PrepareCueModel`] with zero inference.
//! - Codecs pool arbitrary cue grids (`128×128` stretched, `256×256`
//!   letterboxed, `14×14` ViT patch tokens, `68×68` attention maps) onto coding
//!   tiles via [`CueView::visit_rect_values`], [`CueView::mean_rect`], and
//!   [`CueView::max_rect`], or combine them directly with IQA error heatmaps
//!   via [`crate::MapView::cue_weighted_mean_rect_density`].

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::{Any, TypeId};
use core::mem::size_of;

use whereat::ResultAtExt as _;
use zenpixels::{PixelRect, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType};

use crate::{
    ErrorKind, EvalOpts, FrameView, MapGrid, MetricError, MetricId, MetricResult, fail,
    implementation,
};

/// Semantic category of a 2D spatial cue map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CueKind {
    /// Visual attention / gaze saliency map.
    Saliency,
    /// Foreground person segmentation matte.
    PersonMatte,
    /// Primary foreground subject segmentation matte.
    SubjectMatte,
    /// Text / glyph probability mask for legibility protection.
    TextMask,
    /// Local edge, gradient, or deep feature energy field.
    EdgeEnergy,
    /// Relative or metric depth map.
    Depth,
    /// Domain-specific cue category with a caller-defined stable key.
    Custom(&'static str),
}

impl CueKind {
    /// Stable default descriptor key for this cue category.
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Saliency => "cue.saliency",
            Self::PersonMatte => "cue.person_matte",
            Self::SubjectMatte => "cue.subject_matte",
            Self::TextMask => "cue.text_mask",
            Self::EdgeEnergy => "cue.edge_energy",
            Self::Depth => "cue.depth",
            Self::Custom(key) => key,
        }
    }
}

/// Mathematical scale and normalization semantics of a [`CueView`]'s raw cells.
///
/// Declaring `CueScale` lets [`CueView::visit_rect_values`],
/// [`CueView::mean_rect`], [`CueView::max_rect`], and
/// [`crate::MapView::cue_weighted_mean_rect_density`] normalize heterogeneous
/// cue models onto comparable, resolution-invariant intensive values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CueScale {
    /// Intensive `[0.0, 1.0]` attention score or alpha matte (for example
    /// lightweight saliency models, portrait mattes, U²-Net/BiRefNet, Apple
    /// Vision attention, or DBNet text probability masks).
    #[default]
    UnitInterval,
    /// Extensive non-negative fixation probability mass summing to `~1.0` over
    /// the active frame (for example SALICON / MIT1003 fixation maps).
    ///
    /// Normalized to `O(1)` resolution-invariant relative importance via
    /// `(input_width * input_height) / clipped_cell_area * raw`, so a uniform
    /// distribution evaluates to `1.0` at every resolution.
    ProbabilityMass,
    /// Log-fixation density `ln p(x, y)` (for example DeepGaze IIE / III).
    ///
    /// Normalized stably in two passes via max-shifted `exp(v - v_max)` divided
    /// by the area-weighted active-frame mean, so uniform log-density evaluates
    /// to `1.0` and fixation peaks exceed `1.0` with zero overflow or
    /// underflow and invariance to additive logit shifts.
    LogDensity,
    /// Non-negative intensive gradient, contrast, or deep feature energy field
    /// without a fixed upper bound (for example Sobel+OKLab energy or
    /// DINOv2/AnyUp/UPLiFT token norms).
    UnboundedEnergy,
}

/// Metadata descriptor for a 2D spatial cue map.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CueSpec {
    kind: CueKind,
    key: Cow<'static, str>,
    scale: CueScale,
}

impl CueSpec {
    /// Create a descriptor for `kind` using [`CueKind::as_key`] and
    /// [`CueScale::UnitInterval`].
    pub const fn new(kind: CueKind) -> Self {
        Self {
            kind,
            key: Cow::Borrowed(kind.as_key()),
            scale: CueScale::UnitInterval,
        }
    }

    /// Replace the stable cue key (including a dynamically constructed key).
    #[must_use]
    pub fn with_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.key = key.into();
        self
    }

    /// Declare the numeric scale of this cue's raw cell samples.
    #[must_use]
    pub const fn with_scale(mut self, scale: CueScale) -> Self {
        self.scale = scale;
        self
    }

    /// Semantic cue category.
    pub const fn kind(&self) -> CueKind {
        self.kind
    }

    /// Stable cue identifier, unique within a [`CueEvaluation`].
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Raw cell numeric scale and normalization semantics.
    pub const fn scale(&self) -> CueScale {
        self.scale
    }
}

/// Precomputed per-frame normalization state for a [`CueView`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum CueScaleContext {
    Direct,
    ProbabilityMass { frame_area: f64 },
    LogDensity { v_max: f64, inv_frame_mean: f64 },
}

/// Pure-Rust `no_std` `exp(x)` accurate to ~1 ULP for all `x <= 0.0`.
///
/// Used exclusively for max-shifted `LogDensity` normalization (`v - v_max <= 0`),
/// avoiding any `std` or `libm` dependency while preventing overflow/underflow.
#[inline]
pub(crate) fn exp_nonpositive(x: f64) -> f64 {
    debug_assert!(x <= 0.0);
    if x == 0.0 {
        return 1.0;
    }
    // `exp(-745.1332191019412)` is the smallest positive IEEE-754 `f64` subnormal.
    if x <= -745.1332191019412 {
        return 0.0;
    }
    // Range reduction: x = k * ln(2) + r, with |r| <= ln(2)/2 ≈ 0.346574.
    // Cody-Waite split of ln(2) preserves full f64 precision up to |k| ~ 1075.
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

    let k = (x * core::f64::consts::LOG2_E - 0.5) as i64;
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;

    // Degree-13 Taylor polynomial on |r| <= 0.3466 has truncation error < 4e-18.
    let mut p = 1.0 / 6_227_020_800.0; // 1/13!
    p = p * r + 1.0 / 479_001_600.0; // 1/12!
    p = p * r + 1.0 / 39_916_800.0; // 1/11!
    p = p * r + 1.0 / 3_628_800.0; // 1/10!
    p = p * r + 1.0 / 362_880.0; // 1/9!
    p = p * r + 1.0 / 40_320.0; // 1/8!
    p = p * r + 1.0 / 5_040.0; // 1/7!
    p = p * r + 1.0 / 720.0; // 1/6!
    p = p * r + 1.0 / 120.0; // 1/5!
    p = p * r + 1.0 / 24.0; // 1/4!
    p = p * r + 1.0 / 6.0; // 1/3!
    p = p * r + 0.5; // 1/2!
    p = p * r + 1.0;
    p = p * r + 1.0;

    if k >= -1022 {
        let scale = f64::from_bits(((k + 1023) as u64) << 52);
        p * scale
    } else {
        // Subnormal range (-1075 <= k < -1022): split exponent across two normal powers of 2.
        const TWO_POW_NEG_512: f64 = f64::from_bits(((-512i64 + 1023) as u64) << 52);
        let scale = f64::from_bits(((k + 512 + 1023) as u64) << 52);
        (p * TWO_POW_NEG_512) * scale
    }
}

/// Borrowed 2D spatial cue plane paired with its [`CueSpec`] and native
/// [`MapGrid`] placement in input-image coordinates.
///
/// Supports arbitrary grid placements without upsampling or resampling:
/// stretched fixed-resolution saliency tensors (e.g. `128×128`), letterboxed
/// segmentation mattes with negative origins (e.g. `256×256` / `320×320`),
/// and ViT patch-token grids (e.g. `MapGrid::with_cells(0, 0, 14, 14)`).
#[derive(Clone, Copy, Debug)]
pub struct CueView<'a> {
    spec: &'a CueSpec,
    values: PlaneView<'a>,
    grid: MapGrid,
}

impl<'a> CueView<'a> {
    /// Borrow an existing cue plane without copying its samples or metadata.
    pub const fn new(spec: &'a CueSpec, values: PlaneView<'a>, grid: MapGrid) -> Self {
        Self { spec, values, grid }
    }

    /// Borrow a tightly packed single-channel `f32` cue plane with explicit
    /// native `grid` placement.
    #[track_caller]
    pub fn from_f32(
        spec: &'a CueSpec,
        values: &'a [f32],
        width: u32,
        height: u32,
        grid: MapGrid,
    ) -> MetricResult<Self> {
        let plane = PlaneView::from_samples(
            values,
            width,
            height,
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e))?;
        Ok(Self::new(spec, plane, grid))
    }

    /// Borrow a strided single-channel `f32` cue plane (`stride_samples` in
    /// `f32` elements) with explicit native `grid` placement.
    #[track_caller]
    pub fn from_f32_strided(
        spec: &'a CueSpec,
        values: &'a [f32],
        width: u32,
        height: u32,
        stride_samples: usize,
        grid: MapGrid,
    ) -> MetricResult<Self> {
        let plane = PlaneView::from_samples_strided(
            values,
            width,
            height,
            SampleStride(stride_samples),
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e))?;
        Ok(Self::new(spec, plane, grid))
    }

    /// Descriptor identifying this cue's kind, key, and scale.
    pub const fn spec(&self) -> &'a CueSpec {
        self.spec
    }

    /// Native cell placement in input-image coordinates.
    pub const fn grid(&self) -> MapGrid {
        self.grid
    }

    /// Underlying borrowed sample plane.
    pub const fn values(&self) -> PlaneView<'a> {
        self.values
    }

    /// Cue grid width in cells.
    pub const fn width(&self) -> u32 {
        self.values.width()
    }

    /// Cue grid height in cells.
    pub const fn height(&self) -> u32 {
        self.values.height()
    }

    /// Read raw native scalar value at cell `(cx, cy)` as `f64` without
    /// applying [`CueScale`] normalization. Returns `None` if out of bounds,
    /// multi-component, or bit-packed.
    pub fn raw_at(&self, cx: u32, cy: u32) -> Option<f64> {
        crate::maps::read_plane_sample_f64(self.values, cx, cy)
    }

    #[track_caller]
    pub(crate) fn prepare_scale_context(&self) -> MetricResult<CueScaleContext> {
        match self.spec.scale {
            CueScale::UnitInterval | CueScale::UnboundedEnergy => Ok(CueScaleContext::Direct),
            CueScale::ProbabilityMass => Ok(CueScaleContext::ProbabilityMass {
                frame_area: f64::from(self.grid.input_width())
                    * f64::from(self.grid.input_height()),
            }),
            CueScale::LogDensity => {
                // Pass 1: find maximum finite log-density across all active cells
                // (skipping out-of-frame letterbox padding bars where clipped area == 0).
                let mut v_max = f64::NEG_INFINITY;
                let mut active_area = 0u64;
                for cy in 0..self.height() {
                    for cx in 0..self.width() {
                        let area = self.grid.clipped_cell_area(cx, cy);
                        if area == 0 {
                            continue;
                        }
                        let raw = self.raw_at(cx, cy).ok_or_else(|| {
                            whereat::at(
                                MetricError::new(ErrorKind::InvalidInput)
                                    .with_message("unreadable cue cell"),
                            )
                        })?;
                        if !raw.is_finite() {
                            return fail(
                                MetricError::new(ErrorKind::InvalidInput)
                                    .with_message("non-finite log-density cue cell"),
                            );
                        }
                        if raw > v_max {
                            v_max = raw;
                        }
                        active_area = active_area.saturating_add(area);
                    }
                }
                if active_area == 0 {
                    return Ok(CueScaleContext::LogDensity {
                        v_max: 0.0,
                        inv_frame_mean: 0.0,
                    });
                }
                // Pass 2: compute area-weighted mean of max-shifted exp(v - v_max).
                let mut weighted_exp_sum = 0.0f64;
                for cy in 0..self.height() {
                    for cx in 0..self.width() {
                        let area = self.grid.clipped_cell_area(cx, cy);
                        if area == 0 {
                            continue;
                        }
                        let raw = self.raw_at(cx, cy).ok_or_else(|| {
                            whereat::at(
                                MetricError::new(ErrorKind::InvalidInput)
                                    .with_message("unreadable cue cell"),
                            )
                        })?;
                        let shifted = raw - v_max;
                        weighted_exp_sum += (area as f64) * exp_nonpositive(shifted);
                    }
                }
                let frame_mean = weighted_exp_sum / (active_area as f64);
                if !(frame_mean > 0.0 && frame_mean.is_finite()) {
                    return fail(
                        MetricError::new(ErrorKind::Degenerate)
                            .with_message("degenerate log-density cue"),
                    );
                }
                Ok(CueScaleContext::LogDensity {
                    v_max,
                    inv_frame_mean: 1.0 / frame_mean,
                })
            }
        }
    }

    #[track_caller]
    #[inline]
    pub(crate) fn normalized_cell_with_ctx(
        &self,
        cx: u32,
        cy: u32,
        ctx: &CueScaleContext,
    ) -> MetricResult<f64> {
        let raw = self.raw_at(cx, cy).ok_or_else(|| {
            whereat::at(
                MetricError::new(ErrorKind::InvalidInput).with_message("unreadable cue cell"),
            )
        })?;
        if !raw.is_finite() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("non-finite cue sample"),
            );
        }
        match *ctx {
            CueScaleContext::Direct => Ok(raw),
            CueScaleContext::ProbabilityMass { frame_area } => {
                if raw < 0.0 {
                    return fail(
                        MetricError::new(ErrorKind::InvalidInput)
                            .with_message("negative probability-mass cue sample"),
                    );
                }
                let clipped = self.grid.clipped_cell_area(cx, cy);
                if clipped == 0 {
                    return fail(
                        MetricError::new(ErrorKind::Degenerate)
                            .with_message("cue cell lies outside active input frame"),
                    );
                }
                let val = (frame_area / (clipped as f64)) * raw;
                if !val.is_finite() {
                    return fail(
                        MetricError::new(ErrorKind::InvalidInput)
                            .with_message("probability-mass cue overflow"),
                    );
                }
                Ok(val)
            }
            CueScaleContext::LogDensity {
                v_max,
                inv_frame_mean,
            } => {
                let val = exp_nonpositive(raw - v_max) * inv_frame_mean;
                if !val.is_finite() {
                    return fail(
                        MetricError::new(ErrorKind::InvalidInput)
                            .with_message("log-density cue overflow"),
                    );
                }
                Ok(val)
            }
        }
    }

    #[track_caller]
    pub(crate) fn visit_rect_with_ctx(
        &self,
        rect: PixelRect,
        ctx: &CueScaleContext,
        mut f: impl FnMut(u64, f64),
    ) -> MetricResult<u64> {
        if rect.width == 0 || rect.height == 0 {
            return fail(MetricError::new(ErrorKind::InvalidInput).with_message("empty cue rect"));
        }
        let rx1 = rect.x.checked_add(rect.width).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("cue rect overflow"))
        })?;
        let ry1 = rect.y.checked_add(rect.height).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("cue rect overflow"))
        })?;
        if rx1 > self.grid.input_width() || ry1 > self.grid.input_height() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("cue rect out of bounds"),
            );
        }

        let rx0 = i64::from(rect.x);
        let ry0 = i64::from(rect.y);
        let rx1_i = i64::from(rx1);
        let ry1_i = i64::from(ry1);
        let ox = self.grid.origin_x();
        let oy = self.grid.origin_y();
        let cw = i64::from(self.grid.cell_width());
        let ch = i64::from(self.grid.cell_height());
        if rx1_i <= ox || ry1_i <= oy {
            return Ok(0);
        }
        let cx_start = (rx0 - ox).div_euclid(cw).max(0);
        let cy_start = (ry0 - oy).div_euclid(ch).max(0);
        let cx_end = ((rx1_i - 1 - ox).div_euclid(cw) + 1)
            .max(0)
            .min(i64::from(self.width()));
        let cy_end = ((ry1_i - 1 - oy).div_euclid(ch) + 1)
            .max(0)
            .min(i64::from(self.height()));
        if cx_start >= cx_end || cy_start >= cy_end {
            return Ok(0);
        }

        let mut covered = 0u64;
        for cy in (cy_start as u32)..(cy_end as u32) {
            for cx in (cx_start as u32)..(cx_end as u32) {
                let (x0, y0, x1, y1) = self.grid.cell_bounds(cx, cy);
                let ox0 = x0.max(rx0);
                let ox1 = x1.min(rx1_i);
                let oy0 = y0.max(ry0);
                let oy1 = y1.min(ry1_i);
                if ox1 <= ox0 || oy1 <= oy0 {
                    continue;
                }
                let area = ((ox1 - ox0) as u64).saturating_mul((oy1 - oy0) as u64);
                let val = self.normalized_cell_with_ctx(cx, cy, ctx)?;
                f(area, val);
                covered = covered.saturating_add(area);
            }
        }
        Ok(covered)
    }

    /// Conservatively visit every cue cell intersecting `rect` (in input
    /// pixels), invoking `f(overlap_pixels, normalized_value)` without heap
    /// allocation, and return total covered pixel area.
    ///
    /// Normalization follows [`CueSpec::scale`]:
    /// - [`CueScale::UnitInterval`] and [`CueScale::UnboundedEnergy`]: intensive
    ///   cell values directly.
    /// - [`CueScale::ProbabilityMass`]: `(input_w * input_h) / clipped_cell_area * raw`
    ///   (resolution-invariant relative importance, mean `≈ 1.0`).
    /// - [`CueScale::LogDensity`]: two-pass max-shifted `exp(v - v_max)`
    ///   normalized by active-frame area-weighted mean (mean `= 1.0`).
    ///
    /// Returns [`ErrorKind::InvalidInput`] if `rect` is empty, overflows, lies
    /// outside the grid's input frame, or hits a non-finite sample (or negative
    /// sample under [`CueScale::ProbabilityMass`]).
    #[track_caller]
    pub fn visit_rect_values(&self, rect: PixelRect, f: impl FnMut(u64, f64)) -> MetricResult<u64> {
        // Validate rect before doing any O(frame) LogDensity pre-pass.
        if rect.width == 0 || rect.height == 0 {
            return fail(MetricError::new(ErrorKind::InvalidInput).with_message("empty cue rect"));
        }
        let rx1 = rect.x.checked_add(rect.width).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("cue rect overflow"))
        })?;
        let ry1 = rect.y.checked_add(rect.height).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("cue rect overflow"))
        })?;
        if rx1 > self.grid.input_width() || ry1 > self.grid.input_height() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("cue rect out of bounds"),
            );
        }
        let ctx = self.prepare_scale_context()?;
        self.visit_rect_with_ctx(rect, &ctx, f)
    }

    /// Conservative area-weighted mean normalized cue value over `rect`.
    ///
    /// Returns [`ErrorKind::Degenerate`] if no cue cells overlap `rect`.
    #[track_caller]
    pub fn mean_rect(&self, rect: PixelRect) -> MetricResult<f64> {
        let mut sum = 0.0f64;
        let covered = self.visit_rect_values(rect, |area, v| {
            sum += v * (area as f64);
        })?;
        if covered == 0 {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("cue does not cover requested rect"),
            );
        }
        Ok(sum / (covered as f64))
    }

    /// Maximum normalized cue value across all cells overlapping `rect`.
    ///
    /// Returns [`ErrorKind::Degenerate`] if no cue cells overlap `rect`.
    #[track_caller]
    pub fn max_rect(&self, rect: PixelRect) -> MetricResult<f64> {
        let mut peak = f64::NEG_INFINITY;
        let covered = self.visit_rect_values(rect, |_, v| {
            if v > peak {
                peak = v;
            }
        })?;
        if covered == 0 {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("cue does not cover requested rect"),
            );
        }
        Ok(peak)
    }
}

/// Semantic category of a detected bounding region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RegionKind {
    /// Human face (optionally carrying an eye/mouth landmark core box).
    Face,
    /// Human body / person.
    Person,
    /// Text line, word, or block (OCR / DBNet detection).
    Text,
    /// Primary foreground subject.
    Subject,
    /// Focal point / primary attention target.
    Focus,
    /// Animal / pet subject.
    Pet,
    /// Product / foreground object.
    Product,
    /// Domain-specific region label.
    Custom(&'static str),
}

impl RegionKind {
    /// Stable lowercase identifier for this region category.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::Person => "person",
            Self::Text => "text",
            Self::Subject => "subject",
            Self::Focus => "focus",
            Self::Pet => "pet",
            Self::Product => "product",
            Self::Custom(name) => name,
        }
    }
}

#[inline]
const fn clamp01_f32(v: f32) -> f32 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    }
}

#[inline]
const fn canonicalize_unit_bbox(b: [f32; 4]) -> [f32; 4] {
    let x1 = clamp01_f32(b[0]);
    let y1 = clamp01_f32(b[1]);
    let x2 = clamp01_f32(b[2]);
    let y2 = clamp01_f32(b[3]);
    let (ax1, ax2) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
    let (ay1, ay2) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
    [ax1, ay1, ax2, ay2]
}

/// Detected semantic region in top-left normalized `[0.0, 1.0]` image
/// coordinates (`[x1, y1, x2, y2]` with `x1 <= x2`, `y1 <= y2`).
///
/// May optionally carry a tighter `core_bbox` (for example an eye/mouth
/// landmark core inside a [`RegionKind::Face`] box).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SemanticRegion {
    kind: RegionKind,
    bbox: [f32; 4],
    core_bbox: Option<[f32; 4]>,
    confidence: f32,
}

impl SemanticRegion {
    /// Construct a region from top-left normalized `[0.0, 1.0]` coordinates
    /// `[x1, y1, x2, y2]` and confidence clamped to `[0.0, 1.0]`.
    pub const fn from_unit(kind: RegionKind, bbox: [f32; 4], confidence: f32) -> Self {
        Self {
            kind,
            bbox: canonicalize_unit_bbox(bbox),
            core_bbox: None,
            confidence: clamp01_f32(confidence),
        }
    }

    /// Construct a region from `[0.0, 100.0]` percentage coordinates
    /// `[x1, y1, x2, y2]` (for example `zensally` face boxes).
    pub const fn from_percent(kind: RegionKind, bbox_pct: [f32; 4], confidence: f32) -> Self {
        Self::from_unit(
            kind,
            [
                bbox_pct[0] * 0.01,
                bbox_pct[1] * 0.01,
                bbox_pct[2] * 0.01,
                bbox_pct[3] * 0.01,
            ],
            confidence,
        )
    }

    /// Construct a region from pixel coordinates `[x1, y1, x2, y2]` on an
    /// `img_w × img_h` frame. Returns `None` if either dimension is zero or any
    /// coordinate is non-finite.
    pub fn from_pixels(
        kind: RegionKind,
        bbox_px: [f32; 4],
        img_w: u32,
        img_h: u32,
        confidence: f32,
    ) -> Option<Self> {
        if img_w == 0
            || img_h == 0
            || !bbox_px[0].is_finite()
            || !bbox_px[1].is_finite()
            || !bbox_px[2].is_finite()
            || !bbox_px[3].is_finite()
        {
            return None;
        }
        let inv_w = 1.0 / f64::from(img_w);
        let inv_h = 1.0 / f64::from(img_h);
        Some(Self::from_unit(
            kind,
            [
                (f64::from(bbox_px[0]) * inv_w) as f32,
                (f64::from(bbox_px[1]) * inv_h) as f32,
                (f64::from(bbox_px[2]) * inv_w) as f32,
                (f64::from(bbox_px[3]) * inv_h) as f32,
            ],
            confidence,
        ))
    }

    /// Attach a tighter core box in normalized `[0.0, 1.0]` coordinates (for
    /// example an eye/mouth landmark core inside a face box).
    #[must_use]
    pub const fn with_core_unit(mut self, core_bbox: [f32; 4]) -> Self {
        self.core_bbox = Some(canonicalize_unit_bbox(core_bbox));
        self
    }

    /// Attach a tighter core box in `[0.0, 100.0]` percentage coordinates.
    #[must_use]
    pub const fn with_core_percent(mut self, core_bbox_pct: [f32; 4]) -> Self {
        self.core_bbox = Some(canonicalize_unit_bbox([
            core_bbox_pct[0] * 0.01,
            core_bbox_pct[1] * 0.01,
            core_bbox_pct[2] * 0.01,
            core_bbox_pct[3] * 0.01,
        ]));
        self
    }

    /// Semantic region category.
    pub const fn kind(&self) -> RegionKind {
        self.kind
    }

    /// Canonical top-left normalized `[x1, y1, x2, y2]` box in `[0.0, 1.0]`.
    pub const fn bbox(&self) -> [f32; 4] {
        self.bbox
    }

    /// Optional tighter core box in normalized `[0.0, 1.0]` coordinates.
    pub const fn core_bbox(&self) -> Option<[f32; 4]> {
        self.core_bbox
    }

    /// Detection confidence in `[0.0, 1.0]`.
    pub const fn confidence(&self) -> f32 {
        self.confidence
    }

    /// Convert [`Self::bbox`] into a conservative pixel rectangle on an
    /// `img_w × img_h` frame (`floor` on top-left, `ceil` on bottom-right,
    /// clamped to frame bounds). Returns `None` if the image or resulting
    /// rectangle is empty.
    pub fn to_pixel_rect(&self, img_w: u32, img_h: u32) -> Option<PixelRect> {
        if img_w == 0 || img_h == 0 {
            return None;
        }
        let w_f = f64::from(img_w);
        let h_f = f64::from(img_h);
        let x0 = ((f64::from(self.bbox[0]) * w_f) as u32).min(img_w);
        let y0 = ((f64::from(self.bbox[1]) * h_f) as u32).min(img_h);

        let rx1_f = f64::from(self.bbox[2]) * w_f;
        let rx1_trunc = rx1_f as u32;
        let x1 = if f64::from(rx1_trunc) < rx1_f {
            rx1_trunc.saturating_add(1)
        } else {
            rx1_trunc
        }
        .min(img_w);

        let ry1_f = f64::from(self.bbox[3]) * h_f;
        let ry1_trunc = ry1_f as u32;
        let y1 = if f64::from(ry1_trunc) < ry1_f {
            ry1_trunc.saturating_add(1)
        } else {
            ry1_trunc
        }
        .min(img_h);

        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(PixelRect::new(x0, y0, x1 - x0, y1 - y0))
    }
}

/// Output of a [`CueModel`] for one input frame: zero or more 2D spatial cue
/// planes plus optional [`SemanticRegion`] detections.
pub trait CueEvaluation {
    /// Borrow all emitted 2D spatial cue maps in deterministic order.
    fn cues(&self) -> impl Iterator<Item = CueView<'_>>;

    /// Visit emitted cues without allocating an erased iterator. Overrides must
    /// yield the exact same order and views as [`Self::cues`].
    fn visit_cues<'a>(&'a self, visitor: &mut dyn FnMut(CueView<'a>)) {
        self.cues().for_each(visitor);
    }

    /// Detected semantic regions (faces, subjects, text lines, etc.).
    fn regions(&self) -> &[SemanticRegion] {
        &[]
    }

    /// Look up the first cue matching `kind` without allocating.
    fn cue(&self, kind: CueKind) -> Option<CueView<'_>> {
        let mut found = None;
        self.visit_cues(&mut |c| {
            if found.is_none() && c.spec().kind() == kind {
                found = Some(c);
            }
        });
        found
    }

    /// Look up the first cue matching exact `key` without allocating.
    fn cue_by_key(&self, key: &str) -> Option<CueView<'_>> {
        let mut found = None;
        self.visit_cues(&mut |c| {
            if found.is_none() && c.spec().key() == key {
                found = Some(c);
            }
        });
        found
    }
}

/// Single-frame visual-importance / semantic cue extractor.
///
/// **Callers** should invoke [`analyze_cues`] rather than calling
/// [`Self::analyze`] directly so frame dimensions, orientation, minimum size,
/// pixel caps, cancellation, and returned cue descriptors are validated
/// automatically.
pub trait CueModel {
    /// Native cue evaluation output.
    type Output: CueEvaluation;

    /// Effective model identity and implementation provenance.
    fn id(&self) -> MetricId;

    /// Fixed cue descriptors emitted by this configuration, when known ahead of
    /// analysis. Empty means dynamic or undeclared.
    fn cue_specs(&self) -> &[CueSpec] {
        &[]
    }

    /// Minimum supported `(width, height)` in pixels, when fixed by this model.
    fn min_size(&self) -> Option<(u32, u32)> {
        None
    }

    /// Estimated working-memory bytes needed to analyze a `width × height`
    /// frame, or `None` if unknown.
    fn workspace_bytes(&self, _width: u32, _height: u32) -> Option<u64> {
        None
    }

    /// Pre-allocation resource plan for [`Self::analyze`].
    ///
    /// Default returns an unknown plan for [`crate::OperationKind::AnalyzeCues`].
    fn plan_cues(
        &self,
        _query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        Ok(crate::resource::ResourcePlan::unknown(
            crate::resource::OperationKind::AnalyzeCues,
        ))
    }

    /// Native single-frame analysis hook. Use [`analyze_cues`] for checked
    /// admission and output validation.
    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output>;
}

/// Thread-safe factory holding shared immutable model weights and spawning
/// independent per-worker [`CueModel`] instances.
pub trait PrepareCueModel: Send + Sync {
    /// Stateful per-worker cue model instance.
    type Instance: CueModel + Send;

    /// Effective model identity and implementation provenance.
    fn id(&self) -> MetricId;

    /// Fixed cue descriptors emitted by instances of this model, when known.
    fn cue_specs(&self) -> &[CueSpec] {
        &[]
    }

    /// Minimum supported `(width, height)` in pixels, when fixed by this model.
    fn min_size(&self) -> Option<(u32, u32)> {
        None
    }

    /// Estimated per-instance working-memory bytes for a `width × height`
    /// frame, or `None` if unknown.
    fn workspace_bytes(&self, _width: u32, _height: u32) -> Option<u64> {
        None
    }

    /// Pre-allocation resource plan for analyzing a frame with an instance of
    /// this model.
    fn plan_cues(
        &self,
        _query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        Ok(crate::resource::ResourcePlan::unknown(
            crate::resource::OperationKind::AnalyzeCues,
        ))
    }

    /// Create an independent per-worker instance sharing this model's weights.
    fn create_instance(&self) -> MetricResult<Self::Instance>;
}

#[track_caller]
fn validate_cues<E: CueEvaluation>(
    eval: &E,
    size: (u32, u32),
    opts: EvalOpts<'_>,
) -> MetricResult<()> {
    let mut bad_keys = false;
    let mut bad_geometry = false;
    eval.visit_cues(&mut |c| {
        let mut occurrences = 0usize;
        eval.visit_cues(&mut |t| {
            occurrences += usize::from(c.spec().key() == t.spec().key());
        });
        bad_keys |= c.spec().key().is_empty() || occurrences != 1;
        bad_geometry |= c.width() == 0
            || c.height() == 0
            || (c.grid().input_width(), c.grid().input_height()) != size;
    });
    if bad_keys {
        return fail(
            MetricError::new(ErrorKind::Internal).with_message("empty or duplicate cue key"),
        );
    }
    if bad_geometry {
        return fail(MetricError::new(ErrorKind::Internal).with_message("invalid native cue view"));
    }
    for region in eval.regions() {
        let b = region.bbox();
        let valid_bbox = |box4: [f32; 4]| {
            box4.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                && box4[0] <= box4[2]
                && box4[1] <= box4[3]
        };
        let valid_core = region.core_bbox().is_none_or(valid_bbox);
        let conf = region.confidence();
        if !valid_bbox(b) || !valid_core || !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
            return fail(
                MetricError::new(ErrorKind::Internal).with_message("invalid semantic region"),
            );
        }
    }
    opts.checkpoint()
}

/// Analyze a single `frame` with `model`, enforcing geometry, pending
/// orientation, pixel ceilings, minimum size, cancellation, and returned cue
/// invariants.
#[track_caller]
pub fn analyze_cues<M: CueModel + ?Sized>(
    model: &mut M,
    frame: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    crate::metric::operation(opts, "analyze cues", |opts| {
        crate::metric::admit(frame, opts)?;
        if let Some((min_w, min_h)) = model.min_size() {
            let (w, h) = frame.size();
            if w < min_w || h < min_h {
                return fail(MetricError::new(ErrorKind::TooSmall));
            }
        }
        let out = model.analyze(frame, opts).at()?;
        validate_cues(&out, frame.size(), opts)?;
        Ok(out)
    })
}

#[derive(Clone, Debug)]
struct OwnedCue {
    spec: CueSpec,
    grid: MapGrid,
    width: u32,
    height: u32,
    values: Vec<f32>,
}

/// Owned, `Send + Sync` carrier for precomputed spatial cues and semantic
/// regions.
///
/// Implements [`CueEvaluation`], [`CueModel`], and [`PrepareCueModel`] with
/// zero inference, making it the standard handoff carrier for external models
/// (for example Python/PyTorch via PyO3 or a sidecar worker) into Rust encoders
/// and [`crate::MapView::cue_weighted_mean_rect_density`].
#[derive(Clone, Debug)]
pub struct PrecomputedCues {
    input_width: u32,
    input_height: u32,
    cues: Vec<OwnedCue>,
    specs: Vec<CueSpec>,
    regions: Vec<SemanticRegion>,
}

impl PrecomputedCues {
    /// Create an empty precomputed cue carrier bound to an
    /// `input_w × input_h` frame.
    pub const fn new(input_w: u32, input_h: u32) -> Self {
        Self {
            input_width: input_w,
            input_height: input_h,
            cues: Vec::new(),
            specs: Vec::new(),
            regions: Vec::new(),
        }
    }

    /// Input frame dimensions `(width, height)` this carrier is bound to.
    pub const fn input_size(&self) -> (u32, u32) {
        (self.input_width, self.input_height)
    }

    /// Attach a tightly packed `width × height` single-channel `f32` cue map
    /// placed on `grid`.
    ///
    /// Validates non-empty unique keys, matching input frame geometry, exact
    /// sample length `width * height`, and finite values (plus non-negativity
    /// for [`CueScale::ProbabilityMass`]).
    #[track_caller]
    pub fn with_cue_f32(
        mut self,
        spec: CueSpec,
        width: u32,
        height: u32,
        grid: MapGrid,
        values: Vec<f32>,
    ) -> MetricResult<Self> {
        if spec.key().is_empty() {
            return fail(MetricError::new(ErrorKind::InvalidConfig).with_message("empty cue key"));
        }
        if self.specs.iter().any(|s| s.key() == spec.key()) {
            return fail(
                MetricError::new(ErrorKind::InvalidConfig).with_message("duplicate cue key"),
            );
        }
        if width == 0 || height == 0 {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("empty cue dimensions"),
            );
        }
        if (grid.input_width(), grid.input_height()) != (self.input_width, self.input_height) {
            return fail(
                MetricError::new(ErrorKind::DimensionMismatch)
                    .with_message("cue grid input size does not match carrier input size"),
            );
        }
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| {
                whereat::at(
                    MetricError::new(ErrorKind::InvalidInput)
                        .with_message("cue dimensions overflow"),
                )
            })?;
        if values.len() != expected_len {
            return fail(
                MetricError::new(ErrorKind::InvalidInput)
                    .with_message("cue sample buffer length does not match width * height"),
            );
        }
        for (idx, &v) in values.iter().enumerate() {
            let cx = (idx as u32) % width;
            let cy = (idx as u32) / width;
            if grid.clipped_cell_area(cx, cy) == 0 {
                continue;
            }
            if !v.is_finite() {
                return fail(
                    MetricError::new(ErrorKind::InvalidInput)
                        .with_message("non-finite active cue sample"),
                );
            }
            if spec.scale() == CueScale::ProbabilityMass && v < 0.0 {
                return fail(
                    MetricError::new(ErrorKind::InvalidInput)
                        .with_message("negative active probability-mass cue sample"),
                );
            }
        }
        self.specs.push(spec.clone());
        self.cues.push(OwnedCue {
            spec,
            grid,
            width,
            height,
            values,
        });
        Ok(self)
    }

    /// Replace the semantic regions carried alongside the spatial cues.
    #[must_use]
    pub fn with_regions(mut self, regions: Vec<SemanticRegion>) -> Self {
        self.regions = regions;
        self
    }

    fn estimated_bytes(&self) -> u64 {
        let cue_bytes: u64 = self
            .cues
            .iter()
            .map(|c| (c.values.len() as u64).saturating_mul(size_of::<f32>() as u64))
            .fold(0u64, u64::saturating_add);
        let region_bytes =
            (self.regions.len() as u64).saturating_mul(size_of::<SemanticRegion>() as u64);
        cue_bytes.saturating_add(region_bytes)
    }
}

impl CueEvaluation for PrecomputedCues {
    fn cues(&self) -> impl Iterator<Item = CueView<'_>> {
        self.cues.iter().map(|c| {
            CueView::from_f32(&c.spec, &c.values, c.width, c.height, c.grid)
                .expect("PrecomputedCues validated geometry at construction")
        })
    }

    fn regions(&self) -> &[SemanticRegion] {
        &self.regions
    }
}

impl CueModel for PrecomputedCues {
    type Output = Self;

    fn id(&self) -> MetricId {
        MetricId::new("precomputed_cues", implementation!(1))
    }

    fn cue_specs(&self) -> &[CueSpec] {
        &self.specs
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        (self.input_width > 0 && self.input_height > 0)
            .then_some((self.input_width, self.input_height))
    }

    fn workspace_bytes(&self, _width: u32, _height: u32) -> Option<u64> {
        Some(self.estimated_bytes())
    }

    fn plan_cues(
        &self,
        _query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        let bytes = self.estimated_bytes();
        Ok(
            crate::resource::ResourcePlan::modeled(crate::resource::OperationKind::AnalyzeCues)
                .with_retained(crate::resource::MemoryFootprint::host_only(
                    crate::resource::MemoryAmount::Exact(bytes),
                ))
                .with_output(crate::resource::MemoryFootprint::host_only(
                    crate::resource::MemoryAmount::Exact(bytes),
                )),
        )
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self> {
        opts.checkpoint()?;
        crate::frame::admit_orientation(frame)?;
        if frame.size() != (self.input_width, self.input_height) {
            return fail(
                MetricError::new(ErrorKind::DimensionMismatch)
                    .with_message("frame dimensions do not match precomputed cues"),
            );
        }
        Ok(self.clone())
    }
}

impl PrepareCueModel for PrecomputedCues {
    type Instance = Self;

    fn id(&self) -> MetricId {
        CueModel::id(self)
    }

    fn cue_specs(&self) -> &[CueSpec] {
        &self.specs
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        CueModel::min_size(self)
    }

    fn workspace_bytes(&self, width: u32, height: u32) -> Option<u64> {
        CueModel::workspace_bytes(self, width, height)
    }

    fn plan_cues(
        &self,
        query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        CueModel::plan_cues(self, query)
    }

    fn create_instance(&self) -> MetricResult<Self::Instance> {
        Ok(self.clone())
    }
}

trait NativeCueEvaluation {
    fn visit_cues<'a>(&'a self, visitor: &mut dyn FnMut(CueView<'a>));
    fn cues(&self) -> Box<dyn Iterator<Item = CueView<'_>> + '_>;
    fn regions(&self) -> &[SemanticRegion];
    fn as_any(&self) -> &dyn Any;
}

impl<T: CueEvaluation + 'static> NativeCueEvaluation for T {
    fn visit_cues<'a>(&'a self, visitor: &mut dyn FnMut(CueView<'a>)) {
        CueEvaluation::visit_cues(self, visitor);
    }

    fn cues(&self) -> Box<dyn Iterator<Item = CueView<'_>> + '_> {
        Box::new(CueEvaluation::cues(self))
    }

    fn regions(&self) -> &[SemanticRegion] {
        CueEvaluation::regions(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Type-erased [`CueEvaluation`] returned by [`ErasedCueModel`] and
/// [`DynCueModel`].
///
/// Implements [`CueEvaluation`] directly and supports downcasting back to the
/// concrete native output via [`Self::native`].
pub struct ErasedCueEvaluation {
    inner: Box<dyn NativeCueEvaluation>,
}

impl ErasedCueEvaluation {
    /// Erase a concrete [`CueEvaluation`], avoiding nested erasure envelopes.
    pub fn new<T: CueEvaluation + 'static>(native: T) -> Self {
        if TypeId::of::<T>() == TypeId::of::<Self>() {
            let native: Box<dyn Any> = Box::new(native);
            return match native.downcast::<Self>() {
                Ok(erased) => *erased,
                Err(_) => unreachable!("matching erased cue evaluation type"),
            };
        }
        Self {
            inner: Box::new(native),
        }
    }

    /// Borrow the original concrete cue evaluation, or `None` if `T` does not
    /// match.
    pub fn native<T: 'static>(&self) -> Option<&T> {
        self.inner.as_any().downcast_ref()
    }
}

impl CueEvaluation for ErasedCueEvaluation {
    fn visit_cues<'a>(&'a self, visitor: &mut dyn FnMut(CueView<'a>)) {
        self.inner.visit_cues(visitor);
    }

    fn cues(&self) -> impl Iterator<Item = CueView<'_>> {
        self.inner.cues()
    }

    fn regions(&self) -> &[SemanticRegion] {
        self.inner.regions()
    }
}

impl core::fmt::Debug for ErasedCueEvaluation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut cue_count = 0usize;
        self.inner.visit_cues(&mut |_| cue_count += 1);
        f.debug_struct("ErasedCueEvaluation")
            .field("cues", &cue_count)
            .field("regions", &self.inner.regions().len())
            .finish()
    }
}

/// Trait object for any [`CueModel`] whose output is erased to
/// [`ErasedCueEvaluation`]. Wrap concrete models with [`ErasedCueModel::new`].
pub type DynCueModel<'a> = dyn CueModel<Output = ErasedCueEvaluation> + 'a;

/// Wrapper that erases a concrete [`CueModel`]'s `Output` type to
/// [`ErasedCueEvaluation`] so heterogeneous cue models can be stored together
/// behind `Box<DynCueModel<'_>>`.
pub struct ErasedCueModel<M>(M);

impl<M> ErasedCueModel<M> {
    /// Wrap a concrete cue model for dynamic dispatch.
    pub const fn new(inner: M) -> Self {
        Self(inner)
    }

    /// Borrow the wrapped concrete cue model.
    pub const fn inner(&self) -> &M {
        &self.0
    }

    /// Recover the wrapped concrete cue model.
    pub fn into_inner(self) -> M {
        self.0
    }
}

impl<M: CueModel> CueModel for ErasedCueModel<M>
where
    M::Output: 'static,
{
    type Output = ErasedCueEvaluation;

    fn id(&self) -> MetricId {
        self.0.id()
    }

    fn cue_specs(&self) -> &[CueSpec] {
        self.0.cue_specs()
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        self.0.min_size()
    }

    fn workspace_bytes(&self, width: u32, height: u32) -> Option<u64> {
        self.0.workspace_bytes(width, height)
    }

    fn plan_cues(
        &self,
        query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        self.0.plan_cues(query)
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        self.0.analyze(frame, opts).map(ErasedCueEvaluation::new)
    }
}

impl<M: PrepareCueModel> PrepareCueModel for ErasedCueModel<M>
where
    <M::Instance as CueModel>::Output: 'static,
{
    type Instance = ErasedCueModel<M::Instance>;

    fn id(&self) -> MetricId {
        self.0.id()
    }

    fn cue_specs(&self) -> &[CueSpec] {
        self.0.cue_specs()
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        self.0.min_size()
    }

    fn workspace_bytes(&self, width: u32, height: u32) -> Option<u64> {
        self.0.workspace_bytes(width, height)
    }

    fn plan_cues(
        &self,
        query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        self.0.plan_cues(query)
    }

    fn create_instance(&self) -> MetricResult<Self::Instance> {
        self.0.create_instance().map(ErasedCueModel::new)
    }
}

impl<M: CueModel + ?Sized> CueModel for Box<M> {
    type Output = M::Output;

    fn id(&self) -> MetricId {
        (**self).id()
    }

    fn cue_specs(&self) -> &[CueSpec] {
        (**self).cue_specs()
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        (**self).min_size()
    }

    fn workspace_bytes(&self, width: u32, height: u32) -> Option<u64> {
        (**self).workspace_bytes(width, height)
    }

    fn plan_cues(
        &self,
        query: &crate::resource::ResourceQuery<'_>,
    ) -> MetricResult<crate::resource::ResourcePlan> {
        (**self).plan_cues(query)
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        (**self).analyze(frame, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_nonpositive_matches_reference_values() {
        let cases: &[(f64, f64)] = &[
            (0.0, 1.0),
            (-0.5, 0.606_530_659_712_633_4),
            (-1.0, 0.367_879_441_171_442_33),
            (-2.5, 0.082_084_998_623_898_8),
            (-10.0, 4.539_992_976_248_485e-5),
            (-50.0, 1.928_749_847_963_917_8e-22),
            (-300.0, 5.148_200_222_412_013e-131),
            (-700.0, 9.859_676_543_759_77e-305),
            (-745.0, 5e-324),
            (-750.0, 0.0),
            (-10_000.0, 0.0),
        ];
        for &(x, want) in cases {
            let got = exp_nonpositive(x);
            if want == 0.0 {
                assert_eq!(got, 0.0, "x={x}");
            } else if x <= -740.0 {
                // Subnormal ULPs are coarse (~5e-324); verify same order and non-zero.
                assert!(
                    got > 0.0 && (got - want).abs() <= 1e-323,
                    "x={x}, got={got:e}"
                );
            } else {
                let rel = (got - want).abs() / want;
                assert!(
                    rel < 1e-14,
                    "exp_nonpositive({x}) = {got:e} vs ref {want:e} (rel={rel:e})"
                );
            }
        }
    }

    #[test]
    fn precomputed_cues_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PrecomputedCues>();
        assert_send_sync::<CueSpec>();
        assert_send_sync::<SemanticRegion>();
    }
}
