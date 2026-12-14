//! Single cohesive conversion policy (`ConvertPolicy`) governing depth, alpha,
//! gamut, signal range, HDR white anchor, HLG rendering, tone mapping, CMS, and SIMD.

use alloc::sync::Arc;
use zenpixels::{Color, DiffuseWhite, HlgRendering, Nits, SampleClaims};

use crate::accelerators::Accelerators;
use crate::cms::{CmsBackend, CmsChoice, ColorServices};
use crate::tonemap::ToneMapper;

/// Policy when destination has lower numeric precision than source (e.g. `F32 → U8`, `U16 → U8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DepthPolicy {
    /// Refuse any precision reduction (`ConvertError::DepthReductionForbidden`).
    Forbid,
    /// Round to nearest integer (`floor(v * max + 0.5)`). Default for display/lossy output.
    #[default]
    Round,
    /// Truncate toward zero (`floor(v * max)` / high-byte drop for `U16 → U8`).
    Truncate,
    /// Ordered 4×4 Bayer dithering before quantization (reduces banding in 8-bit gradients).
    OrderedDither,
}

/// Policy when destination drops an alpha channel (`RGBA → RGB`, `GrayA → Gray`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum AlphaPolicy {
    /// Refuse dropping any alpha channel unless destination also carries alpha (`ConvertError::AlphaLossForbidden`).
    #[default]
    Forbid,
    /// Allow dropping alpha only when proven opaque (`AlphaMode::Opaque` or `SampleClaims::exact.all_opaque`).
    DiscardIfOpaque,
    /// Unconditionally drop the alpha channel without compositing.
    DiscardUnchecked,
    /// Composite transparent pixels over an explicit linear-light matte [`Color`] before dropping alpha.
    CompositeOnto(Color),
}

/// Policy when converting from a wider gamut or HDR range into a narrower or bounded destination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GamutPolicy {
    /// Refuse any gamut narrowing or out-of-range clipping (`ConvertError::GamutLossForbidden`).
    Forbid,
    /// Preserve extended `< 0.0` and `> 1.0` values on floating-point targets (odd-symmetric transfer curves).
    PreserveExtended,
    /// Hard-clamp out-of-gamut channels to `[0.0, 1.0]`.
    #[default]
    Clip,
    /// Smooth OKLch chroma roll-off preserving hue and lightness (requires `oklab` feature).
    SoftCompress,
}

/// Policy when source and destination disagree on [`SignalRange`](zenpixels::SignalRange) (`Full ↔ Narrow`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RangePolicy {
    /// Refuse silent Full↔Narrow range conversion (`ConvertError::RangeConversionForbidden`).
    Forbid,
    /// Explicitly expand narrow studio swing (`16..=235` / `4096..=60160`) ↔ full swing (`0..=255` / `0..=65535`).
    #[default]
    Convert,
}

/// Luminance weights used when converting `RGB → Gray`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum LumaCoefficients {
    /// Derive linear luminance weights from the source RGB primaries (`Bt709`, `DisplayP3`, `Bt2020`, `AdobeRgb`).
    #[default]
    FromSourcePrimaries,
    /// ITU-R BT.709 (`0.2126, 0.7152, 0.0722`).
    Bt709,
    /// ITU-R BT.601 (`0.299, 0.587, 0.114`).
    Bt601,
    /// ITU-R BT.2020 (`0.2627, 0.6780, 0.0593`).
    Bt2020,
    /// Custom linear luminance weights `[Yr, Yg, Yb]`.
    Custom([f32; 3]),
}

/// Domain in which `RGB → Gray` luminance weights are evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LumaDomain {
    /// Evaluate luma weights directly on transfer-encoded RGB samples (`Y' = w_r·R' + w_g·G' + w_b·B'`).
    ///
    /// Matches the JPEG/video Y' convention and `zenpixels 0.2` defaults, preserves
    /// neutral gray (`R' = G' = B' → Y' = R'`) bit-for-bit, and enables SIMD integer
    /// `U8` fast paths.
    #[default]
    Encoded,
    /// Linearize RGB via the source EOTF, compute physical luminance (`Y = w_r·R + w_g·G + w_b·B`),
    /// then apply the destination OETF.
    LinearLight,
}

/// Cohesive conversion policy controlling precision, alpha, gamut, signal range,
/// HDR anchors, tone mapping, CMS fallback, and SIMD acceleration.
///
/// ## Preset Defaults
///
/// | Field | `lossless()` / `default()` | `working_linear()` | `codec_fit()` | `canvas_render()` | `permissive()` | `display_sdr(white, peak)` |
/// |---|---|---|---|---|---|---|
/// | `depth` | `Forbid` | `Round` | `Round` | `Round` | `Round` | `Round` |
/// | `alpha` | `Forbid` | `DiscardIfOpaque` | `DiscardIfOpaque` | `CompositeOnto(BLACK)` | `DiscardUnchecked` | `CompositeOnto(BLACK)` |
/// | `gamut` | `PreserveExtended` | `PreserveExtended` | `Clip` | `Clip` | `Clip` | `Clip` |
/// | `range` | `Forbid` | `Convert` | `Convert` | `Convert` | `Convert` | `Convert` |
/// | `diffuse_white` | `None` | `Some(BT2408)` | `Some(BT2408)` | `Some(BT2408)` | `None` | `Some(white)` |
/// | `hlg_rendering` | `None` | `None` | `Some(REFERENCE_1000_NIT)` | `Some(REFERENCE_1000_NIT)` | `None` | `Some(REFERENCE_1000_NIT)` |
/// | `tone_map_hdr_to_sdr` | `false` | `false` | `false` | `false` | `false` | `true` |
/// | `allow_icc_substitution` | `false` | `true` | `true` | `true` | `true` | `true` |
/// | `allow_approximate` | `false` | `false` | `false` | `false` | `false` | `false` |
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ConvertPolicy {
    /// Depth/quantization behavior.
    pub(crate) depth: DepthPolicy,
    /// Alpha removal / compositing behavior.
    pub(crate) alpha: AlphaPolicy,
    /// Gamut narrowing / extended-range behavior.
    pub(crate) gamut: GamutPolicy,
    /// Explicit Full ↔ Narrow range conversion policy.
    pub(crate) range: RangePolicy,
    /// RGB → Gray luma weights.
    pub(crate) luma: LumaCoefficients,
    /// Domain in which `RGB → Gray` weights are evaluated (`Encoded` Y' default vs `LinearLight` Y).
    pub(crate) luma_domain: LumaDomain,
    /// Relative-linear `1.0` diffuse white anchor (required when crossing PQ ↔ relative light unless carried on `ColorSpace`).
    pub(crate) diffuse_white: Option<DiffuseWhite>,
    /// Target SDR peak luminance in cd/m² for HDR → SDR tone mapping (default `100.0` cd/m²).
    pub(crate) sdr_peak: Nits,
    /// Explicit HLG display rendering override when source/dest carries `HlgMode::Scene`.
    pub(crate) hlg_rendering: Option<HlgRendering>,
    /// Optional custom HDR → SDR tone mapper (defaults to built-in `Bt2446A` when `bt2446a` feature is enabled).
    pub(crate) tone_mapper: Option<Arc<dyn ToneMapper>>,
    /// Optional CMS backend for arbitrary `ColorSpace::Icc` or `ColorSpace::Cmyk` transforms.
    pub(crate) cms: Option<Arc<dyn CmsBackend>>,
    /// Optional hermetic accelerator table override (when `None`, consults the process registry / `fast` feature default).
    pub(crate) accelerators: Option<Accelerators>,
    /// Caller-asserted source sample facts (merged with buffer facts in `PixelPlan`).
    pub(crate) source_claims: SampleClaims,
    /// Whether to apply tone mapping when converting HDR → SDR (`true` in `display_sdr()`, `false` in `lossless()`/`working_linear()`).
    pub(crate) tone_map_hdr_to_sdr: bool,
    /// Whether recognized matrix+TRC ICC profiles may substitute directly into native math
    /// (for non-absolute intents) instead of requiring a CMS backend.
    ///
    /// Default is `true` in `permissive()`/`working_linear()`/`display_sdr()`, and `false` in `lossless()`.
    pub(crate) allow_icc_substitution: bool,
    /// Whether opt-in fast fixed-point approximations (max error <= 1 LSB vs exact float,
    /// e.g. Q13/Q14 integer LUT U8 sRGB-matrix fast path) may be selected.
    ///
    /// Default is `false` (exact 0-bit parity with the float strip pipeline).
    pub(crate) allow_approximate: bool,
}

impl Default for ConvertPolicy {
    /// Defaults to [`ConvertPolicy::lossless`] so callers never silently discard alpha,
    /// narrow bit depth, clip gamut, or rescale signal range without opting in.
    ///
    /// Use [`ConvertPolicy::permissive`], [`ConvertPolicy::working_linear`], or
    /// [`ConvertPolicy::display_sdr`] when lossy conversion is desired.
    fn default() -> Self {
        Self::lossless()
    }
}

impl ConvertPolicy {
    /// Strict lossless-permission policy: forbids depth reduction, alpha loss, gamut clipping,
    /// RGB→Gray chroma loss (unless proven grayscale), and range scaling.
    ///
    /// Allows lossless widening (`U8 → U16 → F32`), channel reordering (`RGB ↔ BGR`),
    /// adding opaque alpha, and floating-point extended-gamut preservation. Note that
    /// `lossless()` describes **loss-permission settings** rather than mathematical
    /// invertibility of arbitrary floating-point color transforms.
    #[must_use]
    pub fn lossless() -> Self {
        Self {
            depth: DepthPolicy::Forbid,
            alpha: AlphaPolicy::Forbid,
            gamut: GamutPolicy::PreserveExtended,
            range: RangePolicy::Forbid,
            luma: LumaCoefficients::FromSourcePrimaries,
            luma_domain: LumaDomain::Encoded,
            diffuse_white: None,
            sdr_peak: Nits::new_positive_or_panic(100.0),
            hlg_rendering: None,
            tone_mapper: None,
            cms: None,
            accelerators: None,
            source_claims: SampleClaims::NONE,
            tone_map_hdr_to_sdr: false,
            allow_icc_substitution: false,
            allow_approximate: false,
        }
    }

    /// Linear-light working-space policy: preserves extended values, defaults diffuse white
    /// to ITU-R BT.2408 (`203 cd/m²`, override via `.with_diffuse_white(...)`), and disables tone mapping.
    ///
    /// Use [`ConvertPolicy::permissive`] or [`ConvertPolicy::lossless`] when unanchored
    /// PQ ↔ relative routes must fail with [`ConvertError::MissingHdrAnchor`](crate::ConvertError::MissingHdrAnchor)
    /// unless a diffuse white is explicitly provided.
    #[inline]
    #[must_use]
    pub fn working_linear() -> Self {
        Self {
            depth: DepthPolicy::Round,
            alpha: AlphaPolicy::DiscardIfOpaque,
            gamut: GamutPolicy::PreserveExtended,
            range: RangePolicy::Convert,
            luma: LumaCoefficients::FromSourcePrimaries,
            luma_domain: LumaDomain::Encoded,
            diffuse_white: Some(DiffuseWhite::BT2408),
            sdr_peak: Nits::new_positive_or_panic(100.0),
            hlg_rendering: None,
            tone_mapper: None,
            cms: None,
            accelerators: None,
            source_claims: SampleClaims::NONE,
            tone_map_hdr_to_sdr: false,
            allow_icc_substitution: true,
            allow_approximate: false,
        }
    }

    /// Display-referred SDR output policy: enables HDR → SDR tone mapping, rounds depth, converts narrow range, and clips/compresses gamut.
    #[must_use]
    pub fn display_sdr(white: DiffuseWhite, sdr_peak: Nits) -> Self {
        Self {
            depth: DepthPolicy::Round,
            alpha: AlphaPolicy::CompositeOnto(Color::BLACK),
            gamut: GamutPolicy::Clip,
            range: RangePolicy::Convert,
            luma: LumaCoefficients::FromSourcePrimaries,
            luma_domain: LumaDomain::Encoded,
            diffuse_white: Some(white),
            sdr_peak,
            hlg_rendering: Some(HlgRendering::REFERENCE_1000_NIT),
            tone_mapper: None,
            cms: None,
            accelerators: None,
            source_claims: SampleClaims::NONE,
            tone_map_hdr_to_sdr: true,
            allow_icc_substitution: true,
            allow_approximate: false,
        }
    }

    /// Zero-argument display-referred SDR policy anchored at ITU-R BT.2408 (`203 cd/m²` diffuse white and SDR peak).
    ///
    /// Equivalent to `ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive_or_panic(203.0))`.
    #[inline]
    #[must_use]
    pub fn display_sdr_bt2408() -> Self {
        Self::display_sdr(DiffuseWhite::BT2408, Nits::new_positive_or_panic(203.0))
    }

    /// Pragmatic codec and pipeline pixel-adaptation policy.
    ///
    /// Rounds depth reductions, expands/compresses narrow studio range, allows dropping
    /// unused padding (`Rgbx`/`Bgrx`) and proven-opaque alpha (`AlphaMode::Opaque` or
    /// `SampleClaims::all_opaque`) while refusing silent destruction of live non-opaque
    /// transparency, anchors PQ ↔ relative routes at BT.2408 (`203 cd/m²`), provides
    /// reference 1000-nit HLG rendering, and enables matrix+TRC ICC substitution (which
    /// `.with_color_services(&ColorServices::strict_no_icc())` clears cleanly).
    ///
    /// Leaves `tone_map_hdr_to_sdr = false` so behavior is feature-independent; chain
    /// `.with_tone_mapping(true)` or `.with_tone_mapper(...)` when tone mapping is desired.
    #[must_use]
    pub fn codec_fit() -> Self {
        Self {
            depth: DepthPolicy::Round,
            alpha: AlphaPolicy::DiscardIfOpaque,
            gamut: GamutPolicy::Clip,
            range: RangePolicy::Convert,
            luma: LumaCoefficients::FromSourcePrimaries,
            luma_domain: LumaDomain::Encoded,
            diffuse_white: Some(DiffuseWhite::BT2408),
            sdr_peak: Nits::new_positive_or_panic(203.0),
            hlg_rendering: Some(HlgRendering::REFERENCE_1000_NIT),
            tone_mapper: None,
            cms: None,
            accelerators: None,
            source_claims: SampleClaims::NONE,
            tone_map_hdr_to_sdr: false,
            allow_icc_substitution: true,
            allow_approximate: false,
        }
    }

    /// Pragmatic display/canvas presentation policy.
    ///
    /// Identical to [`ConvertPolicy::codec_fit`], except that dropping live alpha onto an
    /// opaque canvas (`RGBA → RGB`, `GrayA → Gray`) composites cleanly over linear black
    /// (`AlphaPolicy::CompositeOnto(Color::BLACK)`) rather than refusing or leaking
    /// uncomposited transparent RGB values. When the destination retains alpha (e.g.
    /// `RGBA8_SRGB`), the matte setting is a zero-cost no-op.
    #[inline]
    #[must_use]
    pub fn canvas_render() -> Self {
        Self::codec_fit().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK))
    }

    /// Permissive general-purpose policy (rounds depth, clips gamut, converts narrow range, discards alpha unchecked unless configured).
    #[must_use]
    pub fn permissive() -> Self {
        Self {
            depth: DepthPolicy::Round,
            alpha: AlphaPolicy::DiscardUnchecked,
            gamut: GamutPolicy::Clip,
            range: RangePolicy::Convert,
            luma: LumaCoefficients::FromSourcePrimaries,
            luma_domain: LumaDomain::Encoded,
            diffuse_white: None,
            sdr_peak: Nits::new_positive_or_panic(100.0),
            hlg_rendering: None,
            tone_mapper: None,
            cms: None,
            accelerators: None,
            source_claims: SampleClaims::NONE,
            tone_map_hdr_to_sdr: false,
            allow_icc_substitution: true,
            allow_approximate: false,
        }
    }

    /// Set depth reduction policy (`Forbid`, `Round`, `Truncate`, `OrderedDither`).
    #[inline]
    #[must_use]
    pub fn with_depth(mut self, depth: DepthPolicy) -> Self {
        self.depth = depth;
        self
    }

    /// Set alpha removal/compositing policy.
    #[inline]
    #[must_use]
    pub fn with_alpha(mut self, alpha: AlphaPolicy) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set gamut narrowing / extended-range policy.
    #[inline]
    #[must_use]
    pub fn with_gamut(mut self, gamut: GamutPolicy) -> Self {
        self.gamut = gamut;
        self
    }

    /// Set explicit Full ↔ Narrow signal range conversion policy.
    #[inline]
    #[must_use]
    pub fn with_range(mut self, range: RangePolicy) -> Self {
        self.range = range;
        self
    }

    /// Set RGB → Gray luminance weights.
    #[inline]
    #[must_use]
    pub fn with_luma(mut self, luma: LumaCoefficients) -> Self {
        self.luma = luma;
        self
    }

    /// Set RGB → Gray evaluation domain ([`LumaDomain::Encoded`] Y' default vs [`LumaDomain::LinearLight`] Y).
    #[inline]
    #[must_use]
    pub fn with_luma_domain(mut self, domain: LumaDomain) -> Self {
        self.luma_domain = domain;
        self
    }

    /// Set relative-linear `1.0` diffuse white anchor (e.g. `DiffuseWhite::BT2408` = 203 nits).
    #[inline]
    #[must_use]
    pub fn with_diffuse_white(mut self, white: DiffuseWhite) -> Self {
        self.diffuse_white = Some(white);
        self
    }

    /// Set target SDR peak luminance in cd/m² for HDR → SDR tone mapping.
    #[inline]
    #[must_use]
    pub fn with_sdr_peak(mut self, peak: Nits) -> Self {
        self.sdr_peak = peak;
        self
    }

    /// Set explicit BT.2100-3 HLG display rendering conditions.
    ///
    /// Applies the ITU-R BT.2100-3 Table 5 OOTF (or inverse OOTF) when converting
    /// scene-referred HLG (`Transfer::Hlg(HlgMode::Scene)`) across linear, SDR, or PQ.
    /// Supports both full-range and narrow-range (>= 8-bit) D65 RGB primaries
    /// (`BT.2020`, `DisplayP3`, `Bt709`, `AdobeRgb`, and other D65 primaries;
    /// narrow ↔ full still respects [`RangePolicy`]). Refuses `Gray`, `Unknown`, `Xyz`,
    /// and non-D65 white-point primaries.
    #[inline]
    #[must_use]
    pub fn with_hlg_rendering(mut self, rendering: HlgRendering) -> Self {
        self.hlg_rendering = Some(rendering);
        self
    }

    /// Enable or disable HDR → SDR tone mapping.
    #[inline]
    #[must_use]
    pub fn with_tone_mapping(mut self, enable: bool) -> Self {
        self.tone_map_hdr_to_sdr = enable;
        self
    }

    /// Attach a custom [`ToneMapper`] and enable HDR → SDR tone mapping.
    #[inline]
    #[must_use]
    pub fn with_tone_mapper(mut self, mapper: Arc<dyn ToneMapper>) -> Self {
        self.tone_mapper = Some(mapper);
        self.tone_map_hdr_to_sdr = true;
        self
    }

    /// Attach a [`CmsBackend`] for arbitrary ICC profiles and CMYK conversions.
    #[inline]
    #[must_use]
    pub fn with_cms(mut self, cms: Arc<dyn CmsBackend>) -> Self {
        self.cms = Some(cms);
        self
    }

    /// Apply a shared [`ColorServices`] bundle to this policy.
    ///
    /// - [`CmsChoice::Inherit`]: leaves `cms` and `allow_icc_substitution` unchanged.
    /// - [`CmsChoice::StrictNoIcc`]: clears `cms` and sets `allow_icc_substitution = false`,
    ///   permitting validated same-profile ICC carriage and known-space math while refusing
    ///   both CMS evaluation and inferred matrix+TRC ICC substitution.
    /// - [`CmsChoice::Use`]: installs the binding's [`CmsBackend`].
    /// - `services.tone_mapper`: attaches the tone mapper if present without altering
    ///   `tone_map_hdr_to_sdr`.
    ///
    /// Apply `with_color_services` last when composing a policy: subsequent calls to
    /// [`with_cms`](Self::with_cms) or [`with_icc_substitution`](Self::with_icc_substitution)
    /// overwrite the fields set here.
    #[inline]
    #[must_use]
    pub fn with_color_services(mut self, services: &ColorServices) -> Self {
        match &services.cms {
            CmsChoice::Inherit => {}
            CmsChoice::StrictNoIcc => {
                self.cms = None;
                self.allow_icc_substitution = false;
            }
            CmsChoice::Use(binding) => {
                self.cms = Some(Arc::clone(binding.backend()));
            }
        }
        if let Some(mapper) = &services.tone_mapper {
            self.tone_mapper = Some(Arc::clone(mapper));
        }
        self
    }

    /// Override the SIMD accelerator table hermetically for plans built with this policy.
    #[inline]
    #[must_use]
    pub fn with_accelerators(mut self, accel: Accelerators) -> Self {
        self.accelerators = Some(accel);
        self
    }

    /// Supply proven source [`SampleClaims`] for row-level plans without buffer headers
    /// (merged with runtime buffer facts in [`PixelPlan`](crate::PixelPlan)).
    #[inline]
    #[must_use]
    pub fn with_source_claims(mut self, facts: SampleClaims) -> Self {
        self.source_claims = facts;
        self
    }

    /// Control whether recognized matrix+TRC ICC profiles may substitute into native math.
    #[inline]
    #[must_use]
    pub fn with_icc_substitution(mut self, allow: bool) -> Self {
        self.allow_icc_substitution = allow;
        self
    }

    /// Control whether fast fixed-point approximations (max error <= 1 LSB vs exact float)
    /// may be used on supported U8 color-matrix routes (default `false`).
    #[inline]
    #[must_use]
    pub fn with_approximate(mut self, allow: bool) -> Self {
        self.allow_approximate = allow;
        self
    }

    /// Configured depth/quantization policy.
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> DepthPolicy {
        self.depth
    }

    /// Configured alpha removal / compositing policy.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> AlphaPolicy {
        self.alpha
    }

    /// Configured gamut narrowing / extended-range policy.
    #[inline]
    #[must_use]
    pub const fn gamut(&self) -> GamutPolicy {
        self.gamut
    }

    /// Configured Full ↔ Narrow range conversion policy.
    #[inline]
    #[must_use]
    pub const fn range(&self) -> RangePolicy {
        self.range
    }

    /// Configured RGB → Gray luma coefficients.
    #[inline]
    #[must_use]
    pub const fn luma(&self) -> LumaCoefficients {
        self.luma
    }

    /// Configured domain in which RGB → Gray luma weights are evaluated.
    #[inline]
    #[must_use]
    pub const fn luma_domain(&self) -> LumaDomain {
        self.luma_domain
    }

    /// Configured relative-linear `1.0` diffuse white anchor, if any.
    #[inline]
    #[must_use]
    pub const fn diffuse_white(&self) -> Option<DiffuseWhite> {
        self.diffuse_white
    }

    /// Configured target SDR peak luminance in cd/m².
    #[inline]
    #[must_use]
    pub const fn sdr_peak(&self) -> Nits {
        self.sdr_peak
    }

    /// Configured HLG display rendering override, if any.
    #[inline]
    #[must_use]
    pub const fn hlg_rendering(&self) -> Option<HlgRendering> {
        self.hlg_rendering
    }

    /// Attached custom HDR → SDR tone mapper, if any.
    #[inline]
    #[must_use]
    pub fn tone_mapper(&self) -> Option<&Arc<dyn ToneMapper>> {
        self.tone_mapper.as_ref()
    }

    /// Attached CMS backend, if any.
    #[inline]
    #[must_use]
    pub fn cms(&self) -> Option<&Arc<dyn CmsBackend>> {
        self.cms.as_ref()
    }

    /// Attached hermetic accelerator override, if any.
    #[inline]
    #[must_use]
    pub const fn accelerators(&self) -> Option<Accelerators> {
        self.accelerators
    }

    /// Caller-asserted source sample claims.
    #[inline]
    #[must_use]
    pub const fn source_claims(&self) -> SampleClaims {
        self.source_claims
    }

    /// Whether HDR → SDR tone mapping is enabled.
    #[inline]
    #[must_use]
    pub const fn tone_map_hdr_to_sdr(&self) -> bool {
        self.tone_map_hdr_to_sdr
    }

    /// Whether recognized matrix+TRC ICC profiles may substitute into native math.
    #[inline]
    #[must_use]
    pub const fn allow_icc_substitution(&self) -> bool {
        self.allow_icc_substitution
    }

    /// Whether opt-in fast fixed-point approximations may be selected.
    #[inline]
    #[must_use]
    pub const fn allow_approximate(&self) -> bool {
        self.allow_approximate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConvertError, PixelPlan, RowPlan};
    use zenpixels::{
        AlphaMode, ColorSpace, PixelBuf, PixelFormat, Primaries, SampleLayout, SignalRange,
        Transfer,
    };

    #[test]
    fn codec_fit_handles_narrow_range_padding_and_opaque_alpha() {
        let policy = ConvertPolicy::codec_fit();

        // Narrow -> Full succeeds.
        let narrow_rgb8 = PixelFormat::new(
            SampleLayout::RGB8,
            ColorSpace::rgb(
                Primaries::Bt709,
                Transfer::Srgb,
                SignalRange::Narrow,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        assert!(RowPlan::build(&narrow_rgb8, &PixelFormat::RGB8_SRGB, &policy, None).is_ok());

        // Rgbx padding -> Rgb succeeds.
        assert!(
            RowPlan::build(
                &PixelFormat::RGBX8_SRGB,
                &PixelFormat::RGB8_SRGB,
                &policy,
                None
            )
            .is_ok()
        );

        // AlphaMode::Opaque -> RGB succeeds.
        let rgba_opaque = PixelFormat::new(
            SampleLayout::RGBA8,
            ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
        )
        .unwrap();
        assert!(RowPlan::build(&rgba_opaque, &PixelFormat::RGB8_SRGB, &policy, None).is_ok());

        // Straight RGBA with unproven alpha -> RGB is refused.
        let err = RowPlan::build(
            &PixelFormat::RGBA8_SRGB,
            &PixelFormat::RGB8_SRGB,
            &policy,
            None,
        )
        .unwrap_err();
        assert_eq!(*err.error(), ConvertError::AlphaLossForbidden);

        // Straight RGBA with proven all_opaque claim -> RGB succeeds.
        let mut opaque_claims = SampleClaims::NONE;
        opaque_claims.all_opaque = true;
        let proven_policy = policy.clone().with_source_claims(opaque_claims);
        assert!(
            RowPlan::build(
                &PixelFormat::RGBA8_SRGB,
                &PixelFormat::RGB8_SRGB,
                &proven_policy,
                None
            )
            .is_ok()
        );
    }

    #[cfg(feature = "hdr-transfers")]
    #[test]
    fn codec_fit_anchors_pq_and_hlg_routes() {
        let policy = ConvertPolicy::codec_fit();
        assert!(
            RowPlan::build(
                &PixelFormat::RGB16_BT2100_PQ,
                &PixelFormat::RGB8_SRGB,
                &policy,
                None
            )
            .is_ok()
        );
        assert!(
            RowPlan::build(
                &PixelFormat::RGB16_BT2100_HLG_SCENE,
                &PixelFormat::RGB8_SRGB,
                &policy,
                None
            )
            .is_ok()
        );
    }

    #[test]
    fn codec_fit_strict_no_icc_clears_substitution() {
        let strict =
            ConvertPolicy::codec_fit().with_color_services(&ColorServices::strict_no_icc());
        assert!(!strict.allow_icc_substitution);
        assert!(strict.cms.is_none());
    }

    #[test]
    fn canvas_render_composites_live_alpha_over_black_and_preserves_identity() {
        let policy = ConvertPolicy::canvas_render();
        let identity = RowPlan::build(
            &PixelFormat::RGBA8_SRGB,
            &PixelFormat::RGBA8_SRGB,
            &policy,
            None,
        )
        .unwrap();
        assert!(identity.is_identity());

        // Semi-transparent red over black should darken cleanly rather than leaving raw 255.
        let src =
            PixelBuf::from_bytes(vec![255, 0, 0, 128], 1, 1, PixelFormat::RGBA8_SRGB).unwrap();
        let out = PixelPlan::convert(&src.as_view(), &PixelFormat::RGB8_SRGB, &policy).unwrap();
        let px = out.row(0);
        assert!(
            px[0] > 100 && px[0] < 220,
            "expected composited red, got {px:?}"
        );
        assert_eq!(px[1], 0);
        assert_eq!(px[2], 0);
    }

    #[test]
    fn display_sdr_bt2408_matches_bt2408_anchors() {
        let p = ConvertPolicy::display_sdr_bt2408();
        assert_eq!(p.diffuse_white, Some(DiffuseWhite::BT2408));
        assert!((p.sdr_peak.nits() - 203.0).abs() < 1e-4);
        assert!(p.tone_map_hdr_to_sdr);
    }
}
