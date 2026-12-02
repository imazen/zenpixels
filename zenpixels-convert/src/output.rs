//! Atomic encode-ready output planning: converted pixels + matching CICP / ICC metadata.
//!
//! [`OutputPlan`] bundles pixel conversion with container color signaling so an
//! encoder can never accidentally write sRGB pixels alongside a stale Display P3
//! ICC profile. On identity (`src == dst`), [`OutputPlan::execute_buf`] reuses
//! the caller's [`PixelBuf`] **zero-copy**!

use alloc::borrow::Cow;
use alloc::sync::Arc;
use how_far::Pulse;
use whereat::At;
use zenpixels::{
    Cicp, ColorOrigin, ColorSpace, HdrMetadata, HlgMode, PeakSource, PixelBuf, PixelCow,
    PixelFormat, PixelView, Primaries, Transfer,
};

use crate::error::{ConvertError, err_at};
use crate::icc_profiles::SynthesizedIcc;
use crate::plan::{ImagePlan, same_color_meaning, same_photometry};
use crate::policy::ConvertPolicy;
use crate::pulse::{check_pulse, live_pulse};

/// Requested container color signaling for an encoder (CICP / ICC metadata emission).
///
/// Selects **container signaling metadata**, not the target pixel color space (which is
/// determined by the destination [`PixelFormat`]).
///
/// | Mode | CICP emitted | ICC emitted | Behavior on non-CICP / display-HLG / mismatch |
/// |---|---|---|---|
/// | `Auto` (default) | Standardized RGB CICP when available | Companion ICC on non-sRGB full-range RGB when available; ICC-only for Adobe RGB, non-sRGB Gray, `ColorSpace::Icc`, `Cmyk(Some)`; `(None, None)` for sRGB Gray and untagged CMYK | Refuses `HlgMode::Display` (no standard CICP/ICC) |
/// | `PreserveOrigin` | Origin CICP if compatible | Origin ICC if compatible | Errors if destination color semantics differ from origin |
/// | `CicpOnly` | Explicit CICP | `None` | Errors if destination has no standard CICP (e.g. Adobe RGB, Gray, custom ICC, display-HLG) |
/// | `IccOnly` | `None` | Synthesized / bundled / embedded ICC | Errors if no ICC profile is available (e.g. default sRGB without explicit ICC, narrow range, HLG, XYZ) |
/// | `CicpAndIcc` | Explicit CICP | Synthesized / bundled ICC | Errors unless **both** standard CICP and a matching ICC profile are available |
/// | `ExplicitIcc(bytes)` | `None` | Exact caller bytes | Validates ICC structure and destination color/transform compatibility |
/// | `Strip` | `None` | `None` | Emits no tags without modifying pixels |
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputSignaling {
    /// Automatic container signaling: emits CICP for standardized RGB (plus a companion ICC
    /// on non-sRGB full-range RGB when available), ICC-only for Adobe RGB / non-sRGB Gray /
    /// active `ColorSpace::Icc` / `ColorSpace::Cmyk(Some)`, and `(None, None)` for full-range
    /// sRGB Gray and untagged CMYK.
    #[default]
    Auto,
    /// Preserve the original file's [`ColorOrigin`] signaling when compatible with `dst`.
    PreserveOrigin,
    /// Emit explicit CICP codes only (`cicp = Some`, `icc = None`).
    CicpOnly,
    /// Emit an ICC profile only (`cicp = None`, `icc = Some`).
    IccOnly,
    /// Require and emit both explicit CICP codes and a matching ICC profile (`cicp = Some`, `icc = Some`).
    CicpAndIcc,
    /// Embed an explicit caller-provided ICC profile (`cicp = None`, `icc = Some`) after
    /// verifying destination compatibility.
    ExplicitIcc(Arc<[u8]>),
    /// Strip color metadata (`cicp = None`, `icc = None`; does not alter pixel values).
    Strip,
}

/// Validated container color signaling (`cicp` and/or `icc`) resolved for a destination format
/// and [`OutputSignaling`] mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedSignaling {
    cicp: Option<Cicp>,
    icc: Option<Cow<'static, [u8]>>,
}

impl ResolvedSignaling {
    /// CICP signaling for the output pixels, if present.
    #[must_use]
    pub const fn cicp(&self) -> Option<Cicp> {
        self.cicp
    }

    /// ICC signaling for the output pixels, if present.
    #[must_use]
    pub fn icc(&self) -> Option<&[u8]> {
        self.icc.as_deref()
    }

    /// Take the CICP and ICC values without copying the profile bytes.
    #[must_use]
    pub fn into_parts(self) -> (Option<Cicp>, Option<Cow<'static, [u8]>>) {
        (self.cicp, self.icc)
    }
}

/// Encoder-ready pixels and their matching CICP, ICC, and HDR metadata.
#[derive(Clone, Debug)]
pub struct EncodeReady<'a> {
    pixels: PixelCow<'a>,
    signaling: ResolvedSignaling,
    hdr: HdrMetadata,
}

impl<'a> EncodeReady<'a> {
    /// Pixels ready for encoding. Identity plans can borrow them or reuse owned storage.
    #[must_use]
    pub const fn pixels(&self) -> &PixelCow<'a> {
        &self.pixels
    }

    /// CICP signaling for these pixels, if present.
    #[must_use]
    pub const fn cicp(&self) -> Option<Cicp> {
        self.signaling.cicp()
    }

    /// ICC signaling for these pixels, if present.
    #[must_use]
    pub fn icc(&self) -> Option<&[u8]> {
        self.signaling.icc()
    }

    /// Container HDR metadata for these pixels. SDR output clears it.
    #[must_use]
    pub const fn hdr(&self) -> HdrMetadata {
        self.hdr
    }

    /// Take the pixels and their matching signaling and HDR metadata without copying.
    #[must_use]
    pub fn into_parts(self) -> (PixelCow<'a>, ResolvedSignaling, HdrMetadata) {
        (self.pixels, self.signaling, self.hdr)
    }
}

/// Atomic encoder preparation plan combining [`ImagePlan`] with [`OutputSignaling`].
#[derive(Clone, Debug)]
pub struct OutputPlan {
    src: PixelFormat,
    dst: PixelFormat,
    signaling: OutputSignaling,
    image_plan: ImagePlan,
    same_spec: bool,
    src_opaque_slot: bool,
    policy_all_opaque: bool,
    is_identity: bool,
}

impl OutputPlan {
    /// Build an encode-ready output plan.
    ///
    /// Accepts either borrowed `&PixelFormat` or owned `PixelFormat` at the call site and borrows
    /// `&ConvertPolicy` (retaining internal clones inside the built plan).
    ///
    /// Validates pixel conversion feasibility AND container signaling compatibility
    /// upfront (for non-origin-dependent signaling modes) so invalid output configurations
    /// fail before processing any pixels. Note that signaling rules inspect the
    /// **destination** spec (`dst`) — for example, `OutputSignaling::CicpOnly` and
    /// `OutputSignaling::Auto` refuse `Transfer::Hlg(HlgMode::Display(_))` when `dst`
    /// targets display-referred HLG (converting *from* display HLG to sRGB or PQ
    /// succeeds because the output signaling is sRGB or PQ).
    #[inline]
    pub fn build(
        src: impl AsRef<PixelFormat>,
        dst: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
        signaling: OutputSignaling,
    ) -> Result<Self, At<ConvertError>> {
        Self::build_inner(src.as_ref(), dst.as_ref(), policy, peak, signaling, None)
    }

    /// Build an encode-ready output plan with optional cooperative cancellation and progress
    /// via `pulse` (forwarded to any configured [`CmsBackend`](crate::CmsBackend) or
    /// [`ToneMapper`](crate::ToneMapper); pass `None` when not needed).
    #[inline]
    pub fn build_with_pulse(
        src: impl AsRef<PixelFormat>,
        dst: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
        signaling: OutputSignaling,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        Self::build_inner(src.as_ref(), dst.as_ref(), policy, peak, signaling, pulse)
    }

    #[inline(never)]
    fn build_inner(
        src: &PixelFormat,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        signaling: OutputSignaling,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        let same_spec = src == dst;
        let src_opaque_slot = src.color().alpha() == zenpixels::AlphaMode::Opaque
            && src.layout().order().has_alpha_slot();
        let policy_all_opaque = policy.source_claims.all_opaque;
        let is_identity = same_spec && (!src_opaque_slot || policy_all_opaque);
        let image_plan = ImagePlan::build_with_pulse(src, dst, policy, peak, pulse)?;
        // Eagerly validate signaling rules that don't depend on runtime `ColorOrigin`.
        match &signaling {
            OutputSignaling::PreserveOrigin => {
                if !same_color_meaning(src.color(), dst.color()) {
                    return Err(err_at(ConvertError::OutputSignalingMismatch));
                }
            }
            _ => {
                let _ = resolve_output_signaling(
                    src.color(),
                    dst.color(),
                    &signaling,
                    &ColorOrigin::assumed(),
                )?;
            }
        }
        Ok(Self {
            src: src.clone(),
            dst: dst.clone(),
            signaling,
            image_plan,
            same_spec,
            src_opaque_slot,
            policy_all_opaque,
            is_identity,
        })
    }

    /// Whether pixel bytes require no conversion under the plan's policy (`src == dst`,
    /// excluding unverified `AlphaMode::Opaque` buffers that need alpha canonicalization).
    ///
    /// Note: even when `is_identity()` is `false` due to an unverified `Opaque` alpha slot,
    /// [`execute_view`](Self::execute_view) and [`execute_buf`](Self::execute_buf) still take
    /// the zero-copy path when the runtime input carries `facts().all_opaque == true`.
    #[inline]
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.is_identity
    }

    /// Execute on a borrowed [`PixelView<'a>`], returning zero-copy [`PixelCow::Borrowed`] on identity.
    pub fn execute_view<'a>(
        &self,
        view: PixelView<'a>,
        origin: &ColorOrigin,
    ) -> Result<EncodeReady<'a>, At<ConvertError>> {
        self.execute_view_with_pulse(view, origin, None)
    }

    /// Execute on a borrowed [`PixelView<'a>`] with optional cooperative cancellation and
    /// progress via `pulse` (pass `None` when not needed).
    pub fn execute_view_with_pulse<'a>(
        &self,
        view: PixelView<'a>,
        origin: &ColorOrigin,
        pulse: Option<&dyn Pulse>,
    ) -> Result<EncodeReady<'a>, At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        if view.format() != &self.src {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let signaling =
            resolve_output_signaling(self.src.color(), self.dst.color(), &self.signaling, origin)?;
        let hdr = if self.dst.can_represent_hdr()
            && same_photometry(self.src.color(), self.dst.color())
        {
            view.hdr()
        } else {
            HdrMetadata::default()
        };
        let runtime_opaque = self.policy_all_opaque || view.attached_claims().all_opaque;
        if self.same_spec && (!self.src_opaque_slot || runtime_opaque) {
            return Ok(EncodeReady {
                pixels: PixelCow::Borrowed(view),
                signaling,
                hdr,
            });
        }
        let converted = self.image_plan.execute_with_pulse(&view, pulse)?;
        Ok(EncodeReady {
            pixels: PixelCow::Owned(converted),
            signaling,
            hdr,
        })
    }

    /// Execute on an owned [`PixelBuf`], moving `buf` **zero-copy** on identity!
    pub fn execute_buf(&self, buf: PixelBuf) -> Result<EncodeReady<'static>, At<ConvertError>> {
        self.execute_buf_with_pulse(buf, None)
    }

    /// Execute on an owned [`PixelBuf`] with optional cooperative cancellation and progress via
    /// `pulse` (pass `None` when not needed).
    pub fn execute_buf_with_pulse(
        &self,
        buf: PixelBuf,
        pulse: Option<&dyn Pulse>,
    ) -> Result<EncodeReady<'static>, At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        if buf.format() != &self.src {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let signaling = resolve_output_signaling(
            self.src.color(),
            self.dst.color(),
            &self.signaling,
            buf.origin(),
        )?;
        let hdr = if self.dst.can_represent_hdr()
            && same_photometry(self.src.color(), self.dst.color())
        {
            buf.hdr()
        } else {
            HdrMetadata::default()
        };
        let runtime_opaque = self.policy_all_opaque || buf.attached_claims().all_opaque;
        if self.same_spec && (!self.src_opaque_slot || runtime_opaque) {
            return Ok(EncodeReady {
                pixels: PixelCow::Owned(buf),
                signaling,
                hdr,
            });
        }
        let converted = self.image_plan.execute_with_pulse(&buf, pulse)?;
        Ok(EncodeReady {
            pixels: PixelCow::Owned(converted),
            signaling,
            hdr,
        })
    }

    /// Source spec.
    #[inline]
    #[must_use]
    pub fn source_format(&self) -> &PixelFormat {
        &self.src
    }

    /// Destination spec.
    #[inline]
    #[must_use]
    pub fn destination_format(&self) -> &PixelFormat {
        &self.dst
    }

    /// Resolve and validate container color signaling (`cicp` and `icc`) upfront before
    /// streaming rows into an encoder (avoids materializing a full `EncodeReady` buffer).
    pub fn resolve_signaling(
        &self,
        origin: &ColorOrigin,
    ) -> Result<ResolvedSignaling, At<ConvertError>> {
        resolve_output_signaling(self.src.color(), self.dst.color(), &self.signaling, origin)
    }

    /// Build a streaming [`RowPlan`](crate::RowPlan) matching this output plan so
    /// row encoders can emit validated headers via [`resolve_signaling`](Self::resolve_signaling)
    /// and convert scanlines without full-frame allocation.
    pub fn build_row_plan(
        &self,
        resolved_source_peak: Option<zenpixels::Nits>,
    ) -> Result<crate::plan::RowPlan, At<ConvertError>> {
        self.build_row_plan_with_pulse(resolved_source_peak, None)
    }

    /// Build a streaming [`RowPlan`](crate::RowPlan) matching this output plan with optional
    /// cooperative cancellation and progress via `pulse` (pass `None` when not needed).
    pub fn build_row_plan_with_pulse(
        &self,
        resolved_source_peak: Option<zenpixels::Nits>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<crate::plan::RowPlan, At<ConvertError>> {
        crate::plan::RowPlan::build_with_pulse(
            &self.src,
            &self.dst,
            self.image_plan.policy(),
            resolved_source_peak,
            pulse,
        )
    }

    /// One-shot encoder preparation: negotiate the lowest-loss, lowest-effort format from
    /// `supported` under `policy`, convert (or borrow **zero-copy** on identity), and resolve
    /// guaranteed-matching container color signaling (`cicp`, `icc`, `hdr`).
    ///
    /// Thin wrapper combining [`Negotiate::select`](crate::Negotiate::select),
    /// [`OutputPlan::build`], and [`OutputPlan::execute_view`], automatically merging
    /// `src.attached_claims()` into `policy.source_claims` before negotiation. Returns
    /// [`ConvertError::UnsupportedRoute`] if no candidate in `supported` satisfies `policy`.
    pub fn adapt_for_encode<'a>(
        src: PixelView<'a>,
        origin: &ColorOrigin,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
        peak: PeakSource,
        signaling: OutputSignaling,
    ) -> Result<(crate::negotiate::NegotiatedFormat, EncodeReady<'a>), At<ConvertError>> {
        Self::adapt_for_encode_with_pulse(src, origin, supported, policy, peak, signaling, None)
    }

    /// One-shot encoder preparation with optional cooperative cancellation and progress via
    /// `pulse` (pass `None` when not needed).
    pub fn adapt_for_encode_with_pulse<'a>(
        src: PixelView<'a>,
        origin: &ColorOrigin,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
        peak: PeakSource,
        signaling: OutputSignaling,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(crate::negotiate::NegotiatedFormat, EncodeReady<'a>), At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        let mut eff_policy = policy.clone();
        eff_policy.source_claims =
            crate::plan::merge_facts(policy.source_claims, src.attached_claims());
        let negotiated = crate::negotiate::Negotiate::select(src.format(), supported, &eff_policy)
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        let plan = Self::build_with_pulse(
            src.format(),
            negotiated.format(),
            &eff_policy,
            peak,
            signaling,
            pulse,
        )?;
        let ready = plan.execute_view_with_pulse(src, origin, pulse)?;
        Ok((negotiated, ready))
    }
}

fn try_clone_bytes(bytes: &[u8]) -> Result<alloc::vec::Vec<u8>, At<ConvertError>> {
    let mut v = alloc::vec::Vec::new();
    v.try_reserve_exact(bytes.len())
        .map_err(|_| err_at(ConvertError::AllocationFailed))?;
    v.extend_from_slice(bytes);
    Ok(v)
}

/// Validate ICC header, declared length, profile class, and tag-table bounds (B10).
fn validate_icc_structure(bytes: &[u8]) -> Result<(), At<ConvertError>> {
    zenpixels::validate_icc_structure(bytes)
        .map_err(|_| err_at(ConvertError::OutputSignalingMismatch))
}

fn validate_custom_icc_for_dst(
    bytes: &[u8],
    dst_color: &ColorSpace,
) -> Result<(), At<ConvertError>> {
    validate_icc_structure(bytes)?;
    let is_narrow = dst_color.range() == Some(zenpixels::SignalRange::Narrow);
    if is_narrow {
        return Err(err_at(ConvertError::OutputSignalingMismatch));
    }
    let Some(sig) = zenpixels::IccColorSpace::from_icc(bytes) else {
        return Err(err_at(ConvertError::OutputSignalingMismatch));
    };
    let matches_model = match dst_color {
        ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } => {
            sig == zenpixels::IccColorSpace::Rgb
        }
        ColorSpace::Gray { .. } => sig == zenpixels::IccColorSpace::Gray,
        ColorSpace::Cmyk { icc: Some(p), .. } => {
            sig == zenpixels::IccColorSpace::Cmyk && zenpixels::icc::normalized_eq(p, bytes)
        }
        ColorSpace::Icc { profile, .. } => {
            zenpixels::IccColorSpace::from_icc(profile) == Some(sig)
                && zenpixels::icc::normalized_eq(profile, bytes)
        }
        _ => false,
    };
    if !matches_model {
        return Err(err_at(ConvertError::OutputSignalingMismatch));
    }
    // Structured RGB/Gray destinations require positive matrix+TRC identification matching
    // destination primaries & transfer — arbitrary or `MetadataOnly` ICC profiles (such as
    // non-D65 / Illuminant C historical profiles) must target `ColorSpace::Icc` explicitly
    // so pixels are converted via CMS rather than mislabeled.
    match dst_color {
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } => {
            let Some(id) = zenpixels::icc::IccIdentification::from_icc(bytes) else {
                return Err(err_at(ConvertError::OutputSignalingMismatch));
            };
            if id.valid_use() != zenpixels::icc::IdentificationUse::MatrixTrcSubstitution
                || !id.primaries().same_chromaticity(*primaries)
                || !id.transfer().same_curve(*transfer)
            {
                return Err(err_at(ConvertError::OutputSignalingMismatch));
            }
            Ok(())
        }
        ColorSpace::RgbCustom {
            primaries,
            transfer,
            ..
        } => {
            if let Some(id) = zenpixels::icc::IccIdentification::from_icc(bytes)
                && id.valid_use() == zenpixels::icc::IdentificationUse::MatrixTrcSubstitution
                && id
                    .primaries()
                    .to_custom()
                    .is_some_and(|c| c.same_chromaticity(**primaries))
                && id.transfer().same_curve(*transfer)
            {
                return Ok(());
            }
            Err(err_at(ConvertError::OutputSignalingMismatch))
        }
        ColorSpace::Gray { transfer, .. } => {
            let Some(id) = zenpixels::icc::IccIdentification::from_icc(bytes) else {
                return Err(err_at(ConvertError::OutputSignalingMismatch));
            };
            if id.valid_use() != zenpixels::icc::IdentificationUse::MatrixTrcSubstitution
                || !id.transfer().same_curve(*transfer)
            {
                return Err(err_at(ConvertError::OutputSignalingMismatch));
            }
            Ok(())
        }
        ColorSpace::Icc { .. } | ColorSpace::Cmyk { .. } => Ok(()),
        _ => Err(err_at(ConvertError::OutputSignalingMismatch)),
    }
}

/// Semantic CICP equality: allows H.273 chromaticity/transfer aliases that evaluate the exact
/// same mathematical primaries/curve (e.g. BT.709 / BT.601 / BT.2020 10-bit/12-bit transfer codes
/// 1, 6, 14, 15, or BT.601 / SMPTE 240M primaries 6 and 7).
fn cicp_semantically_eq(a: Cicp, b: Cicp) -> bool {
    if a == b {
        return true;
    }
    let prim_eq = a.color_primaries == b.color_primaries
        || match (
            Primaries::from_cicp(a.color_primaries),
            Primaries::from_cicp(b.color_primaries),
        ) {
            (Some(pa), Some(pb)) => pa.same_chromaticity(pb),
            _ => false,
        };
    let tf_eq = a.transfer_characteristics == b.transfer_characteristics
        || match (
            Transfer::from_cicp(a.transfer_characteristics),
            Transfer::from_cicp(b.transfer_characteristics),
        ) {
            (Some(ta), Some(tb)) => ta.same_curve(tb),
            _ => false,
        };
    prim_eq
        && tf_eq
        && a.matrix_coefficients == b.matrix_coefficients
        && a.full_range == b.full_range
}

/// Check whether `orig_cicp` agrees with `dst_color` (including `ColorSpace::Icc` via embedded
/// `cicp` tag or qualified `IccIdentification` — B12).
fn origin_cicp_agrees(orig_cicp: Cicp, dst_color: &ColorSpace) -> bool {
    if let Some(dst_cicp) = dst_color.to_cicp_lossy() {
        return cicp_semantically_eq(dst_cicp, orig_cicp);
    }
    if let ColorSpace::Icc {
        profile,
        color_channels: 3,
        ..
    } = dst_color
    {
        if let Some(tag_cicp) = Cicp::from_icc(profile) {
            return cicp_semantically_eq(tag_cicp, orig_cicp);
        }
        if let Some(id) = zenpixels::icc::IccIdentification::from_icc(profile)
            && id
                .to_cicp()
                .is_some_and(|c| cicp_semantically_eq(c, orig_cicp))
        {
            return true;
        }
    }
    false
}

fn resolve_cicp_for_dst(dst_color: &ColorSpace) -> Result<Cicp, At<ConvertError>> {
    if matches!(
        dst_color,
        ColorSpace::Rgb {
            transfer: Transfer::Hlg(HlgMode::Display(_)),
            ..
        } | ColorSpace::RgbCustom {
            transfer: Transfer::Hlg(HlgMode::Display(_)),
            ..
        }
    ) {
        return Err(err_at(ConvertError::OutputSignalingUnavailable));
    }
    dst_color
        .to_cicp_lossy()
        .ok_or_else(|| err_at(ConvertError::OutputSignalingUnavailable))
}

fn resolve_icc_for_dst(dst_color: &ColorSpace) -> Result<Cow<'static, [u8]>, At<ConvertError>> {
    let icc = match dst_color {
        ColorSpace::Icc { profile, .. } => {
            validate_custom_icc_for_dst(profile, dst_color)?;
            Some(Cow::Owned(try_clone_bytes(profile)?))
        }
        ColorSpace::Cmyk { icc: Some(b), .. } => {
            validate_custom_icc_for_dst(b, dst_color)?;
            Some(Cow::Owned(try_clone_bytes(b)?))
        }
        ColorSpace::Rgb {
            primaries,
            transfer,
            range: zenpixels::SignalRange::Full,
            ..
        } => bundled_icc_for(*primaries, *transfer).or_else(|| {
            dst_color
                .to_cicp_lossy()
                .and_then(|c| match SynthesizedIcc::for_cicp(c) {
                    SynthesizedIcc::Profile(b) => Some(b),
                    _ => None,
                })
        }),
        ColorSpace::Gray {
            transfer,
            range: zenpixels::SignalRange::Full,
            ..
        } => transfer.to_cicp().and_then(|tc| {
            let gray_cicp = Cicp::new(1, tc, 0, true);
            match SynthesizedIcc::for_gray_cicp(gray_cicp) {
                SynthesizedIcc::Profile(b) => Some(b),
                _ => None,
            }
        }),
        _ => None,
    };
    icc.ok_or_else(|| err_at(ConvertError::OutputSignalingUnavailable))
}

fn resolve_output_signaling(
    src_color: &ColorSpace,
    dst_color: &ColorSpace,
    signaling: &OutputSignaling,
    origin: &ColorOrigin,
) -> Result<ResolvedSignaling, At<ConvertError>> {
    match signaling {
        OutputSignaling::Strip => Ok(ResolvedSignaling {
            cicp: None,
            icc: None,
        }),
        OutputSignaling::ExplicitIcc(bytes) => {
            validate_custom_icc_for_dst(bytes, dst_color)?;
            // Do not synthesize a potentially contradicting CICP alongside an explicit ICC.
            Ok(ResolvedSignaling {
                cicp: None,
                icc: Some(Cow::Owned(try_clone_bytes(bytes)?)),
            })
        }
        OutputSignaling::CicpOnly => {
            let cicp = resolve_cicp_for_dst(dst_color)?;
            Ok(ResolvedSignaling {
                cicp: Some(cicp),
                icc: None,
            })
        }
        OutputSignaling::PreserveOrigin => {
            if !same_color_meaning(src_color, dst_color) {
                return Err(err_at(ConvertError::OutputSignalingMismatch));
            }
            // Untagged / assumed origin carries no tags — preserve `(None, None)` verbatim
            // rather than inventing a CICP tuple (B12).
            if origin.icc().is_none() && origin.cicp().is_none() {
                return Ok(ResolvedSignaling {
                    cicp: None,
                    icc: None,
                });
            }
            let is_narrow = dst_color.range() == Some(zenpixels::SignalRange::Narrow);
            // Verify that preserved origin ICC and CICP actually agree with `dst_color`
            // (never leak historical P3/CMYK/YCbCr provenance onto converted sRGB pixels!).
            let icc = if let Some(orig_icc) = origin.icc().as_ref() {
                if is_narrow {
                    return Err(err_at(ConvertError::OutputSignalingMismatch));
                }
                validate_custom_icc_for_dst(orig_icc, dst_color)?;
                Some(Cow::Owned(try_clone_bytes(orig_icc)?))
            } else {
                None
            };
            let cicp = if let Some(orig_cicp) = origin.cicp() {
                if !origin_cicp_agrees(orig_cicp, dst_color) {
                    return Err(err_at(ConvertError::OutputSignalingMismatch));
                }
                Some(orig_cicp)
            } else {
                None
            };
            Ok(ResolvedSignaling { cicp, icc })
        }
        OutputSignaling::IccOnly => {
            let icc_bytes = resolve_icc_for_dst(dst_color)?;
            Ok(ResolvedSignaling {
                cicp: None,
                icc: Some(icc_bytes),
            })
        }
        OutputSignaling::CicpAndIcc => {
            let cicp = resolve_cicp_for_dst(dst_color)?;
            let icc_bytes = resolve_icc_for_dst(dst_color)?;
            Ok(ResolvedSignaling {
                cicp: Some(cicp),
                icc: Some(icc_bytes),
            })
        }
        OutputSignaling::Auto => match dst_color {
            ColorSpace::Icc { profile, .. } => {
                validate_custom_icc_for_dst(profile, dst_color)?;
                Ok(ResolvedSignaling {
                    cicp: None,
                    icc: Some(Cow::Owned(try_clone_bytes(profile)?)),
                })
            }
            ColorSpace::Cmyk { icc: Some(b), .. } => {
                validate_custom_icc_for_dst(b, dst_color)?;
                Ok(ResolvedSignaling {
                    cicp: None,
                    icc: Some(Cow::Owned(try_clone_bytes(b)?)),
                })
            }
            ColorSpace::Cmyk { icc: None, .. } => Ok(ResolvedSignaling {
                cicp: None,
                icc: None,
            }),
            ColorSpace::Rgb {
                primaries,
                transfer,
                range,
                ..
            } => {
                // CICP TC=18 carries scene-referred HLG syntax only; display-rendered HLG
                // parameters (`peak`, `black_nits`, `system_gamma`) cannot be represented in CICP
                // or ICC without explicit conversion.
                if matches!(transfer, Transfer::Hlg(HlgMode::Display(_))) {
                    return Err(err_at(ConvertError::OutputSignalingUnavailable));
                }
                let cicp = dst_color.to_cicp_lossy();
                // ICC RGB profiles describe full-range sample codes; never attach them to narrow-range outputs.
                let is_default_srgb = *primaries == Primaries::Bt709
                    && *transfer == Transfer::Srgb
                    && *range == zenpixels::SignalRange::Full;
                let icc = if *range != zenpixels::SignalRange::Full || is_default_srgb {
                    None
                } else {
                    bundled_icc_for(*primaries, *transfer).or_else(|| {
                        cicp.and_then(|c| match SynthesizedIcc::for_cicp(c) {
                            SynthesizedIcc::Profile(b) => Some(b),
                            _ => None,
                        })
                    })
                };
                if cicp.is_none() && icc.is_none() && !is_default_srgb {
                    return Err(err_at(ConvertError::OutputSignalingUnavailable));
                }
                Ok(ResolvedSignaling { cicp, icc })
            }
            ColorSpace::Gray {
                transfer, range, ..
            } => {
                // Default full-range sRGB Gray needs no ICC tag (universally assumed default).
                if *transfer == Transfer::Srgb && *range == zenpixels::SignalRange::Full {
                    return Ok(ResolvedSignaling {
                        cicp: None,
                        icc: None,
                    });
                }
                if *range != zenpixels::SignalRange::Full {
                    return Err(err_at(ConvertError::OutputSignalingUnavailable));
                }
                let icc = transfer.to_cicp().and_then(|tc| {
                    match SynthesizedIcc::for_gray_cicp(Cicp::new(1, tc, 0, true)) {
                        SynthesizedIcc::Profile(b) => Some(b),
                        _ => None,
                    }
                });
                let Some(icc_bytes) = icc else {
                    return Err(err_at(ConvertError::OutputSignalingUnavailable));
                };
                Ok(ResolvedSignaling {
                    cicp: None,
                    icc: Some(icc_bytes),
                })
            }
            _ => match dst_color.to_cicp_lossy() {
                Some(c) => Ok(ResolvedSignaling {
                    cicp: Some(c),
                    icc: None,
                }),
                None => Err(err_at(ConvertError::OutputSignalingUnavailable)),
            },
        },
    }
}

fn bundled_icc_for(primaries: Primaries, transfer: Transfer) -> Option<Cow<'static, [u8]>> {
    crate::icc_profiles::bundled_icc_profile(primaries, transfer).map(Cow::Borrowed)
}
