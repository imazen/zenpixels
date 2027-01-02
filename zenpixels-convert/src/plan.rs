//! Type-safe row-level ([`RowPlan`]) and image-level ([`PixelPlan`]) conversion plans.
//!
//! - [`RowPlan::build`] accepts **`hdr_peak: Option<Nits>`** — a compile-time
//!   known peak luminance. Passing `PeakSource::Measured` to a single-row
//!   converter is impossible at compile time. Executing a `RowPlan` allocates
//!   **zero heap scratch** (uses a 1 KiB stack 64-pixel SoA tile).
//! - [`PixelPlan::build`] accepts **`peak: PeakSource`** (`Measured`, `Declared`,
//!   or `Fixed(Nits)`), streams HDR peak measurement in O(1) row memory, runs
//!   uniformly over any [`PixelSource`] → [`PixelSink`] (`PixelView`, `PixelBuf`,
//!   `BandedBuf`), caches invariant row plans, and propagates proven [`SampleClaims`].

use alloc::sync::Arc;
use alloc::vec::Vec;
use how_far::{Complete, PhaseSpec, Pulse, Stages, Total};
use whereat::At;
use zenpixels::{
    AlphaMode, ColorSpace, DiffuseWhite, ExactDepth, FloatClaims, HdrMetadata, HlgMode,
    HlgRendering, Nits, PeakSource, PixelBuf, PixelCow, PixelFormat, PixelSink, PixelSource,
    PixelView, Primaries, SampleClaims, SampleLayout, SampleType, SignalRange, Transfer,
    full_range_grid_nests, narrow_range_grid_nests,
};

use crate::accelerators::{self, Accelerators};
use crate::cms::CmsTransform;
use crate::error::{ConvertError, err_at};
use crate::policy::{
    AlphaPolicy, ConvertPolicy, DepthPolicy, GamutPolicy, LumaDomain, RangePolicy,
};
use crate::pulse::{check_pulse, is_stop_at, live_pulse, step_pulse};
use crate::strip::{self, ByteFastPath, FastRow, MicroOp};
use crate::tonemap::{PreparedMapper, StripMapper, ToneMapContext};

#[cfg(feature = "hdr-transfers")]
use crate::hlg_render::PreparedHlg;
#[cfg(not(feature = "hdr-transfers"))]
type PreparedHlg = ();
#[cfg(feature = "oklab")]
use crate::tonemap::SoftCompress;

/// Execution strategy compiled inside a [`RowPlan`].
#[derive(Clone)]
enum RowExec {
    /// Zero-float byte/integer/wide-layout fast path.
    Byte(ByteFastPath),
    /// Direct contiguous single-stage row fast path (zero AoS↔SoA bounce).
    FastRow(FastRow),
    /// Composable micro-op pipeline running on 64-pixel stack SoA strips.
    Strip {
        ops: Vec<MicroOp>,
        src_opaque_alpha: bool,
    },
    /// External CMS row transform (`ColorSpace::Icc` / `ColorSpace::Cmyk`).
    Cms {
        transform: Arc<dyn CmsTransform>,
        clip_f32_color: bool,
    },
}

/// Shared preflight result used by both [`RowPlan::build`] and [`Negotiate`](crate::Negotiate).
pub(crate) struct PreflightOutcome {
    pub matte_color: Option<zenpixels::Color>,
    pub range_change: bool,
    pub uses_cms: bool,
    pub is_identity: bool,
    pub drops_alpha: bool,
    pub alpha_proven_opaque: bool,
    pub drops_chroma: bool,
    pub chroma_proven_gray: bool,
    pub gamut_narrows: bool,
    pub is_hdr_to_sdr: bool,
    pub depth_reduces: bool,
}

/// Compiled, reusable, thread-safe single-row pixel converter.
///
/// Built via [`RowPlan::build`] with an explicit optional `hdr_peak: Option<Nits>`.
/// Calling [`convert_row`](Self::convert_row) on native routes allocates **zero
/// heap memory** and uses a 1 KiB stack-allocated 64-pixel SoA tile.
#[derive(Clone)]
pub struct RowPlan {
    src: PixelFormat,
    dst: PixelFormat,
    exec: RowExec,
    depth_policy: DepthPolicy,
    accel: Accelerators,
    output_claims: SampleClaims,
}

impl core::fmt::Debug for RowPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RowPlan")
            .field("src", &self.src)
            .field("dst", &self.dst)
            .field("depth_policy", &self.depth_policy)
            .field("accel", &self.accel)
            .finish()
    }
}

impl RowPlan {
    /// Compile a single-row conversion plan from `src` to `dst` under `policy`.
    ///
    /// Accepts either borrowed `&PixelFormat` or owned `PixelFormat` at the call site (retaining
    /// internal clones inside the compiled plan).
    ///
    /// For HDR → SDR tone mapping with a pipeline-managed mapper, pass
    /// `resolved_source_peak: Some(nits)` (`None` means no peak supplied — never "measure this
    /// row"). To measure peak automatically over a whole image, use [`PixelPlan::build`] with
    /// [`PeakSource::Measured`].
    #[inline]
    pub fn build(
        src: impl AsRef<PixelFormat>,
        dst: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        resolved_source_peak: Option<Nits>,
    ) -> Result<Self, At<ConvertError>> {
        Self::build_inner(
            src.as_ref(),
            dst.as_ref(),
            policy,
            resolved_source_peak,
            None,
        )
    }

    /// Build a compiled [`RowPlan`] with optional cooperative cancellation and progress via
    /// `pulse` (forwarded to [`CmsBackend::build_transform`](crate::CmsBackend::build_transform)
    /// and [`ToneMapper::prepare`](crate::ToneMapper::prepare); pass `None` when not needed).
    #[inline]
    pub fn build_with_pulse(
        src: impl AsRef<PixelFormat>,
        dst: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        resolved_source_peak: Option<Nits>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        Self::build_inner(
            src.as_ref(),
            dst.as_ref(),
            policy,
            resolved_source_peak,
            pulse,
        )
    }

    #[inline(never)]
    fn build_inner(
        src: &PixelFormat,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        hdr_peak: Option<Nits>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        let pre = preflight_and_classify(src, dst, policy)?;
        let accel = accelerators::resolve(policy.accelerators);

        // 1. Byte-exact identity (supports all 11 sample types).
        if pre.is_identity {
            return Ok(Self {
                output_claims: policy.source_claims,
                src: src.clone(),
                dst: dst.clone(),
                exec: RowExec::Byte(ByteFastPath::Memcpy),
                depth_policy: policy.depth,
                accel,
            });
        }

        let matte_color = pre.matte_color;
        let range_change = pre.range_change;

        // 2. Fast byte-only path (also handles same-profile opaque ICC / CMYK layout, widening,
        //    opaque alpha fill, same-depth integer repacking, and BT.2100 narrow bit shifts
        //    without requiring a CMS backend!).
        //    Pass `policy.source_claims.all_opaque` (proven stored max alpha, NOT merely logical
        //    `AlphaMode::Opaque`) so unverified `Opaque` junk alpha bytes are canonicalized!
        if let Some(bp) = strip::detect_byte_fast_path(
            src,
            dst,
            policy.depth,
            policy.luma,
            policy.luma_domain,
            matte_color.is_some(),
            policy.source_claims.all_opaque,
        ) {
            let output_claims = derive_output_facts_byte(src, dst, policy.source_claims, bp);
            return Ok(Self {
                src: src.clone(),
                dst: dst.clone(),
                exec: RowExec::Byte(bp),
                depth_policy: policy.depth,
                accel,
                output_claims,
            });
        }

        // 3. ICC / CMYK routing (policy checks have ALREADY passed in `preflight_and_classify`!).
        if pre.uses_cms {
            if let (Some(sub_src), Some(sub_dst)) = (
                try_substitute_icc(src, policy),
                try_substitute_icc(dst, policy),
            ) {
                let mut inner = Self::build_inner(&sub_src, &sub_dst, policy, hdr_peak, pulse)?;
                inner.src = src.clone();
                inner.dst = dst.clone();
                return Ok(inner);
            }
            return Self::build_cms(
                src.clone(),
                dst.clone(),
                policy,
                pre.matte_color.is_some(),
                accel,
                pulse,
            );
        }

        // 4. Resolve photometry, transfers, HDR white anchors, and HLG BEFORE FastRow or Strip!
        let src_tf = color_transfer(src.color());
        let dst_tf = color_transfer(dst.color());
        let src_range = color_range(src.color());
        let dst_range = color_range(dst.color());
        let src_bits = effective_color_bits(src);
        let dst_bits = effective_color_bits(dst);

        let src_is_pq = matches!(src_tf, Transfer::Pq);
        let dst_is_pq = matches!(dst_tf, Transfer::Pq);

        let relative_white_scale = if !src_is_pq && !dst_is_pq {
            match (src.color().diffuse_white(), dst.color().diffuse_white()) {
                (Some(sw), Some(dw)) if ((sw.nits() / dw.nits()) - 1.0).abs() > 1e-6 => {
                    sw.nits() / dw.nits()
                }
                _ => 1.0,
            }
        } else {
            1.0
        };
        let has_relative_white_rescale = (relative_white_scale - 1.0).abs() > 1e-6;

        let need_linear_space = needs_linear_domain(
            src.color(),
            dst.color(),
            matte_color.is_some(),
            has_relative_white_rescale,
            policy,
        );

        // Reject `Transfer::Unknown` whenever transfer changes or linear-domain math is required.
        if (src_tf == Transfer::Unknown || dst_tf == Transfer::Unknown)
            && (!src_tf.same_curve(dst_tf) || need_linear_space)
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }

        let crosses_hdr_feature = src_tf.is_hdr() || dst_tf.is_hdr();
        if crosses_hdr_feature && !cfg!(feature = "hdr-transfers") {
            return Err(err_at(ConvertError::HdrFeatureRequired));
        }

        let white = if src_is_pq && !dst_is_pq {
            dst.color()
                .diffuse_white()
                .or(policy.diffuse_white)
                .ok_or_else(|| err_at(ConvertError::MissingHdrAnchor))?
        } else if !src_is_pq && dst_is_pq {
            src.color()
                .diffuse_white()
                .or(policy.diffuse_white)
                .ok_or_else(|| err_at(ConvertError::MissingHdrAnchor))?
        } else {
            src.color()
                .diffuse_white()
                .or_else(|| dst.color().diffuse_white())
                .or(policy.diffuse_white)
                .unwrap_or(DiffuseWhite::BT2408)
        };
        let white_nits = white.nits();

        // Separate source and destination white anchors for HLG display OOTF so a
        // relative white rescale (`Linear(100) -> HLG(200)`) never double-scales (B16).
        let src_hlg_white_nits = if src_is_pq || dst_is_pq {
            white_nits
        } else {
            src.color()
                .diffuse_white()
                .or_else(|| dst.color().diffuse_white())
                .or(policy.diffuse_white)
                .unwrap_or(DiffuseWhite::BT2408)
                .nits()
        };
        let dst_hlg_white_nits = if src_is_pq || dst_is_pq {
            white_nits
        } else {
            dst.color()
                .diffuse_white()
                .or_else(|| src.color().diffuse_white())
                .or(policy.diffuse_white)
                .unwrap_or(DiffuseWhite::BT2408)
                .nits()
        };

        let preserve_extended =
            policy.gamut == GamutPolicy::PreserveExtended && dst.layout().sample().is_float();

        // Resolve HLG display rendering BEFORE FastRow detection so identical semantics apply
        // regardless of channel order / layout!
        #[allow(unused_variables)]
        let (src_hlg_tf, src_prepared_hlg) = resolve_hlg(
            src.color(),
            src_bits,
            src_tf,
            dst_tf,
            policy.hlg_rendering,
            false,
            src_hlg_white_nits,
            !preserve_extended,
        )?;
        #[allow(unused_variables)]
        let (dst_hlg_tf, dst_prepared_hlg) = resolve_hlg(
            dst.color(),
            dst_bits,
            dst_tf,
            src_tf,
            policy.hlg_rendering,
            true,
            dst_hlg_white_nits,
            !preserve_extended,
        )?;

        // 5. Direct contiguous single-stage row fast path (zero AoS↔SoA bounce)
        // ONLY after policy, Transfer::Unknown, relative-white, and HLG are resolved!
        let is_linear_hdr = is_scene_linear_hdr_candidate(src, dst)
            && hdr_peak.is_some_and(|p| p.nits() > white_nits * (1.0 + 1e-4));
        let is_hdr_to_sdr = pre.is_hdr_to_sdr || is_linear_hdr;
        if !(is_hdr_to_sdr && policy.tone_map_hdr_to_sdr)
            && !has_relative_white_rescale
            && src_prepared_hlg.is_none()
            && dst_prepared_hlg.is_none()
            && policy.gamut != GamutPolicy::SoftCompress
            && let Some(fr) = strip::detect_fast_row(
                src,
                dst,
                policy.depth,
                policy.gamut,
                policy.allow_approximate,
                matte_color.is_some(),
                preserve_extended,
                white_nits,
            )
        {
            let clamped_color = !preserve_extended
                && !dst_tf.is_hdr()
                && !matches!(
                    fr,
                    FastRow::TransferF32 {
                        transfer: Transfer::Pq,
                        is_eotf: true,
                        ..
                    }
                )
                && matches!(
                    fr,
                    FastRow::SrgbU8ToLinF32 { .. }
                        | FastRow::U8ToF32 { .. }
                        | FastRow::U16ToF32 { .. }
                        | FastRow::TransferF32 { .. }
                );
            let alpha_filled_opaque = matches!(
                fr,
                FastRow::Srgb8MatrixExact {
                    fill_opaque: true,
                    ..
                } | FastRow::Srgb8MatrixApproxQ14 {
                    fill_opaque: true,
                    ..
                }
            );
            let safe_no_subnormals = matches!(
                fr,
                FastRow::SrgbU8ToLinF32 { .. } | FastRow::U8ToF32 { .. } | FastRow::U16ToF32 { .. }
            );
            let output_claims = derive_output_facts_math(
                src,
                dst,
                policy.source_claims,
                clamped_color,
                alpha_filled_opaque,
                false,
                matches!(fr, FastRow::F32ToF16 { .. } | FastRow::F16ToF32 { .. }),
                safe_no_subnormals,
            );
            return Ok(Self {
                src: src.clone(),
                dst: dst.clone(),
                exec: RowExec::FastRow(fr),
                depth_policy: policy.depth,
                accel,
                output_claims,
            });
        }

        // 6. Compile composable micro-op sequence on 64-px stack SoA StripBuf.
        let mut ops: Vec<MicroOp> = Vec::with_capacity(14);
        let narrow_depth_change = src_range == SignalRange::Narrow
            && dst_range == SignalRange::Narrow
            && src_bits != dst_bits;

        // 6a. Source narrow range expansion (before unpremul/EOTF!).
        if src_range == SignalRange::Narrow
            && (range_change || need_linear_space || !src_tf.is_linear() || narrow_depth_change)
        {
            ops.push(MicroOp::ExpandNarrow { bits: src_bits });
        }

        // 6b. Unpremultiply source if premultiplied (when transfer/gamut/matte/alpha changes).
        let src_premul = src.color().alpha() == AlphaMode::Premultiplied;
        let dst_premul = dst.color().alpha() == AlphaMode::Premultiplied;
        if src_premul && (need_linear_space || !dst_premul) {
            ops.push(MicroOp::Unpremul);
        }

        // 6c. Source EOTF (into linear light) or Oklab/Perceptual/XYZ decode into linear RGB.
        let mut cur_primaries = color_primaries(src.color());
        let dst_primaries = color_primaries(dst.color());
        let mut cur_is_gray = matches!(src.color(), ColorSpace::Gray { .. });
        let mut already_in_dst_xyz = false;

        match &src.color() {
            ColorSpace::Xyz { white_point, .. } => {
                if let ColorSpace::Xyz {
                    white_point: dst_wp,
                    ..
                } = &dst.color()
                    && *white_point == *dst_wp
                    && matte_color.is_none()
                    && policy.gamut != GamutPolicy::SoftCompress
                {
                    already_in_dst_xyz = true;
                } else {
                    let target_p = if !dst_primaries.is_unknown() {
                        dst_primaries
                    } else {
                        RgbPrimaries::BT709
                    };
                    let m = target_p
                        .xyz_to_rgb_f32(*white_point)
                        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                    ops.push(MicroOp::Gamut3x3(m));
                    cur_primaries = target_p;
                }
            }
            ColorSpace::Oklab { .. } => {
                #[cfg(not(feature = "oklab"))]
                return Err(err_at(ConvertError::FeatureRequired("oklab")));
                #[cfg(feature = "oklab")]
                {
                    let target_p = if !dst_primaries.is_unknown() {
                        dst_primaries
                    } else {
                        RgbPrimaries::BT709
                    };
                    let space = target_p
                        .oklab_space()
                        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                    ops.push(MicroOp::OklabToRgb(*space.lms_to_rgb().rows()));
                    cur_primaries = target_p;
                }
            }
            ColorSpace::Perceptual { space, .. } => {
                #[cfg(not(feature = "perceptual"))]
                {
                    let _ = space;
                    return Err(err_at(ConvertError::FeatureRequired("perceptual")));
                }
                #[cfg(feature = "perceptual")]
                {
                    let target_std = dst_primaries
                        .as_standard()
                        .filter(|p| *p != Primaries::Unknown)
                        .unwrap_or(Primaries::Bt709);
                    ops.push(MicroOp::PerceptualToRgb {
                        space: *space,
                        primaries: target_std,
                        diffuse_white: white,
                    });
                    cur_primaries = RgbPrimaries::Standard(target_std);
                }
            }
            ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. } => {
                if need_linear_space && !src_hlg_tf.is_linear() {
                    let pq_scale = if src_is_pq {
                        10_000.0 / white_nits
                    } else {
                        1.0
                    };
                    ops.push(MicroOp::Eotf {
                        transfer: src_hlg_tf,
                        pq_scale,
                        #[cfg(feature = "hdr-transfers")]
                        hlg: src_prepared_hlg,
                        preserve_extended,
                    });
                }
            }
            _ => return Err(err_at(ConvertError::UnsupportedRoute)),
        }

        // If source was Gray and destination is RGB/Oklab/Perceptual, broadcast Y -> R,G,B.
        if cur_is_gray && !matches!(dst.color(), ColorSpace::Gray { .. }) {
            ops.push(MicroOp::GrayToRgb);
            cur_is_gray = false;
            cur_primaries = if !dst_primaries.is_unknown() {
                dst_primaries
            } else {
                RgbPrimaries::BT709
            };
        }

        // 6d. Relative-to-relative diffuse white rescale (in linear light).
        if has_relative_white_rescale {
            ops.push(MicroOp::ScaleLinear(relative_white_scale));
        }

        // 6e. Linear-light alpha matte compositing BEFORE tone mapping & gamut clipping!
        // Both pixel RGB and matte color are in diffuse-white-relative linear light here.
        if let Some(matte) = matte_color {
            let matte_primaries = if cur_primaries.is_unknown() {
                RgbPrimaries::BT709
            } else {
                cur_primaries
            };
            let matte_rgb = match matte_primaries {
                RgbPrimaries::Standard(p) => matte.to_primaries(p),
                RgbPrimaries::Custom(cp) => matte.to_custom_primaries(cp),
            }
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
            ops.push(MicroOp::CompositeMatte(matte_rgb));
        }

        // 6f. HDR -> SDR Tone Mapping (in linear light, in mapper's working primaries!).
        if is_hdr_to_sdr && policy.tone_map_hdr_to_sdr {
            let mapper_arc = resolve_tone_mapper(policy)?;
            let work_std = mapper_arc
                .working_primaries_for(dst_primaries.as_standard().unwrap_or(Primaries::Bt2020));
            let work_primaries = RgbPrimaries::Standard(work_std);
            if !cur_primaries.same_chromaticity(work_primaries) {
                let m = cur_primaries
                    .gamut_matrix_to(work_primaries)
                    .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                ops.push(MicroOp::Gamut3x3(m));
                cur_primaries = work_primaries;
            }
            let req = mapper_arc.requirements();
            if req.full_image {
                return Err(err_at(ConvertError::FullImageMapperNotSupported));
            }
            let (src_peak_nits, target_peak_nits) = if let Some((bs, bd)) = mapper_arc.baked_peaks()
            {
                (bs, bd)
            } else {
                let s_peak = if let Some(p) = hdr_peak {
                    p.nits()
                } else if !req.source_peak_nits {
                    1000.0
                } else if let Transfer::Hlg(HlgMode::Display(r)) = src_hlg_tf {
                    r.peak().nits()
                } else {
                    return Err(err_at(ConvertError::MissingDeclaredPeak));
                };
                (s_peak, policy.sdr_peak.nits())
            };
            let ctx = ToneMapContext {
                source_peak_nits: src_peak_nits,
                target_peak_nits,
                working_primaries: work_std,
            };
            let PreparedMapper::Streaming(strip_mapper) = mapper_arc.prepare(&ctx, pulse)?;
            let mapper_shared: Arc<dyn StripMapper> = Arc::from(strip_mapper);
            // Input strip is relative-linear (`1.0 = white_nits`); ToneMapper expects `1.0 = src_peak_nits`.
            // Output of ToneMapper is `1.0 = target_peak_nits`. If destination declares a different
            // SDR diffuse white than `target_peak_nits`, rescale cleanly.
            let out_scale = match dst.color().diffuse_white() {
                Some(dw) if ((target_peak_nits / dw.nits()) - 1.0).abs() > 1e-6 => {
                    target_peak_nits / dw.nits()
                }
                _ => 1.0,
            };
            // Input strip is relative-linear (`1.0 = dst_hlg_white_nits`, after any relative white rescale).
            let strip_white_nits = if has_relative_white_rescale {
                dst_hlg_white_nits
            } else {
                white_nits
            };
            ops.push(MicroOp::ToneMap {
                in_scale: strip_white_nits / src_peak_nits.max(1e-3),
                out_scale,
                mapper: mapper_shared,
            });
        }

        // 6g. Linear-light 3×3 Gamut Matrix (ALWAYS BEFORE encoding or clamping!).
        if !cur_is_gray && dst.color().is_rgb() && !cur_primaries.same_chromaticity(dst_primaries) {
            let m = cur_primaries
                .gamut_matrix_to(dst_primaries)
                .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
            ops.push(MicroOp::Gamut3x3(m));
            cur_primaries = dst_primaries;
        }

        // 6h. Gamut mapping (`SoftCompress` or `ClampUnit` in linear light before OETF!).
        let mut clamped_color = false;
        if !cur_is_gray && dst.color().is_rgb() {
            match policy.gamut {
                GamutPolicy::SoftCompress => {
                    #[cfg(not(feature = "oklab"))]
                    return Err(err_at(ConvertError::FeatureRequired("oklab")));
                    #[cfg(feature = "oklab")]
                    {
                        let space = cur_primaries
                            .oklab_space()
                            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                        ops.push(MicroOp::SoftCompress(SoftCompress::new(
                            &space,
                            SoftCompress::DEFAULT_KNEE,
                        )));
                        if !preserve_extended {
                            ops.push(MicroOp::ClampUnit);
                            clamped_color = true;
                        }
                    }
                }
                GamutPolicy::Clip => {
                    if !dst_tf.is_hdr()
                        && !matches!(dst_tf, Transfer::DciCinema)
                        && (pre.gamut_narrows || is_hdr_to_sdr || !dst.layout().sample().is_float())
                    {
                        ops.push(MicroOp::ClampUnit);
                        clamped_color = true;
                    }
                }
                GamutPolicy::PreserveExtended | GamutPolicy::Forbid => {}
            }
        }

        // 6i. RGB -> Gray in linear light (or directly on encoded RGB when `!need_linear_space`).
        // When `LumaDomain::Encoded` AND `need_linear_space` (e.g. Display P3 / Linear / matte -> sRGB Gray),
        // defer `RgbToGray` until AFTER step 6j's destination OETF so luma weights evaluate in
        // destination encoded space rather than linear light!
        let defer_encoded_luma = !cur_is_gray
            && matches!(dst.color(), ColorSpace::Gray { .. })
            && need_linear_space
            && policy.luma_domain == LumaDomain::Encoded;
        let deferred_luma_weights =
            if !cur_is_gray && matches!(dst.color(), ColorSpace::Gray { .. }) {
                let weights = strip::resolve_luma_weights(policy.luma, cur_primaries)
                    .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                if defer_encoded_luma {
                    Some(weights)
                } else {
                    ops.push(MicroOp::RgbToGray(weights));
                    None
                }
            } else {
                None
            };

        // 6j. Encode to destination color model (`Xyz`, `Oklab`, `Perceptual`, or `Oetf`).
        match &dst.color() {
            ColorSpace::Xyz { white_point, .. } => {
                if !already_in_dst_xyz {
                    let m = cur_primaries
                        .rgb_to_xyz_f32(*white_point)
                        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                    ops.push(MicroOp::Gamut3x3(m));
                }
                clamped_color = false;
            }
            ColorSpace::Oklab { .. } => {
                #[cfg(not(feature = "oklab"))]
                return Err(err_at(ConvertError::FeatureRequired("oklab")));
                #[cfg(feature = "oklab")]
                {
                    let space = cur_primaries
                        .oklab_space()
                        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                    ops.push(MicroOp::RgbToOklab(*space.rgb_to_lms().rows()));
                    clamped_color = false;
                }
            }
            ColorSpace::Perceptual { space, .. } => {
                #[cfg(not(feature = "perceptual"))]
                {
                    let _ = space;
                    return Err(err_at(ConvertError::FeatureRequired("perceptual")));
                }
                #[cfg(feature = "perceptual")]
                {
                    let perceptual_std = match cur_primaries {
                        RgbPrimaries::Standard(p) => p,
                        RgbPrimaries::Custom(_) => {
                            let m = cur_primaries
                                .gamut_matrix_to(RgbPrimaries::BT709)
                                .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                            ops.push(MicroOp::Gamut3x3(m));
                            Primaries::Bt709
                        }
                    };
                    ops.push(MicroOp::RgbToPerceptual {
                        space: *space,
                        primaries: perceptual_std,
                        diffuse_white: white,
                    });
                    clamped_color = false;
                }
            }
            ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. } => {
                if need_linear_space && !dst_hlg_tf.is_linear() {
                    let pq_inv_scale = if dst_is_pq {
                        white_nits / 10_000.0
                    } else {
                        1.0
                    };
                    ops.push(MicroOp::Oetf {
                        transfer: dst_hlg_tf,
                        pq_inv_scale,
                        #[cfg(feature = "hdr-transfers")]
                        hlg: dst_prepared_hlg,
                        preserve_extended,
                        gray_only: matches!(dst.color(), ColorSpace::Gray { .. })
                            && !defer_encoded_luma,
                    });
                    if !preserve_extended && !dst_hlg_tf.is_hdr() {
                        clamped_color = true;
                    }
                }
            }
            _ => return Err(err_at(ConvertError::UnsupportedRoute)),
        }

        if let Some(weights) = deferred_luma_weights {
            ops.push(MicroOp::RgbToGray(weights));
        }

        // 6k. Destination alpha normalization / premultiplication.
        let mut alpha_filled_opaque = matte_color.is_some()
            || !src.layout().order().has_alpha_slot()
            || src.color().alpha() == AlphaMode::Opaque;
        if matches!(dst.color().alpha(), AlphaMode::Opaque) {
            ops.push(MicroOp::FillOpaqueAlpha);
            alpha_filled_opaque = true;
        }
        if dst_premul && (need_linear_space || !src_premul) {
            ops.push(MicroOp::Premul);
        }

        // 6l. Destination narrow range compression.
        if dst_range == SignalRange::Narrow
            && (range_change || need_linear_space || !dst_hlg_tf.is_linear() || narrow_depth_change)
        {
            ops.push(MicroOp::CompressNarrow {
                bits: dst_bits,
                clip_nominal: policy.gamut == GamutPolicy::Clip,
            });
        }

        let src_opaque_alpha = src.color().alpha() == AlphaMode::Opaque;
        let safe_no_subnormals = !has_relative_white_rescale
            && !src.layout().sample().is_float()
            && dst.layout().sample() == SampleType::F32
            && matches!(src.layout().sample(), SampleType::U8 | SampleType::U16)
            && !pre.gamut_narrows
            && !is_hdr_to_sdr
            && matte_color.is_none()
            && matches!(
                (src_tf, dst_tf),
                (Transfer::Srgb, Transfer::Linear)
                    | (Transfer::Linear, Transfer::Srgb)
                    | (Transfer::Linear, Transfer::Linear)
                    | (Transfer::Srgb, Transfer::Srgb)
            );
        let output_claims = derive_output_facts_math(
            src,
            dst,
            policy.source_claims,
            clamped_color,
            alpha_filled_opaque,
            matte_color.is_some(),
            false,
            safe_no_subnormals,
        );

        Ok(Self {
            src: src.clone(),
            dst: dst.clone(),
            exec: RowExec::Strip {
                ops,
                src_opaque_alpha,
            },
            depth_policy: policy.depth,
            accel,
            output_claims,
        })
    }

    fn build_cms(
        src: PixelFormat,
        dst: PixelFormat,
        policy: &ConvertPolicy,
        matte_active: bool,
        accel: Accelerators,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        // CMS backends do not composite linear mattes, convert premultiplied alpha,
        // apply Bayer ordered dithering, or run OKLch soft gamut compression.
        if matte_active
            || src.color().alpha() == AlphaMode::Premultiplied
            || dst.color().alpha() == AlphaMode::Premultiplied
            || policy.depth == DepthPolicy::OrderedDither
            || policy.gamut == GamutPolicy::SoftCompress
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let cms = policy
            .cms
            .as_ref()
            .ok_or_else(|| err_at(ConvertError::CmsRequired))?;
        let transform = cms.build_transform(&src, &dst, pulse)?;
        let depth = if dst.layout().sample() == SampleType::U8 && dst.layout().packing().is_full() {
            ExactDepth::new(SampleType::U8, color_range(dst.color()), 8, 8).ok()
        } else {
            None
        };
        let all_opaque = matches!(
            dst.color().alpha(),
            AlphaMode::None | AlphaMode::Opaque | AlphaMode::Undefined
        );
        let output_claims = SampleClaims::NONE
            .with_depth(depth)
            .with_all_opaque(all_opaque)
            .with_all_grayscale(matches!(dst.color(), ColorSpace::Gray { .. }))
            .with_binary_alpha(all_opaque);
        let clip_f32_color = policy.gamut == GamutPolicy::Clip
            && dst.layout().sample() == SampleType::F32
            && match &dst.color() {
                ColorSpace::Rgb { transfer, .. }
                | ColorSpace::RgbCustom { transfer, .. }
                | ColorSpace::Gray { transfer, .. } => !transfer.is_hdr(),
                ColorSpace::Icc { .. } => true,
                _ => false,
            };
        Ok(Self {
            output_claims,
            src,
            dst,
            exec: RowExec::Cms {
                transform,
                clip_f32_color,
            },
            depth_policy: policy.depth,
            accel,
        })
    }

    /// Source image specification.
    #[inline]
    #[must_use]
    pub fn source_format(&self) -> &PixelFormat {
        &self.src
    }

    /// Destination image specification.
    #[inline]
    #[must_use]
    pub fn destination_format(&self) -> &PixelFormat {
        &self.dst
    }

    /// Proven [`SampleClaims`] guaranteed on pixels emitted by this plan.
    #[inline]
    #[must_use]
    pub const fn output_claims(&self) -> SampleClaims {
        self.output_claims
    }

    /// Whether this plan executes as a direct byte-copy (`Memcpy`) route with no per-sample work.
    ///
    /// Includes identical `src == dst` (unless unverified `AlphaMode::Opaque` requires alpha
    /// canonicalization) as well as same-layout proven-opaque `Straight <-> Premultiplied` or
    /// same-layout metadata relabels that need no pixel transformation.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        matches!(self.exec, RowExec::Byte(ByteFastPath::Memcpy))
    }

    /// Convert a single row of `width_pixels` pixels from `src_row` into `dst_row` with
    /// **zero heap allocation**.
    ///
    /// Uses row index `0` for ordered dithering. When converting a multi-row image with
    /// [`DepthPolicy::OrderedDither`], use [`convert_row_at`](Self::convert_row_at) to pass
    /// the vertical row coordinate so the 2D Bayer 4×4 matrix varies across rows.
    #[inline]
    pub fn convert_row(
        &self,
        src_row: &[u8],
        dst_row: &mut [u8],
        width_pixels: u32,
    ) -> Result<(), At<ConvertError>> {
        self.convert_row_at(0, src_row, dst_row, width_pixels)
    }

    /// Convert a single row of `width_pixels` pixels at vertical coordinate `row_index` from
    /// `src_row` into `dst_row` with **zero heap allocation**.
    ///
    /// `row_index` selects the vertical phase of the 2D Bayer 4×4 matrix under
    /// [`DepthPolicy::OrderedDither`] so strips and bands produce identical dither patterns
    /// to whole-image conversion.
    pub fn convert_row_at(
        &self,
        row_index: u32,
        src_row: &[u8],
        dst_row: &mut [u8],
        width_pixels: u32,
    ) -> Result<(), At<ConvertError>> {
        let w = width_pixels as usize;
        let need_src = w
            .checked_mul(self.src.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        let need_dst = w
            .checked_mul(self.dst.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        if src_row.len() < need_src || dst_row.len() < need_dst {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        if w == 0 {
            return Ok(());
        }
        match &self.exec {
            RowExec::Byte(bp) => {
                bp.exec(
                    &src_row[..need_src],
                    &mut dst_row[..need_dst],
                    w,
                    &self.accel,
                );
                Ok(())
            }
            RowExec::FastRow(fr) => {
                strip::exec_fast_row(
                    fr,
                    &src_row[..need_src],
                    &mut dst_row[..need_dst],
                    w,
                    &self.accel,
                );
                Ok(())
            }
            RowExec::Strip {
                ops,
                src_opaque_alpha,
            } => {
                strip::exec_strip_row(
                    self.src.layout(),
                    self.dst.layout(),
                    ops,
                    self.depth_policy,
                    *src_opaque_alpha,
                    &self.accel,
                    &src_row[..need_src],
                    &mut dst_row[..need_dst],
                    w,
                    row_index,
                );
                Ok(())
            }
            RowExec::Cms {
                transform,
                clip_f32_color,
            } => {
                let dst_active = &mut dst_row[..need_dst];
                transform.transform_row(&src_row[..need_src], dst_active, width_pixels)?;
                if *clip_f32_color {
                    let ch = self.dst.layout().channels();
                    let color_ch = if self.dst.layout().order().has_alpha_slot() {
                        ch - 1
                    } else {
                        ch
                    };
                    if let Ok(floats) = bytemuck::try_cast_slice_mut::<u8, f32>(dst_active) {
                        for px in floats.chunks_exact_mut(ch) {
                            for v in &mut px[..color_ch] {
                                *v = v.clamp(0.0, 1.0);
                            }
                        }
                    } else {
                        let px_bytes = ch * 4;
                        for px in dst_active.chunks_exact_mut(px_bytes) {
                            for slot in px[..color_ch * 4].as_chunks_mut::<4>().0 {
                                let v = f32::from_ne_bytes(*slot).clamp(0.0, 1.0);
                                *slot = v.to_ne_bytes();
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// Zero-allocation sized wrapper allowing any `S: PixelSource + ?Sized` (including
/// `dyn PixelSource` itself) to coerce to `&dyn PixelSource` for monomorphization erasure.
#[repr(transparent)]
pub(crate) struct RefSource<'a, S: PixelSource + ?Sized>(pub(crate) &'a S);

impl<S: PixelSource + ?Sized> PixelSource for RefSource<'_, S> {
    #[inline]
    fn source_width(&self) -> u32 {
        self.0.source_width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        self.0.source_height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        self.0.source_format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        self.0.source_claims()
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        self.0.source_hdr()
    }
    #[inline]
    fn source_origin(&self) -> Option<&zenpixels::ColorOrigin> {
        self.0.source_origin()
    }
    #[inline]
    fn source_orientation(&self) -> zenpixels::Orientation {
        self.0.source_orientation()
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        self.0.source_row(y)
    }
}

/// Zero-allocation sized wrapper allowing any `D: PixelSink + ?Sized` (including
/// `dyn PixelSink` itself) to coerce to `&mut dyn PixelSink` for monomorphization erasure.
#[repr(transparent)]
pub(crate) struct RefSink<'a, D: PixelSink + ?Sized>(pub(crate) &'a mut D);

impl<D: PixelSink + ?Sized> PixelSink for RefSink<'_, D> {
    #[inline]
    fn sink_width(&self) -> u32 {
        self.0.sink_width()
    }
    #[inline]
    fn sink_height(&self) -> u32 {
        self.0.sink_height()
    }
    #[inline]
    fn sink_format(&self) -> &PixelFormat {
        self.0.sink_format()
    }
    #[inline]
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<zenpixels::BufferError>> {
        self.0.sink_row_mut(y)
    }
    #[inline]
    fn sink_finish(&mut self, claims: SampleClaims, hdr: HdrMetadata) {
        self.0.sink_finish(claims, hdr);
    }
    #[inline]
    fn sink_set_origin(&mut self, origin: zenpixels::ColorOrigin) {
        self.0.sink_set_origin(origin);
    }
    #[inline]
    fn sink_set_orientation(&mut self, orientation: zenpixels::Orientation) {
        self.0.sink_set_orientation(orientation);
    }
}

/// Whole-image conversion plan supporting streaming HDR peak measurement
/// ([`PeakSource::Measured`]), container metadata peaks ([`PeakSource::Declared`]),
/// and uniform execution across [`PixelView`] and single-slab or banded [`PixelBuf`].
#[derive(Clone, Debug)]
pub struct PixelPlan {
    src: PixelFormat,
    dst: PixelFormat,
    policy: ConvertPolicy,
    peak: PeakSource,
    /// Cached compiled [`RowPlan`] when the route does not depend on per-image
    /// measured/declared HDR peaks or runtime buffer [`SampleClaims`].
    cached_row_plan: Option<RowPlan>,
}

impl PixelPlan {
    /// Policy used to construct this plan (crate-internal for streaming `OutputPlan`).
    #[inline]
    pub(crate) fn policy(&self) -> &ConvertPolicy {
        &self.policy
    }

    /// Validate and construct an image-level conversion plan.
    ///
    /// Accepts either borrowed `&PixelFormat` or owned `PixelFormat` at the call site and borrows
    /// `&ConvertPolicy` (retaining internal clones inside the built plan).
    ///
    /// When the route does not require per-image HDR peak resolution or runtime
    /// buffer facts (`DiscardIfOpaque` / `Forbid` on U16→U8, RGB→Gray, or float→int),
    /// the compiled [`RowPlan`] is built **once** and reused across every `execute` call.
    #[inline]
    pub fn build(
        src: impl AsRef<PixelFormat>,
        dst: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<Self, At<ConvertError>> {
        Self::build_inner(src.as_ref(), dst.as_ref(), policy, peak, None)
    }

    /// Build a reusable [`PixelPlan`] with optional cooperative cancellation and progress via
    /// `pulse` (forwarded to [`CmsBackend::build_transform`](crate::CmsBackend::build_transform)
    /// and [`ToneMapper::prepare`](crate::ToneMapper::prepare) when eagerly compiling the row
    /// plan; pass `None` when not needed).
    #[inline]
    pub fn build_with_pulse(
        src: impl AsRef<PixelFormat>,
        dst: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        Self::build_inner(src.as_ref(), dst.as_ref(), policy, peak, pulse)
    }

    #[inline(never)]
    fn build_inner(
        src: &PixelFormat,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Self, At<ConvertError>> {
        let u16_narrowable = src.layout().sample() == SampleType::U16
            && src.layout().packing().is_full()
            && !dst.layout().sample().is_float()
            && color_range(src.color()) == color_range(dst.color())
            && same_color_meaning(src.color(), dst.color())
            && is_depth_reducing(src, dst, policy.source_claims);

        let reassociates_alpha = matches!(
            (src.color().alpha(), dst.color().alpha()),
            (AlphaMode::Straight, AlphaMode::Premultiplied)
                | (AlphaMode::Premultiplied, AlphaMode::Straight)
        );

        let needs_runtime_facts = (src == dst
            && src.color().alpha() == AlphaMode::Opaque
            && src.layout().order().has_alpha_slot()
            && !policy.source_claims.all_opaque)
            || (policy.alpha == AlphaPolicy::DiscardIfOpaque
                && matches!(
                    src.color().alpha(),
                    AlphaMode::Straight | AlphaMode::Premultiplied
                )
                && matches!(
                    dst.color().alpha(),
                    AlphaMode::None | AlphaMode::Undefined | AlphaMode::Opaque
                )
                && !policy.source_claims.all_opaque)
            || (policy.depth == DepthPolicy::Forbid
                && reassociates_alpha
                && !policy.source_claims.all_opaque)
            || (policy.depth == DepthPolicy::Forbid && u16_narrowable)
            || ((policy.depth == DepthPolicy::Forbid || policy.gamut == GamutPolicy::Forbid)
                && !matches!(src.color(), ColorSpace::Gray { .. })
                && matches!(dst.color(), ColorSpace::Gray { .. })
                && !policy.source_claims.all_grayscale)
            || (policy.gamut == GamutPolicy::Forbid
                && src.layout().sample().is_float()
                && !dst.layout().sample().is_float()
                && !policy.source_claims.float.is_unit_interval());

        let is_hdr_tonemap = color_transfer(src.color()).is_hdr()
            && !color_transfer(dst.color()).is_hdr()
            && matches!(
                dst.color(),
                ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
            )
            && policy.tone_map_hdr_to_sdr;

        let is_linear_hdr_candidate =
            is_scene_linear_hdr_candidate(src, dst) && policy.tone_map_hdr_to_sdr;

        let mapper_needs_runtime_peak = (is_hdr_tonemap
            && !matches!(peak, PeakSource::Fixed(_))
            && resolve_tone_mapper(policy)
                .map(|m| m.requirements().source_peak_nits && m.baked_peaks().is_none())
                .unwrap_or(true))
            || (is_linear_hdr_candidate && !matches!(peak, PeakSource::Fixed(_)));

        if !needs_runtime_facts && !mapper_needs_runtime_peak {
            let fixed_peak = match peak {
                PeakSource::Fixed(n) => {
                    if is_linear_hdr_candidate {
                        let ceiling = linear_sdr_ceiling_nits(src, dst, policy);
                        if n.nits() > ceiling * (1.0 + 1e-4) {
                            Some(n)
                        } else {
                            None
                        }
                    } else {
                        Some(n)
                    }
                }
                _ => None,
            };
            let compiled = RowPlan::build_inner(src, dst, policy, fixed_peak, pulse)?;
            return Ok(Self {
                src: src.clone(),
                dst: dst.clone(),
                policy: policy.clone(),
                peak,
                cached_row_plan: Some(compiled),
            });
        }

        // Validate structural/policy compatibility without needlessly invoking CMS/mapper twice.
        let mut probe_policy = policy.clone();
        if src != dst && (probe_policy.alpha == AlphaPolicy::DiscardIfOpaque || reassociates_alpha)
        {
            probe_policy.source_claims.all_opaque = true;
        }
        if probe_policy.depth == DepthPolicy::Forbid && u16_narrowable {
            let sr = color_range(src.color());
            let min_c = min_color_bits(dst).max(if sr == SignalRange::Narrow { 8 } else { 1 });
            let min_a = if dst.layout().order().has_alpha_slot() {
                raw_channel_bits(dst, dst.layout().channels() - 1).min(16)
            } else {
                16
            };
            probe_policy.source_claims.depth =
                ExactDepth::new(SampleType::U16, sr, min_c.min(16), min_a.max(1)).ok();
        }
        if (probe_policy.depth == DepthPolicy::Forbid || probe_policy.gamut == GamutPolicy::Forbid)
            && !matches!(src.color(), ColorSpace::Gray { .. })
            && matches!(dst.color(), ColorSpace::Gray { .. })
        {
            probe_policy.source_claims.all_grayscale = true;
        }
        if probe_policy.gamut == GamutPolicy::Forbid
            && src.layout().sample().is_float()
            && !dst.layout().sample().is_float()
        {
            probe_policy.source_claims.float = FloatClaims::UNIT_INTERVAL;
        }
        let pre = preflight_and_classify(src, dst, &probe_policy)?;
        if !pre.uses_cms {
            let test_peak = match peak {
                PeakSource::Fixed(n) => Some(n),
                _ if is_hdr_tonemap => Some(Nits::new_positive_or_panic(1000.0)),
                _ => None,
            };
            let _ = RowPlan::build_inner(src, dst, &probe_policy, test_peak, pulse)?;
        }
        Ok(Self {
            src: src.clone(),
            dst: dst.clone(),
            policy: policy.clone(),
            peak,
            cached_row_plan: None,
        })
    }

    /// Execute into an existing [`PixelSink`] (`PixelViewMut`, `PixelBuf`, `BandedBuf`)
    /// with O(1) row scratch memory (never allocates a full-image F32 temporary!).
    #[inline]
    pub fn execute_into<S: PixelSource + ?Sized, D: PixelSink + ?Sized>(
        &self,
        src: &S,
        dst: &mut D,
    ) -> Result<(), At<ConvertError>> {
        self.execute_into_dyn(&RefSource(src), &mut RefSink(dst), None)
    }

    /// Execute into an existing [`PixelSink`] with optional cooperative cancellation and
    /// row progress via `pulse` (pass `None` when not needed).
    #[inline]
    pub fn execute_into_with_pulse<S: PixelSource + ?Sized, D: PixelSink + ?Sized>(
        &self,
        src: &S,
        dst: &mut D,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        self.execute_into_dyn(&RefSource(src), &mut RefSink(dst), pulse)
    }

    #[inline(never)]
    fn execute_into_dyn(
        &self,
        src: &dyn PixelSource,
        dst: &mut dyn PixelSink,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        let w = src.source_width();
        let h = src.source_height();
        if dst.sink_width() != w || dst.sink_height() != h {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        if src.source_format() != &self.src || dst.sink_format() != &self.dst {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }

        let merged_src_facts = merge_facts(self.policy.source_claims, src.source_claims());
        let built_plan: RowPlan;
        let row_plan: &RowPlan = if let Some(cached) = &self.cached_row_plan {
            Self::run_rows_dyn(cached, src, dst, w, h, pulse)?;
            cached
        } else {
            let mut eff_policy = self.policy.clone();
            eff_policy.source_claims = merged_src_facts;
            if let Some(p) = pulse
                && self.needs_measured_peak_pass(&eff_policy)
            {
                let rows = u64::from(h);
                built_plan = Stages::new(
                    p,
                    &[
                        PhaseSpec::new("measure-peak", 1, Total::Exact(rows)).units("rows"),
                        PhaseSpec::new("convert", 3, Total::Exact(rows)).units("rows"),
                    ],
                )
                .complete_with_classified(is_stop_at, |stages| {
                    let resolved_peak = stages.run_classified(is_stop_at, |st| {
                        self.resolve_peak_dyn(src, &eff_policy, Some(st))
                    })?;
                    stages.run_classified(is_stop_at, |st| {
                        let plan = RowPlan::build_inner(
                            &self.src,
                            &self.dst,
                            &eff_policy,
                            resolved_peak,
                            Some(st),
                        )?;
                        Self::run_rows_dyn(&plan, src, dst, w, h, Some(st))?;
                        Ok(plan)
                    })
                })?;
            } else {
                let resolved_peak = self.resolve_peak_dyn(src, &eff_policy, pulse)?;
                built_plan =
                    RowPlan::build_inner(&self.src, &self.dst, &eff_policy, resolved_peak, pulse)?;
                Self::run_rows_dyn(&built_plan, src, dst, w, h, pulse)?;
            }
            &built_plan
        };

        finish_conversion(row_plan, src, dst, &self.policy);
        Ok(())
    }

    #[inline(never)]
    fn run_rows_dyn(
        row_plan: &RowPlan,
        src: &dyn PixelSource,
        dst: &mut dyn PixelSink,
        w: u32,
        h: u32,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        for y in 0..h {
            let dst_row = dst
                .sink_row_mut(y)
                .map_err(|e| err_at((*e.error()).into()))?;
            row_plan.convert_row_at(y, src.source_row(y), dst_row, w)?;
            step_pulse(pulse, 1)?;
        }
        Ok(())
    }

    /// Execute into a freshly allocated tightly packed [`PixelBuf`].
    #[inline]
    pub fn execute<S: PixelSource + ?Sized>(&self, src: &S) -> Result<PixelBuf, At<ConvertError>> {
        self.execute_dyn(&RefSource(src), None)
    }

    /// Execute into a freshly allocated tightly packed [`PixelBuf`] with optional cooperative
    /// cancellation and row progress via `pulse` (pass `None` when not needed).
    #[inline]
    pub fn execute_with_pulse<S: PixelSource + ?Sized>(
        &self,
        src: &S,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.execute_dyn(&RefSource(src), pulse)
    }

    #[inline(never)]
    fn execute_dyn(
        &self,
        src: &dyn PixelSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        // Validate source spec BEFORE allocating destination memory!
        if src.source_format() != &self.src {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let mut out = PixelBuf::new(src.source_width(), src.source_height(), self.dst.clone())
            .map_err(|e| err_at((*e.error()).into()))?;
        self.execute_into_dyn(src, &mut out, pulse)?;
        Ok(out)
    }

    /// One-shot conversion from any [`PixelSource`] ([`PixelBuf`], [`PixelView`],
    /// banded [`PixelBuf`], or `dyn PixelSource`) into a newly allocated
    /// tightly packed [`PixelBuf`].
    ///
    /// Resolves HDR source peak via [`PeakSource::Measured`] **only when HDR→SDR tone mapping
    /// actually requires it**; for explicit peak control (`Declared` / `Fixed`), use
    /// [`PixelPlan::convert_with_peak`].
    #[inline]
    pub fn convert<S: PixelSource + ?Sized>(
        src: &S,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            &RefSource(src),
            destination_format.as_ref(),
            policy,
            PeakSource::Measured,
            None,
        )
    }

    /// One-shot layout-retargeting conversion preserving the source [`ColorSpace`].
    ///
    /// Derives the destination format via
    /// [`PixelFormat::with_layout_adapting_alpha`](zenpixels::PixelFormat::with_layout_adapting_alpha)
    /// and converts via [`PixelPlan::convert`].
    #[inline]
    pub fn convert_to_layout<S: PixelSource + ?Sized>(
        src: &S,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let target = src
            .source_format()
            .with_layout_adapting_alpha(layout, added_alpha)
            .map_err(|e| err_at((*e.error()).into()))?;
        Self::convert(src, &target, policy)
    }

    /// Adapt a borrowed [`PixelView<'v>`], `&PixelBuf`, owned [`PixelBuf`], or [`PixelCow<'v>`]
    /// to the lowest-loss, lowest-effort format in `supported` (treated as an unordered set of
    /// supported formats, such as an encoder's format list) under `policy`.
    ///
    /// - On an exact match, borrowed inputs stay [`PixelCow::Borrowed`] preserving `'v` and
    ///   owned [`PixelBuf`] inputs stay [`PixelCow::Owned`] without re-allocating. An
    ///   [`AlphaMode::Opaque`] buffer lacking `SampleClaims::all_opaque` triggers a defensive
    ///   canonicalizing copy so unverified alpha bytes never leak.
    /// - Avoids temporary-view borrow errors (`PixelPlan::adapt(decoded.pixels(), &supported, &policy)`).
    /// - Automatically merges attached [`SampleClaims`] with `policy.source_claims`.
    /// - Uses [`PeakSource::Measured`] with no cancellation pulse. Streaming strip callers
    ///   requiring [`PeakSource::Declared`] or cooperative cancellation should use
    ///   [`OutputPlan::adapt_for_encode_with_pulse`](crate::OutputPlan::adapt_for_encode_with_pulse).
    pub fn adapt<'v>(
        src: impl Into<PixelCow<'v>>,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'v>, At<ConvertError>> {
        let cow = src.into();
        let view = cow.as_view();
        let mut eff_policy = policy.clone();
        eff_policy.source_claims = merge_facts(policy.source_claims, view.attached_claims());
        let chosen =
            crate::negotiate::Negotiate::select_or_err(view.format(), supported, &eff_policy)
                .map_err(err_at)?;
        let needs_opaque_canon = view.format().color().alpha() == AlphaMode::Opaque
            && view.format().layout().order().has_alpha_slot()
            && !eff_policy.source_claims.all_opaque;
        if view.format() == chosen.format() && !needs_opaque_canon {
            return Ok(cow);
        }
        let converted = Self::convert(&view, chosen.format(), &eff_policy)?;
        Ok(PixelCow::Owned(converted))
    }

    /// Adapt a borrowed [`PixelView<'v>`], `&PixelBuf`, owned [`PixelBuf`], or [`PixelCow<'v>`]
    /// to a [`SampleLayout`] in `layouts` while preserving its [`ColorSpace`].
    ///
    /// Selects the **first lossless** candidate in `layouts` order (matching
    /// `zencodec::OutputRequest::Layouts`), even if the native layout appears later in the
    /// slice. Only when no candidate is lossless and `policy` permits loss does it fall back
    /// to ranking candidates by retained precision, effort, and bytes per pixel.
    ///
    /// Same zero-copy, claim-merging, opaque-canonicalization, peak-source, and cancellation
    /// semantics as [`PixelPlan::adapt`].
    pub fn adapt_layouts<'v>(
        src: impl Into<PixelCow<'v>>,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'v>, At<ConvertError>> {
        let cow = src.into();
        let view = cow.as_view();
        let mut eff_policy = policy.clone();
        eff_policy.source_claims = merge_facts(policy.source_claims, view.attached_claims());
        let candidates = layout_candidates_for_source(view.format(), layouts)?;
        let chosen = crate::negotiate::Negotiate::select_or_err_layout_order(
            view.format(),
            &candidates,
            &eff_policy,
        )
        .map_err(err_at)?;
        let needs_opaque_canon = view.format().color().alpha() == AlphaMode::Opaque
            && view.format().layout().order().has_alpha_slot()
            && !eff_policy.source_claims.all_opaque;
        if view.format() == chosen.format() && !needs_opaque_canon {
            return Ok(cow);
        }
        let converted = Self::convert(&view, chosen.format(), &eff_policy)?;
        Ok(PixelCow::Owned(converted))
    }

    pub(crate) fn adapt_source_to<'v, S: PixelSource + ?Sized>(
        src: &S,
        view: Option<PixelView<'v>>,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'v>, At<ConvertError>> {
        if let Some(v) = view {
            return Self::adapt(v, supported, policy);
        }
        let mut eff_policy = policy.clone();
        eff_policy.source_claims = merge_facts(policy.source_claims, src.source_claims());
        let chosen =
            crate::negotiate::Negotiate::select_or_err(src.source_format(), supported, &eff_policy)
                .map_err(err_at)?;
        let converted = Self::convert(src, chosen.format(), &eff_policy)?;
        Ok(PixelCow::Owned(converted))
    }

    pub(crate) fn adapt_source_to_layouts<'v, S: PixelSource + ?Sized>(
        src: &S,
        view: Option<PixelView<'v>>,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'v>, At<ConvertError>> {
        if let Some(v) = view {
            return Self::adapt_layouts(v, layouts, policy);
        }
        let mut eff_policy = policy.clone();
        eff_policy.source_claims = merge_facts(policy.source_claims, src.source_claims());
        let candidates = layout_candidates_for_source(src.source_format(), layouts)?;
        let chosen = crate::negotiate::Negotiate::select_or_err_layout_order(
            src.source_format(),
            &candidates,
            &eff_policy,
        )
        .map_err(err_at)?;
        let converted = Self::convert(src, chosen.format(), &eff_policy)?;
        Ok(PixelCow::Owned(converted))
    }

    /// One-shot conversion from any [`PixelSource`] into a newly allocated [`PixelBuf`]
    /// with an explicit [`PeakSource`] (`Measured`, `Declared`, or `Fixed`).
    #[inline]
    pub fn convert_with_peak<S: PixelSource + ?Sized>(
        src: &S,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            &RefSource(src),
            destination_format.as_ref(),
            policy,
            peak,
            None,
        )
    }

    /// One-shot conversion from any [`PixelSource`] into a newly allocated [`PixelBuf`]
    /// with an explicit [`PeakSource`] and optional cooperative cancellation/progress via
    /// `pulse` (pass `None` when not needed).
    #[inline]
    pub fn convert_with_pulse<S: PixelSource + ?Sized>(
        src: &S,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            &RefSource(src),
            destination_format.as_ref(),
            policy,
            peak,
            pulse,
        )
    }

    #[inline(never)]
    fn convert_with_peak_dyn(
        src: &dyn PixelSource,
        destination_format: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        let plan = Self::build_inner(src.source_format(), destination_format, policy, peak, pulse)?;
        plan.execute_dyn(src, pulse)
    }

    /// One-shot conversion from any [`PixelSource`] into any existing [`PixelSink`]
    /// (`PixelBuf`, [`PixelViewMut`](zenpixels::PixelViewMut), or
    /// banded [`PixelBuf`]) with O(1) row scratch memory.
    ///
    /// Resolves HDR source peak via [`PeakSource::Measured`] **only when HDR→SDR tone mapping
    /// actually requires it**; for explicit peak control, use [`PixelPlan::convert_into_with_peak`].
    #[inline]
    pub fn convert_into<S: PixelSource + ?Sized, D: PixelSink + ?Sized>(
        src: &S,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        Self::convert_into_with_peak_dyn(
            &RefSource(src),
            &mut RefSink(dst),
            policy,
            PeakSource::Measured,
            None,
        )
    }

    /// One-shot conversion from any [`PixelSource`] into any [`PixelSink`] with an explicit
    /// [`PeakSource`].
    #[inline]
    pub fn convert_into_with_peak<S: PixelSource + ?Sized, D: PixelSink + ?Sized>(
        src: &S,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        Self::convert_into_with_peak_dyn(&RefSource(src), &mut RefSink(dst), policy, peak, None)
    }

    /// One-shot conversion from any [`PixelSource`] into any [`PixelSink`] with an explicit
    /// [`PeakSource`] and optional cooperative cancellation/progress via `pulse` (pass `None`
    /// when not needed).
    #[inline]
    pub fn convert_into_with_pulse<S: PixelSource + ?Sized, D: PixelSink + ?Sized>(
        src: &S,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        Self::convert_into_with_peak_dyn(&RefSource(src), &mut RefSink(dst), policy, peak, pulse)
    }

    #[inline(never)]
    fn convert_into_with_peak_dyn(
        src: &dyn PixelSource,
        dst: &mut dyn PixelSink,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        let plan = Self::build_inner(src.source_format(), dst.sink_format(), policy, peak, pulse)?;
        plan.execute_into_dyn(src, dst, pulse)
    }

    /// One-shot conversion from any [`PixelSource`] to full-range sRGB `RGB8` under
    /// [`ConvertPolicy::codec_fit`] (includes `AlphaPolicy::DiscardIfOpaque`, BT.2408 diffuse
    /// white, and 1000-nit reference HLG rendering so PQ/HLG HDR sources convert cleanly).
    ///
    /// `DiscardIfOpaque` is a **metadata-only** check (`AlphaMode::None`, `AlphaMode::Opaque`,
    /// `AlphaMode::Undefined`, or `src.source_claims().all_opaque == true`) — it does **not** scan
    /// pixels. For straight-alpha buffers whose pixels happen to be opaque, run
    /// [`PixelScanExt::measure_claims`](crate::PixelScanExt::measure_claims) first (or pass [`AlphaPolicy::CompositeOnto`] /
    /// [`AlphaPolicy::DiscardUnchecked`] to [`PixelPlan::convert`]).
    #[doc(alias = "to_rgb8")]
    #[inline]
    pub fn to_rgb8_if_opaque<S: PixelSource + ?Sized>(
        src: &S,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::to_rgb8_if_opaque_dyn(&RefSource(src))
    }

    #[inline(never)]
    fn to_rgb8_if_opaque_dyn(src: &dyn PixelSource) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            src,
            &zenpixels::formats::RGB8_SRGB,
            &ConvertPolicy::codec_fit(),
            PeakSource::Measured,
            None,
        )
    }

    /// One-shot conversion from any [`PixelSource`] to full-range sRGB straight-alpha `RGBA8`
    /// under [`ConvertPolicy::codec_fit`] (HDR-safe for PQ and HLG inputs via BT.2408 diffuse
    /// white and 1000-nit reference HLG rendering).
    #[inline]
    pub fn to_rgba8<S: PixelSource + ?Sized>(src: &S) -> Result<PixelBuf, At<ConvertError>> {
        Self::to_rgba8_dyn(&RefSource(src))
    }

    #[inline(never)]
    fn to_rgba8_dyn(src: &dyn PixelSource) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            src,
            &zenpixels::formats::RGBA8_SRGB,
            &ConvertPolicy::codec_fit(),
            PeakSource::Measured,
            None,
        )
    }

    /// One-shot conversion from any [`PixelSource`] to full-range sRGB `GRAY8` (encoded Y' luma
    /// by default) under [`ConvertPolicy::codec_fit`] (includes `AlphaPolicy::DiscardIfOpaque`,
    /// BT.2408 diffuse white, and 1000-nit reference HLG rendering).
    ///
    /// `DiscardIfOpaque` is a **metadata-only** check (`AlphaMode::None`, `AlphaMode::Opaque`,
    /// `AlphaMode::Undefined`, or `src.source_claims().all_opaque == true`) — it does **not** scan
    /// pixels. For straight-alpha buffers whose pixels happen to be opaque, run
    /// [`PixelScanExt::measure_claims`](crate::PixelScanExt::measure_claims) first (or pass [`AlphaPolicy::CompositeOnto`] /
    /// [`AlphaPolicy::DiscardUnchecked`] to [`PixelPlan::convert`]).
    #[doc(alias = "to_gray8")]
    #[inline]
    pub fn to_gray8_if_opaque<S: PixelSource + ?Sized>(
        src: &S,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::to_gray8_if_opaque_dyn(&RefSource(src))
    }

    #[inline(never)]
    fn to_gray8_if_opaque_dyn(src: &dyn PixelSource) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            src,
            &zenpixels::formats::GRAY8_SRGB,
            &ConvertPolicy::codec_fit(),
            PeakSource::Measured,
            None,
        )
    }

    /// One-shot conversion from any [`PixelSource`] to full-range sRGB straight-alpha `BGRA8`
    /// under [`ConvertPolicy::codec_fit`] (HDR-safe for PQ and HLG inputs via BT.2408 diffuse
    /// white and 1000-nit reference HLG rendering).
    #[inline]
    pub fn to_bgra8<S: PixelSource + ?Sized>(src: &S) -> Result<PixelBuf, At<ConvertError>> {
        Self::to_bgra8_dyn(&RefSource(src))
    }

    #[inline(never)]
    fn to_bgra8_dyn(src: &dyn PixelSource) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_with_peak_dyn(
            src,
            &zenpixels::formats::BGRA8_SRGB,
            &ConvertPolicy::codec_fit(),
            PeakSource::Measured,
            None,
        )
    }

    pub(crate) fn needs_measured_peak_pass(&self, policy: &ConvertPolicy) -> bool {
        if self.peak != PeakSource::Measured || !policy.tone_map_hdr_to_sdr {
            return false;
        }
        let is_transfer_hdr = color_transfer(self.src.color()).is_hdr()
            && !color_transfer(self.dst.color()).is_hdr()
            && matches!(
                self.dst.color(),
                ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
            );
        let is_linear_hdr_cand = is_scene_linear_hdr_candidate(&self.src, &self.dst);
        if is_linear_hdr_cand {
            return !policy.source_claims.float.is_unit_interval();
        }
        if !is_transfer_hdr {
            return false;
        }
        resolve_tone_mapper(policy)
            .map(|m| m.requirements().source_peak_nits && m.baked_peaks().is_none())
            .unwrap_or(true)
    }

    #[inline(never)]
    pub(crate) fn resolve_peak_dyn(
        &self,
        src: &dyn PixelSource,
        policy: &ConvertPolicy,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Option<Nits>, At<ConvertError>> {
        let is_transfer_hdr = color_transfer(self.src.color()).is_hdr()
            && !color_transfer(self.dst.color()).is_hdr()
            && matches!(
                self.dst.color(),
                ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
            );
        let is_linear_hdr_cand = is_scene_linear_hdr_candidate(&self.src, &self.dst);

        if (!is_transfer_hdr && !is_linear_hdr_cand) || !policy.tone_map_hdr_to_sdr {
            return Ok(None);
        }

        if is_linear_hdr_cand {
            let ceiling = linear_sdr_ceiling_nits(&self.src, &self.dst, policy);
            let threshold = ceiling * (1.0 + 1e-4);
            return match self.peak {
                PeakSource::Fixed(n) => {
                    if n.nits() > threshold {
                        Ok(Some(n))
                    } else {
                        Ok(None)
                    }
                }
                PeakSource::Declared => {
                    let hdr = src.source_hdr();
                    if let Some(cll) = hdr.content_light_level
                        && f32::from(cll.max_content_light_level) > threshold
                        && let Some(n) = Nits::new_positive(f32::from(cll.max_content_light_level))
                    {
                        return Ok(Some(n));
                    }
                    if let Some(md) = hdr.mastering
                        && md.max_luminance > threshold
                        && let Some(n) = Nits::new_positive(md.max_luminance)
                    {
                        return Ok(Some(n));
                    }
                    Ok(None)
                }
                PeakSource::Measured => {
                    if policy.source_claims.float.is_unit_interval() {
                        return Ok(None);
                    }
                    let white = self
                        .src
                        .color()
                        .diffuse_white()
                        .or_else(|| self.dst.color().diffuse_white())
                        .or(policy.diffuse_white)
                        .unwrap_or(DiffuseWhite::BT2408);
                    let measured = crate::measure::measure_max_nits_streaming_dyn(
                        src,
                        white,
                        policy.hlg_rendering,
                        pulse,
                    )?;
                    if measured > threshold {
                        Ok(Nits::new_positive(measured))
                    } else {
                        Ok(None)
                    }
                }
                _ => Err(err_at(ConvertError::UnsupportedRoute)),
            };
        }

        if let Ok(mapper) = resolve_tone_mapper(policy)
            && (!mapper.requirements().source_peak_nits || mapper.baked_peaks().is_some())
        {
            return Ok(None);
        }
        match self.peak {
            PeakSource::Fixed(n) => Ok(Some(n)),
            PeakSource::Declared => {
                let hdr = src.source_hdr();
                if let Some(cll) = hdr.content_light_level
                    && cll.max_content_light_level > 0
                    && let Some(n) = Nits::new_positive(f32::from(cll.max_content_light_level))
                {
                    return Ok(Some(n));
                }
                if let Some(md) = hdr.mastering
                    && let Some(n) = Nits::new_positive(md.max_luminance)
                {
                    return Ok(Some(n));
                }
                Err(err_at(ConvertError::MissingDeclaredPeak))
            }
            PeakSource::Measured => {
                let white = self
                    .src
                    .color()
                    .diffuse_white()
                    .or_else(|| self.dst.color().diffuse_white())
                    .or(policy.diffuse_white)
                    .unwrap_or(DiffuseWhite::BT2408);
                let measured = crate::measure::measure_max_nits_streaming_dyn(
                    src,
                    white,
                    policy.hlg_rendering,
                    pulse,
                )?;
                Ok(Some(
                    Nits::new_positive(measured.max(policy.sdr_peak.nits()))
                        .unwrap_or(policy.sdr_peak),
                ))
            }
            _ => Err(err_at(ConvertError::UnsupportedRoute)),
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl<T: Sealed + ?Sized> Sealed for &T {}
    impl Sealed for zenpixels::PixelBuf {}
    impl Sealed for zenpixels::PixelView<'_> {}
    impl Sealed for zenpixels::PixelViewMut<'_> {}
    impl Sealed for zenpixels::BandView<'_> {}
    impl Sealed for zenpixels::PixelCow<'_> {}
    impl Sealed for dyn zenpixels::PixelSource + '_ {}
    impl Sealed for zenpixels::PlanarView<'_> {}
    impl Sealed for zenpixels::PlanarBuf {}
    impl Sealed for zenpixels::ImageSignalView<'_> {}
    impl Sealed for zenpixels::ImageSignal {}
    impl Sealed for zenpixels::ImageView<'_> {}
    impl Sealed for zenpixels::ImageBuf {}
}

/// Unified ergonomic one-shot conversion methods across packed (`PixelBuf`, `PixelView`,
/// `PixelViewMut`, `BandView`, `PixelCow`, `dyn PixelSource`), planar (`PlanarView`, `PlanarBuf`),
/// polymorphic signal (`ImageSignalView`, `ImageSignal`), and multi-group image (`ImageView`,
/// `ImageBuf`) carriers.
///
/// Also re-exported as [`ConvertExt`] so callers can import either name without ambiguity.
/// Packed sources forward into [`PixelPlan`]'s type-erased execution core; planar and multi-layer
/// sources route through [`ConvertPlan`](crate::ConvertPlan) (taking a 1-pass SIMD fast path when
/// bit-exact, or bounded 16-row streaming otherwise, and refusing unacknowledged gain maps on
/// `ImageView` / `ImageBuf`).
pub trait PixelConvertExt: sealed::Sealed {
    /// Convert `self` into a newly allocated tightly packed [`PixelBuf`].
    ///
    /// Resolves HDR source peak via [`PeakSource::Measured`] only when HDR→SDR tone mapping
    /// requires it; use [`convert_to_with_peak`](Self::convert_to_with_peak) for explicit control.
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>>;

    /// Convert `self` to a new [`SampleLayout`] while preserving `self`'s [`ColorSpace`]
    /// and adapting [`AlphaMode`] via [`PixelFormat::with_layout_adapting_alpha`](zenpixels::PixelFormat::with_layout_adapting_alpha).
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>>;

    /// Convert `self` into a newly allocated [`PixelBuf`] with an explicit [`PeakSource`].
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>>;

    /// Convert `self` directly into any existing [`PixelSink`] (`PixelBuf`,
    /// [`PixelViewMut`](zenpixels::PixelViewMut), or banded [`PixelBuf`]).
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>>;

    /// Convert `self` directly into any existing [`PixelSink`] with an explicit [`PeakSource`].
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>>;

    /// Convert `self` to full-range sRGB `RGB8` under [`ConvertPolicy::codec_fit`], refusing
    /// unproven alpha discard (`AlphaPolicy::DiscardIfOpaque`) while handling PQ/HLG HDR sources
    /// cleanly via BT.2408 diffuse white and 1000-nit reference HLG rendering.
    ///
    /// The alpha-discard decision trusts the source format and attached facts.
    /// To prove opacity from the bytes of an owned buffer, use
    /// [`PixelBuf::into_opaque_verified`] before conversion.
    #[doc(alias = "to_rgb8")]
    #[inline]
    fn to_rgb8_if_opaque(&self) -> Result<PixelBuf, At<ConvertError>> {
        self.convert_to(&zenpixels::formats::RGB8_SRGB, &ConvertPolicy::codec_fit())
    }

    /// Convert `self` to full-range sRGB straight-alpha `RGBA8` under [`ConvertPolicy::codec_fit`]
    /// (HDR-safe for PQ and HLG sources).
    #[inline]
    fn to_rgba8(&self) -> Result<PixelBuf, At<ConvertError>> {
        self.convert_to(&zenpixels::formats::RGBA8_SRGB, &ConvertPolicy::codec_fit())
    }

    /// Convert `self` to full-range sRGB `GRAY8` under [`ConvertPolicy::codec_fit`], refusing
    /// unproven alpha discard (`AlphaPolicy::DiscardIfOpaque`) while handling PQ/HLG HDR sources
    /// cleanly.
    ///
    /// The alpha-discard decision trusts the source format and attached facts.
    /// To prove opacity from the bytes of an owned buffer, use
    /// [`PixelBuf::into_opaque_verified`] before conversion.
    #[doc(alias = "to_gray8")]
    #[inline]
    fn to_gray8_if_opaque(&self) -> Result<PixelBuf, At<ConvertError>> {
        self.convert_to(&zenpixels::formats::GRAY8_SRGB, &ConvertPolicy::codec_fit())
    }

    /// Convert `self` to full-range sRGB straight-alpha `BGRA8` under [`ConvertPolicy::codec_fit`]
    /// (HDR-safe for PQ and HLG sources).
    #[inline]
    fn to_bgra8(&self) -> Result<PixelBuf, At<ConvertError>> {
        self.convert_to(&zenpixels::formats::BGRA8_SRGB, &ConvertPolicy::codec_fit())
    }

    /// Negotiate the lowest-loss, lowest-effort match from `supported` under `policy`,
    /// Adapt `self` to the lowest-loss, lowest-effort format in `supported` (treated as an
    /// unordered set of supported formats, such as an encoder's format list) under `policy`,
    /// borrowing **zero-copy** (`PixelCow::Borrowed`) when `self` is packed and already matches.
    ///
    /// - For temporary views (`decoded.pixels()`), call [`PixelPlan::adapt`] instead to keep
    ///   the underlying buffer's lifetime.
    /// - Automatically merges attached [`SampleClaims`] with `policy.source_claims`. An
    ///   [`AlphaMode::Opaque`] buffer lacking `SampleClaims::all_opaque` triggers a defensive
    ///   canonicalizing copy on identity hit.
    /// - Uses [`PeakSource::Measured`] with no cancellation pulse; streaming strip callers
    ///   should use [`OutputPlan::adapt_for_encode_with_pulse`](crate::OutputPlan::adapt_for_encode_with_pulse).
    /// - On [`ImageBuf`](zenpixels::ImageBuf) / [`ImageView`](zenpixels::ImageView), refuses
    ///   any attached auxiliary group ([`ConvertError::AuxiliaryGroupsPresent`]); call
    ///   `.primary()` first to drop auxiliary groups explicitly. (Legacy [`convert_to`](Self::convert_to)
    ///   refuses only gain maps in 0.6.)
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>>;

    /// Adapt `self` to a [`SampleLayout`] in `layouts` under `policy` while preserving
    /// `self`'s [`ColorSpace`], borrowing **zero-copy** (`PixelCow::Borrowed`) on hit.
    ///
    /// Selects the **first lossless** layout in `layouts` order (matching
    /// `zencodec::OutputRequest::Layouts`), falling back to lowest-loss ranking only when no
    /// layout is lossless and `policy` permits loss.
    ///
    /// - When adding an alpha slot to an opaque source (`RGB8 -> BGRA8`), labels it
    ///   [`AlphaMode::Opaque`] (or [`AlphaMode::Undefined`] for padded slots like `BGRX8`).
    /// - Pure same-sample-type byte-order/layout reordering works on [`ColorSpace::Untagged`].
    /// - For temporary views (`decoded.pixels()`), call [`PixelPlan::adapt_layouts`].
    /// - Uses [`PeakSource::Measured`] with no cancellation pulse, copies unverified
    ///   [`AlphaMode::Opaque`] buffers defensively, and refuses any auxiliary group on
    ///   [`ImageBuf`](zenpixels::ImageBuf) / [`ImageView`](zenpixels::ImageView) until
    ///   `.primary()` is called.
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>>;
}

/// Canonical unified alias for [`PixelConvertExt`].
pub use PixelConvertExt as ConvertExt;

fn layout_candidates_for_source(
    src: &PixelFormat,
    layouts: &[SampleLayout],
) -> Result<Vec<PixelFormat>, At<ConvertError>> {
    if layouts.is_empty() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let mut candidates = Vec::new();
    candidates
        .try_reserve(layouts.len())
        .map_err(|_| err_at(ConvertError::AllocationFailed))?;
    for &layout in layouts {
        if let Ok(fmt) = src.with_layout_adapting_alpha(layout, AlphaMode::Opaque) {
            candidates.push(fmt);
            continue;
        }
        let order = layout.order();
        let target_alpha = if order.has_padding_slot() {
            AlphaMode::Undefined
        } else if order.has_alpha_slot() {
            match src.color().alpha() {
                AlphaMode::None | AlphaMode::Undefined => AlphaMode::Opaque,
                existing => existing,
            }
        } else {
            AlphaMode::None
        };
        let cross_family = match *src.color() {
            ColorSpace::Gray {
                transfer,
                range,
                diffuse_white,
                ..
            } if order.is_rgb_family() => Some(ColorSpace::rgb(
                Primaries::Bt709,
                transfer,
                range,
                target_alpha,
                diffuse_white,
            )),
            ColorSpace::Rgb {
                transfer,
                range,
                diffuse_white,
                ..
            }
            | ColorSpace::RgbCustom {
                transfer,
                range,
                diffuse_white,
                ..
            } if order.is_gray_family() => Some(ColorSpace::gray(
                transfer,
                range,
                target_alpha,
                diffuse_white,
            )),
            ColorSpace::Untagged { .. }
                if src.layout().order().is_rgb_family() && order.is_gray_family() =>
            {
                Some(ColorSpace::untagged(order.channels() as u8, target_alpha))
            }
            _ => None,
        };
        if let Some(color) = cross_family
            && let Ok(fmt) = PixelFormat::new(layout, color)
        {
            candidates.push(fmt);
        }
    }
    if candidates.is_empty() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    Ok(candidates)
}

fn adapt_planar_to(
    view: &zenpixels::PlanarView<'_>,
    supported: &[PixelFormat],
    policy: &ConvertPolicy,
) -> Result<PixelBuf, At<ConvertError>> {
    let base = crate::planar::reconstruction_format(view)?;
    let chosen =
        crate::negotiate::Negotiate::select_or_err(&base, supported, policy).map_err(err_at)?;
    crate::ConvertPlan::convert_signal(
        zenpixels::ImageSignalView::Planar(view.clone()),
        chosen.format(),
        policy,
    )
}

fn adapt_planar_to_layouts(
    view: &zenpixels::PlanarView<'_>,
    layouts: &[SampleLayout],
    policy: &ConvertPolicy,
) -> Result<PixelBuf, At<ConvertError>> {
    if layouts.is_empty() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let base = crate::planar::reconstruction_format(view)?;
    let mut candidates = Vec::new();
    candidates
        .try_reserve(layouts.len())
        .map_err(|_| err_at(ConvertError::AllocationFailed))?;
    for &layout in layouts {
        if let Ok(fmt) = planar_target_format_for_layout(view, layout, AlphaMode::Opaque) {
            candidates.push(fmt);
        } else if let Ok(more) = layout_candidates_for_source(&base, core::slice::from_ref(&layout))
        {
            candidates.extend(more);
        }
    }
    if candidates.is_empty() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let chosen =
        crate::negotiate::Negotiate::select_or_err_layout_order(&base, &candidates, policy)
            .map_err(err_at)?;
    crate::ConvertPlan::convert_signal(
        zenpixels::ImageSignalView::Planar(view.clone()),
        chosen.format(),
        policy,
    )
}

macro_rules! impl_packed_convert_ext {
    ($(($ty:ty, |$s:ident| $view_expr:expr)),* $(,)?) => {
        $(
            impl PixelConvertExt for $ty {
                #[inline]
                fn convert_to(
                    &self,
                    destination_format: impl AsRef<PixelFormat>,
                    policy: &ConvertPolicy,
                ) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::convert(self, destination_format, policy)
                }

                #[inline]
                fn convert_to_layout(
                    &self,
                    layout: zenpixels::SampleLayout,
                    added_alpha: AlphaMode,
                    policy: &ConvertPolicy,
                ) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::convert_to_layout(self, layout, added_alpha, policy)
                }

                #[inline]
                fn convert_to_with_peak(
                    &self,
                    destination_format: impl AsRef<PixelFormat>,
                    policy: &ConvertPolicy,
                    peak: PeakSource,
                ) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::convert_with_peak(self, destination_format, policy, peak)
                }

                #[inline]
                fn convert_into<D: PixelSink + ?Sized>(
                    &self,
                    dst: &mut D,
                    policy: &ConvertPolicy,
                ) -> Result<(), At<ConvertError>> {
                    PixelPlan::convert_into(self, dst, policy)
                }

                #[inline]
                fn convert_into_with_peak<D: PixelSink + ?Sized>(
                    &self,
                    dst: &mut D,
                    policy: &ConvertPolicy,
                    peak: PeakSource,
                ) -> Result<(), At<ConvertError>> {
                    PixelPlan::convert_into_with_peak(self, dst, policy, peak)
                }

                #[inline]
                fn to_rgb8_if_opaque(&self) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::to_rgb8_if_opaque(self)
                }

                #[inline]
                fn to_rgba8(&self) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::to_rgba8(self)
                }

                #[inline]
                fn to_gray8_if_opaque(&self) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::to_gray8_if_opaque(self)
                }

                #[inline]
                fn to_bgra8(&self) -> Result<PixelBuf, At<ConvertError>> {
                    PixelPlan::to_bgra8(self)
                }

                #[inline]
                fn adapt_to(
                    &self,
                    supported: &[PixelFormat],
                    policy: &ConvertPolicy,
                ) -> Result<PixelCow<'_>, At<ConvertError>> {
                    let $s = self;
                    PixelPlan::adapt_source_to(self, $view_expr, supported, policy)
                }

                #[inline]
                fn adapt_to_layouts(
                    &self,
                    layouts: &[SampleLayout],
                    policy: &ConvertPolicy,
                ) -> Result<PixelCow<'_>, At<ConvertError>> {
                    let $s = self;
                    PixelPlan::adapt_source_to_layouts(self, $view_expr, layouts, policy)
                }
            }
        )*
    };
}

impl_packed_convert_ext!(
    (PixelBuf, |s| Some(s.as_view())),
    (zenpixels::PixelView<'_>, |s| Some(s.reborrow())),
    (zenpixels::PixelViewMut<'_>, |s| Some(s.as_view())),
    (zenpixels::BandView<'_>, |s| Some(s.clone().into_pixel_view())),
    (zenpixels::PixelCow<'_>, |s| Some(s.as_view())),
    (dyn PixelSource + '_, |_s| None),
);

fn planar_target_format_for_layout(
    view: &zenpixels::PlanarView<'_>,
    layout: zenpixels::SampleLayout,
    added_alpha: AlphaMode,
) -> Result<PixelFormat, At<ConvertError>> {
    let base = crate::planar::reconstruction_format(view)?;
    match base.with_layout_adapting_alpha(layout, added_alpha) {
        Ok(fmt) => Ok(fmt),
        Err(e) => {
            if let Ok(reconstructed) = crate::planar::reconstructed_planar_format(view, layout) {
                if !view.plane_by_role(zenpixels::PlaneRole::Alpha).is_some()
                    && layout.order().has_alpha_slot()
                {
                    PixelFormat::new(
                        layout,
                        reconstructed.color().clone().with_alpha(added_alpha),
                    )
                    .map_err(|err| err_at((*err.error()).into()))
                } else {
                    Ok(reconstructed)
                }
            } else {
                Err(err_at((*e.error()).into()))
            }
        }
    }
}

impl PixelConvertExt for zenpixels::PlanarView<'_> {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        crate::ConvertPlan::convert_signal(
            zenpixels::ImageSignalView::Planar(self.clone()),
            destination_format.as_ref(),
            policy,
        )
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let dst = planar_target_format_for_layout(self, layout, added_alpha)?;
        self.convert_to(&dst, policy)
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        crate::ConvertPlan::convert_signal_with_options(
            zenpixels::ImageSignalView::Planar(self.clone()),
            destination_format.as_ref(),
            policy,
            peak,
            crate::PlanarReconstructionOptions::default(),
            None,
        )
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        crate::ConvertPlan::convert_signal_into(
            zenpixels::ImageSignalView::Planar(self.clone()),
            dst,
            policy,
        )
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        crate::ConvertPlan::convert_signal_into_with_options(
            zenpixels::ImageSignalView::Planar(self.clone()),
            dst,
            policy,
            peak,
            crate::PlanarReconstructionOptions::default(),
            None,
        )
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        adapt_planar_to(self, supported, policy).map(PixelCow::Owned)
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        adapt_planar_to_layouts(self, layouts, policy).map(PixelCow::Owned)
    }
}

impl PixelConvertExt for zenpixels::PlanarBuf {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view().convert_to(destination_format, policy)
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view()
            .convert_to_layout(layout, added_alpha, policy)
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view()
            .convert_to_with_peak(destination_format, policy, peak)
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        self.as_view().convert_into(dst, policy)
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        self.as_view().convert_into_with_peak(dst, policy, peak)
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        adapt_planar_to(&self.as_view(), supported, policy).map(PixelCow::Owned)
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        adapt_planar_to_layouts(&self.as_view(), layouts, policy).map(PixelCow::Owned)
    }
}

impl PixelConvertExt for zenpixels::ImageSignalView<'_> {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        crate::ConvertPlan::convert_signal(self.clone(), destination_format.as_ref(), policy)
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        match self {
            zenpixels::ImageSignalView::Packed(pv) => {
                pv.convert_to_layout(layout, added_alpha, policy)
            }
            zenpixels::ImageSignalView::Planar(pl) => {
                pl.convert_to_layout(layout, added_alpha, policy)
            }
        }
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        crate::ConvertPlan::convert_signal_with_options(
            self.clone(),
            destination_format.as_ref(),
            policy,
            peak,
            crate::PlanarReconstructionOptions::default(),
            None,
        )
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        crate::ConvertPlan::convert_signal_into(self.clone(), dst, policy)
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        crate::ConvertPlan::convert_signal_into_with_options(
            self.clone(),
            dst,
            policy,
            peak,
            crate::PlanarReconstructionOptions::default(),
            None,
        )
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        match self {
            zenpixels::ImageSignalView::Packed(pv) => pv.adapt_to(supported, policy),
            zenpixels::ImageSignalView::Planar(pl) => {
                adapt_planar_to(pl, supported, policy).map(PixelCow::Owned)
            }
        }
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        match self {
            zenpixels::ImageSignalView::Packed(pv) => pv.adapt_to_layouts(layouts, policy),
            zenpixels::ImageSignalView::Planar(pl) => {
                adapt_planar_to_layouts(pl, layouts, policy).map(PixelCow::Owned)
            }
        }
    }
}

impl PixelConvertExt for zenpixels::ImageSignal {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view().convert_to(destination_format, policy)
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view()
            .convert_to_layout(layout, added_alpha, policy)
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view()
            .convert_to_with_peak(destination_format, policy, peak)
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        self.as_view().convert_into(dst, policy)
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        self.as_view().convert_into_with_peak(dst, policy, peak)
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        match self {
            zenpixels::ImageSignal::Packed(pb) => pb.adapt_to(supported, policy),
            zenpixels::ImageSignal::Planar(pl) => pl.adapt_to(supported, policy),
        }
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        match self {
            zenpixels::ImageSignal::Packed(pb) => pb.adapt_to_layouts(layouts, policy),
            zenpixels::ImageSignal::Planar(pl) => pl.adapt_to_layouts(layouts, policy),
        }
    }
}

impl PixelConvertExt for zenpixels::ImageView<'_> {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        crate::ConvertPlan::convert_image(self, destination_format.as_ref(), policy)
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        if self
            .groups_iter()
            .any(|g| matches!(g.role(), zenpixels::GroupRole::GainMap { .. }))
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        self.primary()
            .convert_to_layout(layout, added_alpha, policy)
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        if self
            .groups_iter()
            .any(|g| matches!(g.role(), zenpixels::GroupRole::GainMap { .. }))
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        self.primary()
            .convert_to_with_peak(destination_format, policy, peak)
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        crate::ConvertPlan::convert_image_into(self, dst, policy)
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        if self
            .groups_iter()
            .any(|g| matches!(g.role(), zenpixels::GroupRole::GainMap { .. }))
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        self.primary().convert_into_with_peak(dst, policy, peak)
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        if self.group_count() > 0 {
            return Err(err_at(ConvertError::AuxiliaryGroupsPresent));
        }
        match self.primary() {
            zenpixels::ImageSignalView::Packed(pv) => PixelPlan::adapt(pv, supported, policy),
            zenpixels::ImageSignalView::Planar(pl) => {
                adapt_planar_to(&pl, supported, policy).map(PixelCow::Owned)
            }
        }
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        if self.group_count() > 0 {
            return Err(err_at(ConvertError::AuxiliaryGroupsPresent));
        }
        match self.primary() {
            zenpixels::ImageSignalView::Packed(pv) => PixelPlan::adapt_layouts(pv, layouts, policy),
            zenpixels::ImageSignalView::Planar(pl) => {
                adapt_planar_to_layouts(&pl, layouts, policy).map(PixelCow::Owned)
            }
        }
    }
}

impl PixelConvertExt for zenpixels::ImageBuf {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view().convert_to(destination_format, policy)
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view()
            .convert_to_layout(layout, added_alpha, policy)
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        self.as_view()
            .convert_to_with_peak(destination_format, policy, peak)
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        self.as_view().convert_into(dst, policy)
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        self.as_view().convert_into_with_peak(dst, policy, peak)
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        if self.group_count() > 0 {
            return Err(err_at(ConvertError::AuxiliaryGroupsPresent));
        }
        self.primary().adapt_to(supported, policy)
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        if self.group_count() > 0 {
            return Err(err_at(ConvertError::AuxiliaryGroupsPresent));
        }
        self.primary().adapt_to_layouts(layouts, policy)
    }
}

impl<T: PixelConvertExt + ?Sized> PixelConvertExt for &T {
    #[inline]
    fn convert_to(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        (**self).convert_to(destination_format, policy)
    }

    #[inline]
    fn convert_to_layout(
        &self,
        layout: zenpixels::SampleLayout,
        added_alpha: AlphaMode,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        (**self).convert_to_layout(layout, added_alpha, policy)
    }

    #[inline]
    fn convert_to_with_peak(
        &self,
        destination_format: impl AsRef<PixelFormat>,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<PixelBuf, At<ConvertError>> {
        (**self).convert_to_with_peak(destination_format, policy, peak)
    }

    #[inline]
    fn convert_into<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        (**self).convert_into(dst, policy)
    }

    #[inline]
    fn convert_into_with_peak<D: PixelSink + ?Sized>(
        &self,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<(), At<ConvertError>> {
        (**self).convert_into_with_peak(dst, policy, peak)
    }

    #[inline]
    fn to_rgb8_if_opaque(&self) -> Result<PixelBuf, At<ConvertError>> {
        (**self).to_rgb8_if_opaque()
    }

    #[inline]
    fn to_rgba8(&self) -> Result<PixelBuf, At<ConvertError>> {
        (**self).to_rgba8()
    }

    #[inline]
    fn to_gray8_if_opaque(&self) -> Result<PixelBuf, At<ConvertError>> {
        (**self).to_gray8_if_opaque()
    }

    #[inline]
    fn to_bgra8(&self) -> Result<PixelBuf, At<ConvertError>> {
        (**self).to_bgra8()
    }

    #[inline]
    fn adapt_to(
        &self,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        (**self).adapt_to(supported, policy)
    }

    #[inline]
    fn adapt_to_layouts(
        &self,
        layouts: &[SampleLayout],
        policy: &ConvertPolicy,
    ) -> Result<PixelCow<'_>, At<ConvertError>> {
        (**self).adapt_to_layouts(layouts, policy)
    }
}

// ---------------------------------------------------------------------------
// Internal validation, preflight, and planning helpers
// ---------------------------------------------------------------------------

/// Shared policy & feasibility preflight invoked BEFORE CMS, ByteFastPath, FastRow, or Strip.
pub(crate) fn preflight_and_classify(
    src: &PixelFormat,
    dst: &PixelFormat,
    policy: &ConvertPolicy,
) -> Result<PreflightOutcome, At<ConvertError>> {
    if src == dst {
        let needs_opaque_canon = src.color().alpha() == AlphaMode::Opaque
            && src.layout().order().has_alpha_slot()
            && !policy.source_claims.all_opaque;
        if needs_opaque_canon && !strip::can_fill_opaque_alpha(src.layout()) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        return Ok(PreflightOutcome {
            matte_color: None,
            range_change: false,
            uses_cms: false,
            is_identity: !needs_opaque_canon,
            drops_alpha: false,
            alpha_proven_opaque: true,
            drops_chroma: false,
            chroma_proven_gray: true,
            gamut_narrows: false,
            is_hdr_to_sdr: false,
            depth_reduces: false,
        });
    }

    let raw_uses_cms = matches!(
        (&src.color(), &dst.color()),
        (ColorSpace::Icc { .. } | ColorSpace::Cmyk { .. }, _)
            | (_, ColorSpace::Icc { .. } | ColorSpace::Cmyk { .. })
    );

    let src_untagged = matches!(src.color(), ColorSpace::Untagged { .. });
    let dst_untagged = matches!(dst.color(), ColorSpace::Untagged { .. });
    if src_untagged != dst_untagged {
        return Err(err_at(ConvertError::UntaggedColor));
    }

    let src_has_meaningful_alpha = matches!(
        src.color().alpha(),
        AlphaMode::Straight | AlphaMode::Premultiplied
    );
    let dst_drops_alpha = matches!(
        dst.color().alpha(),
        AlphaMode::None | AlphaMode::Undefined | AlphaMode::Opaque
    );
    let drops_alpha = src_has_meaningful_alpha && dst_drops_alpha;
    let alpha_proven_opaque = !drops_alpha || policy.source_claims.all_opaque;
    let matte_color = if drops_alpha {
        match policy.alpha {
            AlphaPolicy::Forbid => return Err(err_at(ConvertError::AlphaLossForbidden)),
            AlphaPolicy::DiscardIfOpaque => {
                if policy.source_claims.all_opaque {
                    None
                } else {
                    return Err(err_at(ConvertError::AlphaLossForbidden));
                }
            }
            AlphaPolicy::DiscardUnchecked => None,
            AlphaPolicy::CompositeOnto(c) => Some(c),
        }
    } else {
        None
    };

    let src_proven_opaque = is_src_proven_opaque(src, policy.source_claims);
    let byte_fast_path_available = strip::detect_byte_fast_path(
        src,
        dst,
        policy.depth,
        policy.luma,
        policy.luma_domain,
        matte_color.is_some(),
        policy.source_claims.all_opaque,
    )
    .is_some();

    if src_untagged && dst_untagged {
        let reassociates_alpha = matches!(
            (src.color().alpha(), dst.color().alpha()),
            (AlphaMode::Straight, AlphaMode::Premultiplied)
                | (AlphaMode::Premultiplied, AlphaMode::Straight)
        );
        let src_order = src.layout().order();
        let dst_order = dst.layout().order();
        let compatible_family = (src_order.is_rgb_family() && dst_order.is_rgb_family())
            || (src_order.is_gray_family()
                && (dst_order.is_gray_family() || dst_order.is_rgb_family()))
            || src_order == dst_order;
        let same_sample = src.layout().sample() == dst.layout().sample();
        let same_max_code = src_order.channels() == dst_order.channels()
            && (0..src_order.channels()).all(|c| {
                src.layout().packing().max_code(src.layout().sample(), c)
                    == dst.layout().packing().max_code(dst.layout().sample(), c)
            });
        let same_effective_depth = same_sample
            && ((src.layout().packing().is_full() && dst.layout().packing().is_full())
                || same_max_code);

        // Color-space-dependent ops -> UntaggedColor ("supply a color space and this could work").
        if matte_color.is_some()
            || (reassociates_alpha && !src_proven_opaque)
            || (src_order.is_rgb_family() && dst_order.is_gray_family())
        {
            return Err(err_at(ConvertError::UntaggedColor));
        }
        // Incompatible channel families (e.g. RGB -> Generic(3)) -> UnsupportedRoute.
        if !compatible_family {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        // Any change of depth or sample type on Untagged -> UntaggedColor (never rescale scalars/HDR).
        if !same_effective_depth {
            return Err(err_at(ConvertError::UntaggedColor));
        }
        // Valid same-type swizzle without a byte fast-path kernel (e.g. U32, I16, F64, GrayAlpha16)
        // -> UnsupportedRoute ("no color space will help").
        if !byte_fast_path_available {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        return Ok(PreflightOutcome {
            matte_color: None,
            range_change: false,
            uses_cms: false,
            is_identity: false,
            drops_alpha,
            alpha_proven_opaque,
            drops_chroma: false,
            chroma_proven_gray: true,
            gamut_narrows: false,
            is_hdr_to_sdr: false,
            depth_reduces: false,
        });
    }

    // Same-profile ICC/CMYK layout, widening, opaque alpha fill, and identity copy bypass CMS (D01).
    let uses_cms = raw_uses_cms && !byte_fast_path_available;

    if !uses_cms && !byte_fast_path_available {
        if !src.layout().sample().is_standard_color() && !src.layout().packing().is_packed_word() {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        if !dst.layout().sample().is_standard_color() && !dst.layout().packing().is_packed_word() {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
    }

    // Policy checks apply UNIFORMLY to native AND CMS routes!
    let reassociates_alpha = matches!(
        (src.color().alpha(), dst.color().alpha()),
        (AlphaMode::Straight, AlphaMode::Premultiplied)
            | (AlphaMode::Premultiplied, AlphaMode::Straight)
    );
    let lossy_reassociation = reassociates_alpha && !src_proven_opaque;

    let cross_profile_cms = uses_cms
        && (try_substitute_icc(src, policy).is_none() || try_substitute_icc(dst, policy).is_none())
        && !same_color_meaning(src.color(), dst.color());

    let range_change = check_range_policy(src, dst, policy)?;

    let depth_reduces = is_depth_reducing(src, dst, policy.source_claims)
        || lossy_reassociation
        || (cross_profile_cms && !dst.layout().sample().is_float());
    if depth_reduces && policy.depth == DepthPolicy::Forbid {
        return Err(err_at(ConvertError::DepthReductionForbidden));
    }

    let drops_chroma = !matches!(src.color(), ColorSpace::Gray { .. })
        && matches!(dst.color(), ColorSpace::Gray { .. });
    let chroma_proven_gray = !drops_chroma || policy.source_claims.all_grayscale;
    if drops_chroma
        && !chroma_proven_gray
        && (policy.depth == DepthPolicy::Forbid || policy.gamut == GamutPolicy::Forbid)
    {
        return Err(err_at(ConvertError::GamutLossForbidden));
    }

    let src_tf = color_transfer(src.color());
    let dst_tf = color_transfer(dst.color());
    let is_hdr_to_sdr = src_tf.is_hdr()
        && !dst_tf.is_hdr()
        && matches!(
            dst.color(),
            ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
        );

    let gamut_narrows =
        is_gamut_narrowing(color_primaries(src.color()), color_primaries(dst.color()))
            || cross_profile_cms;
    let unproven_float_to_int = src.layout().sample().is_float()
        && !dst.layout().sample().is_float()
        && !policy.source_claims.float.is_unit_interval();
    if policy.gamut == GamutPolicy::Forbid
        && (gamut_narrows
            || (is_hdr_to_sdr && !dst.layout().sample().is_float())
            || unproven_float_to_int)
    {
        return Err(err_at(ConvertError::GamutLossForbidden));
    }
    // Bounded integer destinations cannot preserve out-of-gamut / extended values:
    // forbid silent clipping under `lossless()` (`PreserveExtended` + `DepthPolicy::Forbid`).
    if policy.gamut == GamutPolicy::PreserveExtended
        && policy.depth == DepthPolicy::Forbid
        && !dst.layout().sample().is_float()
        && (gamut_narrows || is_hdr_to_sdr)
    {
        return Err(err_at(ConvertError::GamutLossForbidden));
    }

    // If CMS will be used (no byte fast path and no substitution), verify CMS is configured and supports requested policy.
    if uses_cms
        && !byte_fast_path_available
        && (try_substitute_icc(src, policy).is_none() || try_substitute_icc(dst, policy).is_none())
    {
        if policy.cms.is_none() {
            return Err(err_at(ConvertError::CmsRequired));
        }
        if matte_color.is_some()
            || src.color().alpha() == AlphaMode::Premultiplied
            || dst.color().alpha() == AlphaMode::Premultiplied
            || policy.depth == DepthPolicy::OrderedDither
            || policy.gamut == GamutPolicy::SoftCompress
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
    }

    Ok(PreflightOutcome {
        matte_color,
        range_change,
        uses_cms,
        is_identity: false,
        drops_alpha,
        alpha_proven_opaque,
        drops_chroma,
        chroma_proven_gray,
        gamut_narrows,
        is_hdr_to_sdr,
        depth_reduces,
    })
}

pub(crate) fn same_color_meaning(a: &ColorSpace, b: &ColorSpace) -> bool {
    match (a, b) {
        (
            ColorSpace::Rgb {
                transfer: ta,
                range: ra,
                diffuse_white: wa,
                ..
            }
            | ColorSpace::RgbCustom {
                transfer: ta,
                range: ra,
                diffuse_white: wa,
                ..
            },
            ColorSpace::Rgb {
                transfer: tb,
                range: rb,
                diffuse_white: wb,
                ..
            }
            | ColorSpace::RgbCustom {
                transfer: tb,
                range: rb,
                diffuse_white: wb,
                ..
            },
        ) => a.same_rgb_chromaticity(b) && ta.same_curve(*tb) && ra == rb && wa == wb,
        (
            ColorSpace::Gray {
                transfer: ta,
                range: ra,
                diffuse_white: wa,
                ..
            },
            ColorSpace::Gray {
                transfer: tb,
                range: rb,
                diffuse_white: wb,
                ..
            },
        ) => ta.same_curve(*tb) && ra == rb && wa == wb,
        (
            ColorSpace::Xyz {
                white_point: wa,
                diffuse_white: wwa,
                ..
            },
            ColorSpace::Xyz {
                white_point: wb,
                diffuse_white: wwb,
                ..
            },
        ) => wa == wb && wwa == wwb,
        (ColorSpace::Oklab { .. }, ColorSpace::Oklab { .. }) => true,
        (ColorSpace::Perceptual { space: sa, .. }, ColorSpace::Perceptual { space: sb, .. }) => {
            sa == sb
        }
        (
            ColorSpace::Cmyk {
                icc: ia,
                inverted: inva,
                ..
            },
            ColorSpace::Cmyk {
                icc: ib,
                inverted: invb,
                ..
            },
        ) => {
            inva == invb
                && match (ia, ib) {
                    (Some(x), Some(y)) => zenpixels::icc::normalized_eq(x, y),
                    (None, None) => true,
                    _ => false,
                }
        }
        (
            ColorSpace::Icc {
                profile: pa,
                color_channels: ca,
                intent: ia,
                ..
            },
            ColorSpace::Icc {
                profile: pb,
                color_channels: cb,
                intent: ib,
                ..
            },
        ) => ca == cb && ia == ib && zenpixels::icc::normalized_eq(pa, pb),
        (
            ColorSpace::Untagged {
                total_channels: ca, ..
            },
            ColorSpace::Untagged {
                total_channels: cb, ..
            },
        ) => ca == cb,
        _ => false,
    }
}

pub(crate) fn same_photometry(a: &ColorSpace, b: &ColorSpace) -> bool {
    match (a, b) {
        (
            ColorSpace::Rgb {
                transfer: ta,
                diffuse_white: wa,
                ..
            }
            | ColorSpace::RgbCustom {
                transfer: ta,
                diffuse_white: wa,
                ..
            },
            ColorSpace::Rgb {
                transfer: tb,
                diffuse_white: wb,
                ..
            }
            | ColorSpace::RgbCustom {
                transfer: tb,
                diffuse_white: wb,
                ..
            },
        ) => a.same_rgb_chromaticity(b) && ta.same_curve(*tb) && wa == wb,
        (
            ColorSpace::Gray {
                transfer: ta,
                diffuse_white: wa,
                ..
            },
            ColorSpace::Gray {
                transfer: tb,
                diffuse_white: wb,
                ..
            },
        ) => ta.same_curve(*tb) && wa == wb,
        _ => same_color_meaning(a, b),
    }
}

fn is_src_proven_opaque(src: &PixelFormat, facts: SampleClaims) -> bool {
    matches!(
        src.color().alpha(),
        AlphaMode::None | AlphaMode::Undefined | AlphaMode::Opaque
    ) || !src.layout().order().has_alpha_slot()
        || facts.all_opaque
}

pub(crate) fn is_scene_linear_hdr_candidate(src: &PixelFormat, dst: &PixelFormat) -> bool {
    matches!(color_transfer(src.color()), Transfer::Linear)
        && src.layout().sample().is_float()
        && !dst.can_represent_hdr()
        && matches!(
            dst.color(),
            ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
        )
}

fn linear_sdr_ceiling_nits(src: &PixelFormat, dst: &PixelFormat, policy: &ConvertPolicy) -> f32 {
    src.color()
        .diffuse_white()
        .or_else(|| dst.color().diffuse_white())
        .or(policy.diffuse_white)
        .unwrap_or(DiffuseWhite::BT2408)
        .nits()
}

pub(crate) fn merge_facts(policy_facts: SampleClaims, buf_facts: SampleClaims) -> SampleClaims {
    let depth = match (policy_facts.depth, buf_facts.depth) {
        (Some(a), Some(b)) => ExactDepth::intersect_same_buffer(a, b).or(Some(a)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let all_opaque = policy_facts.all_opaque || buf_facts.all_opaque;
    SampleClaims::NONE
        .with_float(policy_facts.float | buf_facts.float)
        .with_depth(depth)
        .with_all_opaque(all_opaque)
        .with_all_grayscale(policy_facts.all_grayscale || buf_facts.all_grayscale)
        .with_binary_alpha(all_opaque || policy_facts.binary_alpha || buf_facts.binary_alpha)
}

pub(crate) fn try_substitute_icc(
    spec: &PixelFormat,
    policy: &ConvertPolicy,
) -> Option<PixelFormat> {
    if !policy.allow_icc_substitution {
        return None;
    }
    match &spec.color() {
        ColorSpace::Cmyk { .. } => None,
        ColorSpace::Icc {
            profile,
            color_channels,
            alpha,
            intent,
            ..
        } => {
            // Check ICC header color-space signature matches carrier channel count.
            let sig = zenpixels::IccColorSpace::from_icc(profile)?;
            if (*color_channels == 1 && sig != zenpixels::IccColorSpace::Gray)
                || (*color_channels == 3 && sig != zenpixels::IccColorSpace::Rgb)
            {
                return None;
            }
            // Intent-aware lookup: refuses AbsoluteColorimetric and honors per-intent safety mask.
            // When a CMS backend is configured, require StrictTrc (±1 u16) tolerance so approximate
            // LUT profiles use the real CMS instead of silently bypassing it.
            let tolerance = if policy.cms.is_some() {
                zenpixels::icc::IccMatchTolerance::StrictTrc
            } else {
                zenpixels::icc::IccMatchTolerance::RelaxedTrc
            };
            let id = zenpixels::icc::IccIdentification::from_icc_for_intent(
                profile, *intent, tolerance,
            )?;
            let color = if *color_channels == 1 {
                ColorSpace::gray(id.transfer(), SignalRange::Full, *alpha, None)
            } else if *color_channels == 3 {
                ColorSpace::rgb(
                    id.primaries(),
                    id.transfer(),
                    SignalRange::Full,
                    *alpha,
                    None,
                )
            } else {
                return None;
            };
            PixelFormat::new(spec.layout(), color).ok()
        }
        _ => Some(spec.clone()),
    }
}

fn effective_color_bits(spec: &PixelFormat) -> u8 {
    if !spec.layout().packing().is_full() {
        let mc = spec.layout().packing().max_code(spec.layout().sample(), 0);
        return (32 - mc.leading_zeros()) as u8;
    }
    spec.layout().sample().bits()
}

fn raw_channel_bits(spec: &PixelFormat, channel: usize) -> u8 {
    if !spec.layout().packing().is_full() {
        let mc = spec
            .layout()
            .packing()
            .max_code(spec.layout().sample(), channel);
        return (32 - mc.leading_zeros()) as u8;
    }
    match spec.layout().sample() {
        SampleType::U8 | SampleType::I8 => 8,
        SampleType::U16 | SampleType::I16 => 16,
        SampleType::F16 => 11, // IEEE binary16 significand precision (11 bits)
        SampleType::F32 => 24, // IEEE binary32 significand precision (24 bits)
        SampleType::U32 | SampleType::I32 => 32,
        SampleType::F64 => 53,
        SampleType::U64 | SampleType::I64 => 64,
        _ => 32,
    }
}

fn min_color_bits(spec: &PixelFormat) -> u8 {
    let ch = spec.layout().channels();
    let color_ch = ch.saturating_sub(usize::from(
        spec.layout().order().has_alpha_slot() || spec.layout().order().has_padding_slot(),
    ));
    let mut min_b = u8::MAX;
    for c in 0..color_ch {
        min_b = min_b.min(raw_channel_bits(spec, c));
    }
    if min_b == u8::MAX { 8 } else { min_b }
}

/// Per-channel lossless precision and exact code-grid inclusion check (B01 & B02).
///
/// - Float → integer always reduces precision.
/// - Non-identity transfer, gamut matrix, cross-model, range, or diffuse-white changes
///   into a bounded integer destination are non-injective / precision-reducing (B01).
/// - Integer → integer checks exact grid inclusion per channel (`full_range_grid_nests`
///   where `dst_bits % src_bits == 0`, or `narrow_range_grid_nests` where `dst >= src >= 8`)
///   and checks color and alpha grids independently, consulting validated [`ExactDepth`]
///   evidence when the nominal grid does not nest (B02).
fn is_depth_reducing(src: &PixelFormat, dst: &PixelFormat, facts: SampleClaims) -> bool {
    let src_is_float = src.layout().sample().is_float();
    let dst_is_float = dst.layout().sample().is_float();

    // Floating-point -> integer is always precision-reducing (loses extended range & sub-LSB precision).
    if src_is_float && !dst_is_float {
        return true;
    }

    let valid_depth = facts.depth.filter(|d| d.validate_format(src).is_ok());

    // B01: Any non-identity color math (transfer, gamut matrix, color model, signal range,
    // or diffuse-white rescale) into an integer destination is non-injective / precision-reducing.
    if !dst_is_float {
        let src_tf = color_transfer(src.color());
        let dst_tf = color_transfer(dst.color());
        let transfer_changes = !src_tf.same_curve(dst_tf);
        let gamut_changes = src.color().is_rgb()
            && dst.color().is_rgb()
            && !color_primaries(src.color()).same_chromaticity(color_primaries(dst.color()));
        let model_changes_lossy = (matches!(
            src.color(),
            ColorSpace::Xyz { .. } | ColorSpace::Oklab { .. } | ColorSpace::Perceptual { .. }
        ) || matches!(
            dst.color(),
            ColorSpace::Xyz { .. } | ColorSpace::Oklab { .. } | ColorSpace::Perceptual { .. }
        )) && !same_color_meaning(src.color(), dst.color());
        let range_changes = color_range(src.color()) != color_range(dst.color());
        let white_changes = match (src.color().diffuse_white(), dst.color().diffuse_white()) {
            (Some(a), Some(b)) => ((a.nits() / b.nits()) - 1.0).abs() > 1e-6,
            _ => false,
        };
        if transfer_changes
            || gamut_changes
            || model_changes_lossy
            || range_changes
            || white_changes
        {
            return true;
        }
    }

    let src_ch = src.layout().channels();
    let dst_ch = dst.layout().channels();
    let src_has_alpha = src.layout().order().has_alpha_slot();
    let dst_has_alpha = dst.layout().order().has_alpha_slot();
    let src_color_ch = src_ch.saturating_sub(usize::from(
        src_has_alpha || src.layout().order().has_padding_slot(),
    ));
    let dst_color_ch = dst_ch.saturating_sub(usize::from(
        dst_has_alpha || dst.layout().order().has_padding_slot(),
    ));

    if !src_is_float && !dst_is_float {
        let range = color_range(src.color());
        // Check every color channel pair for exact code-grid inclusion (B02).
        for sc in 0..src_color_ch {
            let s_bits = raw_channel_bits(src, sc);
            for dc in 0..dst_color_ch {
                let d_bits = raw_channel_bits(dst, dc);
                let nests = match range {
                    SignalRange::Full => full_range_grid_nests(s_bits, d_bits),
                    SignalRange::Narrow => narrow_range_grid_nests(s_bits, d_bits),
                    _ => false,
                };
                if !nests {
                    let proven = valid_depth.is_some_and(|d| d.color_exact_at(d_bits));
                    if !proven {
                        return true;
                    }
                }
            }
        }
        // Check alpha channel independently (always full scale).
        if src_has_alpha
            && dst_has_alpha
            && matches!(
                src.color().alpha(),
                AlphaMode::Straight | AlphaMode::Premultiplied
            )
            && matches!(
                dst.color().alpha(),
                AlphaMode::Straight | AlphaMode::Premultiplied
            )
        {
            let sa_bits = raw_channel_bits(src, src_ch - 1);
            let da_bits = raw_channel_bits(dst, dst_ch - 1);
            if !full_range_grid_nests(sa_bits, da_bits) {
                let proven = valid_depth.is_some_and(|d| d.alpha_exact_at(da_bits));
                if !proven {
                    return true;
                }
            }
        }
        return false;
    }

    // Float destination (`int -> float` or `float -> float`): compare against float significand bits.
    let dst_sig_bits = raw_channel_bits(dst, 0);
    let mut src_max_color_bits = 0u8;
    for c in 0..src_color_ch {
        src_max_color_bits = src_max_color_bits.max(raw_channel_bits(src, c));
    }
    let eff_color_bits = valid_depth.map_or(src_max_color_bits, |d| d.color_bits());
    if dst_sig_bits < eff_color_bits {
        return true;
    }

    if src_has_alpha
        && dst_has_alpha
        && matches!(
            src.color().alpha(),
            AlphaMode::Straight | AlphaMode::Premultiplied
        )
        && matches!(
            dst.color().alpha(),
            AlphaMode::Straight | AlphaMode::Premultiplied
        )
    {
        let sa_bits = raw_channel_bits(src, src_ch - 1);
        let eff_alpha_bits = valid_depth.map_or(sa_bits, |d| d.alpha_bits());
        if dst_sig_bits < eff_alpha_bits {
            return true;
        }
    }

    false
}

fn check_range_policy(
    src: &PixelFormat,
    dst: &PixelFormat,
    policy: &ConvertPolicy,
) -> Result<bool, At<ConvertError>> {
    let sr = color_range(src.color());
    let dr = color_range(dst.color());
    if sr != dr {
        if policy.range == RangePolicy::Forbid {
            return Err(err_at(ConvertError::RangeConversionForbidden));
        }
        return Ok(true);
    }
    Ok(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RgbPrimaries {
    Standard(Primaries),
    Custom(zenpixels::CustomPrimaries),
}

impl RgbPrimaries {
    pub(crate) const UNKNOWN: Self = Self::Standard(Primaries::Unknown);
    pub(crate) const BT709: Self = Self::Standard(Primaries::Bt709);

    #[inline]
    pub(crate) const fn is_unknown(self) -> bool {
        matches!(self, Self::Standard(Primaries::Unknown))
    }

    #[inline]
    pub(crate) const fn as_standard(self) -> Option<Primaries> {
        match self {
            Self::Standard(p) => Some(p),
            Self::Custom(_) => None,
        }
    }

    #[inline]
    pub(crate) const fn to_custom(self) -> Option<zenpixels::CustomPrimaries> {
        match self {
            Self::Standard(p) => p.to_custom(),
            Self::Custom(cp) => Some(cp),
        }
    }

    #[inline]
    pub(crate) const fn same_chromaticity(self, other: Self) -> bool {
        match (self, other) {
            (Self::Standard(a), Self::Standard(b)) => a.same_chromaticity(b),
            (Self::Custom(a), Self::Custom(b)) => a.same_chromaticity(b),
            _ => match (self.to_custom(), other.to_custom()) {
                (Some(a), Some(b)) => a.same_chromaticity(b),
                _ => false,
            },
        }
    }

    #[inline]
    pub(crate) const fn gamut_matrix_to(self, dst: Self) -> Option<[[f32; 3]; 3]> {
        match (self, dst) {
            (Self::Standard(a), Self::Standard(b)) => a.gamut_matrix_to(b),
            _ => match (self.to_custom(), dst.to_custom()) {
                (Some(a), Some(b)) => a.gamut_matrix_to(b),
                _ => None,
            },
        }
    }

    #[inline]
    pub(crate) const fn xyz_to_rgb_f32(
        self,
        src_white: zenpixels::WhitePoint,
    ) -> Option<[[f32; 3]; 3]> {
        match self {
            Self::Standard(p) => p.xyz_to_rgb_f32(src_white),
            Self::Custom(cp) => cp.xyz_to_rgb_f32(src_white),
        }
    }

    #[inline]
    pub(crate) const fn rgb_to_xyz_f32(
        self,
        dst_white: zenpixels::WhitePoint,
    ) -> Option<[[f32; 3]; 3]> {
        match self {
            Self::Standard(p) => p.rgb_to_xyz_f32(dst_white),
            Self::Custom(cp) => cp.rgb_to_xyz_f32(dst_white),
        }
    }

    #[inline]
    pub(crate) const fn try_luma_weights(self) -> Option<[f32; 3]> {
        match self {
            Self::Standard(p) => p.try_luma_weights(),
            Self::Custom(cp) => cp.try_luma_weights(),
        }
    }

    #[cfg(feature = "gainmap")]
    #[inline]
    pub(crate) const fn luma_weights(self) -> [f32; 3] {
        match self {
            Self::Standard(p) => p.luma_weights(),
            Self::Custom(cp) => cp.luma_weights(),
        }
    }

    #[cfg(feature = "oklab")]
    #[inline]
    pub(crate) fn oklab_space(self) -> Option<crate::oklab::OklabSpace> {
        match self {
            Self::Standard(p) => crate::oklab::OklabSpace::for_primaries(p),
            Self::Custom(cp) => crate::oklab::OklabSpace::for_custom_primaries(cp),
        }
    }

    #[cfg(feature = "gainmap")]
    #[inline]
    pub(crate) fn to_color_space(
        self,
        transfer: Transfer,
        range: SignalRange,
        alpha: AlphaMode,
        white: Option<DiffuseWhite>,
    ) -> ColorSpace {
        match self {
            Self::Standard(primaries) => ColorSpace::rgb(primaries, transfer, range, alpha, white),
            Self::Custom(primaries) => {
                ColorSpace::rgb_custom(primaries, transfer, range, alpha, white)
            }
        }
    }
}

pub(crate) fn color_range(cs: &ColorSpace) -> SignalRange {
    match *cs {
        ColorSpace::Rgb { range, .. }
        | ColorSpace::RgbCustom { range, .. }
        | ColorSpace::Gray { range, .. } => range,
        _ => SignalRange::Full,
    }
}

pub(crate) fn color_transfer(cs: &ColorSpace) -> Transfer {
    match *cs {
        ColorSpace::Rgb { transfer, .. }
        | ColorSpace::RgbCustom { transfer, .. }
        | ColorSpace::Gray { transfer, .. } => transfer,
        _ => Transfer::Linear,
    }
}

pub(crate) fn color_primaries(cs: &ColorSpace) -> RgbPrimaries {
    match cs {
        ColorSpace::Rgb { primaries, .. } => RgbPrimaries::Standard(*primaries),
        ColorSpace::RgbCustom { primaries, .. } => RgbPrimaries::Custom(**primaries),
        ColorSpace::Gray { .. } => RgbPrimaries::BT709,
        _ => RgbPrimaries::UNKNOWN,
    }
}

fn needs_linear_domain(
    src: &ColorSpace,
    dst: &ColorSpace,
    matte_active: bool,
    white_rescale: bool,
    policy: &ConvertPolicy,
) -> bool {
    if matte_active || white_rescale {
        return true;
    }
    if matches!(
        src,
        ColorSpace::Oklab { .. } | ColorSpace::Perceptual { .. } | ColorSpace::Xyz { .. }
    ) || matches!(
        dst,
        ColorSpace::Oklab { .. } | ColorSpace::Perceptual { .. } | ColorSpace::Xyz { .. }
    ) {
        return true;
    }
    let st = color_transfer(src);
    let dt = color_transfer(dst);
    if !st.same_curve(dt) {
        return true;
    }
    if src.is_rgb() && dst.is_rgb() && !color_primaries(src).same_chromaticity(color_primaries(dst))
    {
        return true;
    }
    if src.is_rgb()
        && matches!(dst, ColorSpace::Gray { .. })
        && policy.luma_domain == LumaDomain::LinearLight
    {
        return true;
    }
    if policy.gamut == GamutPolicy::SoftCompress {
        return true;
    }
    false
}

/// Resolve CIE linear luminance weights `[Yr, Yg, Yb]` for the ITU-R BT.2100-3 Table 5
/// HLG display OOTF.
///
/// - `Primaries::Bt2020` uses the normative BT.2100-3 Table 5 4-digit coefficients
///   `[0.2627, 0.6780, 0.0593]`.
/// - Other D65-white RGB primaries (`DisplayP3`, `Bt709`, `AdobeRgb`, `Bt470Bg`, `Bt601`,
///   `Smpte240M`, `Ebu3213`, and D65 `RgbCustom` with positive finite CIE-`Y` weights) use
///   the exact CIE `Y` row of `rgb_to_xyz_f64()`. Per ITU-R BT.2390-11 §6.2–6.3, the HLG
///   OOTF multiplies all three scene-linear RGB components by the same scalar function of
///   CIE scene luminance `Y_S`. Because D65→D65 primary matrices preserve CIE `Y` without
///   chromatic adaptation, applying the OOTF in native D65 primaries with native CIE `Y`
///   weights commutes identically with converting scene-linear RGB to BT.2020 before the
///   OOTF and converting back (exact for CIE `Y`; within `1.7e-6` of BT.2100's 4-digit
///   rounding), and similarly in reverse for the inverse OOTF.
/// - Refuses `Gray`, `Primaries::Unknown`, `Primaries::Xyz`, and non-D65 white-point
///   primaries (`DciP3`, `Bt470M`, `GenericFilm`, non-D65 `RgbCustom`) because Bradford
///   chromatic adaptation does not commute with scalar CIE-`Y` OOTF scaling.
#[cfg(feature = "hdr-transfers")]
fn hlg_display_luma_for_color(cs: &ColorSpace) -> Option<[f64; 3]> {
    const D65_X: f32 = 0.3127;
    const D65_Y: f32 = 0.3290;
    let is_d65 = |(wx, wy): (f32, f32)| (wx - D65_X).abs() <= 1e-4 && (wy - D65_Y).abs() <= 1e-4;
    match cs {
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            ..
        } => Some(crate::hlg_render::BT2020_LUMA),
        ColorSpace::Rgb { primaries, .. } => {
            if !primaries.white_point().is_some_and(is_d65) {
                return None;
            }
            let y = primaries.rgb_to_xyz_f64()?[1];
            if y.iter().all(|&w| w.is_finite() && w > 0.0) {
                Some(y)
            } else {
                None
            }
        }
        ColorSpace::RgbCustom { primaries, .. } => {
            if !is_d65(primaries.white_point().xy()) {
                return None;
            }
            let y = primaries.rgb_to_xyz_f64()?[1];
            if y.iter().all(|&w| w.is_finite() && w > 0.0) {
                Some(y)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_hlg(
    cs: &ColorSpace,
    color_bits: u8,
    tf: Transfer,
    other_tf: Transfer,
    override_rendering: Option<HlgRendering>,
    inverse: bool,
    white_nits: f32,
    clip: bool,
) -> Result<(Transfer, Option<PreparedHlg>), At<ConvertError>> {
    match tf {
        Transfer::Hlg(HlgMode::Display(r)) => {
            #[cfg(feature = "hdr-transfers")]
            {
                let _ = color_bits;
                Ok((
                    Transfer::Hlg(HlgMode::Display(r)),
                    Some(PreparedHlg::new(r, inverse, white_nits, clip)),
                ))
            }
            #[cfg(not(feature = "hdr-transfers"))]
            {
                let _ = (cs, color_bits, r, inverse, white_nits, clip);
                Err(err_at(ConvertError::HdrFeatureRequired))
            }
        }
        Transfer::Hlg(HlgMode::Scene) => {
            if matches!(other_tf, Transfer::Hlg(HlgMode::Scene)) {
                return Ok((Transfer::Hlg(HlgMode::Scene), None));
            }
            if let Some(r) = override_rendering {
                // ITU-R BT.2100-3 Table 9 narrow-range quantization is defined for >= 8-bit
                // integer code values; `RowPlan` expands source narrow range in Step 6a
                // before `Eotf` and compresses destination narrow range in Step 6l after `Oetf`.
                if color_range(cs) == SignalRange::Narrow && color_bits < 8 {
                    return Err(err_at(ConvertError::UnsupportedRoute).at_str(
                        "narrow-range HLG display rendering requires at least 8-bit integer samples",
                    ));
                }
                #[cfg(feature = "hdr-transfers")]
                {
                    let Some(luma) = hlg_display_luma_for_color(cs) else {
                        return Err(err_at(ConvertError::UnsupportedRoute).at_str(
                            "HLG display rendering requires D65 RGB primaries (e.g. BT.2020, Display P3, BT.709); Gray, Unknown, XYZ, and non-D65 primaries are refused",
                        ));
                    };
                    Ok((
                        Transfer::Hlg(HlgMode::Display(r)),
                        Some(PreparedHlg::new_with_luma(
                            r, inverse, white_nits, clip, luma,
                        )),
                    ))
                }
                #[cfg(not(feature = "hdr-transfers"))]
                {
                    let _ = (r, inverse, white_nits, clip);
                    Err(err_at(ConvertError::HdrFeatureRequired))
                }
            } else {
                Err(err_at(ConvertError::HlgRenderingRequired))
            }
        }
        other => Ok((other, None)),
    }
}

pub(crate) fn resolve_tone_mapper(
    policy: &ConvertPolicy,
) -> Result<Arc<dyn crate::tonemap::ToneMapper>, At<ConvertError>> {
    if let Some(m) = &policy.tone_mapper {
        return Ok(Arc::clone(m));
    }
    #[cfg(feature = "bt2446a")]
    {
        Ok(Arc::new(crate::tonemap::Bt2446A::pipeline_managed()))
    }
    #[cfg(not(feature = "bt2446a"))]
    {
        Err(err_at(ConvertError::FeatureRequired("bt2446a")))
    }
}

pub(crate) fn is_gamut_narrowing(src: RgbPrimaries, dst: RgbPrimaries) -> bool {
    if src.same_chromaticity(dst) || src.is_unknown() || dst.is_unknown() {
        return false;
    }
    // Exact geometric test over convex RGB cones: source primaries lie inside destination
    // gamut iff every entry of the 3x3 linear transform matrix is non-negative.
    match src.gamut_matrix_to(dst) {
        Some(m) => m.iter().flatten().any(|&v| v < -1e-5),
        None => false,
    }
}

fn derive_output_facts_byte(
    src: &PixelFormat,
    dst: &PixelFormat,
    src_facts: SampleClaims,
    bp: ByteFastPath,
) -> SampleClaims {
    let float = if dst.layout().sample().is_float() {
        src_facts.float
    } else {
        FloatClaims::NONE
    };
    let dst_range = color_range(dst.color());
    let valid_src_depth = src_facts.depth.filter(|d| d.validate_format(src).is_ok());
    let fills_alpha = matches!(
        bp,
        ByteFastPath::Rgb8ToRgba8
            | ByteFastPath::Rgb8ToBgra8
            | ByteFastPath::FillAlpha4U8
            | ByteFastPath::SwapRbFillAlpha4U8
            | ByteFastPath::Gray8ToRgba8
            | ByteFastPath::GrayAlpha8ToRgba8Opaque
            | ByteFastPath::Gray8ToGrayAlpha8
            | ByteFastPath::AddAlpha3To4B2(_)
            | ByteFastPath::SwapAddAlpha3To4B2(_)
            | ByteFastPath::GrayToRgbaB2(_)
            | ByteFastPath::AddAlpha3To4B4
            | ByteFastPath::SwapAddAlpha3To4B4
            | ByteFastPath::GrayToRgbaB4
            | ByteFastPath::FillAlpha4B2(_)
            | ByteFastPath::SwapRbFillAlpha4B2(_)
            | ByteFastPath::FillAlpha4B4
            | ByteFastPath::SwapRbFillAlpha4B4
            | ByteFastPath::FillAlpha2U8
            | ByteFastPath::FillAlpha2B2(_)
            | ByteFastPath::FillAlpha2B4
            | ByteFastPath::CopyFillOpaqueAlpha(_)
            | ByteFastPath::RepackIntSameDepth {
                fill_opaque_alpha: true,
                ..
            }
            | ByteFastPath::NarrowBitShift {
                fill_opaque_alpha: true,
                ..
            }
    );
    // Exhaustive allow-list: ONLY byte paths that move, broadcast, or exactly widen/repack
    // samples without modifying color code values may propagate source `ExactDepth::color_bits`.
    let preserves_color_values = match bp {
        ByteFastPath::Memcpy
        | ByteFastPath::Rgb8ToRgba8
        | ByteFastPath::Rgb8ToBgra8
        | ByteFastPath::Rgba8ToRgb8
        | ByteFastPath::Bgra8ToRgb8
        | ByteFastPath::SwapRb3U8
        | ByteFastPath::SwapRb4U8
        | ByteFastPath::FillAlpha4U8
        | ByteFastPath::SwapRbFillAlpha4U8
        | ByteFastPath::Gray8ToRgb8
        | ByteFastPath::Gray8ToRgba8
        | ByteFastPath::GrayAlpha8ToRgb8
        | ByteFastPath::GrayAlpha8ToRgba8
        | ByteFastPath::GrayAlpha8ToRgba8Opaque
        | ByteFastPath::Gray8ToGrayAlpha8
        | ByteFastPath::GrayAlpha8ToGray8
        | ByteFastPath::U8ToU16Exact
        | ByteFastPath::DropAlpha4To3B2
        | ByteFastPath::SwapDropAlpha4To3B2
        | ByteFastPath::AddAlpha3To4B2(_)
        | ByteFastPath::SwapAddAlpha3To4B2(_)
        | ByteFastPath::SwapRb3B2
        | ByteFastPath::SwapRb4B2
        | ByteFastPath::GrayToRgbB2
        | ByteFastPath::GrayToRgbaB2(_)
        | ByteFastPath::DropAlpha4To3B4
        | ByteFastPath::SwapDropAlpha4To3B4
        | ByteFastPath::AddAlpha3To4B4
        | ByteFastPath::SwapAddAlpha3To4B4
        | ByteFastPath::SwapRb3B4
        | ByteFastPath::SwapRb4B4
        | ByteFastPath::GrayToRgbB4
        | ByteFastPath::GrayToRgbaB4
        | ByteFastPath::FillAlpha4B2(_)
        | ByteFastPath::SwapRbFillAlpha4B2(_)
        | ByteFastPath::FillAlpha4B4
        | ByteFastPath::SwapRbFillAlpha4B4
        | ByteFastPath::FillAlpha2U8
        | ByteFastPath::FillAlpha2B2(_)
        | ByteFastPath::FillAlpha2B4
        | ByteFastPath::CopyFillOpaqueAlpha(_)
        | ByteFastPath::RepackIntSameDepth { .. }
        | ByteFastPath::NarrowBitShift { .. } => true,
        ByteFastPath::U16ToU8Round
        | ByteFastPath::U16ToU8Trunc
        | ByteFastPath::Rgba8StraightToPremul { .. }
        | ByteFastPath::Rgba8PremulToStraight
        | ByteFastPath::Rgb8ToGray8 { .. } => false,
    };
    let all_opaque = !dst.layout().order().has_alpha_slot()
        || fills_alpha
        || !src.layout().order().has_alpha_slot()
        || src_facts.all_opaque;
    let binary_alpha = all_opaque || src_facts.binary_alpha;
    // Full-range U8 -> U16 widening (`v * 257`) preserves an N-bit sub-grid ONLY when N divides 8
    // (`1, 2, 4, 8`): e.g. U8 3-bit code `36` widens to `9252 != round(65535/7) = 9362`!
    let widen_u8_full_bits = |b: u8| if b > 0 && 8 % b == 0 { b } else { 8 };
    let depth = match dst.layout().sample() {
        SampleType::U8 if dst.layout().packing().is_full() => {
            if src.layout().sample() == SampleType::U8 && src.layout().packing().is_full() {
                if let Some(d) = valid_src_depth {
                    let c_bits = if preserves_color_values {
                        d.color_bits()
                    } else {
                        8
                    };
                    let a_bits = if all_opaque && dst.layout().order().has_alpha_slot() {
                        1
                    } else if dst.layout().order().has_alpha_slot() {
                        d.alpha_bits()
                    } else {
                        8
                    };
                    ExactDepth::new(SampleType::U8, dst_range, c_bits, a_bits).ok()
                } else {
                    ExactDepth::new(SampleType::U8, dst_range, 8, if all_opaque { 1 } else { 8 })
                        .ok()
                }
            } else {
                ExactDepth::new(SampleType::U8, dst_range, 8, if all_opaque { 1 } else { 8 }).ok()
            }
        }
        SampleType::U16 if dst.layout().packing().is_full() => match bp {
            ByteFastPath::U8ToU16Exact => {
                let c_bits = valid_src_depth.map_or(8, |d| widen_u8_full_bits(d.color_bits()));
                let a_bits = if all_opaque && dst.layout().order().has_alpha_slot() {
                    1
                } else if dst.layout().order().has_alpha_slot() {
                    valid_src_depth.map_or(8, |d| widen_u8_full_bits(d.alpha_bits()))
                } else {
                    16
                };
                ExactDepth::new(SampleType::U16, SignalRange::Full, c_bits, a_bits).ok()
            }
            ByteFastPath::NarrowBitShift {
                src_bits,
                dst_bits: 16,
                ..
            } if src_bits < 16 => {
                let c_bits = valid_src_depth.map_or(src_bits, |d| d.color_bits());
                let a_bits = if all_opaque && dst.layout().order().has_alpha_slot() {
                    1
                } else if dst.layout().order().has_alpha_slot() {
                    valid_src_depth.map_or(src_bits, |d| {
                        if src_bits == 8 {
                            widen_u8_full_bits(d.alpha_bits())
                        } else {
                            src_bits
                        }
                    })
                } else {
                    16
                };
                ExactDepth::new(SampleType::U16, SignalRange::Narrow, c_bits, a_bits).ok()
            }
            _ if src.layout().sample() == SampleType::U16 && src.layout().packing().is_full() => {
                valid_src_depth.and_then(|d| {
                    let c_bits = if preserves_color_values {
                        d.color_bits()
                    } else {
                        16
                    };
                    let a_bits = if !dst.layout().order().has_alpha_slot() {
                        16
                    } else if all_opaque {
                        1
                    } else {
                        d.alpha_bits()
                    };
                    ExactDepth::new(SampleType::U16, dst_range, c_bits, a_bits).ok()
                })
            }
            _ => None,
        },
        _ => None,
    };
    let all_grayscale = matches!(dst.color(), ColorSpace::Gray { .. })
        || matches!(src.color(), ColorSpace::Gray { .. })
        || src_facts.all_grayscale;
    SampleClaims::NONE
        .with_float(float)
        .with_depth(depth)
        .with_all_opaque(all_opaque)
        .with_all_grayscale(all_grayscale)
        .with_binary_alpha(binary_alpha)
}

#[allow(clippy::too_many_arguments)]
fn derive_output_facts_math(
    src: &PixelFormat,
    dst: &PixelFormat,
    src_facts: SampleClaims,
    clamped_color: bool,
    alpha_filled_opaque: bool,
    matte_applied: bool,
    is_f16_cast_only: bool,
    safe_no_subnormals: bool,
) -> SampleClaims {
    let dst_is_rgb_or_gray = matches!(
        dst.color(),
        ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
    );
    let float = if dst.layout().sample().is_float() && dst_is_rgb_or_gray {
        if is_f16_cast_only {
            // F32 -> F16 overflows > 65504 to +/-inf and preserves NaN/Inf; only UNIT_INTERVAL
            // survives safely as UNIT_INTERVAL (subnormals can arise in F16!).
            if src_facts.float.is_unit_interval() {
                FloatClaims::UNIT_INTERVAL
            } else {
                FloatClaims::NONE
            }
        } else if clamped_color {
            let alpha_unit = !dst.layout().order().has_alpha_slot()
                || alpha_filled_opaque
                || !src.layout().sample().is_float()
                || src_facts.float.is_unit_interval();
            if alpha_unit {
                if safe_no_subnormals {
                    FloatClaims::NORMAL_UNIT_INTERVAL
                } else {
                    // Clamping guarantees [0, 1] finite, NOT absence of subnormals.
                    FloatClaims::UNIT_INTERVAL
                }
            } else {
                FloatClaims::NONE
            }
        } else {
            FloatClaims::NONE
        }
    } else {
        FloatClaims::NONE
    };

    let all_opaque = matches!(
        dst.color().alpha(),
        AlphaMode::None | AlphaMode::Opaque | AlphaMode::Undefined
    ) || matte_applied
        || alpha_filled_opaque
        || src_facts.all_opaque;
    let binary_alpha = all_opaque || src_facts.binary_alpha;
    // Never propagate U8 exactness into U16 after transfer/gamut/narrow/premul math!
    let depth = if dst.layout().sample() == SampleType::U8 && dst.layout().packing().is_full() {
        ExactDepth::new(
            SampleType::U8,
            color_range(dst.color()),
            8,
            if all_opaque { 1 } else { 8 },
        )
        .ok()
    } else {
        None
    };
    let all_grayscale = matches!(dst.color(), ColorSpace::Gray { .. });
    SampleClaims::NONE
        .with_float(float)
        .with_depth(depth)
        .with_all_opaque(all_opaque)
        .with_all_grayscale(all_grayscale)
        .with_binary_alpha(binary_alpha)
}

/// Shared metadata completion for eager and directly fused lazy sinks.
pub(crate) fn finish_conversion(
    row_plan: &RowPlan,
    src: &dyn PixelSource,
    dst: &mut dyn PixelSink,
    policy: &ConvertPolicy,
) {
    let merged_src_facts = merge_facts(policy.source_claims, src.source_claims());
    let preserves_icc_hdr = matches!(row_plan.dst.color(), ColorSpace::Icc { .. })
        && !(row_plan.src.layout().sample().is_float()
            && !row_plan.dst.layout().sample().is_float());
    let out_hdr = if same_photometry(row_plan.src.color(), row_plan.dst.color())
        && (row_plan.dst.can_represent_hdr() || preserves_icc_hdr)
    {
        src.source_hdr()
    } else {
        HdrMetadata::default()
    };
    let out_facts = match &row_plan.exec {
        RowExec::Byte(bp) => {
            derive_output_facts_byte(&row_plan.src, &row_plan.dst, merged_src_facts, *bp)
        }
        _ => row_plan.output_claims(),
    };
    if same_color_meaning(row_plan.src.color(), row_plan.dst.color())
        && let Some(orig) = src.source_origin()
    {
        dst.sink_set_origin(orig.clone());
    } else {
        // Clear any stale `ColorOrigin` on a reused sink when color meaning changed!
        dst.sink_set_origin(zenpixels::ColorOrigin::assumed());
    }
    dst.sink_set_orientation(src.source_orientation());
    dst.sink_finish(out_facts, out_hdr);
}
