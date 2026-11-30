//! Codec format negotiation: select the lowest-loss, lowest-effort supported [`PixelFormat`].

use zenpixels::{ColorSpace, ParametricFormat, PixelFormat, Primaries, Transfer};

use crate::plan::{
    color_primaries, color_transfer, preflight_and_classify, same_color_meaning, try_substitute_icc,
};
use crate::policy::{ConvertPolicy, DepthPolicy, GamutPolicy};

/// Category of information lost when converting `src` to a candidate format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LossKind {
    /// Zero information loss (exact or lossless widening/swizzle).
    None,
    /// Quantization or bit-depth narrowing (`F32 → U16 → U8`, `RGBA8 → RGB10A2`).
    Depth,
    /// Gamut narrowing, signal-range scaling, or HDR → SDR compression.
    Gamut,
    /// Dropping color into grayscale (`RGB → Gray`).
    Chroma,
    /// Dropping unproven non-opaque alpha.
    Alpha,
}

/// Deterministic cost score for comparing candidate encoder formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FormatCost {
    /// Highest severity information loss (lower is better; `0` = lossless).
    pub loss_rank: u8,
    /// Secondary bitmask of all active loss axes (breaks ties when two candidates share `loss_rank`).
    pub loss_mask: u8,
    /// Conversion effort (`0` = identity zero-copy, `1` = byte/layout swizzle, `2` = color/transfer math).
    pub effort: u8,
    /// Bytes per pixel tiebreaker (smaller preferred when loss & effort match).
    pub bytes_per_pixel: u8,
}

/// Selected negotiation candidate with its cost breakdown.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NegotiatedFormat {
    /// Index into the caller's `supported` slice.
    index: usize,
    /// Chosen destination pixel format.
    format: PixelFormat,
    /// Worst-case loss category.
    loss: LossKind,
    /// Deterministic ranking cost.
    cost: FormatCost,
}

impl NegotiatedFormat {
    /// Index of the selected entry in the candidate slice.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Format at the selected index.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> &PixelFormat {
        &self.format
    }

    /// Worst-case loss class of the selected conversion.
    #[inline]
    #[must_use]
    pub const fn loss(&self) -> LossKind {
        self.loss
    }

    /// Ordering cost of the selected conversion.
    #[inline]
    #[must_use]
    pub const fn cost(&self) -> FormatCost {
        self.cost
    }
}

/// Format negotiator selecting the best feasible candidate from a codec's supported list.
pub struct Negotiate;

impl Negotiate {
    /// Select the best candidate from `supported` that satisfies `policy`.
    ///
    /// Shares the planner's deterministic feasibility checks (policy gates,
    /// `Transfer::Unknown` linear-math guards, PQ/HLG anchor requirements,
    /// feature gates, and `CmsBackend::supports_formats`) so selected candidates
    /// do not unexpectedly fail in `RowPlan::build`.
    #[must_use]
    pub fn select(
        src: &PixelFormat,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Option<NegotiatedFormat> {
        let mut best: Option<NegotiatedFormat> = None;
        for (index, cand) in supported.iter().enumerate() {
            if let Some(scored) = score_candidate(src, cand, index, policy)
                && best.as_ref().is_none_or(|prev| scored.cost < prev.cost)
            {
                best = Some(scored);
            }
        }
        best
    }

    /// Select the best candidate from a `Copy`/`const` [`ParametricFormat`] capability table
    /// (e.g. `&[ParametricFormat::RGB8_SRGB, ParametricFormat::RGBA8_SRGB]`) under `policy`.
    #[must_use]
    pub fn select_parametric(
        src: &PixelFormat,
        supported: &[ParametricFormat],
        policy: &ConvertPolicy,
    ) -> Option<NegotiatedFormat> {
        let mut best: Option<NegotiatedFormat> = None;
        for (index, &fmt) in supported.iter().enumerate() {
            let cand = fmt.to_pixel_format();
            if let Some(scored) = score_candidate(src, &cand, index, policy)
                && best.as_ref().is_none_or(|prev| scored.cost < prev.cost)
            {
                best = Some(scored);
            }
        }
        best
    }
}

fn score_candidate(
    src: &PixelFormat,
    cand: &PixelFormat,
    index: usize,
    policy: &ConvertPolicy,
) -> Option<NegotiatedFormat> {
    let pre = preflight_and_classify(src, cand, policy).ok()?;

    if !pre.is_identity {
        // Check CMS substitution vs direct CMS feasibility.
        let eff_src_owned = if pre.uses_cms {
            try_substitute_icc(src, policy)
        } else {
            None
        };
        let eff_dst_owned = if pre.uses_cms {
            try_substitute_icc(cand, policy)
        } else {
            None
        };
        let direct_cms = pre.uses_cms && (eff_src_owned.is_none() || eff_dst_owned.is_none());

        if direct_cms {
            let cms = policy.cms.as_ref()?;
            if policy.depth == DepthPolicy::OrderedDither
                || policy.gamut == GamutPolicy::SoftCompress
            {
                return None;
            }
            if !cms.supports_formats(src, cand) {
                return None;
            }
        } else {
            let eff_src = eff_src_owned.as_ref().unwrap_or(src);
            let eff_dst = eff_dst_owned.as_ref().unwrap_or(cand);
            if !native_route_feasible(eff_src, eff_dst, policy, pre.matte_color.is_some()) {
                return None;
            }
        }
    }

    let mut loss_mask = 0u8;
    if pre.depth_reduces {
        loss_mask |= 1 << 0;
    }
    if pre.gamut_narrows || pre.is_hdr_to_sdr || pre.range_change {
        loss_mask |= 1 << 1;
    }
    if pre.drops_chroma && !pre.chroma_proven_gray {
        loss_mask |= 1 << 2;
    }
    if pre.drops_alpha && !pre.alpha_proven_opaque {
        loss_mask |= 1 << 3;
    }

    let (loss, loss_rank) = if (loss_mask & (1 << 3)) != 0 {
        (LossKind::Alpha, 4)
    } else if (loss_mask & (1 << 2)) != 0 {
        (LossKind::Chroma, 3)
    } else if (loss_mask & (1 << 1)) != 0 {
        (LossKind::Gamut, 2)
    } else if (loss_mask & (1 << 0)) != 0 {
        (LossKind::Depth, 1)
    } else {
        (LossKind::None, 0)
    };

    let effort = if pre.is_identity {
        0
    } else if same_color_meaning(src.color(), cand.color())
        && !pre.range_change
        && src.color().alpha() == cand.color().alpha()
    {
        1
    } else {
        2
    };

    let cost = FormatCost {
        loss_rank,
        loss_mask,
        effort,
        bytes_per_pixel: cand.layout().bytes_per_pixel().min(255) as u8,
    };
    Some(NegotiatedFormat {
        index,
        format: cand.clone(),
        loss,
        cost,
    })
}

fn native_route_feasible(
    src: &PixelFormat,
    dst: &PixelFormat,
    policy: &ConvertPolicy,
    matte_active: bool,
) -> bool {
    let st = color_transfer(src.color());
    let dt = color_transfer(dst.color());
    let sp = color_primaries(src.color());
    let dp = color_primaries(dst.color());

    if (st.is_hdr() || dt.is_hdr()) && !cfg!(feature = "hdr-transfers") {
        return false;
    }
    if (matches!(src.color(), ColorSpace::Oklab { .. })
        || matches!(dst.color(), ColorSpace::Oklab { .. }))
        && !cfg!(feature = "oklab")
    {
        return false;
    }
    if (matches!(src.color(), ColorSpace::Perceptual { .. })
        || matches!(dst.color(), ColorSpace::Perceptual { .. }))
        && !cfg!(feature = "perceptual")
    {
        return false;
    }
    if policy.gamut == GamutPolicy::SoftCompress && !cfg!(feature = "oklab") {
        return false;
    }

    let src_is_pq = st == Transfer::Pq;
    let dst_is_pq = dt == Transfer::Pq;
    if src_is_pq && !dst_is_pq && dst.color().white().is_none() && policy.sdr_white.is_none() {
        return false;
    }
    if !src_is_pq && dst_is_pq && src.color().white().is_none() && policy.sdr_white.is_none() {
        return false;
    }

    let gamut_changes = !sp.same_chromaticity(dp) && src.color().is_rgb() && dst.color().is_rgb();
    if gamut_changes && (sp.is_unknown() || dp.is_unknown()) {
        return false;
    }

    // B09: RGB -> Gray requires resolvable luma weights (FromSourcePrimaries on Unknown fails).
    if src.color().is_rgb()
        && matches!(dst.color(), ColorSpace::Gray { .. })
        && crate::strip::resolve_luma_weights(policy.luma, sp).is_none()
    {
        return false;
    }

    // B05 + G14: HDR -> SDR (including unproven scene-linear float -> SDR) with tone
    // mapping enabled requires a streaming tone mapper (either injected on policy or the
    // built-in `bt2446a` feature).
    let is_hdr_to_sdr = (st.is_hdr()
        && !dt.is_hdr()
        && matches!(
            dst.color(),
            ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Gray { .. }
        ))
        || (crate::plan::is_scene_linear_hdr_candidate(src, dst)
            && !policy.source_facts.float.is_unit_interval());
    if is_hdr_to_sdr && policy.tone_map_hdr_to_sdr {
        match crate::plan::resolve_tone_mapper(policy) {
            Ok(m) if !m.requirements().full_image => {}
            _ => return false,
        }
    }

    let need_linear = !st.same_curve(dt)
        || gamut_changes
        || matte_active
        || matches!(
            src.color(),
            ColorSpace::Oklab { .. } | ColorSpace::Perceptual { .. } | ColorSpace::Xyz { .. }
        )
        || matches!(
            dst.color(),
            ColorSpace::Oklab { .. } | ColorSpace::Perceptual { .. } | ColorSpace::Xyz { .. }
        )
        || (src.color().is_rgb()
            && matches!(dst.color(), ColorSpace::Gray { .. })
            && policy.luma_domain == crate::policy::LumaDomain::LinearLight)
        || (src.color().white() != dst.color().white()
            && src.color().white().is_some()
            && dst.color().white().is_some());

    if (need_linear || !st.same_curve(dt)) && (st == Transfer::Unknown || dt == Transfer::Unknown) {
        return false;
    }

    let is_bt2020_full = |cs: &ColorSpace| {
        matches!(
            cs,
            ColorSpace::Rgb {
                primaries: Primaries::Bt2020,
                range: zenpixels::SignalRange::Full,
                ..
            }
        )
    };
    if matches!(st, Transfer::Hlg(zenpixels::HlgMode::Scene))
        && !matches!(dt, Transfer::Hlg(zenpixels::HlgMode::Scene))
        && (policy.hlg_rendering.is_none() || !is_bt2020_full(src.color()))
    {
        return false;
    }
    if matches!(dt, Transfer::Hlg(zenpixels::HlgMode::Scene))
        && !matches!(st, Transfer::Hlg(zenpixels::HlgMode::Scene))
        && (policy.hlg_rendering.is_none() || !is_bt2020_full(dst.color()))
    {
        return false;
    }

    true
}
