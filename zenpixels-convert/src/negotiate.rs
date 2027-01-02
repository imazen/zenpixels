//! Codec format negotiation: select the lowest-loss, lowest-effort supported [`PixelFormat`].

use core::cmp::Ordering;
use zenpixels::{ColorSpace, Nits, PixelFormat};

use crate::error::ConvertError;
use crate::plan::{RowPlan, preflight_and_classify, same_color_meaning, try_substitute_icc};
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
///
/// Ordered lexicographically by
/// `(loss_rank, loss_mask, lost_bits, effort, bytes_per_pixel)` (lower is better).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FormatCost {
    /// Highest severity information loss (lower is better; `0` = lossless).
    loss_rank: u8,
    /// Secondary bitmask of all active loss axes (breaks ties when two candidates share `loss_rank`).
    loss_mask: u8,
    /// Stored precision bits given up by a depth-reducing route (`0` when not depth-reducing).
    lost_bits: u8,
    /// Conversion effort (`0` = identity zero-copy, `1` = byte/layout swizzle, `2` = color/transfer math).
    effort: u8,
    /// Bytes per pixel tiebreaker (smaller preferred when loss & effort match).
    bytes_per_pixel: u8,
}

impl FormatCost {
    /// Highest severity information loss (`0` = lossless, `1` = depth, `2` = gamut, `3` = chroma, `4` = alpha).
    #[inline]
    #[must_use]
    pub const fn loss_rank(&self) -> u8 {
        self.loss_rank
    }

    /// Bitmask of all active loss axes (breaks ties when two candidates share `loss_rank`).
    #[inline]
    #[must_use]
    pub const fn loss_mask(&self) -> u8 {
        self.loss_mask
    }

    /// Effective precision bits lost when a candidate reduces depth (`0` when not depth-reducing).
    #[inline]
    #[must_use]
    pub const fn lost_bits(&self) -> u8 {
        self.lost_bits
    }

    /// Conversion effort tier (`0` = identity zero-copy, `1` = byte/layout swizzle, `2` = color/transfer math).
    #[inline]
    #[must_use]
    pub const fn effort(&self) -> u8 {
        self.effort
    }

    /// Bytes per pixel tiebreaker (smaller preferred when loss & effort match).
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(&self) -> u8 {
        self.bytes_per_pixel
    }
}

impl Ord for FormatCost {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (
            self.loss_rank,
            self.loss_mask,
            self.lost_bits,
            self.effort,
            self.bytes_per_pixel,
        )
            .cmp(&(
                other.loss_rank,
                other.loss_mask,
                other.lost_bits,
                other.effort,
                other.bytes_per_pixel,
            ))
    }
}

impl PartialOrd for FormatCost {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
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
        Self::select_or_err(src, supported, policy).ok()
    }

    /// Select the best feasible candidate, or return the most informative rejection
    /// [`ConvertError`] observed across `supported` (or [`ConvertError::UnsupportedRoute`]
    /// if `supported` is empty).
    pub(crate) fn select_or_err(
        src: &PixelFormat,
        supported: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<NegotiatedFormat, ConvertError> {
        let src_is_untagged = matches!(src.color(), ColorSpace::Untagged { .. });
        let mut best: Option<NegotiatedFormat> = None;
        let mut best_err: Option<(u8, ConvertError)> = None;
        for (index, cand) in supported.iter().enumerate() {
            match score_candidate(src, cand, index, policy) {
                Ok(scored) => {
                    if best.as_ref().is_none_or(|prev| scored.cost < prev.cost) {
                        best = Some(scored);
                    }
                }
                Err(err) => {
                    let prio = error_specificity(&err, src_is_untagged);
                    if best_err.as_ref().is_none_or(|(p, _)| prio > *p) {
                        best_err = Some((prio, err));
                    }
                }
            }
        }
        match best {
            Some(chosen) => Ok(chosen),
            None => Err(best_err
                .map(|(_, e)| e)
                .unwrap_or(ConvertError::UnsupportedRoute)),
        }
    }

    /// Select from caller-ordered layout candidates: return the **first lossless** candidate
    /// in slice order (matching `zencodec::OutputRequest::Layouts`), falling back to the
    /// lowest-cost lossy candidate only when no candidate is lossless and `policy` permits loss.
    pub(crate) fn select_or_err_layout_order(
        src: &PixelFormat,
        candidates: &[PixelFormat],
        policy: &ConvertPolicy,
    ) -> Result<NegotiatedFormat, ConvertError> {
        let src_is_untagged = matches!(src.color(), ColorSpace::Untagged { .. });
        let mut best_lossy: Option<NegotiatedFormat> = None;
        let mut best_err: Option<(u8, ConvertError)> = None;
        for (index, cand) in candidates.iter().enumerate() {
            match score_candidate(src, cand, index, policy) {
                Ok(scored) => {
                    if scored.loss == LossKind::None {
                        return Ok(scored);
                    }
                    if best_lossy
                        .as_ref()
                        .is_none_or(|prev| scored.cost < prev.cost)
                    {
                        best_lossy = Some(scored);
                    }
                }
                Err(err) => {
                    let prio = error_specificity(&err, src_is_untagged);
                    if best_err.as_ref().is_none_or(|(p, _)| prio > *p) {
                        best_err = Some((prio, err));
                    }
                }
            }
        }
        match best_lossy {
            Some(chosen) => Ok(chosen),
            None => Err(best_err
                .map(|(_, e)| e)
                .unwrap_or(ConvertError::UnsupportedRoute)),
        }
    }
}

/// Rank rejection specificity so callers get actionable errors (missing HDR anchor / CMS /
/// feature / policy refusal) ahead of generic `UnsupportedRoute`.
///
/// `UntaggedColor` outranks policy refusals only when the source itself is `Untagged`;
/// otherwise one stray `Untagged` candidate must not hide a real policy refusal such as
/// `AlphaLossForbidden` on a tagged candidate.
fn error_specificity(err: &ConvertError, src_is_untagged: bool) -> u8 {
    match err {
        ConvertError::MissingHdrAnchor
        | ConvertError::HlgRenderingRequired
        | ConvertError::MissingDeclaredPeak
        | ConvertError::HdrFeatureRequired
        | ConvertError::FeatureRequired(_)
        | ConvertError::CmsRequired
        | ConvertError::AuxiliaryGroupsPresent
        | ConvertError::FullImageMapperNotSupported => 3,
        ConvertError::UntaggedColor => {
            if src_is_untagged {
                3
            } else {
                1
            }
        }
        ConvertError::DepthReductionForbidden
        | ConvertError::AlphaLossForbidden
        | ConvertError::RangeConversionForbidden
        | ConvertError::GamutLossForbidden => 2,
        ConvertError::UnsupportedRoute => 0,
        _ => 1,
    }
}

/// Effective precision bits of a format's primary channel for lossy depth-reduction tie-breaking.
fn effective_precision_bits(f: &PixelFormat) -> u8 {
    let layout = f.layout();
    let sample = layout.sample();
    if !layout.packing().is_full() {
        let max_code = layout.packing().max_code(sample, 0);
        return (32 - max_code.leading_zeros()) as u8;
    }
    match sample {
        zenpixels::SampleType::F16 => 11,
        zenpixels::SampleType::F32 => 24,
        zenpixels::SampleType::F64 => 53,
        other => (other.byte_size() * 8) as u8,
    }
}

fn score_candidate(
    src: &PixelFormat,
    cand: &PixelFormat,
    index: usize,
    policy: &ConvertPolicy,
) -> Result<NegotiatedFormat, ConvertError> {
    let pre = preflight_and_classify(src, cand, policy).map_err(|e| e.error().clone())?;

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
            let Some(cms) = policy.cms.as_ref() else {
                return Err(ConvertError::CmsRequired);
            };
            if policy.depth == DepthPolicy::OrderedDither
                || policy.gamut == GamutPolicy::SoftCompress
            {
                return Err(ConvertError::UnsupportedRoute);
            }
            if !cms.supports_formats(src, cand) {
                return Err(ConvertError::UnsupportedRoute);
            }
        } else {
            let eff_src = eff_src_owned.as_ref().unwrap_or(src);
            let eff_dst = eff_dst_owned.as_ref().unwrap_or(cand);
            // Ask the real planner directly (single source of truth for route feasibility).
            // Supply a synthetic HDR peak only when the route is actually HDR->SDR or an
            // unproven-range linear float source so unit-interval-proven linear F32 never
            // falsely demands a tone mapper when `bt2446a` is disabled.
            let probe_peak = if pre.is_hdr_to_sdr
                || (crate::plan::is_scene_linear_hdr_candidate(eff_src, eff_dst)
                    && !policy.source_claims.float.is_unit_interval())
            {
                Some(Nits::new_positive_or_panic(10_000.0))
            } else {
                None
            };
            RowPlan::build(eff_src, eff_dst, policy, probe_peak).map_err(|e| e.error().clone())?;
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

    let both_untagged = matches!(
        (src.color(), cand.color()),
        (ColorSpace::Untagged { .. }, ColorSpace::Untagged { .. })
    );
    let effort = if pre.is_identity {
        0
    } else if (both_untagged || same_color_meaning(src.color(), cand.color()))
        && !pre.range_change
        && src.color().alpha() == cand.color().alpha()
    {
        1
    } else {
        2
    };

    let lost_bits = if pre.depth_reduces {
        effective_precision_bits(src).saturating_sub(effective_precision_bits(cand))
    } else {
        0
    };

    let cost = FormatCost {
        loss_rank,
        loss_mask,
        lost_bits,
        effort,
        bytes_per_pixel: cand.layout().bytes_per_pixel().min(255) as u8,
    };
    Ok(NegotiatedFormat {
        index,
        format: cand.clone(),
        loss,
        cost,
    })
}
