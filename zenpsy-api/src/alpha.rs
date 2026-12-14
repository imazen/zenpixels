//! Deterministic linear-light noise-matte alpha normalization for IQA.
//!
//! Quality metrics in `zenpsy-api` reject alpha-bearing inputs rather than
//! silently flattening them onto an arbitrary color. Flattening onto
//! `Color::BLACK` hides dark/shadow alpha corruption because dark pixels
//! composite to near-black regardless of alpha.
//!
//! [`normalize`] passes alpha-free frames through zero-copy
//! ([`NormalizedFrame::is_composited`] is `false`) and converts alpha-bearing
//! SDR frames row-by-row via `zenpixels-convert` into linear BT.709
//! `RGBF32_LINEAR` composited onto [`noise_matte_linear`].

use alloc::vec::Vec;
use whereat::At;
use zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, PixelBuf, PixelViewMut, PlaneRole, Primaries,
    SampleLayout, Transfer, formats,
};
use zenpixels_convert::{
    ConvertError, ConvertPolicy, PlanarReconstructionOptions, RowPlan,
    reconstruct_planar_rows_into, reconstructed_planar_format,
};

use crate::frame::admit_orientation;
use crate::{ErrorKind, EvalOpts, FrameView, MetricError, MetricResult, fail};

/// Precomputed 4,096-entry (16 KiB) deterministic linear-light gray noise
/// table in `[0.2, 0.8]`, bit-identical to `zensim`'s alpha background.
const ALPHA_BG_TABLE: [f32; 4096] = {
    let mut table = [0.0f32; 4096];
    let mut i = 0u32;
    while i < 4096 {
        let mut h = i.wrapping_mul(2654435761);
        h ^= h >> 16;
        h = h.wrapping_mul(0x45d9f3b);
        h ^= h >> 16;
        table[i as usize] = 0.2 + (h & 0xFFFF) as f32 * (0.6 / 65535.0);
        i += 1;
    }
    table
};

/// Return the canonical deterministic linear-light gray noise matte value in
/// `[0.2, 0.8]` at full-frame pixel coordinate `(x, y)` (bit-identical to `zensim`).
#[inline]
pub const fn noise_matte_linear(x: u32, y: u32) -> f32 {
    ALPHA_BG_TABLE[(x ^ y.wrapping_mul(2654435761)) as usize & 0xFFF]
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum Inner<'a> {
    Borrowed(FrameView<'a>),
    Owned(PixelBuf),
}

/// Output of [`normalize`]: either a zero-copy borrow of an alpha-free input
/// or an owned linear BT.709 `RGBF32_LINEAR` [`PixelBuf`] composited onto
/// [`noise_matte_linear`].
#[derive(Clone, Debug)]
pub struct NormalizedFrame<'a>(Inner<'a>);

impl<'a> NormalizedFrame<'a> {
    /// Borrow the normalized frame as a [`FrameView`] for scoring.
    #[inline]
    pub fn as_view(&self) -> FrameView<'_> {
        match &self.0 {
            Inner::Borrowed(v) => v.clone(),
            Inner::Owned(buf) => FrameView::from(buf.as_view()),
        }
    }

    /// `true` if the frame carried alpha and was composited; `false` if passed through zero-copy.
    #[inline]
    pub const fn is_composited(&self) -> bool {
        matches!(self.0, Inner::Owned(_))
    }

    /// Extract the owned composited [`PixelBuf`], or `None` if passed through zero-copy.
    #[inline]
    pub fn into_owned(self) -> Option<PixelBuf> {
        match self.0 {
            Inner::Borrowed(_) => None,
            Inner::Owned(buf) => Some(buf),
        }
    }
}

#[track_caller]
fn map_convert_err(err: At<ConvertError>) -> At<MetricError> {
    let kind = match err.error() {
        ConvertError::AllocationFailed => ErrorKind::Resource,
        ConvertError::Cancelled(r) => ErrorKind::Stopped(*r),
        ConvertError::DimensionMismatch | ConvertError::Buffer(_) => ErrorKind::InvalidInput,
        _ => ErrorKind::UnsupportedInput,
    };
    MetricError::from_located(kind, err)
}

#[track_caller]
fn validate_color(color: &ColorSpace, has_hdr: bool) -> MetricResult<()> {
    let ok = !has_hdr
        && match color {
            ColorSpace::Rgb {
                primaries,
                transfer,
                ..
            } => {
                *primaries != Primaries::Unknown
                    && *transfer != Transfer::Unknown
                    && !transfer.is_hdr()
            }
            ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. } => {
                *transfer != Transfer::Unknown && !transfer.is_hdr()
            }
            ColorSpace::Xyz { .. } => true,
            _ => false,
        };
    if !ok {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("unsupported color space or HDR transfer for alpha normalization"),
        );
    }
    Ok(())
}

fn alloc_bytes(n: usize) -> MetricResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    v.resize(n, 0);
    Ok(v)
}

#[track_caller]
fn composite_rgba_row(
    rgba_bytes: &[u8],
    out: &mut Vec<f32>,
    gx0: u32,
    gy: u32,
    is_opaque: bool,
) -> MetricResult<()> {
    let yh = gy.wrapping_mul(2654435761);
    let (pixels, _) = rgba_bytes.as_chunks::<16>();
    for (x, px) in pixels.iter().enumerate() {
        let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
        let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
        let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
        let a = f32::from_ne_bytes([px[12], px[13], px[14], px[15]]);
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("non-finite RGB sample"),
            );
        }
        if is_opaque {
            out.extend_from_slice(&[r, g, b]);
        } else {
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return fail(
                    MetricError::new(ErrorKind::InvalidInput)
                        .with_message("non-finite alpha sample or alpha outside [0.0, 1.0]"),
                );
            }
            let bg = ALPHA_BG_TABLE[(gx0.wrapping_add(x as u32) ^ yh) as usize & 0xFFF];
            let bg_term = bg * (1.0 - a);
            out.extend_from_slice(&[r * a + bg_term, g * a + bg_term, b * a + bg_term]);
        }
    }
    Ok(())
}

/// Normalize `frame` for alpha-preserving SDR IQA, anchored at full-frame `origin`.
///
/// Alpha-free frames pass through zero-copy (`NormalizedFrame::is_composited() == false`).
/// Alpha-bearing SDR frames (packed RGBA/BGRA/GrayAlpha/RGBx/BGRx across sRGB,
/// linear, Display P3, BT.2020, Adobe RGB, BT.709, Gamma 2.2, and planar
/// RGBA/YCbCrA/GrayA) are converted row-by-row to linear BT.709 and composited
/// onto [`noise_matte_linear`]. Pending orientation, untagged/unknown spaces,
/// ICC-only profiles, CMYK, and HDR transfers fail with
/// [`ErrorKind::UnsupportedInput`]; zero dimensions fail with
/// [`ErrorKind::TooSmall`]; `max_pixels` overflow fails with
/// [`ErrorKind::Resource`]; non-finite or out-of-range alpha fails with
/// [`ErrorKind::InvalidInput`].
#[track_caller]
pub fn normalize<'a>(
    frame: &FrameView<'a>,
    origin: (u32, u32),
    opts: EvalOpts<'_>,
) -> MetricResult<NormalizedFrame<'a>> {
    opts.checkpoint()?;
    match frame {
        FrameView::Packed(p) if p.format().color().alpha() == AlphaMode::None => {
            return Ok(NormalizedFrame(Inner::Borrowed(frame.clone())));
        }
        FrameView::Planar(p)
            if !p
                .planes()
                .iter()
                .any(|pl| pl.format().role() == PlaneRole::Alpha)
                && p.effective_alpha().is_none_or(|a| a == AlphaMode::None) =>
        {
            return Ok(NormalizedFrame(Inner::Borrowed(frame.clone())));
        }
        _ => {}
    }

    let (w, h) = frame.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::TooSmall));
    }
    if opts
        .max_pixels()
        .is_some_and(|n| u64::from(w) * u64::from(h) > n)
    {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    admit_orientation(frame)?;

    let (src_fmt, is_opaque, recon_opts) = match frame {
        FrameView::Packed(p) => {
            validate_color(p.format().color(), !p.hdr().is_empty())?;
            let opaque = matches!(
                p.format().color().alpha(),
                AlphaMode::Opaque | AlphaMode::Undefined
            );
            (p.format().clone(), opaque, None)
        }
        FrameView::Planar(p) => {
            let Some(color) = p.color() else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            validate_color(color, !p.hdr().is_empty())?;
            let Some(alpha @ (AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque)) =
                p.effective_alpha()
            else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let inter =
                reconstructed_planar_format(p, SampleLayout::RGBAF32).map_err(map_convert_err)?;
            let ro = if p.chroma_siting() != ChromaSiting::Unknown {
                PlanarReconstructionOptions::bilinear()
            } else {
                PlanarReconstructionOptions::nearest()
            };
            (inter, alpha == AlphaMode::Opaque, Some(ro))
        }
    };

    let policy = ConvertPolicy::working_linear().with_icc_substitution(false);
    let plan = RowPlan::build(&src_fmt, &formats::RGBAF32_LINEAR, &policy, None)
        .map_err(map_convert_err)?;
    let row_bytes = (w as usize)
        .checked_mul(16)
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let sample_count = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let mut out = Vec::<f32>::new();
    out.try_reserve_exact(sample_count)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let mut recon_row = if recon_opts.is_some() {
        alloc_bytes(row_bytes)?
    } else {
        Vec::new()
    };
    let mut linear_row = if plan.is_identity() {
        Vec::new()
    } else {
        alloc_bytes(row_bytes)?
    };

    for y in 0..h {
        if y & 15 == 0 {
            opts.checkpoint()?;
        }
        let src_row: &[u8] = match (frame, recon_opts) {
            (FrameView::Packed(p), _) => p.row(y),
            (FrameView::Planar(p), Some(ro)) => {
                let mut dst = PixelViewMut::new(&mut recon_row, w, 1, row_bytes, &src_fmt)
                    .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;
                reconstruct_planar_rows_into(p, y, &mut dst, &ro).map_err(map_convert_err)?;
                &recon_row
            }
            _ => unreachable!(),
        };
        let rgba_row = if plan.is_identity() {
            src_row
        } else {
            plan.convert_row_at(y, src_row, &mut linear_row, w)
                .map_err(map_convert_err)?;
            &linear_row
        };
        composite_rgba_row(
            rgba_row,
            &mut out,
            origin.0,
            origin.1.wrapping_add(y),
            is_opaque,
        )?;
    }

    let buf = PixelBuf::from_samples(out, w, h, &formats::RGBF32_LINEAR)
        .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;
    Ok(NormalizedFrame(Inner::Owned(buf)))
}
