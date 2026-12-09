//! Native multi-plane YCbCr / GBR / planar RGB / monochrome (`PlanarView` / `PlanarBuf`,
//! including 8/10/12-bit `BitPacking::P010` and `U10_LSB`, 4:4:4 / 4:2:2 / 4:2:0 / 4:4:0 / 4:1:1)
//! → strided interleaved `U8` / `U16` / `F32` (`RGB`, `RGBA`, `BGR`, `BGRA`, `RGBX`, `BGRX`,
//! `Gray`, `GrayAlpha`).
//!
//! All three entry points read source color interpretation identically from the [`PlanarView`]
//! (`color()`, `effective_range()`, `matrix_coefficients()`, `effective_alpha()`,
//! `chroma_siting()`, `crop_origin()`, `hdr()`, `origin()`, and `orientation()`):
//! - [`reconstruct_planar_to_buf`] allocates a tightly packed interleaved [`PixelBuf`] with
//!   caller-chosen [`SampleLayout`], deriving output [`ColorSpace`] and propagating `hdr()`,
//!   `origin()`, and `orientation()`.
//! - [`reconstruct_planar_into`] writes directly into a caller-provided strided
//!   [`PixelViewMut`] with **zero heap allocation**, validating that the destination's
//!   [`ColorSpace`] matches the source's derived color interpretation (no silent color
//!   conversion) and propagating `src.orientation()` onto `dst`.
//! - [`reconstruct_planar_f32`] allocates a full-range `RGBF32` / `RGBAF32` [`PixelBuf`]
//!   with caller-chosen [`PlanarReconstructionOptions`].

use how_far::Pulse;
use whereat::At;
use zenpixels::{
    AlphaMode, ChannelOrder, ChromaSiting, ColorSpace, PixelBuf, PixelFormat, PixelRect,
    PixelViewMut, PlanarView, PlaneFormat, PlaneRole, PlaneView, Primaries, SampleLayout,
    SampleType, SignalRange,
};

use crate::error::{ConvertError, err_at};
use crate::planar_simd::{
    MonoRowParams, PlanarRgbRowParams, SimdPlaneKind, YcbcrNclRowParams, simd_reconstruct_mono_row,
    simd_reconstruct_planar_rgb_row, simd_reconstruct_ycbcr_ncl_row,
};
use crate::pulse::{check_pulse, live_pulse, step_pulse};
use crate::ycbcr::YcbcrMatrix;

/// Chroma upsampling kernel for subsampled YCbCr planes (`4:2:0`, `4:2:2`, `4:4:0`, `4:1:1`).
///
/// Ignored for full-resolution (`1×1`) planar RGB, 4:4:4 YCbCr, and monochrome sources.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChromaUpsample {
    /// Nearest-neighbor sample replication honoring [`PlanarView::crop_origin`] phase.
    #[default]
    Nearest,
    /// Siting-exact separable bilinear / triangle interpolation honoring
    /// [`PlanarView::chroma_siting`] and [`PlanarView::crop_origin`].
    ///
    /// Produces exact 9:3:3:1 ("fancy" triangle) weights for 4:2:0 [`ChromaSiting::Center`],
    /// H.264/HEVC/AV1 `CSP_VERTICAL` weights for [`ChromaSiting::Left`], and BT.2020 co-sited
    /// weights for [`ChromaSiting::TopLeft`].
    Bilinear,
}

/// Configuration for planar reconstruction ([`reconstruct_planar_to_buf`],
/// [`reconstruct_planar_into`]).
///
/// Chroma resampling options apply only when a chroma axis is subsampled (`> 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PlanarReconstructionOptions {
    /// Chroma upsampling kernel (`Nearest` default; `Bilinear` for smooth siting-exact upsampling).
    pub upsample: ChromaUpsample,
    /// Optional fallback [`ChromaSiting`] used when `upsample == ChromaUpsample::Bilinear`,
    /// a chroma axis is subsampled, and `src.chroma_siting() == ChromaSiting::Unknown`.
    ///
    /// When `None`, `Bilinear` refuses subsampled views with `ChromaSiting::Unknown` rather
    /// than silently guessing a siting.
    pub unknown_siting_fallback: Option<ChromaSiting>,
}

impl PlanarReconstructionOptions {
    /// Nearest-neighbor upsampling (`ChromaUpsample::Nearest`).
    #[inline]
    #[must_use]
    pub const fn nearest() -> Self {
        Self {
            upsample: ChromaUpsample::Nearest,
            unknown_siting_fallback: None,
        }
    }

    /// Siting-exact separable bilinear / triangle upsampling (`ChromaUpsample::Bilinear`).
    ///
    /// Refuses subsampled views with `ChromaSiting::Unknown` unless
    /// [`with_unknown_siting_fallback`](Self::with_unknown_siting_fallback) is set.
    #[inline]
    #[must_use]
    pub const fn bilinear() -> Self {
        Self {
            upsample: ChromaUpsample::Bilinear,
            unknown_siting_fallback: None,
        }
    }

    /// Select the chroma upsampling kernel.
    #[inline]
    #[must_use]
    pub const fn with_upsample(mut self, upsample: ChromaUpsample) -> Self {
        self.upsample = upsample;
        self
    }

    /// Provide an explicit fallback [`ChromaSiting`] when the source declares `ChromaSiting::Unknown`.
    #[inline]
    #[must_use]
    pub const fn with_unknown_siting_fallback(mut self, siting: ChromaSiting) -> Self {
        self.unknown_siting_fallback = Some(siting);
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_plane(
    plane: &PlaneView<'_>,
    crop_x: u32,
    crop_y: u32,
    frame_w: u32,
    frame_h: u32,
    expected_components: u8,
    require_full_res: bool,
    allow_f32: bool,
) -> Result<(), At<ConvertError>> {
    let spec = plane.format();
    let sample_ok =
        matches!(
            spec.sample(),
            SampleType::U8 | SampleType::U16 | SampleType::U32
        ) || (allow_f32 && spec.sample() == SampleType::F32 && spec.packing().is_full());
    if !sample_ok {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    if spec.components() != expected_components {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    if require_full_res && spec.subsampling_divisors() != (1, 1) {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let (ew, eh) = spec
        .cropped_plane_dimensions(PixelRect::new(crop_x, crop_y, frame_w, frame_h))
        .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
    if plane.width() != ew || plane.height() != eh || plane.width() == 0 || plane.height() == 0 {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    Ok(())
}

fn luma_scale_params(
    spec: PlaneFormat,
    range: SignalRange,
) -> Result<(f32, f32), At<ConvertError>> {
    if spec.sample() == SampleType::F32 {
        return Ok((0.0, 1.0));
    }
    let max_u32 = spec.packing().max_code(spec.sample(), 0).max(1);
    let max_f = max_u32 as f32;
    let bits = (32 - max_u32.leading_zeros()) as i32;
    match range {
        SignalRange::Full => Ok((0.0, max_f)),
        SignalRange::Narrow => {
            let shift = (bits - 8).max(0);
            let lo = (16u32 << shift) as f32;
            let span = (219u32 << shift) as f32;
            Ok((lo, span))
        }
        _ => Err(err_at(ConvertError::UnsupportedRoute)),
    }
}

fn chroma_scale_params(
    spec: PlaneFormat,
    comp: usize,
    range: SignalRange,
) -> Result<(f32, f32), At<ConvertError>> {
    let max_u32 = spec.packing().max_code(spec.sample(), comp).max(1);
    let max_f = max_u32 as f32;
    let bits = (32 - max_u32.leading_zeros()) as i32;
    match range {
        SignalRange::Full => {
            let mid = (1u32 << (bits - 1).max(0)) as f32;
            Ok((mid, max_f))
        }
        SignalRange::Narrow => {
            let shift = (bits - 8).max(0);
            let mid = (128u32 << shift) as f32;
            let span = (224u32 << shift) as f32;
            Ok((mid, span))
        }
        _ => Err(err_at(ConvertError::UnsupportedRoute)),
    }
}

enum ParsedPlanar<'a, 'p> {
    Monochrome {
        y: &'a PlaneView<'p>,
        alpha: Option<&'a PlaneView<'p>>,
    },
    YcbcrPlanar {
        y: &'a PlaneView<'p>,
        cb: &'a PlaneView<'p>,
        cr: &'a PlaneView<'p>,
        alpha: Option<&'a PlaneView<'p>>,
    },
    YcbcrSemi {
        y: &'a PlaneView<'p>,
        uv: &'a PlaneView<'p>,
        swapped: bool,
        alpha: Option<&'a PlaneView<'p>>,
    },
    PlanarRgb {
        r: &'a PlaneView<'p>,
        g: &'a PlaneView<'p>,
        b: &'a PlaneView<'p>,
        alpha: Option<&'a PlaneView<'p>>,
    },
}

impl<'a, 'p> ParsedPlanar<'a, 'p> {
    fn alpha_plane(&self) -> Option<&'a PlaneView<'p>> {
        match *self {
            Self::Monochrome { alpha, .. }
            | Self::YcbcrPlanar { alpha, .. }
            | Self::YcbcrSemi { alpha, .. }
            | Self::PlanarRgb { alpha, .. } => alpha,
        }
    }

    fn is_monochrome(&self) -> bool {
        matches!(self, Self::Monochrome { .. })
    }
}

fn parse_planar<'a, 'p>(src: &'a PlanarView<'p>) -> Result<ParsedPlanar<'a, 'p>, At<ConvertError>> {
    let (ox, oy) = src.crop_origin();
    parse_planar_slice(src.planes(), src.width(), src.height(), ox, oy)
}

fn parse_planar_slice<'a, 'p>(
    planes: &'a [PlaneView<'p>],
    w: u32,
    h: u32,
    ox: u32,
    oy: u32,
) -> Result<ParsedPlanar<'a, 'p>, At<ConvertError>> {
    if w == 0 || h == 0 || planes.is_empty() {
        return Err(err_at(ConvertError::DimensionMismatch));
    }

    let mut y_plane: Option<&PlaneView<'_>> = None;
    let mut cb_plane: Option<&PlaneView<'_>> = None;
    let mut cr_plane: Option<&PlaneView<'_>> = None;
    let mut semi_plane: Option<&PlaneView<'_>> = None;
    let mut r_plane: Option<&PlaneView<'_>> = None;
    let mut g_plane: Option<&PlaneView<'_>> = None;
    let mut b_plane: Option<&PlaneView<'_>> = None;
    let mut alpha_plane: Option<&PlaneView<'_>> = None;

    for p in planes {
        match p.format().role() {
            PlaneRole::Y => {
                if y_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::Cb => {
                if cb_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::Cr => {
                if cr_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::CbCr | PlaneRole::CrCb => {
                if semi_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::R => {
                if r_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::G => {
                if g_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::B => {
                if b_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            PlaneRole::Alpha => {
                if alpha_plane.replace(p).is_some() {
                    return Err(err_at(ConvertError::UnsupportedRoute));
                }
            }
            // Refuse unrecognized/auxiliary roles (including GainMap, Depth, Extra) instead of silently dropping them.
            _ => return Err(err_at(ConvertError::UnsupportedRoute)),
        }
    }

    if let (Some(r), Some(g), Some(b)) = (r_plane, g_plane, b_plane) {
        if y_plane.is_some() || cb_plane.is_some() || cr_plane.is_some() || semi_plane.is_some() {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        validate_plane(r, ox, oy, w, h, 1, true, true)?;
        validate_plane(g, ox, oy, w, h, 1, true, true)?;
        validate_plane(b, ox, oy, w, h, 1, true, true)?;
        if let Some(ap) = alpha_plane {
            validate_plane(ap, ox, oy, w, h, 1, true, true)?;
        }
        return Ok(ParsedPlanar::PlanarRgb {
            r,
            g,
            b,
            alpha: alpha_plane,
        });
    }
    if r_plane.is_some() || g_plane.is_some() || b_plane.is_some() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }

    let y = y_plane.ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
    validate_plane(y, ox, oy, w, h, 1, true, false)?;
    if let Some(ap) = alpha_plane {
        validate_plane(ap, ox, oy, w, h, 1, true, false)?;
    }

    if let Some(uv) = semi_plane {
        if cb_plane.is_some() || cr_plane.is_some() {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        validate_plane(uv, ox, oy, w, h, 2, false, false)?;
        Ok(ParsedPlanar::YcbcrSemi {
            y,
            uv,
            swapped: uv.format().role() == PlaneRole::CrCb,
            alpha: alpha_plane,
        })
    } else if cb_plane.is_none() && cr_plane.is_none() {
        Ok(ParsedPlanar::Monochrome {
            y,
            alpha: alpha_plane,
        })
    } else {
        let cb = cb_plane.ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        let cr = cr_plane.ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        validate_plane(cb, ox, oy, w, h, 1, false, false)?;
        validate_plane(cr, ox, oy, w, h, 1, false, false)?;
        Ok(ParsedPlanar::YcbcrPlanar {
            y,
            cb,
            cr,
            alpha: alpha_plane,
        })
    }
}

struct ResolvedPlanarSource {
    dst_color: ColorSpace,
    range: SignalRange,
    matrix: YcbcrMatrix,
    has_alpha: bool,
}

fn resolve_planar_source(
    src: &PlanarView<'_>,
    parsed: &ParsedPlanar<'_, '_>,
    dst_layout: SampleLayout,
) -> Result<ResolvedPlanarSource, At<ConvertError>> {
    resolve_planar_source_meta(
        src.color(),
        src.effective_alpha(),
        src.effective_range(),
        src.matrix_coefficients(),
        parsed,
        dst_layout,
    )
}

fn resolve_planar_source_meta(
    color: Option<&ColorSpace>,
    effective_alpha: Option<AlphaMode>,
    effective_range: Option<SignalRange>,
    matrix_coefficients: Option<zenpixels::MatrixCoefficients>,
    parsed: &ParsedPlanar<'_, '_>,
    dst_layout: SampleLayout,
) -> Result<ResolvedPlanarSource, At<ConvertError>> {
    let has_alpha = parsed.alpha_plane().is_some();
    if !dst_layout.packing().is_full()
        || !matches!(
            dst_layout.sample(),
            SampleType::U8 | SampleType::U16 | SampleType::F32
        )
    {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }

    let is_gray_dst = dst_layout.order().is_gray_family();
    if is_gray_dst && !parsed.is_monochrome() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    if has_alpha && !dst_layout.order().has_alpha_slot() {
        return Err(err_at(ConvertError::AlphaLossForbidden));
    }

    let dst_alpha = if dst_layout.order().has_padding_slot() {
        AlphaMode::Undefined
    } else if dst_layout.order().has_alpha_slot() {
        if has_alpha {
            match effective_alpha {
                Some(AlphaMode::Premultiplied) => AlphaMode::Premultiplied,
                Some(AlphaMode::Opaque) => AlphaMode::Opaque,
                _ => AlphaMode::Straight,
            }
        } else {
            AlphaMode::Opaque
        }
    } else {
        AlphaMode::None
    };

    let (dst_color, is_planar_f32_rgb) = match (parsed, color) {
        (
            ParsedPlanar::Monochrome { .. },
            Some(ColorSpace::Gray {
                transfer,
                diffuse_white,
                ..
            }),
        ) if is_gray_dst => (
            ColorSpace::gray(*transfer, SignalRange::Full, dst_alpha, *diffuse_white),
            false,
        ),
        (
            ParsedPlanar::Monochrome { .. },
            Some(ColorSpace::Gray {
                transfer,
                diffuse_white,
                ..
            }),
        ) => (
            ColorSpace::rgb(
                Primaries::Bt709,
                *transfer,
                SignalRange::Full,
                dst_alpha,
                *diffuse_white,
            ),
            false,
        ),
        (
            _,
            Some(ColorSpace::Rgb {
                primaries,
                transfer,
                diffuse_white,
                ..
            }),
        ) => {
            let color = if is_gray_dst {
                ColorSpace::gray(*transfer, SignalRange::Full, dst_alpha, *diffuse_white)
            } else {
                ColorSpace::rgb(
                    *primaries,
                    *transfer,
                    SignalRange::Full,
                    dst_alpha,
                    *diffuse_white,
                )
            };
            let planar_f32 = matches!(
                parsed,
                ParsedPlanar::PlanarRgb { r, g, b, .. }
                    if r.format().sample() == SampleType::F32
                        && g.format().sample() == SampleType::F32
                        && b.format().sample() == SampleType::F32
            );
            (color, planar_f32)
        }
        (
            _,
            Some(ColorSpace::RgbCustom {
                primaries,
                transfer,
                diffuse_white,
                ..
            }),
        ) => {
            let color = if is_gray_dst {
                ColorSpace::gray(*transfer, SignalRange::Full, dst_alpha, *diffuse_white)
            } else {
                ColorSpace::rgb_custom_arc(
                    alloc::sync::Arc::clone(primaries),
                    *transfer,
                    SignalRange::Full,
                    dst_alpha,
                    *diffuse_white,
                )
            };
            let planar_f32 = matches!(
                parsed,
                ParsedPlanar::PlanarRgb { r, g, b, .. }
                    if r.format().sample() == SampleType::F32
                        && g.format().sample() == SampleType::F32
                        && b.format().sample() == SampleType::F32
            );
            (color, planar_f32)
        }
        _ => return Err(err_at(ConvertError::UnsupportedRoute)),
    };

    let range = match effective_range {
        Some(r) => r,
        None if is_planar_f32_rgb => SignalRange::Full,
        None => return Err(err_at(ConvertError::UnsupportedRoute)),
    };

    let matrix = match parsed {
        ParsedPlanar::Monochrome { .. } | ParsedPlanar::PlanarRgb { .. } => YcbcrMatrix::Bt709,
        ParsedPlanar::YcbcrPlanar { .. } | ParsedPlanar::YcbcrSemi { .. } => matrix_coefficients
            .and_then(YcbcrMatrix::from_matrix_coefficients)
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?,
    };

    Ok(ResolvedPlanarSource {
        dst_color,
        range,
        matrix,
        has_alpha,
    })
}

fn alpha_compatible(
    expected: AlphaMode,
    actual: AlphaMode,
    has_alpha: bool,
    dst_layout: SampleLayout,
) -> bool {
    if !has_alpha && dst_layout.order().has_alpha_slot() {
        // Constant 1.0 alpha written into RGBA/BGRA/GrayAlpha is valid under Opaque,
        // Straight, or Premultiplied tags (e.g., callers writing into `PixelFormat::RGBA8_SRGB`).
        matches!(
            actual,
            AlphaMode::Opaque | AlphaMode::Straight | AlphaMode::Premultiplied
        )
    } else {
        actual == expected
    }
}

pub(crate) fn validate_dst_color_compatible(
    expected: &ColorSpace,
    actual: &ColorSpace,
    has_alpha: bool,
    dst_layout: SampleLayout,
) -> Result<(), At<ConvertError>> {
    let ok = match (expected, actual) {
        (
            ColorSpace::Rgb {
                primaries: ep,
                transfer: et,
                range: er,
                alpha: ea,
                diffuse_white: ew,
                ..
            },
            ColorSpace::Rgb {
                primaries: ap,
                transfer: at,
                range: ar,
                alpha: aa,
                diffuse_white: aw,
                ..
            },
        ) => {
            ep == ap
                && et == at
                && er == ar
                && ew == aw
                && alpha_compatible(*ea, *aa, has_alpha, dst_layout)
        }
        (
            ColorSpace::RgbCustom {
                primaries: ep,
                transfer: et,
                range: er,
                alpha: ea,
                diffuse_white: ew,
                ..
            },
            ColorSpace::RgbCustom {
                primaries: ap,
                transfer: at,
                range: ar,
                alpha: aa,
                diffuse_white: aw,
                ..
            },
        ) => {
            ep == ap
                && et == at
                && er == ar
                && ew == aw
                && alpha_compatible(*ea, *aa, has_alpha, dst_layout)
        }
        (
            ColorSpace::Gray {
                transfer: et,
                range: er,
                alpha: ea,
                diffuse_white: ew,
                ..
            },
            ColorSpace::Gray {
                transfer: at,
                range: ar,
                alpha: aa,
                diffuse_white: aw,
                ..
            },
        ) => et == at && er == ar && ew == aw && alpha_compatible(*ea, *aa, has_alpha, dst_layout),
        _ => false,
    };
    if !ok {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    Ok(())
}

fn attach_planar_metadata(mut out: PixelBuf, src: &PlanarView<'_>) -> PixelBuf {
    out = out.with_hdr(src.hdr()).with_orientation(src.orientation());
    if let Some(origin) = src.origin() {
        out = out.with_origin(origin.clone());
    }
    out
}

mod sealed {
    pub trait Sealed {}

    impl Sealed for zenpixels::PlanarView<'_> {}
}

/// Reconstruct interleaved pixels from a tagged [`PlanarView`].
pub trait PlanarConvertExt: sealed::Sealed {
    /// Reconstruct a full-range `RGBF32` / `RGBAF32` [`PixelBuf`] directly from a tagged
    /// [`PlanarView`] (`color()`, `effective_range()`, `matrix_coefficients()`,
    /// `effective_alpha()`, `hdr()`, `origin()`, and `orientation()`).
    ///
    /// Handles 3-plane YCbCr (`Y`, `Cb`, `Cr`), 2-plane semi-planar YCbCr (`Y`, `CbCr` / `CrCb`,
    /// e.g. NV12 / P010), 3-plane RGB (`R`, `G`, `B`), and 1-plane monochrome (`Y`), each with
    /// optional `Alpha` plane, using caller-chosen [`PlanarReconstructionOptions`] (e.g.
    /// [`PlanarReconstructionOptions::bilinear()`] or [`PlanarReconstructionOptions::nearest()`]).
    ///
    /// Refuses views missing required range, color space (`Rgb` / `Gray`), or (for YCbCr chroma
    /// views) recognized ITU-T H.273 [`MatrixCoefficients`](zenpixels::MatrixCoefficients) with
    /// [`ConvertError::UnsupportedRoute`].
    fn reconstruct_f32(
        &self,
        options: &PlanarReconstructionOptions,
    ) -> Result<PixelBuf, At<ConvertError>>;

    /// Reconstruct an interleaved [`PixelBuf`] with caller-chosen [`SampleLayout`] (`RGB8`, `RGBA8`,
    /// `BGR8`, `BGRA8`, `RGBX8`, `BGRX8`, `RGB16`, `RGBA16`, `RGBF32`, `RGBAF32`, `GRAY8`, `GRAYA8`,
    /// `GRAY16`, `GRAYA16`, `GRAYF32`, `GRAYAF32`) directly from a tagged [`PlanarView`] using
    /// explicit [`PlanarReconstructionOptions`] (e.g. siting-exact [`ChromaUpsample::Bilinear`]).
    ///
    /// Reads source interpretation (`color()`, `effective_range()`, `matrix_coefficients()`,
    /// `effective_alpha()`) from `self`, derives the output [`ColorSpace`], and propagates
    /// `self.hdr()`, `self.origin()`, and `self.orientation()` onto the returned [`PixelBuf`].
    #[doc(alias = "ycbcr_to_rgb")]
    #[doc(alias = "yuv_to_rgb")]
    #[doc(alias = "interleave")]
    fn reconstruct_to_buf(
        &self,
        dst_layout: SampleLayout,
        options: &PlanarReconstructionOptions,
    ) -> Result<PixelBuf, At<ConvertError>>;

    /// Reconstruct a tagged [`PlanarView`] (YCbCr, GBR, planar RGB/RGBA, or monochrome) directly
    /// into a caller-provided strided `U8`, `U16`, or `F32` [`PixelViewMut`] (`RGB`, `RGBA`, `BGR`,
    /// `BGRA`, `RGBX`, `BGRX`, `Gray`, `GrayAlpha`) with **zero heap allocation**.
    ///
    /// Uses the exact same source interpretation metadata as [`Self::reconstruct_to_buf`]
    /// (`color()`, `effective_range()`, `matrix_coefficients()`, `effective_alpha()`), and
    /// validates that `dst.format().color` matches the derived full-range destination color space
    /// (refusing mismatched primaries, transfer, white point, narrow range, or conflicting alpha
    /// semantics rather than silently converting). Sets `dst.set_orientation(src.orientation())`;
    /// `hdr()` and `origin()` remain caller-managed on the destination storage.
    #[doc(alias = "ycbcr_to_rgb_into")]
    #[doc(alias = "yuv_to_rgb")]
    #[doc(alias = "interleave")]
    fn reconstruct_into(
        &self,
        dst: &mut PixelViewMut<'_>,
        options: &PlanarReconstructionOptions,
    ) -> Result<(), At<ConvertError>>;

    /// Derive the full-range interleaved [`PixelFormat`] produced when reconstructing `self`
    /// into `dst_layout` (matching [`Self::reconstruct_to_buf`] / [`Self::reconstruct_into`]).
    fn reconstructed_format(
        &self,
        dst_layout: SampleLayout,
    ) -> Result<PixelFormat, At<ConvertError>>;

    /// Reconstruct rows `start_y..start_y + dst.height()` directly into `dst` with **zero heap
    /// allocation**, yielding 0-bit-identical pixels to slicing full-frame
    /// [`Self::reconstruct_to_buf`] at `start_y..start_y + dst.height()`.
    fn reconstruct_rows_into(
        &self,
        start_y: u32,
        dst: &mut PixelViewMut<'_>,
        options: &PlanarReconstructionOptions,
    ) -> Result<(), At<ConvertError>>;
}

impl PlanarConvertExt for PlanarView<'_> {
    fn reconstruct_f32(
        &self,
        options: &PlanarReconstructionOptions,
    ) -> Result<PixelBuf, At<ConvertError>> {
        reconstruct_planar_f32_with_pulse(self, options, None)
    }

    fn reconstruct_to_buf(
        &self,
        dst_layout: SampleLayout,
        options: &PlanarReconstructionOptions,
    ) -> Result<PixelBuf, At<ConvertError>> {
        reconstruct_planar_to_buf_with_pulse(self, dst_layout, options, None)
    }

    fn reconstruct_into(
        &self,
        dst: &mut PixelViewMut<'_>,
        options: &PlanarReconstructionOptions,
    ) -> Result<(), At<ConvertError>> {
        reconstruct_planar_into_with_pulse(self, dst, options, None)
    }

    fn reconstructed_format(
        &self,
        dst_layout: SampleLayout,
    ) -> Result<PixelFormat, At<ConvertError>> {
        reconstructed_planar_format(self, dst_layout)
    }

    fn reconstruct_rows_into(
        &self,
        start_y: u32,
        dst: &mut PixelViewMut<'_>,
        options: &PlanarReconstructionOptions,
    ) -> Result<(), At<ConvertError>> {
        reconstruct_planar_rows_into_with_pulse(self, start_y, dst, options, None)
    }
}

impl sealed::Sealed for zenpixels::PlanarBuf {}

impl PlanarConvertExt for zenpixels::PlanarBuf {
    #[inline]
    fn reconstruct_f32(
        &self,
        options: &PlanarReconstructionOptions,
    ) -> Result<PixelBuf, At<ConvertError>> {
        reconstruct_planar_f32_with_pulse(&self.as_view(), options, None)
    }

    #[inline]
    fn reconstruct_to_buf(
        &self,
        dst_layout: SampleLayout,
        options: &PlanarReconstructionOptions,
    ) -> Result<PixelBuf, At<ConvertError>> {
        reconstruct_planar_to_buf_with_pulse(&self.as_view(), dst_layout, options, None)
    }

    #[inline]
    fn reconstruct_into(
        &self,
        dst: &mut PixelViewMut<'_>,
        options: &PlanarReconstructionOptions,
    ) -> Result<(), At<ConvertError>> {
        reconstruct_planar_into_with_pulse(&self.as_view(), dst, options, None)
    }

    #[inline]
    fn reconstructed_format(
        &self,
        dst_layout: SampleLayout,
    ) -> Result<PixelFormat, At<ConvertError>> {
        reconstructed_planar_format(&self.as_view(), dst_layout)
    }

    #[inline]
    fn reconstruct_rows_into(
        &self,
        start_y: u32,
        dst: &mut PixelViewMut<'_>,
        options: &PlanarReconstructionOptions,
    ) -> Result<(), At<ConvertError>> {
        reconstruct_planar_rows_into_with_pulse(&self.as_view(), start_y, dst, options, None)
    }
}

/// Reconstruct an RGB or RGBA float buffer. See [`PlanarConvertExt::reconstruct_f32`].
#[inline]
pub fn reconstruct_planar_f32(
    src: &PlanarView<'_>,
    options: &PlanarReconstructionOptions,
) -> Result<PixelBuf, At<ConvertError>> {
    reconstruct_planar_f32_with_pulse(src, options, None)
}

/// Reconstruct an RGB or RGBA float buffer with optional cooperative cancellation and row
/// progress via `pulse` (pass `None` when not needed).
pub fn reconstruct_planar_f32_with_pulse(
    src: &PlanarView<'_>,
    options: &PlanarReconstructionOptions,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let parsed = parse_planar(src)?;
    let layout = if parsed.alpha_plane().is_some() {
        SampleLayout::RGBAF32
    } else {
        SampleLayout::RGBF32
    };
    reconstruct_planar_to_buf_with_pulse(src, layout, options, pulse)
}

/// Reconstruct into a new interleaved buffer. See [`PlanarConvertExt::reconstruct_to_buf`].
#[inline]
pub fn reconstruct_planar_to_buf(
    src: &PlanarView<'_>,
    dst_layout: SampleLayout,
    options: &PlanarReconstructionOptions,
) -> Result<PixelBuf, At<ConvertError>> {
    reconstruct_planar_to_buf_with_pulse(src, dst_layout, options, None)
}

/// Reconstruct into a new interleaved buffer with optional cooperative cancellation and row
/// progress via `pulse` (pass `None` when not needed).
pub fn reconstruct_planar_to_buf_with_pulse(
    src: &PlanarView<'_>,
    dst_layout: SampleLayout,
    options: &PlanarReconstructionOptions,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let parsed = parse_planar(src)?;
    let resolved = resolve_planar_source(src, &parsed, dst_layout)?;
    let destination_format = PixelFormat::new(dst_layout, resolved.dst_color.clone())
        .map_err(|e| err_at((*e.error()).into()))?;
    // Avoid redundant Opaque alpha pre-fill on freshly allocated U8 buffers since
    // `reconstruct_parsed_into` overwrites every pixel (including alpha = 255).
    let mut out = if dst_layout.sample() == SampleType::U8
        && destination_format.color().alpha() == AlphaMode::Opaque
    {
        let total = (src.width() as usize)
            .checked_mul(src.height() as usize)
            .and_then(|px| px.checked_mul(dst_layout.bytes_per_pixel()))
            .ok_or_else(|| err_at(zenpixels::BufferError::InvalidDimensions.into()))?;
        let data = bytemuck::allocation::try_zeroed_vec::<u8>(total)
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        PixelBuf::from_bytes(data, src.width(), src.height(), destination_format)
            .map_err(|e| err_at((*e.error()).into()))?
    } else {
        PixelBuf::new(src.width(), src.height(), destination_format)
            .map_err(|e| err_at((*e.error()).into()))?
    };
    reconstruct_parsed_into(
        src,
        &parsed,
        &resolved,
        options,
        0,
        &mut out.as_view_mut(),
        pulse,
        true,
    )?;
    Ok(attach_planar_metadata(out, src))
}

/// Derive the full-range interleaved [`PixelFormat`] produced when reconstructing `src`
/// into `dst_layout`. See [`PlanarConvertExt::reconstructed_format`].
pub fn reconstructed_planar_format(
    src: &PlanarView<'_>,
    dst_layout: SampleLayout,
) -> Result<PixelFormat, At<ConvertError>> {
    let parsed = parse_planar(src)?;
    let resolved = resolve_planar_source(src, &parsed, dst_layout)?;
    PixelFormat::new(dst_layout, resolved.dst_color).map_err(|e| err_at((*e.error()).into()))
}

/// Reconstruct rows `start_y..start_y + dst.height()` of `src` directly into `dst`.
/// See [`PlanarConvertExt::reconstruct_rows_into`].
#[inline]
pub fn reconstruct_planar_rows_into(
    src: &PlanarView<'_>,
    start_y: u32,
    dst: &mut PixelViewMut<'_>,
    options: &PlanarReconstructionOptions,
) -> Result<(), At<ConvertError>> {
    reconstruct_planar_rows_into_with_pulse(src, start_y, dst, options, None)
}

/// Reconstruct rows `start_y..start_y + dst.height()` of `src` directly into `dst` with
/// optional cooperative cancellation and row progress via `pulse` (pass `None` when not needed).
pub fn reconstruct_planar_rows_into_with_pulse(
    src: &PlanarView<'_>,
    start_y: u32,
    dst: &mut PixelViewMut<'_>,
    options: &PlanarReconstructionOptions,
    pulse: Option<&dyn Pulse>,
) -> Result<(), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let parsed = parse_planar(src)?;
    let w = src.width();
    let h = src.height();
    let dst_layout = dst.format().layout();
    if dst.width() != w {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    let end_y = start_y
        .checked_add(dst.height())
        .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
    if end_y > h {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    let resolved = resolve_planar_source(src, &parsed, dst_layout)?;
    validate_dst_color_compatible(
        &resolved.dst_color,
        dst.format().color(),
        resolved.has_alpha,
        dst_layout,
    )?;
    reconstruct_parsed_into(src, &parsed, &resolved, options, start_y, dst, pulse, true)
}

/// Reconstruct all rows of `src` directly into any [`zenpixels::PixelSink`] row-by-row with
/// zero intermediate full-frame buffer and a single up-front plane/color validation.
pub(crate) fn reconstruct_planar_into_sink_with_pulse(
    src: &PlanarView<'_>,
    dst: &mut dyn zenpixels::PixelSink,
    options: &PlanarReconstructionOptions,
    pulse: Option<&dyn Pulse>,
) -> Result<(), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let parsed = parse_planar(src)?;
    let w = src.width();
    let h = src.height();
    if (dst.sink_width(), dst.sink_height()) != (w, h) {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    let dst_fmt = dst.sink_format().clone();
    let dst_layout = dst_fmt.layout();
    let resolved = resolve_planar_source(src, &parsed, dst_layout)?;
    validate_dst_color_compatible(
        &resolved.dst_color,
        dst_fmt.color(),
        resolved.has_alpha,
        dst_layout,
    )?;
    for y in 0..h {
        check_pulse(pulse)?;
        let row = dst
            .sink_row_mut(y)
            .map_err(|e| err_at((*e.error()).into()))?;
        let stride = row.len();
        let mut row_view = PixelViewMut::new(row, w, 1, stride, &dst_fmt)
            .map_err(|e| err_at((*e.error()).into()))?;
        reconstruct_parsed_into(
            src,
            &parsed,
            &resolved,
            options,
            y,
            &mut row_view,
            pulse,
            true,
        )?;
    }
    Ok(())
}

/// Reconstruct into an existing view. See [`PlanarConvertExt::reconstruct_into`].
#[inline]
pub fn reconstruct_planar_into(
    src: &PlanarView<'_>,
    dst: &mut PixelViewMut<'_>,
    options: &PlanarReconstructionOptions,
) -> Result<(), At<ConvertError>> {
    reconstruct_planar_into_with_pulse(src, dst, options, None)
}

/// Reconstruct into an existing view with optional cooperative cancellation and row progress
/// via `pulse` (pass `None` when not needed).
pub fn reconstruct_planar_into_with_pulse(
    src: &PlanarView<'_>,
    dst: &mut PixelViewMut<'_>,
    options: &PlanarReconstructionOptions,
    pulse: Option<&dyn Pulse>,
) -> Result<(), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let parsed = parse_planar(src)?;
    let w = src.width();
    let h = src.height();
    let dst_layout = dst.format().layout();
    if dst.width() != w || dst.height() != h {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    let resolved = resolve_planar_source(src, &parsed, dst_layout)?;
    validate_dst_color_compatible(
        &resolved.dst_color,
        dst.format().color(),
        resolved.has_alpha,
        dst_layout,
    )?;
    reconstruct_parsed_into(src, &parsed, &resolved, options, 0, dst, pulse, true)
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_parsed_into(
    src: &PlanarView<'_>,
    parsed: &ParsedPlanar<'_, '_>,
    resolved: &ResolvedPlanarSource,
    options: &PlanarReconstructionOptions,
    start_y: u32,
    dst: &mut PixelViewMut<'_>,
    pulse: Option<&dyn Pulse>,
    use_simd: bool,
) -> Result<(), At<ConvertError>> {
    let w = src.width();
    let h = dst.height();
    let (ox, oy) = src.crop_origin();
    let dst_layout = dst.format().layout();
    let writer = DstWriter::from_layout(dst_layout, resolved.has_alpha, parsed.is_monochrome())?;
    let alpha_max = parsed.alpha_plane().map(|ap| {
        let s = ap.format();
        if s.sample() == SampleType::F32 {
            1.0_f32
        } else {
            s.packing().max_code(s.sample(), 0).max(1) as f32
        }
    });

    match *parsed {
        ParsedPlanar::Monochrome { y: y_plane, alpha } => {
            let y_spec = y_plane.format();
            let (y_off, y_span) = luma_scale_params(y_spec, resolved.range)?;
            let y_kind = if use_simd {
                SimdPlaneKind::from_spec(y_spec)
            } else {
                None
            };
            let a_kind = match alpha {
                Some(ap) if use_simd => SimdPlaneKind::from_spec(ap.format()),
                _ => None,
            };
            let simd_ok = y_kind.is_some() && (alpha.is_none() || a_kind.is_some());
            for y in 0..h {
                let y_row = y_plane.row(y + start_y);
                let alpha_row = alpha.map(|ap| (ap.format(), ap.row(y + start_y)));
                let dst_row = dst.row_mut(y);
                let handled = if simd_ok {
                    let params = MonoRowParams {
                        w,
                        y_spec,
                        y_kind: y_kind.unwrap(),
                        y_row,
                        y_off,
                        y_span,
                        alpha_row: match (alpha_row, a_kind) {
                            (Some((s, r)), Some(k)) => Some((s, k, r)),
                            _ => None,
                        },
                        alpha_max,
                        writer,
                    };
                    simd_reconstruct_mono_row(&params, dst_row)
                } else {
                    false
                };
                if !handled {
                    for x in 0..w {
                        let yn = (read_plane_f32(y_spec, y_row, x as usize, 0) - y_off) / y_span;
                        let a = read_alpha(alpha_row, alpha_max, x as usize);
                        writer.write_pixel(dst_row, x as usize, yn, yn, yn, a);
                    }
                }
                step_pulse(pulse, 1)?;
            }
        }
        ParsedPlanar::PlanarRgb { r, g, b, alpha } => {
            let r_spec = r.format();
            let g_spec = g.format();
            let b_spec = b.format();
            let (r_off, r_span) = luma_scale_params(r_spec, resolved.range)?;
            let (g_off, g_span) = luma_scale_params(g_spec, resolved.range)?;
            let (b_off, b_span) = luma_scale_params(b_spec, resolved.range)?;
            let r_kind = if use_simd {
                SimdPlaneKind::from_spec(r_spec)
            } else {
                None
            };
            let g_kind = if use_simd {
                SimdPlaneKind::from_spec(g_spec)
            } else {
                None
            };
            let b_kind = if use_simd {
                SimdPlaneKind::from_spec(b_spec)
            } else {
                None
            };
            let a_kind = match alpha {
                Some(ap) if use_simd => SimdPlaneKind::from_spec(ap.format()),
                _ => None,
            };
            let simd_ok = r_kind.is_some()
                && g_kind.is_some()
                && b_kind.is_some()
                && (alpha.is_none() || a_kind.is_some());
            for y in 0..h {
                let r_row = r.row(y + start_y);
                let g_row = g.row(y + start_y);
                let b_row = b.row(y + start_y);
                let alpha_row = alpha.map(|ap| (ap.format(), ap.row(y + start_y)));
                let dst_row = dst.row_mut(y);
                let handled = if simd_ok {
                    let params = PlanarRgbRowParams {
                        w,
                        r_spec,
                        r_kind: r_kind.unwrap(),
                        r_row,
                        r_off,
                        r_span,
                        g_spec,
                        g_kind: g_kind.unwrap(),
                        g_row,
                        g_off,
                        g_span,
                        b_spec,
                        b_kind: b_kind.unwrap(),
                        b_row,
                        b_off,
                        b_span,
                        alpha_row: match (alpha_row, a_kind) {
                            (Some((s, r)), Some(k)) => Some((s, k, r)),
                            _ => None,
                        },
                        alpha_max,
                        writer,
                    };
                    simd_reconstruct_planar_rgb_row(&params, dst_row)
                } else {
                    false
                };
                if !handled {
                    for x in 0..w {
                        let xu = x as usize;
                        let rv = (read_plane_f32(r_spec, r_row, xu, 0) - r_off) / r_span;
                        let gv = (read_plane_f32(g_spec, g_row, xu, 0) - g_off) / g_span;
                        let bv = (read_plane_f32(b_spec, b_row, xu, 0) - b_off) / b_span;
                        let a = read_alpha(alpha_row, alpha_max, xu);
                        writer.write_pixel(dst_row, xu, rv, gv, bv, a);
                    }
                }
                step_pulse(pulse, 1)?;
            }
        }
        ParsedPlanar::YcbcrPlanar {
            y: y_plane,
            cb: cb_plane,
            cr: cr_plane,
            alpha,
        } => {
            let primaries = extract_primaries(src.color(), dst.format().color());
            reconstruct_ycbcr_planes(
                y_plane,
                cb_plane,
                cr_plane,
                false,
                false,
                alpha,
                alpha_max,
                w,
                h,
                ox,
                oy,
                src.chroma_siting(),
                resolved.matrix,
                primaries,
                resolved.range,
                options,
                writer,
                start_y,
                dst,
                pulse,
                use_simd,
            )?;
        }
        ParsedPlanar::YcbcrSemi {
            y: y_plane,
            uv,
            swapped,
            alpha,
        } => {
            let primaries = extract_primaries(src.color(), dst.format().color());
            reconstruct_ycbcr_planes(
                y_plane,
                uv,
                uv,
                true,
                swapped,
                alpha,
                alpha_max,
                w,
                h,
                ox,
                oy,
                src.chroma_siting(),
                resolved.matrix,
                primaries,
                resolved.range,
                options,
                writer,
                start_y,
                dst,
                pulse,
                use_simd,
            )?;
        }
    }

    dst.set_orientation(src.orientation());
    Ok(())
}

fn extract_primaries(src_color: Option<&ColorSpace>, dst_color: &ColorSpace) -> Option<Primaries> {
    if let Some(ColorSpace::Rgb { primaries, .. }) = src_color
        && *primaries != Primaries::Unknown
    {
        return Some(*primaries);
    }
    if let ColorSpace::Rgb { primaries, .. } = dst_color
        && *primaries != Primaries::Unknown
    {
        return Some(*primaries);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_ycbcr_planes(
    y_plane: &PlaneView<'_>,
    cb_plane: &PlaneView<'_>,
    cr_plane: &PlaneView<'_>,
    semi: bool,
    swapped: bool,
    alpha: Option<&PlaneView<'_>>,
    alpha_max: Option<f32>,
    w: u32,
    h: u32,
    ox: u32,
    oy: u32,
    declared_siting: ChromaSiting,
    matrix: YcbcrMatrix,
    primaries: Option<Primaries>,
    range: SignalRange,
    options: &PlanarReconstructionOptions,
    writer: DstWriter,
    start_y: u32,
    dst: &mut PixelViewMut<'_>,
    pulse: Option<&dyn Pulse>,
    use_simd: bool,
) -> Result<(), At<ConvertError>> {
    let y_spec = y_plane.format();
    let cb_spec = cb_plane.format();
    let cr_spec = cr_plane.format();
    let (y_off, y_span) = luma_scale_params(y_spec, range)?;

    let (cb_hx, cb_vy) = cb_spec.subsampling_divisors();
    let (cr_hx, cr_vy) = cr_spec.subsampling_divisors();
    let any_subsampled = cb_hx > 1 || cb_vy > 1 || cr_hx > 1 || cr_vy > 1;

    let effective_siting = if options.upsample == ChromaUpsample::Bilinear && any_subsampled {
        let s = if declared_siting != ChromaSiting::Unknown {
            declared_siting
        } else if let Some(fb) = options.unknown_siting_fallback
            && fb != ChromaSiting::Unknown
        {
            fb
        } else {
            return Err(err_at(ConvertError::UnsupportedRoute));
        };
        Some(s)
    } else {
        None
    };

    let cb_comp = usize::from(semi && swapped);
    let cr_comp = usize::from(semi && !swapped);

    let cb_ox0 = ox / u32::from(cb_hx);
    let cb_oy0 = oy / u32::from(cb_vy);
    let cr_ox0 = ox / u32::from(cr_hx);
    let cr_oy0 = oy / u32::from(cr_vy);

    let (cb_dx, cb_dy) = effective_siting
        .and_then(|s| s.offset_in_luma_pixels_for_divisors(cb_hx, cb_vy))
        .unwrap_or((0.0, 0.0));
    let (cr_dx, cr_dy) = effective_siting
        .and_then(|s| s.offset_in_luma_pixels_for_divisors(cr_hx, cr_vy))
        .unwrap_or((0.0, 0.0));

    let bilinear = options.upsample == ChromaUpsample::Bilinear && any_subsampled;

    enum MatrixOp {
        Identity {
            b_off: f32,
            b_span: f32,
            r_off: f32,
            r_span: f32,
        },
        YCgCo {
            cb_mid: f32,
            cb_span: f32,
            cr_mid: f32,
            cr_span: f32,
        },
        Ncl {
            cb_mid: f32,
            cb_span: f32,
            cr_mid: f32,
            cr_span: f32,
            cr_to_r: f32,
            cb_to_b: f32,
            cr_to_g: f32,
            cb_to_g: f32,
        },
    }

    let op = match matrix {
        YcbcrMatrix::Identity => {
            let (b_off, b_span) = luma_scale_params(cb_spec, range)?;
            let (r_off, r_span) = luma_scale_params(cr_spec, range)?;
            MatrixOp::Identity {
                b_off,
                b_span,
                r_off,
                r_span,
            }
        }
        YcbcrMatrix::YCgCo => {
            let (cb_mid, cb_span) = chroma_scale_params(cb_spec, cb_comp, range)?;
            let (cr_mid, cr_span) = chroma_scale_params(cr_spec, cr_comp, range)?;
            MatrixOp::YCgCo {
                cb_mid,
                cb_span,
                cr_mid,
                cr_span,
            }
        }
        _ => {
            let (kr, kb) = matrix
                .kr_kb_for(primaries)
                .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
            let kg = 1.0 - kr - kb;
            let (cb_mid, cb_span) = chroma_scale_params(cb_spec, cb_comp, range)?;
            let (cr_mid, cr_span) = chroma_scale_params(cr_spec, cr_comp, range)?;
            MatrixOp::Ncl {
                cb_mid,
                cb_span,
                cr_mid,
                cr_span,
                cr_to_r: 2.0 * (1.0 - kr),
                cb_to_b: 2.0 * (1.0 - kb),
                cr_to_g: -2.0 * kr * (1.0 - kr) / kg,
                cb_to_g: -2.0 * kb * (1.0 - kb) / kg,
            }
        }
    };

    let cb_w_max = cb_plane.width() - 1;
    let cb_h_max = cb_plane.height() - 1;
    let cr_w_max = cr_plane.width() - 1;
    let cr_h_max = cr_plane.height() - 1;

    let y_kind = if use_simd {
        SimdPlaneKind::from_spec(y_spec)
    } else {
        None
    };
    let cb_kind = if use_simd {
        SimdPlaneKind::from_spec(cb_spec)
    } else {
        None
    };
    let cr_kind = if use_simd {
        SimdPlaneKind::from_spec(cr_spec)
    } else {
        None
    };
    let a_kind = match alpha {
        Some(ap) if use_simd => SimdPlaneKind::from_spec(ap.format()),
        _ => None,
    };
    let hx_ok = (cb_hx == 1 || cb_hx == 2) && (cr_hx == 1 || cr_hx == 2);
    let dx_ok = !bilinear
        || ((cb_hx == 1 || cb_dx == 0.0 || cb_dx == 0.5)
            && (cr_hx == 1 || cr_dx == 0.0 || cr_dx == 0.5));
    let simd_ncl_ok = use_simd
        && matches!(op, MatrixOp::Ncl { .. })
        && hx_ok
        && dx_ok
        && y_kind.is_some()
        && cb_kind.is_some()
        && cr_kind.is_some()
        && (alpha.is_none() || a_kind.is_some());

    for y in 0..h {
        let y_row = y_plane.row(y + start_y);
        let gy = oy + y + start_y;
        let alpha_row = alpha.map(|ap| (ap.format(), ap.row(y + start_y)));
        let dst_row = dst.row_mut(y);

        let (cby0, cby1, cb_ty) = if bilinear && cb_vy > 1 {
            axis_bilinear_taps(gy, cb_vy, cb_dy, cb_oy0, cb_h_max)
        } else {
            let iy = (gy / u32::from(cb_vy) - cb_oy0).min(cb_h_max);
            (iy, iy, 0.0)
        };
        let (cry0, cry1, cr_ty) = if bilinear && cr_vy > 1 {
            axis_bilinear_taps(gy, cr_vy, cr_dy, cr_oy0, cr_h_max)
        } else {
            let iy = (gy / u32::from(cr_vy) - cr_oy0).min(cr_h_max);
            (iy, iy, 0.0)
        };

        let cb_row0 = cb_plane.row(cby0);
        let cb_row1 = if cby1 == cby0 {
            cb_row0
        } else {
            cb_plane.row(cby1)
        };
        let cr_row0 = cr_plane.row(cry0);
        let cr_row1 = if cry1 == cry0 {
            cr_row0
        } else {
            cr_plane.row(cry1)
        };

        let handled_simd = if simd_ncl_ok {
            if let MatrixOp::Ncl {
                cb_mid,
                cb_span,
                cr_mid,
                cr_span,
                cr_to_r,
                cb_to_b,
                cr_to_g,
                cb_to_g,
            } = op
            {
                let params = YcbcrNclRowParams {
                    w,
                    ox,
                    y_spec,
                    y_kind: y_kind.unwrap(),
                    y_row,
                    y_off,
                    y_span,
                    cb_spec,
                    cb_kind: cb_kind.unwrap(),
                    cb_row0,
                    cb_row1,
                    cb_ty,
                    cb_hx,
                    cb_dx,
                    cb_ox0,
                    cb_w_max,
                    cb_comp,
                    cb_mid,
                    cb_span,
                    cr_spec,
                    cr_kind: cr_kind.unwrap(),
                    cr_row0,
                    cr_row1,
                    cr_ty,
                    cr_hx,
                    cr_dx,
                    cr_ox0,
                    cr_w_max,
                    cr_comp,
                    cr_mid,
                    cr_span,
                    semi,
                    bilinear,
                    cr_to_r,
                    cb_to_b,
                    cr_to_g,
                    cb_to_g,
                    alpha_row: match (alpha_row, a_kind) {
                        (Some((s, r)), Some(k)) => Some((s, k, r)),
                        _ => None,
                    },
                    alpha_max,
                    writer,
                };
                simd_reconstruct_ycbcr_ncl_row(&params, dst_row)
            } else {
                false
            }
        } else {
            false
        };

        if !handled_simd {
            for x in 0..w {
                let gx = ox + x;
                let xu = x as usize;
                let y_code = read_plane_code(y_spec, y_row, xu, 0) as f32;
                let yn = (y_code - y_off) / y_span;

                let (cb_code, cr_code) = if bilinear {
                    let cb_v = sample_chroma_bilinear(
                        cb_spec, cb_row0, cb_row1, cb_ty, gx, cb_hx, cb_dx, cb_ox0, cb_w_max,
                        cb_comp,
                    );
                    let cr_v = sample_chroma_bilinear(
                        cr_spec, cr_row0, cr_row1, cr_ty, gx, cr_hx, cr_dx, cr_ox0, cr_w_max,
                        cr_comp,
                    );
                    (cb_v, cr_v)
                } else {
                    let cbx = ((gx / u32::from(cb_hx) - cb_ox0).min(cb_w_max)) as usize;
                    let crx = if semi {
                        cbx
                    } else {
                        ((gx / u32::from(cr_hx) - cr_ox0).min(cr_w_max)) as usize
                    };
                    (
                        read_plane_code(cb_spec, cb_row0, cbx, cb_comp) as f32,
                        read_plane_code(cr_spec, cr_row0, crx, cr_comp) as f32,
                    )
                };

                let (r, g, b) = match op {
                    MatrixOp::Identity {
                        b_off,
                        b_span,
                        r_off,
                        r_span,
                    } => ((cr_code - r_off) / r_span, yn, (cb_code - b_off) / b_span),
                    MatrixOp::YCgCo {
                        cb_mid,
                        cb_span,
                        cr_mid,
                        cr_span,
                    } => {
                        let cg = (cb_code - cb_mid) / cb_span;
                        let co = (cr_code - cr_mid) / cr_span;
                        let t = yn - cg;
                        (t + co, yn + cg, t - co)
                    }
                    MatrixOp::Ncl {
                        cb_mid,
                        cb_span,
                        cr_mid,
                        cr_span,
                        cr_to_r,
                        cb_to_b,
                        cr_to_g,
                        cb_to_g,
                    } => {
                        // Exact IEEE division so narrow white (235/940/3760) yields exact 1.0f32.
                        let cb = (cb_code - cb_mid) / cb_span;
                        let cr = (cr_code - cr_mid) / cr_span;
                        (
                            yn + cr_to_r * cr,
                            yn + cr_to_g * cr + cb_to_g * cb,
                            yn + cb_to_b * cb,
                        )
                    }
                };

                let a = read_alpha(alpha_row, alpha_max, xu);
                writer.write_pixel(dst_row, xu, r, g, b, a);
            }
        }
        step_pulse(pulse, 1)?;
    }

    Ok(())
}

#[inline(always)]
fn axis_bilinear_taps(
    global_pos: u32,
    factor: u8,
    offset_in_cell: f32,
    plane_origin: u32,
    max_idx: u32,
) -> (u32, u32, f32) {
    let u_global = (global_pos as f32 - offset_in_cell) / f32::from(factor);
    let u_rel = (u_global - plane_origin as f32).clamp(0.0, max_idx as f32);
    let i0 = (libm::floorf(u_rel) as u32).min(max_idx);
    let i1 = (i0 + 1).min(max_idx);
    let t = u_rel - (i0 as f32);
    (i0, i1, t)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_chroma_bilinear(
    spec: PlaneFormat,
    row0: &[u8],
    row1: &[u8],
    ty: f32,
    gx: u32,
    hx: u8,
    dx: f32,
    ox0: u32,
    w_max: u32,
    comp: usize,
) -> f32 {
    let (x0, x1, tx) = if hx > 1 {
        axis_bilinear_taps(gx, hx, dx, ox0, w_max)
    } else {
        let ix = (gx - ox0).min(w_max);
        (ix, ix, 0.0)
    };
    let s00 = read_plane_code(spec, row0, x0 as usize, comp) as f32;
    let top = if x1 == x0 {
        s00
    } else {
        let s01 = read_plane_code(spec, row0, x1 as usize, comp) as f32;
        s00 + (s01 - s00) * tx
    };
    if ty == 0.0 {
        return top;
    }
    let s10 = read_plane_code(spec, row1, x0 as usize, comp) as f32;
    let bot = if x1 == x0 {
        s10
    } else {
        let s11 = read_plane_code(spec, row1, x1 as usize, comp) as f32;
        s10 + (s11 - s10) * tx
    };
    top + (bot - top) * ty
}

#[derive(Clone, Copy)]
pub(crate) struct DstWriter {
    pub(crate) sample: SampleType,
    pub(crate) order: ChannelOrder,
}

impl DstWriter {
    fn from_layout(
        layout: SampleLayout,
        src_has_alpha: bool,
        src_is_mono: bool,
    ) -> Result<Self, At<ConvertError>> {
        let supported_order = matches!(
            layout.order(),
            ChannelOrder::Rgb
                | ChannelOrder::Rgba
                | ChannelOrder::Bgr
                | ChannelOrder::Bgra
                | ChannelOrder::Rgbx
                | ChannelOrder::Bgrx
                | ChannelOrder::Gray
                | ChannelOrder::GrayAlpha
        );
        if !supported_order {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        if layout.order().is_gray_family() && !src_is_mono {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        if src_has_alpha && !layout.order().has_alpha_slot() {
            return Err(err_at(ConvertError::AlphaLossForbidden));
        }
        Ok(Self {
            sample: layout.sample(),
            order: layout.order(),
        })
    }

    #[inline(always)]
    pub(crate) fn write_pixel(self, row: &mut [u8], x: usize, r: f32, g: f32, b: f32, a: f32) {
        match self.sample {
            SampleType::U8 => {
                let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
                match self.order {
                    ChannelOrder::Rgb => {
                        let o = x * 3;
                        row[o] = to_u8(r);
                        row[o + 1] = to_u8(g);
                        row[o + 2] = to_u8(b);
                    }
                    ChannelOrder::Bgr => {
                        let o = x * 3;
                        row[o] = to_u8(b);
                        row[o + 1] = to_u8(g);
                        row[o + 2] = to_u8(r);
                    }
                    ChannelOrder::Rgba | ChannelOrder::Rgbx => {
                        let o = x * 4;
                        row[o] = to_u8(r);
                        row[o + 1] = to_u8(g);
                        row[o + 2] = to_u8(b);
                        row[o + 3] = to_u8(a);
                    }
                    ChannelOrder::Bgra | ChannelOrder::Bgrx => {
                        let o = x * 4;
                        row[o] = to_u8(b);
                        row[o + 1] = to_u8(g);
                        row[o + 2] = to_u8(r);
                        row[o + 3] = to_u8(a);
                    }
                    ChannelOrder::Gray => {
                        row[x] = to_u8(r);
                    }
                    ChannelOrder::GrayAlpha => {
                        let o = x * 2;
                        row[o] = to_u8(r);
                        row[o + 1] = to_u8(a);
                    }
                    _ => {}
                }
            }
            SampleType::U16 => {
                let to_u16 = |v: f32| -> [u8; 2] {
                    ((v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_ne_bytes()
                };
                match self.order {
                    ChannelOrder::Rgb => {
                        let o = x * 6;
                        row[o..o + 2].copy_from_slice(&to_u16(r));
                        row[o + 2..o + 4].copy_from_slice(&to_u16(g));
                        row[o + 4..o + 6].copy_from_slice(&to_u16(b));
                    }
                    ChannelOrder::Bgr => {
                        let o = x * 6;
                        row[o..o + 2].copy_from_slice(&to_u16(b));
                        row[o + 2..o + 4].copy_from_slice(&to_u16(g));
                        row[o + 4..o + 6].copy_from_slice(&to_u16(r));
                    }
                    ChannelOrder::Rgba | ChannelOrder::Rgbx => {
                        let o = x * 8;
                        row[o..o + 2].copy_from_slice(&to_u16(r));
                        row[o + 2..o + 4].copy_from_slice(&to_u16(g));
                        row[o + 4..o + 6].copy_from_slice(&to_u16(b));
                        row[o + 6..o + 8].copy_from_slice(&to_u16(a));
                    }
                    ChannelOrder::Bgra | ChannelOrder::Bgrx => {
                        let o = x * 8;
                        row[o..o + 2].copy_from_slice(&to_u16(b));
                        row[o + 2..o + 4].copy_from_slice(&to_u16(g));
                        row[o + 4..o + 6].copy_from_slice(&to_u16(r));
                        row[o + 6..o + 8].copy_from_slice(&to_u16(a));
                    }
                    ChannelOrder::Gray => {
                        let o = x * 2;
                        row[o..o + 2].copy_from_slice(&to_u16(r));
                    }
                    ChannelOrder::GrayAlpha => {
                        let o = x * 4;
                        row[o..o + 2].copy_from_slice(&to_u16(r));
                        row[o + 2..o + 4].copy_from_slice(&to_u16(a));
                    }
                    _ => {}
                }
            }
            SampleType::F32 => match self.order {
                ChannelOrder::Rgb => {
                    let o = x * 12;
                    row[o..o + 4].copy_from_slice(&r.to_ne_bytes());
                    row[o + 4..o + 8].copy_from_slice(&g.to_ne_bytes());
                    row[o + 8..o + 12].copy_from_slice(&b.to_ne_bytes());
                }
                ChannelOrder::Bgr => {
                    let o = x * 12;
                    row[o..o + 4].copy_from_slice(&b.to_ne_bytes());
                    row[o + 4..o + 8].copy_from_slice(&g.to_ne_bytes());
                    row[o + 8..o + 12].copy_from_slice(&r.to_ne_bytes());
                }
                ChannelOrder::Rgba | ChannelOrder::Rgbx => {
                    let o = x * 16;
                    row[o..o + 4].copy_from_slice(&r.to_ne_bytes());
                    row[o + 4..o + 8].copy_from_slice(&g.to_ne_bytes());
                    row[o + 8..o + 12].copy_from_slice(&b.to_ne_bytes());
                    row[o + 12..o + 16].copy_from_slice(&a.to_ne_bytes());
                }
                ChannelOrder::Bgra | ChannelOrder::Bgrx => {
                    let o = x * 16;
                    row[o..o + 4].copy_from_slice(&b.to_ne_bytes());
                    row[o + 4..o + 8].copy_from_slice(&g.to_ne_bytes());
                    row[o + 8..o + 12].copy_from_slice(&r.to_ne_bytes());
                    row[o + 12..o + 16].copy_from_slice(&a.to_ne_bytes());
                }
                ChannelOrder::Gray => {
                    let o = x * 4;
                    row[o..o + 4].copy_from_slice(&r.to_ne_bytes());
                }
                ChannelOrder::GrayAlpha => {
                    let o = x * 8;
                    row[o..o + 4].copy_from_slice(&r.to_ne_bytes());
                    row[o + 4..o + 8].copy_from_slice(&a.to_ne_bytes());
                }
                _ => {}
            },
            _ => {}
        }
    }
}

#[inline(always)]
pub(crate) fn read_alpha(
    alpha_row: Option<(PlaneFormat, &[u8])>,
    alpha_max: Option<f32>,
    x: usize,
) -> f32 {
    if let (Some((a_spec, a_row)), Some(a_max)) = (alpha_row, alpha_max) {
        read_plane_f32(a_spec, a_row, x, 0) / a_max
    } else {
        1.0
    }
}

#[inline(always)]
pub(crate) fn read_plane_f32(spec: PlaneFormat, row: &[u8], x: usize, comp: usize) -> f32 {
    if spec.sample() == SampleType::F32 {
        let elem = spec.bytes_per_element();
        let off = x * elem + comp * 4;
        f32::from_ne_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]])
    } else {
        read_plane_code(spec, row, x, comp) as f32
    }
}

#[inline(always)]
pub(crate) fn read_plane_code(spec: PlaneFormat, row: &[u8], x: usize, comp: usize) -> u32 {
    let sz = spec.sample().byte_size();
    let elem = spec.bytes_per_element();
    // Packed bitfield words store all components inside one word at `x * elem`;
    // unpacked multi-component planes store component `comp` at `x * elem + comp * sz`.
    let off = if spec.packing().is_packed_word() {
        x * elem
    } else {
        x * elem + comp * sz
    };
    let w = match spec.sample() {
        SampleType::U8 => u32::from(row[off]),
        SampleType::U16 => u32::from(u16::from_ne_bytes([row[off], row[off + 1]])),
        SampleType::U32 => u32::from_ne_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]),
        _ => 0,
    };
    spec.packing().extract_code(spec.sample(), comp, w)
}

/// Resolve the canonical interleaved float descriptor without allocating pixels.
#[allow(dead_code)] // used under std (raster_rows) and tests
pub(crate) fn reconstruction_format(src: &PlanarView<'_>) -> Result<PixelFormat, At<ConvertError>> {
    let parsed = parse_planar(src)?;
    let layout = if parsed.alpha_plane().is_some() {
        SampleLayout::RGBAF32
    } else if parsed.is_monochrome() {
        SampleLayout::GRAYF32
    } else {
        SampleLayout::RGBF32
    };
    let resolved = resolve_planar_source(src, &parsed, layout)?;
    PixelFormat::new(layout, resolved.dst_color).map_err(|e| err_at((*e.error()).into()))
}

pub(crate) fn reconstruction_format_from_slice(
    planes: &[PlaneView<'_>],
    p: &zenpixels::PlanarInfo<'_>,
) -> Result<PixelFormat, At<ConvertError>> {
    let parsed = parse_planar_slice(planes, 1, 1, 0, 0)?;
    let layout = if parsed.alpha_plane().is_some() {
        SampleLayout::RGBAF32
    } else if parsed.is_monochrome() {
        SampleLayout::GRAYF32
    } else {
        SampleLayout::RGBF32
    };
    let color = p.color.as_deref();
    let effective_alpha = p.alpha_override.or_else(|| color.map(ColorSpace::alpha));
    let effective_range = p
        .range_override
        .or_else(|| color.and_then(ColorSpace::range));
    let resolved = resolve_planar_source_meta(
        color,
        effective_alpha,
        effective_range,
        p.matrix_coefficients,
        &parsed,
        layout,
    )?;
    PixelFormat::new(layout, resolved.dst_color).map_err(|e| err_at((*e.error()).into()))
}
/// Reconstruct only requested output rows while retaining the full source edge domain.
pub(crate) fn reconstruct_rows(
    src: &PlanarView<'_>,
    start_y: u32,
    dst: &mut PixelViewMut<'_>,
    options: &PlanarReconstructionOptions,
) -> Result<(), At<ConvertError>> {
    if start_y
        .checked_add(dst.height())
        .is_none_or(|end| end > src.height())
        || dst.width() != src.width()
    {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    let parsed = parse_planar(src)?;
    let resolved = resolve_planar_source(src, &parsed, dst.format().layout())?;
    reconstruct_parsed_into(src, &parsed, &resolved, options, start_y, dst, None, true)
}

#[cfg(test)]
pub(crate) fn reconstruct_planar_to_buf_scalar(
    src: &PlanarView<'_>,
    dst_layout: SampleLayout,
    options: &PlanarReconstructionOptions,
) -> Result<PixelBuf, At<ConvertError>> {
    let parsed = parse_planar(src)?;
    let resolved = resolve_planar_source(src, &parsed, dst_layout)?;
    let destination_format = PixelFormat::new(dst_layout, resolved.dst_color.clone())
        .map_err(|e| err_at((*e.error()).into()))?;
    let mut out = PixelBuf::new(src.width(), src.height(), destination_format)
        .map_err(|e| err_at((*e.error()).into()))?;
    reconstruct_parsed_into(
        src,
        &parsed,
        &resolved,
        options,
        0,
        &mut out.as_view_mut(),
        None,
        false,
    )?;
    Ok(attach_planar_metadata(out, src))
}

#[cfg(test)]
mod simd_parity_tests {
    use super::*;
    use crate::plan::{PixelConvertExt, PixelPlan};
    use crate::policy::ConvertPolicy;
    use alloc::vec;
    use zenpixels::{BitPacking, MatrixCoefficients, PlanarBuf, PlaneBuf, PlaneView};

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn assert_simd_matches_scalar(
        src: &PlanarView<'_>,
        layout: SampleLayout,
        options: &PlanarReconstructionOptions,
        ctx: &str,
    ) {
        let simd = reconstruct_planar_to_buf(src, layout, options).unwrap_or_else(|e| {
            panic!("simd failed for {ctx}: {e}");
        });
        let scalar = reconstruct_planar_to_buf_scalar(src, layout, options).unwrap_or_else(|e| {
            panic!("scalar failed for {ctx}: {e}");
        });
        assert_eq!(simd.format(), scalar.format(), "format mismatch: {ctx}");
        let simd_bytes = simd.as_view().to_contiguous_bytes().unwrap();
        let scalar_bytes = scalar.as_view().to_contiguous_bytes().unwrap();
        if simd_bytes != scalar_bytes {
            let pos = simd_bytes
                .iter()
                .zip(scalar_bytes.iter())
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "0-bit parity mismatch for {ctx} at byte {pos}: simd={} vs scalar={}",
                simd_bytes[pos], scalar_bytes[pos]
            );
        }
    }

    #[test]
    fn planar_ycbcr_simd_zero_bit_parity_exhaustive() {
        let mut s = 0xDEAD_BEEFu32;
        let sitings = [
            ChromaSiting::Center,
            ChromaSiting::Left,
            ChromaSiting::TopLeft,
            ChromaSiting::Top,
            ChromaSiting::BottomLeft,
            ChromaSiting::Bottom,
        ];
        let layouts = [
            SampleLayout::RGB8,
            SampleLayout::RGBA8,
            SampleLayout::BGR8,
            SampleLayout::BGRA8,
            SampleLayout::RGBX8,
            SampleLayout::BGRX8,
            SampleLayout::RGB16,
            SampleLayout::RGBA16,
            SampleLayout::RGBF32,
            SampleLayout::RGBAF32,
        ];

        // 1. Subsampled 4:2:0 / 4:2:2 / 4:4:4 across odd dimensions, crop origins, sitings, ranges, U8/U10/U12/P010/U16.
        for &(w, h, ox, oy) in &[
            (1u32, 1u32, 0u32, 0u32),
            (3, 5, 1, 1),
            (17, 13, 0, 0),
            (67, 53, 3, 2),
            (129, 77, 1, 0),
        ] {
            for &(sub_x, sub_y) in &[(2u8, 2u8), (2, 1), (1, 1), (1, 2)] {
                let fw = w + ox;
                let fh = h + oy;
                let cw = fw.div_ceil(u32::from(sub_x));
                let ch = fh.div_ceil(u32::from(sub_y));

                for &(sample, packing, max_code) in &[
                    (SampleType::U8, BitPacking::Full, 255u32),
                    (SampleType::U16, BitPacking::lsb(10).unwrap(), 1023u32),
                    (SampleType::U16, BitPacking::lsb(12).unwrap(), 4095u32),
                    (SampleType::U16, BitPacking::msb(10).unwrap(), 1023u32),
                    (SampleType::U16, BitPacking::Full, 65535u32),
                ] {
                    let make_plane =
                        |role: PlaneRole, pw: u32, ph: u32, sx: u8, sy: u8, st: &mut u32| {
                            let mut fmt = PlaneFormat::new(role, sample)
                                .try_with_packing(packing)
                                .unwrap();
                            if sx == 2 && sy == 2 {
                                fmt = fmt.with_subsampling_420();
                            } else if sx == 2 && sy == 1 {
                                fmt = fmt.with_subsampling_422();
                            } else if sx == 1 && sy == 2 {
                                fmt = fmt.with_subsampling_440();
                            }
                            if sample == SampleType::U8 {
                                let data: Vec<u8> = (0..(pw * ph) as usize)
                                    .map(|_| (lcg(st) >> 24) as u8)
                                    .collect();
                                PlaneBuf::from_samples(data, pw, ph, fmt).unwrap()
                            } else {
                                let shift = match packing {
                                    BitPacking::Msb { bits } => 16 - bits.get(),
                                    _ => 0,
                                };
                                let data: Vec<u16> = (0..(pw * ph) as usize)
                                    .map(|_| (((lcg(st) >> 16) % (max_code + 1)) as u16) << shift)
                                    .collect();
                                PlaneBuf::from_samples(data, pw, ph, fmt).unwrap()
                            }
                        };

                    let yp = make_plane(PlaneRole::Y, fw, fh, 1, 1, &mut s);
                    let cbp = make_plane(PlaneRole::Cb, cw, ch, sub_x, sub_y, &mut s);
                    let crp = make_plane(PlaneRole::Cr, cw, ch, sub_x, sub_y, &mut s);

                    for &range in &[SignalRange::Narrow, SignalRange::Full] {
                        let siting =
                            sitings[(w as usize + ox as usize + sub_x as usize) % sitings.len()];
                        let buf = PlanarBuf::new(
                            fw,
                            fh,
                            vec![
                                yp.try_clone().unwrap(),
                                cbp.try_clone().unwrap(),
                                crp.try_clone().unwrap(),
                            ],
                        )
                        .unwrap()
                        .with_color(ColorSpace::SRGB)
                        .with_matrix_coefficients(MatrixCoefficients::BT709)
                        .with_range_override(range)
                        .with_chroma_siting(siting);
                        let view = buf.as_view().crop(PixelRect::new(ox, oy, w, h)).unwrap();

                        for &upsample in &[ChromaUpsample::Nearest, ChromaUpsample::Bilinear] {
                            let opts =
                                PlanarReconstructionOptions::default().with_upsample(upsample);
                            // Test RGB8 + RGBA8 + one rotating extra layout per combo to keep runtime fast.
                            let extra = layouts[(w as usize
                                + sub_y as usize
                                + (range == SignalRange::Full) as usize)
                                % layouts.len()];
                            for &layout in &[SampleLayout::RGB8, SampleLayout::RGBA8, extra] {
                                assert_simd_matches_scalar(
                                    &view,
                                    layout,
                                    &opts,
                                    &alloc::format!(
                                        "{w}x{h}@({ox},{oy}) {sub_x}x{sub_y} {sample:?}/{packing:?} {range:?} {siting:?} {upsample:?} -> {layout:?}"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. All 6 sitings explicitly on 67x53@(3,2) 4:2:0 for every output layout + with Alpha!
        let (w, h, ox, oy) = (67u32, 53u32, 3u32, 2u32);
        let (fw, fh) = (w + ox, h + oy);
        let cw = fw.div_ceil(2);
        let ch = fh.div_ceil(2);
        let y_data: Vec<u8> = (0..(fw * fh) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();
        let cb_data: Vec<u8> = (0..(cw * ch) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();
        let cr_data: Vec<u8> = (0..(cw * ch) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();
        let a_data: Vec<u8> = (0..(fw * fh) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();

        for &siting in &sitings {
            let yuv = PlanarBuf::new(
                fw,
                fh,
                vec![
                    PlaneBuf::from_samples(
                        y_data.clone(),
                        fw,
                        fh,
                        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                    )
                    .unwrap(),
                    PlaneBuf::from_samples(
                        cb_data.clone(),
                        cw,
                        ch,
                        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
                    )
                    .unwrap(),
                    PlaneBuf::from_samples(
                        cr_data.clone(),
                        cw,
                        ch,
                        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
                    )
                    .unwrap(),
                ],
            )
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow)
            .with_chroma_siting(siting);
            let yuv_v = yuv.as_view().crop(PixelRect::new(ox, oy, w, h)).unwrap();

            for &layout in &layouts {
                assert_simd_matches_scalar(
                    &yuv_v,
                    layout,
                    &PlanarReconstructionOptions::bilinear(),
                    &alloc::format!("all-sitings {siting:?} -> {layout:?}"),
                );
            }

            let yuva = PlanarBuf::new(
                fw,
                fh,
                vec![
                    PlaneBuf::from_samples(
                        y_data.clone(),
                        fw,
                        fh,
                        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                    )
                    .unwrap(),
                    PlaneBuf::from_samples(
                        cb_data.clone(),
                        cw,
                        ch,
                        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
                    )
                    .unwrap(),
                    PlaneBuf::from_samples(
                        cr_data.clone(),
                        cw,
                        ch,
                        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
                    )
                    .unwrap(),
                    PlaneBuf::from_samples(
                        a_data.clone(),
                        fw,
                        fh,
                        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
                    )
                    .unwrap(),
                ],
            )
            .unwrap()
            .with_color(ColorSpace::SRGB_ALPHA)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow)
            .with_chroma_siting(siting);
            let yuva_v = yuva.as_view().crop(PixelRect::new(ox, oy, w, h)).unwrap();
            for &layout in &[
                SampleLayout::RGBA8,
                SampleLayout::BGRA8,
                SampleLayout::RGBA16,
                SampleLayout::RGBAF32,
            ] {
                assert_simd_matches_scalar(
                    &yuva_v,
                    layout,
                    &PlanarReconstructionOptions::bilinear(),
                    &alloc::format!("yuva {siting:?} -> {layout:?}"),
                );
            }
        }
    }

    #[test]
    fn planar_semi_mono_rgb_and_row_window_parity() {
        let mut s = 0x1357_9BDFu32;
        let (w, h, ox, oy) = (67u32, 41u32, 1u32, 1u32);
        let (fw, fh) = (w + ox, h + oy);
        let fcw = fw.div_ceil(2);
        let fch = fh.div_ceil(2);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);

        // NV12 & NV21 semi-planar U8 + P010 semi-planar U16
        let y8_full: Vec<u8> = (0..(fw * fh) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();
        let uv8: Vec<u8> = (0..(fcw * fch * 2) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();
        let y8: Vec<u8> = (0..(w * h) as usize)
            .map(|_| (lcg(&mut s) >> 24) as u8)
            .collect();
        for &role in &[PlaneRole::CbCr, PlaneRole::CrCb] {
            let nv = PlanarBuf::new(
                fw,
                fh,
                vec![
                    PlaneBuf::from_samples(
                        y8_full.clone(),
                        fw,
                        fh,
                        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                    )
                    .unwrap(),
                    PlaneBuf::from_samples(
                        uv8.clone(),
                        fcw,
                        fch,
                        PlaneFormat::new(role, SampleType::U8).with_subsampling_420(),
                    )
                    .unwrap(),
                ],
            )
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow)
            .with_chroma_siting(ChromaSiting::Center);
            let nv_v = nv.as_view().crop(PixelRect::new(ox, oy, w, h)).unwrap();

            for &opt in &[
                PlanarReconstructionOptions::nearest(),
                PlanarReconstructionOptions::bilinear(),
            ] {
                assert_simd_matches_scalar(&nv_v, SampleLayout::RGB8, &opt, "nv12/nv21 rgb8");
                assert_simd_matches_scalar(&nv_v, SampleLayout::BGRA8, &opt, "nv12/nv21 bgra8");
            }

            // Test reconstructed_planar_format & reconstruct_planar_rows_into row-window parity!
            let full = nv_v
                .reconstruct_to_buf(SampleLayout::RGB8, &PlanarReconstructionOptions::bilinear())
                .unwrap();
            let fmt = nv_v.reconstructed_format(SampleLayout::RGB8).unwrap();
            assert_eq!(&fmt, full.format());

            let mut strip_1 = PixelBuf::new(w, 1, fmt.clone()).unwrap();
            for row_y in [0u32, 1, 7, 20, h - 1] {
                nv_v.reconstruct_rows_into(
                    row_y,
                    &mut strip_1.as_view_mut(),
                    &PlanarReconstructionOptions::bilinear(),
                )
                .unwrap();
                assert_eq!(
                    strip_1.row(0),
                    full.row(row_y),
                    "1-row window mismatch at y={row_y}"
                );
            }
            let mut strip_5 = PixelBuf::new(w, 5, fmt).unwrap();
            nv_v.reconstruct_rows_into(
                12,
                &mut strip_5.as_view_mut(),
                &PlanarReconstructionOptions::bilinear(),
            )
            .unwrap();
            for dy in 0..5 {
                assert_eq!(strip_5.row(dy), full.row(12 + dy));
            }
        }

        // Odd-byte-strided U16 Y plane (stride = w*2 + 1) parity
        let p10 = BitPacking::msb(10).unwrap();
        let odd_stride = w as usize * 2 + 6;
        let mut y_odd_u16 = vec![0xFFFFu16; (odd_stride / 2) * h as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                let code = ((lcg(&mut s) >> 22) as u16) << 6;
                y_odd_u16[row * (odd_stride / 2) + col] = code;
            }
        }
        let uv10: Vec<u16> = (0..(cw * ch * 2) as usize)
            .map(|_| ((lcg(&mut s) >> 22) as u16) << 6)
            .collect();
        let y_view = PlaneView::new(
            bytemuck::cast_slice(&y_odd_u16),
            w,
            h,
            odd_stride,
            PlaneFormat::new(PlaneRole::Y, SampleType::U16)
                .try_with_packing(p10)
                .unwrap(),
        )
        .unwrap();
        let uv_buf = PlaneBuf::from_samples(
            uv10,
            cw,
            ch,
            PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
                .try_with_packing(p10)
                .unwrap()
                .with_subsampling_420(),
        )
        .unwrap();
        let planes = [y_view, uv_buf.as_view()];
        let p010 = PlanarView::new(w, h, &planes)
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow)
            .with_chroma_siting(ChromaSiting::Left);
        assert_simd_matches_scalar(
            &p010,
            SampleLayout::RGB16,
            &PlanarReconstructionOptions::bilinear(),
            "odd-stride p010 rgb16",
        );

        // Monochrome + PlanarRgb parity
        let mono = PlanarBuf::new(
            w,
            h,
            vec![
                PlaneBuf::from_samples(
                    y8.clone(),
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                )
                .unwrap(),
            ],
        )
        .unwrap()
        .with_color(ColorSpace::gray(
            zenpixels::Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ))
        .with_range_override(SignalRange::Full);
        for &layout in &[
            SampleLayout::GRAY8,
            SampleLayout::GRAYA8,
            SampleLayout::GRAY16,
            SampleLayout::GRAYF32,
            SampleLayout::RGB8,
            SampleLayout::RGBA8,
        ] {
            assert_simd_matches_scalar(
                &mono.as_view(),
                layout,
                &PlanarReconstructionOptions::nearest(),
                "mono",
            );
        }

        let r_p = PlaneBuf::from_samples(
            y8.clone(),
            w,
            h,
            PlaneFormat::new(PlaneRole::R, SampleType::U8),
        )
        .unwrap();
        let g_p = PlaneBuf::from_samples(
            y8.iter().map(|v| v.wrapping_add(17)).collect(),
            w,
            h,
            PlaneFormat::new(PlaneRole::G, SampleType::U8),
        )
        .unwrap();
        let b_p = PlaneBuf::from_samples(
            y8.iter().map(|v| v.wrapping_add(53)).collect(),
            w,
            h,
            PlaneFormat::new(PlaneRole::B, SampleType::U8),
        )
        .unwrap();
        let prgb = PlanarBuf::new(w, h, vec![r_p, g_p, b_p])
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_range_override(SignalRange::Full);
        for &layout in &[
            SampleLayout::RGB8,
            SampleLayout::BGRA8,
            SampleLayout::RGB16,
            SampleLayout::RGBAF32,
        ] {
            assert_simd_matches_scalar(
                &prgb.as_view(),
                layout,
                &PlanarReconstructionOptions::nearest(),
                "planar_rgb",
            );
        }

        // PixelPlan::convert_to_layout & PixelConvertExt::convert_to_layout
        let rgb_buf = prgb
            .as_view()
            .reconstruct_to_buf(SampleLayout::RGB8, &PlanarReconstructionOptions::nearest())
            .unwrap();
        let via_plan = PixelPlan::convert_to_layout(
            &rgb_buf.as_view(),
            SampleLayout::RGBA8,
            AlphaMode::Opaque,
            &ConvertPolicy::default(),
        )
        .unwrap();
        let via_ext = rgb_buf
            .as_view()
            .convert_to_layout(
                SampleLayout::RGBA8,
                AlphaMode::Opaque,
                &ConvertPolicy::default(),
            )
            .unwrap();
        assert!(via_plan.as_view().pixels_eq(&via_ext.as_view()));
        assert_eq!(via_plan.format().layout(), SampleLayout::RGBA8);
        assert_eq!(via_plan.format().alpha(), AlphaMode::Opaque);
    }
}
