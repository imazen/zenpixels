//! Linear-light alpha matte compositing onto opaque RGB outputs.
//!
//! Flattens alpha-bearing `U8`, `U16`, and `F32` pixel views onto an opaque
//! linear-light matte [`Color`] in linear light, preserving the source image's
//! sample depth, primaries, transfer function (`sRGB`, `Linear`, `PQ`, `HLG`,
//! `BT.709`, `Gamma22`, etc.), signal range, and diffuse-white anchor.
//!
//! Both [`AlphaMode::Straight`] and [`AlphaMode::Premultiplied`] inputs are
//! handled properly: premultiplied inputs are unpremultiplied before EOTF
//! linearization, composited in diffuse-white-relative linear light as
//! `src_linear * alpha + matte_linear * (1.0 - alpha)`, and re-encoded through
//! the source transfer's OETF.

use how_far::Pulse;
use whereat::At;
use zenpixels::{
    AlphaMode, ChannelOrder, Color, ColorSpace, DiffuseWhite, PeakSource, PixelBuf, PixelFormat,
    PixelView, PixelViewMut, Primaries, SampleLayout, SampleType,
};

use crate::error::{ConvertError, err_at};
use crate::plan::PixelPlan;
use crate::policy::{AlphaPolicy, ConvertPolicy, GamutPolicy};

/// Convert an 8-bit sRGB matte triple `[r, g, b]` into a linear-light [`Color`]
/// in BT.709 / sRGB primaries (`[0.0, 1.0]` relative to diffuse white).
#[inline]
#[must_use]
pub fn color_from_srgb_u8(rgb: [u8; 3]) -> Color {
    Color::linear(
        [
            linear_srgb::default::srgb_u8_to_linear(rgb[0]),
            linear_srgb::default::srgb_u8_to_linear(rgb[1]),
            linear_srgb::default::srgb_u8_to_linear(rgb[2]),
        ],
        Primaries::Bt709,
    )
}

/// Compute the opaque RGB destination [`PixelFormat`] produced by
/// [`flatten_alpha_matte`] for `src`.
///
/// Supports full-packed `U8`, `U16`, and `F32` formats with RGB/BGR/RGBA/BGRA/
/// RGBX/BGRX or `GrayAlpha` channel order. Preserves sample depth, primaries,
/// transfer function, signal range, and diffuse white while setting
/// [`ChannelOrder::Rgb`] and [`AlphaMode::None`]. `GrayAlpha` inputs promote
/// to [`Primaries::Bt709`] RGB so colored mattes preserve chroma.
///
/// # Errors
///
/// Returns [`ConvertError::UnsupportedRoute`] if `src` is not a full-packed
/// `U8`/`U16`/`F32` format with a supported channel order or color space, or
/// [`ConvertError::InvalidFormat`] if constructing the opaque format fails.
pub fn flattened_matte_format(src: &PixelFormat) -> Result<PixelFormat, At<ConvertError>> {
    let layout = src.layout();
    if !layout.packing().is_full() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let sample = layout.sample();
    if !matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::F32) {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let order = layout.order();
    if !matches!(
        order,
        ChannelOrder::Rgba
            | ChannelOrder::Bgra
            | ChannelOrder::Rgbx
            | ChannelOrder::Bgrx
            | ChannelOrder::Rgb
            | ChannelOrder::Bgr
            | ChannelOrder::GrayAlpha
    ) {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }

    let dst_color = match src.color() {
        ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. } | ColorSpace::Icc { .. } => {
            src.color().clone().with_alpha(AlphaMode::None)
        }
        ColorSpace::Gray {
            transfer,
            range,
            diffuse_white,
            ..
        } if order == ChannelOrder::GrayAlpha => ColorSpace::rgb(
            Primaries::Bt709,
            *transfer,
            *range,
            AlphaMode::None,
            *diffuse_white,
        ),
        _ => return Err(err_at(ConvertError::UnsupportedRoute)),
    };

    let dst_layout = SampleLayout::new(sample, ChannelOrder::Rgb);
    PixelFormat::new(dst_layout, dst_color).map_err(|e| e.map_error(ConvertError::from))
}

fn validate_matte(matte: Color) -> Result<(), At<ConvertError>> {
    if !matte.rgb_linear.iter().all(|v| v.is_finite()) {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    Ok(())
}

fn matte_policy(src_fmt: &PixelFormat, dst_fmt: &PixelFormat, matte: Color) -> ConvertPolicy {
    let gamut = if dst_fmt.layout().sample().is_float() {
        GamutPolicy::PreserveExtended
    } else {
        GamutPolicy::Clip
    };
    let white = src_fmt
        .color()
        .diffuse_white()
        .unwrap_or(DiffuseWhite::BT2408);
    ConvertPolicy::permissive()
        .with_alpha(AlphaPolicy::CompositeOnto(matte))
        .with_gamut(gamut)
        .with_diffuse_white(white)
}

/// Flatten an alpha-bearing `U8`, `U16`, or `F32` [`PixelView`] onto an opaque
/// linear-light matte [`Color`], returning an opaque RGB [`PixelBuf`].
///
/// Compositing runs in linear light via `zenpixels-convert`'s transfer and
/// primary-conversion pipeline:
/// - Handles both [`AlphaMode::Straight`] and [`AlphaMode::Premultiplied`].
/// - Handles `sRGB`, `Linear`, `PQ`, `HLG` (`Scene` and `Display`), `BT.709`,
///   and gamma transfers (PQ and HLG require the `hdr-transfers` feature).
/// - Converts `matte` into `src`'s primaries automatically.
/// - Preserves extended floating-point range (`< 0.0` or `> 1.0`) for `F32`
///   inputs.
/// - Passes already-opaque RGB/BGR/RGBX/BGRX views through without altering
///   pixel values.
///
/// # Errors
///
/// Returns [`ConvertError::UnsupportedRoute`] for unsupported sample types,
/// layouts, color spaces, or non-finite matte values;
/// [`ConvertError::HdrFeatureRequired`] if `src` uses PQ or HLG without the
/// `hdr-transfers` feature; or allocation/conversion errors from [`PixelPlan`].
pub fn flatten_alpha_matte(
    src: &PixelView<'_>,
    matte: Color,
) -> Result<PixelBuf, At<ConvertError>> {
    flatten_alpha_matte_with_pulse(src, matte, None)
}

/// Like [`flatten_alpha_matte`], with optional cooperative [`Pulse`]
/// cancellation and progress reporting.
///
/// # Errors
///
/// See [`flatten_alpha_matte`], plus [`ConvertError::Cancelled`] if `pulse`
/// triggers cancellation.
pub fn flatten_alpha_matte_with_pulse(
    src: &PixelView<'_>,
    matte: Color,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    validate_matte(matte)?;
    let dst_fmt = flattened_matte_format(src.format())?;
    let policy = matte_policy(src.format(), &dst_fmt, matte);
    PixelPlan::convert_with_pulse(src, &dst_fmt, &policy, PeakSource::Declared, pulse)
}

/// Flatten an alpha-bearing `U8`, `U16`, or `F32` [`PixelView`] onto an opaque
/// linear-light matte [`Color`], writing into a caller-provided opaque RGB
/// [`PixelViewMut`].
///
/// `dst` must match `src`'s dimensions and [`flattened_matte_format(src.format())`](flattened_matte_format).
///
/// # Errors
///
/// Returns [`ConvertError::DimensionMismatch`] if dimensions differ,
/// [`ConvertError::UnsupportedRoute`] if formats or matte are unsupported or
/// `dst.format()` does not match `flattened_matte_format(src.format())`, or
/// conversion errors from [`PixelPlan`].
pub fn flatten_alpha_matte_into(
    src: &PixelView<'_>,
    matte: Color,
    dst: &mut PixelViewMut<'_>,
) -> Result<(), At<ConvertError>> {
    flatten_alpha_matte_into_with_pulse(src, matte, dst, None)
}

/// Like [`flatten_alpha_matte_into`], with optional cooperative [`Pulse`]
/// cancellation and progress reporting.
///
/// # Errors
///
/// See [`flatten_alpha_matte_into`], plus [`ConvertError::Cancelled`] if
/// `pulse` triggers cancellation.
pub fn flatten_alpha_matte_into_with_pulse(
    src: &PixelView<'_>,
    matte: Color,
    dst: &mut PixelViewMut<'_>,
    pulse: Option<&dyn Pulse>,
) -> Result<(), At<ConvertError>> {
    validate_matte(matte)?;
    if src.width() != dst.width() || src.height() != dst.height() {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    let expected_dst = flattened_matte_format(src.format())?;
    if dst.format() != &expected_dst {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let policy = matte_policy(src.format(), &expected_dst, matte);
    PixelPlan::convert_into_with_pulse(src, dst, &policy, PeakSource::Declared, pulse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use zenpixels::{PixelRect, SignalRange, Transfer};

    #[test]
    fn u8_srgb_straight_alpha_linear_light_midpoint_is_188_not_128() {
        // 50% white (alpha = 128/255 ≈ 0.50196) over black:
        // linear = 0.50196 -> sRGB OETF = 0.7366 -> u8 = 188 (NOT naive 128!).
        let pixels: &[u8] = &[
            255, 255, 255, 0, // alpha = 0 -> pure matte (black = 0)
            255, 255, 255, 128, // alpha ≈ 0.5 -> linear midpoint (~188)
            255, 255, 255, 255, // alpha = 1 -> pure white (255)
            0, 0, 0, 128, // 50% black over black -> 0
        ];
        let src = PixelBuf::from_typed(pixels.to_vec(), 4, 1, PixelFormat::RGBA8_SRGB).unwrap();
        let out = flatten_alpha_matte(&src.as_view(), Color::BLACK).unwrap();
        assert_eq!(out.format(), &PixelFormat::RGB8_SRGB);

        let row = out.as_view().row_as::<[u8; 3]>(0).unwrap();
        assert_eq!(row[0], [0, 0, 0]);
        assert!(
            (row[1][0] as i32 - 188).abs() <= 1,
            "expected ~188 for linear-light 50% white over black, got {:?}",
            row[1]
        );
        assert_eq!(row[1][0], row[1][1]);
        assert_eq!(row[1][1], row[1][2]);
        assert_eq!(row[2], [255, 255, 255]);
        assert_eq!(row[3], [0, 0, 0]);

        // Composite over opaque sRGB colored matte [255, 0, 128]:
        let matte = color_from_srgb_u8([255, 0, 128]);
        let out_colored = flatten_alpha_matte(&src.as_view(), matte).unwrap();
        let crow = out_colored.as_view().row_as::<[u8; 3]>(0).unwrap();
        assert_eq!(crow[0], [255, 0, 128]); // alpha = 0 -> exact matte
        assert_eq!(crow[2], [255, 255, 255]); // alpha = 1 -> pure white
        // 50% black over red matte -> linear 0.5 -> ~188 red
        assert!((crow[3][0] as i32 - 188).abs() <= 1, "got {:?}", crow[3]);
        assert_eq!(crow[3][1], 0);
    }

    #[test]
    fn u8_srgb_premultiplied_matches_straight_for_alpha_0_half_1() {
        let premul_fmt = PixelFormat::RGBA8_SRGB
            .with_alpha(AlphaMode::Premultiplied)
            .unwrap();
        let pixels: &[u8] = &[
            0, 0, 0, 0, // alpha = 0 -> matte
            128, 128, 128, 128, // premul 50% white (unpremul = 255) -> ~188 over black
            255, 255, 255, 255, // alpha = 1 -> 255
        ];
        let src = PixelBuf::from_typed(pixels.to_vec(), 3, 1, premul_fmt).unwrap();
        let over_black = flatten_alpha_matte(&src.as_view(), Color::BLACK).unwrap();
        let row = over_black.as_view().row_as::<[u8; 3]>(0).unwrap();
        assert_eq!(row[0], [0, 0, 0]);
        assert!(
            (row[1][0] as i32 - 188).abs() <= 1,
            "premul 50% white over black: got {:?}",
            row[1]
        );
        assert_eq!(row[2], [255, 255, 255]);

        let over_white = flatten_alpha_matte(&src.as_view(), Color::WHITE).unwrap();
        let wrow = over_white.as_view().row_as::<[u8; 3]>(0).unwrap();
        assert_eq!(wrow[0], [255, 255, 255]);
        assert_eq!(wrow[1], [255, 255, 255]);
        assert_eq!(wrow[2], [255, 255, 255]);
    }

    #[test]
    fn u16_srgb_straight_and_premultiplied_linear_light_midpoint() {
        let expected_mid =
            (linear_srgb::default::linear_to_srgb(32768.0 / 65535.0) * 65535.0 + 0.5) as u16;
        assert!(expected_mid > 48000 && expected_mid < 48400);

        let straight_px: Vec<u16> = vec![
            65535, 65535, 65535, 0, // alpha = 0
            65535, 65535, 65535, 32768, // alpha ≈ 0.5
            65535, 65535, 65535, 65535, // alpha = 1
        ];
        let straight_buf =
            PixelBuf::from_typed(straight_px, 3, 1, PixelFormat::RGBA16_SRGB).unwrap();
        let out_s = flatten_alpha_matte(&straight_buf.as_view(), Color::BLACK).unwrap();
        assert_eq!(out_s.format(), &PixelFormat::RGB16_SRGB);
        let rs = out_s.as_view().row_as::<[u16; 3]>(0).unwrap();
        assert_eq!(rs[0], [0, 0, 0]);
        assert!(
            (rs[1][0] as i32 - expected_mid as i32).abs() <= 2,
            "U16 straight midpoint: got {} expected ~{expected_mid}",
            rs[1][0]
        );
        assert_eq!(rs[2], [65535, 65535, 65535]);

        let premul_fmt = PixelFormat::RGBA16_SRGB
            .with_alpha(AlphaMode::Premultiplied)
            .unwrap();
        let premul_px: Vec<u16> = vec![
            0, 0, 0, 0, // alpha = 0
            32768, 32768, 32768, 32768, // premul 50% white
            65535, 65535, 65535, 65535, // alpha = 1
        ];
        let premul_buf = PixelBuf::from_typed(premul_px, 3, 1, premul_fmt).unwrap();
        let out_p = flatten_alpha_matte(&premul_buf.as_view(), Color::BLACK).unwrap();
        let rp = out_p.as_view().row_as::<[u16; 3]>(0).unwrap();
        assert_eq!(rp[0], [0, 0, 0]);
        assert!(
            (rp[1][0] as i32 - expected_mid as i32).abs() <= 2,
            "U16 premul midpoint: got {} expected ~{expected_mid}",
            rp[1][0]
        );
        assert_eq!(rp[2], [65535, 65535, 65535]);
    }

    #[test]
    fn f32_linear_straight_premultiplied_and_extended_hdr_preservation() {
        let matte = Color::linear([0.2, 0.4, 0.8], Primaries::Bt709);

        // Straight F32 linear, including extended HDR highlight > 1.0:
        let straight_px: Vec<f32> = vec![
            0.9, 0.1, 0.5, 0.0, // alpha = 0 -> exact matte
            1.0, 0.5, 0.0, 0.5, // alpha = 0.5 -> 0.5 * src + 0.5 * matte
            0.3, 0.6, 0.9, 1.0, // alpha = 1.0 -> exact src
            4.0, 2.0, 0.0, 0.5, // extended HDR: 2.0 + 0.1, 1.0 + 0.2, 0.0 + 0.4
        ];
        let straight_buf =
            PixelBuf::from_typed(straight_px, 4, 1, PixelFormat::RGBAF32_LINEAR).unwrap();
        let out_s = flatten_alpha_matte(&straight_buf.as_view(), matte).unwrap();
        assert_eq!(out_s.format(), &PixelFormat::RGBF32_LINEAR);
        let rs = out_s.as_view().row_as::<[f32; 3]>(0).unwrap();
        let expected = [
            [0.2, 0.4, 0.8],
            [0.6, 0.45, 0.4],
            [0.3, 0.6, 0.9],
            [2.1, 1.2, 0.4],
        ];
        for (px, exp) in rs.iter().zip(&expected) {
            for c in 0..3 {
                assert!(
                    (px[c] - exp[c]).abs() < 1e-6,
                    "F32 straight mismatch: got {px:?} expected {exp:?}"
                );
            }
        }

        // Premultiplied F32 linear:
        let premul_fmt = PixelFormat::RGBAF32_LINEAR
            .with_alpha(AlphaMode::Premultiplied)
            .unwrap();
        let premul_px: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, // alpha = 0 -> matte
            0.5, 0.25, 0.0, 0.5, // premul of [1.0, 0.5, 0.0] at a=0.5 -> [0.6, 0.45, 0.4]
            0.3, 0.6, 0.9, 1.0, // alpha = 1 -> exact src
        ];
        let premul_buf = PixelBuf::from_typed(premul_px, 3, 1, premul_fmt).unwrap();
        let out_p = flatten_alpha_matte(&premul_buf.as_view(), matte).unwrap();
        let rp = out_p.as_view().row_as::<[f32; 3]>(0).unwrap();
        for (px, exp) in rp.iter().zip(&expected[..3]) {
            for c in 0..3 {
                assert!(
                    (px[c] - exp[c]).abs() < 1e-6,
                    "F32 premul mismatch: got {px:?} expected {exp:?}"
                );
            }
        }
    }

    #[cfg(feature = "hdr-transfers")]
    #[test]
    fn pq_u16_and_f32_composite_in_physical_linear_light() {
        let white_nits = DiffuseWhite::BT2408.nits();
        let pq_white = linear_srgb::default::linear_to_pq(white_nits / 10_000.0);
        let pq_half_white = linear_srgb::default::linear_to_pq((white_nits * 0.5) / 10_000.0);

        let pq_rgba16 = PixelFormat::new(
            SampleLayout::RGBA16,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Pq,
                SignalRange::Full,
                AlphaMode::Straight,
                Some(DiffuseWhite::BT2408),
            ),
        )
        .unwrap();
        let pq_w16 = (pq_white * 65535.0 + 0.5) as u16;
        let expected_half16 = (pq_half_white * 65535.0 + 0.5) as u16;

        let px: Vec<u16> = vec![
            0, 0, 0, 0, // alpha = 0 over white -> PQ(203 nits)
            pq_w16, pq_w16, pq_w16, 32768, // 50% PQ(203) over black -> PQ(101.5 nits)
            pq_w16, pq_w16, pq_w16, 65535, // alpha = 1 -> PQ(203 nits)
        ];
        let buf = PixelBuf::from_typed(px, 3, 1, pq_rgba16).unwrap();

        let over_black = flatten_alpha_matte(&buf.as_view(), Color::BLACK).unwrap();
        assert_eq!(over_black.format().color().transfer(), Some(Transfer::Pq));
        assert_eq!(over_black.format().color().alpha(), AlphaMode::None);
        let rb = over_black.as_view().row_as::<[u16; 3]>(0).unwrap();
        assert_eq!(rb[0], [0, 0, 0]);
        assert!(
            (rb[1][0] as i32 - expected_half16 as i32).abs() <= 4,
            "PQ 50% diffuse white over black: got {} expected ~{expected_half16}",
            rb[1][0]
        );
        assert!((rb[2][0] as i32 - pq_w16 as i32).abs() <= 2);

        let over_white = flatten_alpha_matte(&buf.as_view(), Color::WHITE).unwrap();
        let rw = over_white.as_view().row_as::<[u16; 3]>(0).unwrap();
        assert!(
            (rw[0][0] as i32 - pq_w16 as i32).abs() <= 4,
            "PQ alpha=0 over diffuse white matte: got {} expected ~{pq_w16}",
            rw[0][0]
        );
    }

    #[cfg(feature = "hdr-transfers")]
    #[test]
    fn hlg_scene_and_display_composite_in_linear_light() {
        use zenpixels::{HlgMode, HlgRendering};

        // 1. HLG Scene F32: HLG OETF(1.0) = 1.0, HLG OETF(0.5) ≈ 0.8716.
        let hlg_scene_fmt = PixelFormat::new(
            SampleLayout::RGBAF32,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Hlg(HlgMode::Scene),
                SignalRange::Full,
                AlphaMode::Straight,
                None,
            ),
        )
        .unwrap();
        let px: Vec<f32> = vec![
            1.0, 1.0, 1.0, 0.0, // alpha = 0 -> matte
            1.0, 1.0, 1.0, 0.5, // 50% peak over black -> linear 0.5 -> HLG OETF(0.5)
            1.0, 1.0, 1.0, 1.0, // alpha = 1 -> 1.0
        ];
        let buf = PixelBuf::from_typed(px, 3, 1, hlg_scene_fmt).unwrap();
        let out = flatten_alpha_matte(&buf.as_view(), Color::BLACK).unwrap();
        let row = out.as_view().row_as::<[f32; 3]>(0).unwrap();
        assert!(row[0][0].abs() < 1e-5);
        let expected_hlg_half = linear_srgb::default::linear_to_hlg(0.5);
        assert!(
            (row[1][0] - expected_hlg_half).abs() < 1e-3,
            "HLG scene 50% over black: got {} expected ~{expected_hlg_half}",
            row[1][0]
        );
        assert!((row[2][0] - 1.0).abs() < 1e-4);

        // 2. HLG Display U16:
        let hlg_disp_fmt = PixelFormat::new(
            SampleLayout::RGBA16,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
                SignalRange::Full,
                AlphaMode::Straight,
                Some(DiffuseWhite::BT2408),
            ),
        )
        .unwrap();
        let px16: Vec<u16> = vec![
            0, 0, 0, 0, // alpha = 0 -> matte
            49152, 49152, 49152, 32768, // 50% alpha
            49152, 49152, 49152, 65535, // alpha = 1
        ];
        let buf16 = PixelBuf::from_typed(px16, 3, 1, hlg_disp_fmt).unwrap();
        let out16 = flatten_alpha_matte(&buf16.as_view(), Color::BLACK).unwrap();
        let r16 = out16.as_view().row_as::<[u16; 3]>(0).unwrap();
        assert_eq!(r16[0], [0, 0, 0]);
        assert!(r16[1][0] > 0 && r16[1][0] < r16[2][0]);
        assert!((r16[2][0] as i32 - 49152).abs() <= 4);
    }

    #[test]
    fn bgra_gray_alpha_cropped_into_and_error_validation() {
        // BGRA8 cropped view via flatten_alpha_matte_into:
        let mut bgra = PixelBuf::new_raw_zeroed(4, 2, PixelFormat::BGRA8_SRGB).unwrap();
        {
            let mut vm = bgra.as_view_mut();
            let row = vm.row_as_mut::<[u8; 4]>(1).unwrap();
            // B=0, G=0, R=255, A=128 at x=1 -> 50% red over black -> R ≈ 188, G=0, B=0
            row[1] = [0, 0, 255, 128];
            row[2] = [255, 0, 0, 255]; // opaque blue -> R=0, G=0, B=255
        }
        let crop = bgra.crop_view(PixelRect::new(1, 1, 2, 1)).unwrap();
        let mut dst = PixelBuf::new_raw_zeroed(2, 1, PixelFormat::RGB8_SRGB).unwrap();
        flatten_alpha_matte_into(&crop, Color::BLACK, &mut dst.as_view_mut()).unwrap();
        let out_row = dst.as_view().row_as::<[u8; 3]>(0).unwrap();
        assert!((out_row[0][0] as i32 - 188).abs() <= 1);
        assert_eq!(out_row[0][1], 0);
        assert_eq!(out_row[0][2], 0);
        assert_eq!(out_row[1], [0, 0, 255]);

        // GrayAlpha8 over colored matte promotes to RGB8_SRGB:
        let ga = PixelBuf::from_typed(
            vec![255u8, 0, 255, 128, 255, 255],
            3,
            1,
            PixelFormat::GRAYA8_SRGB,
        )
        .unwrap();
        let matte = color_from_srgb_u8([255, 0, 0]);
        let ga_out = flatten_alpha_matte(&ga.as_view(), matte).unwrap();
        assert_eq!(ga_out.format(), &PixelFormat::RGB8_SRGB);
        let ga_row = ga_out.as_view().row_as::<[u8; 3]>(0).unwrap();
        assert_eq!(ga_row[0], [255, 0, 0]);
        assert_eq!(ga_row[1][0], 255);
        assert!((ga_row[1][1] as i32 - 188).abs() <= 1);
        assert_eq!(ga_row[2], [255, 255, 255]);

        // Already-opaque RGB8 passes through unchanged:
        let rgb = PixelBuf::from_typed(vec![12u8, 34, 56], 1, 1, PixelFormat::RGB8_SRGB).unwrap();
        let rgb_out = flatten_alpha_matte(&rgb.as_view(), Color::WHITE).unwrap();
        assert_eq!(
            rgb_out.as_view().row_as::<[u8; 3]>(0).unwrap()[0],
            [12, 34, 56]
        );

        // Non-finite matte rejected:
        assert_eq!(
            *flatten_alpha_matte(
                &rgb.as_view(),
                Color::linear([f32::NAN, 0.0, 0.0], Primaries::Bt709)
            )
            .unwrap_err()
            .error(),
            ConvertError::UnsupportedRoute
        );

        // Dimension mismatch in _into rejected:
        let mut wrong_dim = PixelBuf::new_raw_zeroed(1, 1, PixelFormat::RGB8_SRGB).unwrap();
        assert_eq!(
            *flatten_alpha_matte_into(&crop, Color::BLACK, &mut wrong_dim.as_view_mut())
                .unwrap_err()
                .error(),
            ConvertError::DimensionMismatch
        );

        // Unsupported sample type (F16) rejected:
        let f16_buf = PixelBuf::new_raw_zeroed(1, 1, PixelFormat::RGBAF16_LINEAR).unwrap();
        assert_eq!(
            *flatten_alpha_matte(&f16_buf.as_view(), Color::BLACK)
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        );
    }

    #[cfg(not(feature = "hdr-transfers"))]
    #[test]
    fn pq_without_hdr_transfers_feature_reports_hdr_feature_required() {
        let pq_rgba16 = PixelFormat::new(
            SampleLayout::RGBA16,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Pq,
                SignalRange::Full,
                AlphaMode::Straight,
                Some(DiffuseWhite::BT2408),
            ),
        )
        .unwrap();
        let buf = PixelBuf::new_raw_zeroed(1, 1, pq_rgba16).unwrap();
        assert_eq!(
            *flatten_alpha_matte(&buf.as_view(), Color::BLACK)
                .unwrap_err()
                .error(),
            ConvertError::HdrFeatureRequired
        );
    }
}
