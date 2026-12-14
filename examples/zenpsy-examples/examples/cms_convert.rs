//! Convert non-sRGB / ICC-tagged / wide-gamut / alpha `zenpixels` frames to
//! linear BT.709 `RGBF32` using `zenpixels-convert` (`cms-lcms`) before scoring
//! through `zenpsy-api`. Explicitly refuses unknown or untagged colour spaces.
#![forbid(unsafe_code)]

use std::error::Error;
use std::sync::Arc;

use butteraugli::ButteraugliMetric;
use zenpixels_convert::icc_profiles;
use zenpixels_convert::{
    AlphaMode, AlphaPolicy, Color, ColorServices, ColorSpace, ConvertExt, ConvertPolicy, Lcms,
    PixelBuf, PixelFormat, PixelView, Primaries, RenderingIntent, SampleLayout, Transfer, formats,
};
use zenpsy_api::{EvalOpts, Evaluation, FrameView, score};

/// Refuse frames whose colour space is untagged or unknown instead of silently
/// guessing sRGB/BT.709.
fn require_known_color(color: &ColorSpace) -> Result<(), &'static str> {
    match color {
        ColorSpace::Untagged { .. } => Err("refusing untagged frame: declare a color space"),
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } if matches!(primaries, Primaries::Unknown) || matches!(transfer, Transfer::Unknown) => {
            Err("refusing RGB frame with unknown primaries or transfer")
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. }
            if matches!(transfer, Transfer::Unknown) =>
        {
            Err("refusing frame with unknown transfer function")
        }
        ColorSpace::Cmyk { icc: None, .. } => Err("refusing CMYK frame without an ICC profile"),
        _ => Ok(()),
    }
}

/// Convert any known-colour `PixelView` into linear BT.709 `RGBF32` using real
/// CMS evaluation (`with_icc_substitution(false)`), compositing alpha in linear
/// light when present.
fn to_linear_bt709(
    view: &PixelView<'_>,
    cms_policy: &ConvertPolicy,
    matte_policy: &ConvertPolicy,
) -> Result<PixelBuf, Box<dyn Error>> {
    require_known_color(view.format().color())?;
    if view.format().color().alpha() != AlphaMode::None {
        let linear_rgba = view.convert_to(&formats::RGBAF32_LINEAR, cms_policy)?;
        Ok(linear_rgba.convert_to(&formats::RGBF32_LINEAR, matte_policy)?)
    } else {
        Ok(view.convert_to(&formats::RGBF32_LINEAR, cms_policy)?)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let services = ColorServices::with_cms_binding(Lcms::binding());
    let cms_policy = ConvertPolicy::working_linear()
        .with_color_services(&services)
        .with_icc_substitution(false);
    let matte_policy =
        ConvertPolicy::working_linear().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));

    // 1. Untagged frames are refused before conversion or scoring.
    let untagged_fmt =
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None))?;
    let untagged = PixelBuf::from_typed(vec![128u8; 16 * 16 * 3], 16, 16, untagged_fmt)?;
    assert!(to_linear_bt709(&untagged.as_view(), &cms_policy, &matte_policy).is_err());

    // 2. Display P3 ICC-tagged 16-bit RGBA frames convert cleanly via Lcms.
    let (w, h) = (16u32, 16u32);
    let p3_icc = ColorSpace::from_icc(
        Arc::from(icc_profiles::DISPLAY_P3_V4),
        AlphaMode::Straight,
        RenderingIntent::RelativeColorimetric,
    )?;
    let fmt = PixelFormat::new(SampleLayout::RGBA16, p3_icc)?;

    let mut ref_px = Vec::with_capacity((w * h * 4) as usize);
    let mut dist_px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 4096).min(65535) as u16;
            let g = (y * 4096).min(65535) as u16;
            let b = 20_000u16;
            let a = 60_000u16;
            ref_px.extend_from_slice(&[r, g, b, a]);
            dist_px.extend_from_slice(&[r.saturating_add(3000), g, b, a]);
        }
    }

    let ref_buf = PixelBuf::from_typed(ref_px, w, h, fmt.clone())?;
    let dist_buf = PixelBuf::from_typed(dist_px, w, h, fmt)?;

    let ref_linear = to_linear_bt709(&ref_buf.as_view(), &cms_policy, &matte_policy)?;
    let dist_linear = to_linear_bt709(&dist_buf.as_view(), &cms_policy, &matte_policy)?;

    // 3. Score the converted linear BT.709 RGBF32 frames via checked `zenpsy_api::score`.
    let mut metric = ButteraugliMetric::new();
    let eval = score(
        &mut metric,
        &FrameView::from(ref_linear.as_view()),
        &FrameView::from(dist_linear.as_view()),
        EvalOpts::new(),
    )?;
    let max_score = eval.primary_score().unwrap().value;
    assert!(max_score > 0.0 && max_score.is_finite());
    println!("Display P3 ICC RGBA16 -> linear BT.709 RGBF32: max={max_score:.4}");

    Ok(())
}
