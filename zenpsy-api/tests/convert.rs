#![cfg(feature = "convert")]

use zenpsy_api::convert::{to_linear_bt709, to_srgb8};
use zenpsy_api::{ErrorKind as K, EvalOpts, FrameView, MetricResult, zenpixels::*};

fn fmt(l: SampleLayout, p: Primaries, t: Transfer) -> PixelFormat {
    let cs = ColorSpace::rgb(p, t, SignalRange::Full, AlphaMode::None, None);
    PixelFormat::new(l, cs).unwrap()
}
fn pv<'a>(b: &'a [u8], w: u32, h: u32, f: &'a PixelFormat) -> PixelView<'a> {
    PixelView::from_bytes(b, w, h, f).unwrap()
}
fn kind<T>(r: MetricResult<T>) -> K {
    r.err().unwrap().error().kind()
}

#[test]
fn passthrough_zero_copy() {
    let o = EvalOpts::new();
    let srgb = FrameView::from(pv(&[10, 20, 30, 40, 50, 60], 2, 1, &formats::RGB8_SRGB));
    let out = to_srgb8(&srgb, o).unwrap();
    assert!(!out.is_converted() && out.into_owned().is_none());

    let lb = bytemuck::cast_slice(&[0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6]);
    let lin = FrameView::from(pv(lb, 2, 1, &formats::RGBF32_LINEAR));
    let out = to_linear_bt709(&lin, None, o).unwrap();
    assert!(!out.is_converted() && out.into_owned().is_none());

    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
    let cs = ColorSpace::LINEAR_SRGB
        .try_with_diffuse_white(DiffuseWhite::BT2408)
        .unwrap();
    let hf = PixelFormat::new(SampleLayout::RGBF32, cs).unwrap();
    let f = FrameView::from(pv(lb, 2, 1, &hf).with_hdr(hdr.clone()));
    let out = to_linear_bt709(&f, Some(DiffuseWhite::BT2408), o).unwrap();
    assert!(!out.is_converted() && out.as_view().hdr() == hdr);
}

#[test]
fn display_p3_and_ycbcr_planar() {
    let o = EvalOpts::new();
    let p3_f = fmt(SampleLayout::RGB8, Primaries::DisplayP3, Transfer::Srgb);
    let p3 = FrameView::from(pv(&[255, 0, 0, 128, 128, 128], 2, 1, &p3_f));
    let s8 = to_srgb8(&p3, o).unwrap();
    assert!(s8.is_converted() && s8.into_owned().unwrap().format() == &formats::RGB8_SRGB);

    let buf = to_linear_bt709(&p3, None, o).unwrap().into_owned().unwrap();
    let f: &[f32] = bytemuck::cast_slice(buf.as_view().row(0));
    assert!(buf.format() == &formats::RGBF32_LINEAR && f[0] > 1.0 && f[1] < 0.0);

    let (y, cb, cr) = ([128u8; 4], [128u8; 1], [128u8; 1]);
    let p_u8 = |r, s| {
        let pf = PlaneFormat::new(r, SampleType::U8);
        if s { pf.with_subsampling_420() } else { pf }
    };
    let planes = [
        PlaneView::new(&y, 2, 2, 2, p_u8(PlaneRole::Y, false)).unwrap(),
        PlaneView::new(&cb, 1, 1, 1, p_u8(PlaneRole::Cb, true)).unwrap(),
        PlaneView::new(&cr, 1, 1, 1, p_u8(PlaneRole::Cr, true)).unwrap(),
    ];
    let yuv = PlanarView::new(2, 2, &planes)
        .unwrap()
        .with_color(ColorSpace::SRGB)
        .with_matrix_coefficients(MatrixCoefficients::BT709)
        .with_range_override(SignalRange::Full);
    let yuv = FrameView::from(yuv);
    assert!(to_srgb8(&yuv, o).unwrap().is_converted());
    assert!(to_linear_bt709(&yuv, None, o).unwrap().is_converted());
}

#[test]
fn hdr_pq_accept_and_reject() {
    let o = EvalOpts::new();
    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
    let f32_f = fmt(SampleLayout::RGBF32, Primaries::Bt2020, Transfer::Pq);
    let f32_b = bytemuck::cast_slice(&[0.75f32; 3]);
    let pq = FrameView::from(pv(f32_b, 1, 1, &f32_f).with_hdr(hdr.clone()));
    assert_eq!(kind(to_srgb8(&pq, o)), K::UnsupportedInput);
    assert_eq!(kind(to_linear_bt709(&pq, None, o)), K::UnsupportedInput);

    let out = to_linear_bt709(&pq, Some(DiffuseWhite::BT2408), o).unwrap();
    assert!(out.is_converted() && out.as_view().hdr() == hdr);
    let buf = out.into_owned().unwrap();
    let vals: &[f32] = bytemuck::cast_slice(buf.as_view().row(0));
    assert_eq!(
        buf.format().color().diffuse_white(),
        Some(DiffuseWhite::BT2408)
    );
    assert!(vals.iter().all(|&v| v > 1.0));

    let u16_f = fmt(SampleLayout::RGB16, Primaries::Bt2020, Transfer::Pq);
    let u16_b = bytemuck::cast_slice(&[49152u16; 3]);
    let pq16 = FrameView::from(pv(u16_b, 1, 1, &u16_f).with_hdr(hdr.clone()));
    let out16 = to_linear_bt709(&pq16, Some(DiffuseWhite::BT2408), o).unwrap();
    assert_eq!(out16.as_view().hdr(), hdr);
}

#[test]
fn rejects_alpha_orientation_unknown_and_nan() {
    let o = EvalOpts::new();
    let pm_cs = ColorSpace::SRGB_ALPHA.with_alpha(AlphaMode::Premultiplied);
    let pm = PixelFormat::new(SampleLayout::RGBA8, pm_cs).unwrap();
    for f_fmt in [&formats::RGBA8_SRGB, &pm] {
        let f = FrameView::from(pv(&[10, 20, 30, 128], 1, 1, f_fmt));
        assert_eq!(kind(to_srgb8(&f, o)), K::UnsupportedInput);
        assert_eq!(kind(to_linear_bt709(&f, None, o)), K::UnsupportedInput);
    }
    let rot = pv(&[10, 20, 30], 1, 1, &formats::RGB8_SRGB).with_orientation(Orientation::Rotate90);
    assert_eq!(
        kind(to_srgb8(&FrameView::from(rot), o)),
        K::UnsupportedInput
    );

    let unk_f = fmt(SampleLayout::RGB8, Primaries::Unknown, Transfer::Srgb);
    let unk = FrameView::from(pv(&[10, 20, 30], 1, 1, &unk_f));
    assert_eq!(kind(to_srgb8(&unk, o)), K::UnsupportedInput);

    let nan_b = bytemuck::cast_slice(&[f32::NAN, 0.5, 0.5]);
    let f_lin = FrameView::from(pv(nan_b, 1, 1, &formats::RGBF32_LINEAR));
    assert_eq!(kind(to_linear_bt709(&f_lin, None, o)), K::InvalidInput);
    assert_eq!(kind(to_srgb8(&f_lin, o)), K::InvalidInput);
}
