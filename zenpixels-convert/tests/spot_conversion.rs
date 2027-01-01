use zenpixels::{
    AlphaMode, At, BandSizing, ChromaSiting, ColorContribution, ColorSpace, GridRegistration,
    GroupRole, ImageBuf, ImageView, MatrixCoefficients, PeakSource, PixelBuf, PixelFormat,
    PlanarBuf, PlaneFormat, PlaneGroupView, PlaneRole, Primaries, RowAlign, SampleLayout,
    SampleType, SignalRange, SpotColor, Transfer, formats,
};
use zenpixels_convert::{ConvertError, ConvertExt, ConvertPlan, ConvertPolicy, PixelPlan};

const W: u32 = 8;
const H: u32 = 6;

fn scalar_plane(w: u32, h: u32, fill: u8) -> PixelBuf {
    let fmt = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut buf = PixelBuf::new(w, h, fmt).unwrap();
    for y in 0..h {
        buf.row_mut(y).fill(fill.wrapping_add(y as u8));
    }
    buf
}

fn primary_rgb() -> PixelBuf {
    let mut buf = PixelBuf::new(W, H, PixelFormat::RGB8_SRGB).unwrap();
    for y in 0..H {
        for (i, b) in buf.row_mut(y).iter_mut().enumerate() {
            *b = ((i * 29 + y as usize * 53) % 251) as u8;
        }
    }
    buf
}

fn primary_planar_420() -> PlanarBuf {
    let planes = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ];
    let mut planar = PlanarBuf::new_zeroed(W, H, &planes, RowAlign::Tight)
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ))
        .with_chroma_siting(ChromaSiting::Center)
        .with_matrix_coefficients(MatrixCoefficients::BT709);
    for (pi, plane) in planar
        .try_as_view_mut()
        .unwrap()
        .planes_mut()
        .iter_mut()
        .enumerate()
    {
        for y in 0..plane.height() {
            for (x, v) in plane.row_mut(y).iter_mut().enumerate() {
                *v = ((64 + pi * 37 + x * 13 + y as usize * 17) % 220) as u8;
            }
        }
    }
    planar
}

fn assert_unsupported<T: core::fmt::Debug>(res: Result<T, At<ConvertError>>) {
    assert_eq!(*res.unwrap_err().error(), ConvertError::UnsupportedRoute);
}

fn assert_generic_routes_refused(view: &ImageView<'_>, policy: &ConvertPolicy) {
    let dst = &formats::RGBA8_SRGB;
    assert_unsupported(ConvertPlan::convert_image(view, dst, policy));
    assert_unsupported(view.convert_to(dst, policy));
    assert_unsupported(view.convert_to_layout(SampleLayout::RGBA8, AlphaMode::Straight, policy));
    assert_unsupported(view.convert_to_with_peak(dst, policy, PeakSource::Measured));
    assert_unsupported(view.to_rgba8());
    assert_unsupported(view.to_rgb8_if_opaque());

    let mut sink = PixelBuf::new(W, H, dst.clone()).unwrap();
    for y in 0..H {
        sink.row_mut(y).fill(0xAA);
    }
    assert_unsupported(ConvertPlan::convert_image_into(view, &mut sink, policy));
    assert_unsupported(view.convert_into(&mut sink, policy));
    assert_unsupported(view.convert_into_with_peak(&mut sink, policy, PeakSource::Measured));
    for y in 0..H {
        assert!(sink.row(y).iter().all(|&b| b == 0xAA));
    }
}

fn assert_generic_routes_match(img: &ImageBuf, expected: &PixelBuf, policy: &ConvertPolicy) {
    let dst = &formats::RGBA8_SRGB;
    let view = img.as_view();
    for out in [
        ConvertPlan::convert_image(&view, dst, policy).unwrap(),
        img.convert_to(dst, policy).unwrap(),
        img.convert_to_layout(SampleLayout::RGBA8, AlphaMode::Straight, policy)
            .unwrap(),
        img.convert_to_with_peak(dst, policy, PeakSource::Measured)
            .unwrap(),
    ] {
        assert!(out.as_view().pixels_eq(&expected.as_view()));
    }
    for use_peak in [false, true] {
        let mut sink = PixelBuf::new(W, H, dst.clone()).unwrap();
        if use_peak {
            img.convert_into_with_peak(&mut sink, policy, PeakSource::Measured)
                .unwrap();
        } else {
            img.convert_into(&mut sink, policy).unwrap();
        }
        assert!(sink.as_view().pixels_eq(&expected.as_view()));
    }
}

#[test]
fn separate_and_applied_spots_across_generic_sink_and_primary_opt_in_routes() {
    let primary = primary_rgb();
    let policy = ConvertPolicy::codec_fit();
    let expected = PixelPlan::convert(&primary, &formats::RGBA8_SRGB, &policy).unwrap();
    let separate = SpotColor::codec_rgb([0.9, 0.2, 0.1], 1.0, ColorContribution::Separate).unwrap();
    let applied = separate.with_contribution(ColorContribution::Applied);

    // 1. Separate spot on ImageBuf / ImageView: all generic & sink routes refuse; primary() works.
    let mut sep_img = ImageBuf::from_primary(primary.clone());
    sep_img
        .add_group(
            GroupRole::spot_color(0, separate, Some("Spot Red".into())),
            GridRegistration::CoSited,
            scalar_plane(W, H, 180),
        )
        .unwrap();
    assert_unsupported(sep_img.convert_to(&formats::RGBA8_SRGB, &policy));
    assert_generic_routes_refused(&sep_img.as_view(), &policy);

    for opt_in in [
        sep_img
            .primary()
            .convert_to(&formats::RGBA8_SRGB, &policy)
            .unwrap(),
        ConvertPlan::convert_signal(sep_img.as_view().primary(), &formats::RGBA8_SRGB, &policy)
            .unwrap(),
    ] {
        assert!(opt_in.as_view().pixels_eq(&expected.as_view()));
    }
    let mut banded = PixelBuf::new_banded(
        W,
        H,
        formats::RGBA8_SRGB.clone(),
        BandSizing::RowsPerBand(2),
    )
    .unwrap();
    ConvertPlan::convert_signal_into(sep_img.as_view().primary(), &mut banded, &policy).unwrap();
    assert!(banded.as_view().pixels_eq(&expected.as_view()));

    // Planar primary + borrowed Separate group refuses generic conversion and allows primary().
    let planar = primary_planar_420();
    let spot_plane = scalar_plane(W, H, 77);
    let groups = [PlaneGroupView::new(
        GroupRole::spot_color(3, separate, None),
        GridRegistration::CoSited,
        spot_plane.as_view(),
    )];
    let stack_view = ImageView::with_groups(planar.as_view(), &groups).unwrap();
    assert_generic_routes_refused(&stack_view, &policy);
    assert!(
        stack_view
            .primary()
            .convert_to(&formats::RGBA8_SRGB, &policy)
            .unwrap()
            .as_view()
            .pixels_eq(
                &planar
                    .convert_to(&formats::RGBA8_SRGB, &policy)
                    .unwrap()
                    .as_view()
            )
    );

    // 2. Applied spot converts across all generic & sink routes, until a Separate spot is added.
    let lossless = ConvertPolicy::lossless();
    let lossless_expected = PixelPlan::convert(&primary, &formats::RGBA8_SRGB, &lossless).unwrap();
    let mut app_img = ImageBuf::from_primary(primary);
    app_img
        .add_group(
            GroupRole::spot_color(1, applied, Some("Applied".into())),
            GridRegistration::CoSited,
            scalar_plane(W, H, 40),
        )
        .unwrap();
    assert_generic_routes_match(&app_img, &lossless_expected, &lossless);

    app_img
        .add_group(
            GroupRole::spot_color(2, separate, Some("Separate".into())),
            GridRegistration::CoSited,
            scalar_plane(W, H, 200),
        )
        .unwrap();
    assert_generic_routes_refused(&app_img.as_view(), &lossless);
}

#[cfg(feature = "gainmap")]
#[test]
fn gain_map_routes_refuse_separate_spots_and_render_applied_spots() {
    use zenpixels::{GainMapMetadata, GainMapView};
    use zenpixels_convert::PlanarReconstructionOptions;
    use zenpixels_convert::gainmap::GainMapApplyConfig;

    let base = primary_rgb();
    let gm = scalar_plane(W / 2, H / 2, 110);
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    let cfg = GainMapApplyConfig::from_headroom_stops(1.25);
    let policy = ConvertPolicy::codec_fit();
    let dst = &formats::RGBAF32_LINEAR;
    let separate = SpotColor::codec_rgb([1.0, 0.0, 0.5], 1.0, ColorContribution::Separate).unwrap();
    let applied = separate.with_contribution(ColorContribution::Applied);

    let with_spot = |has_gm: bool, ink: SpotColor| {
        let mut img = if has_gm {
            ImageBuf::with_gain_map(base.clone(), gm.clone(), meta.clone(), None).unwrap()
        } else {
            ImageBuf::from_primary(base.clone())
        };
        img.add_group(
            GroupRole::spot_color(0, ink, None),
            GridRegistration::CoSited,
            scalar_plane(W, H, 90),
        )
        .unwrap();
        img
    };

    let mut sink = PixelBuf::new(W, H, dst.clone()).unwrap();
    // Separate spots refused with or without gain map, and even when Some(&cfg) is provided.
    for (img, gm_arg) in [
        (with_spot(false, separate), None),
        (with_spot(true, separate), None),
        (with_spot(true, separate), Some(&cfg)),
    ] {
        assert_unsupported(ConvertPlan::convert_image_with_gain_map(
            &img.as_view(),
            gm_arg,
            dst,
            &policy,
        ));
        assert_unsupported(ConvertPlan::convert_image_into_with_options(
            &img.as_view(),
            gm_arg,
            &mut sink,
            &policy,
            PeakSource::Measured,
            PlanarReconstructionOptions::nearest(),
            None,
        ));
    }

    // Applied spot + gain map: None still refused (gain-map safety unchanged), Some(&cfg) renders.
    let gm_applied = with_spot(true, applied);
    assert_unsupported(ConvertPlan::convert_image_with_gain_map(
        &gm_applied.as_view(),
        None,
        dst,
        &policy,
    ));

    let gmv = GainMapView::new(base.as_view(), gm.as_view(), meta, None).unwrap();
    let expected =
        ConvertPlan::convert_gain_map(&gmv, &cfg, dst, &policy, PeakSource::Measured, None)
            .unwrap();
    let rendered =
        ConvertPlan::convert_image_with_gain_map(&gm_applied.as_view(), Some(&cfg), dst, &policy)
            .unwrap();
    ConvertPlan::convert_image_into_with_gain_map(
        &gm_applied.as_view(),
        Some(&cfg),
        &mut sink,
        &policy,
    )
    .unwrap();
    assert!(rendered.as_view().pixels_eq(&expected.as_view()));
    assert!(sink.as_view().pixels_eq(&expected.as_view()));
}
