//! Public integration proofs for unified `ConvertExt` (`PixelConvertExt`),
//! `PlanarConvertExt for PlanarBuf`, 1-pass planar SIMD fusion 0-bit parity,
//! HDR-safe `.to_rgba8()` / `.to_bgra8()` / `.to_*_if_opaque()`, and
//! `ConvertPlan` sink-writing & gain-map `planar_options` passthrough.

use zenpixels_convert::{
    AlphaMode, AlphaPolicy, BandSizing, ChromaSiting, ChromaSubsampling, ColorSpace, ConvertError,
    ConvertExt, ConvertPlan, ConvertPolicy, DepthPolicy, HlgMode, ImageBuf, ImageSignal,
    ImageSignalView, MatrixCoefficients, PeakSource, PixelBuf, PixelConvertExt, PixelFormat,
    PixelRect, PixelSource, PlanarBuf, PlanarConvertExt, PlanarReconstructionOptions, PlaneFormat,
    PlaneRole, Primaries, RowAlign, SampleLayout, SampleType, SignalRange, Transfer, formats,
    reconstruct_planar_f32,
};

fn make_ycbcr_planar(
    w: u32,
    h: u32,
    sub: ChromaSubsampling,
    transfer: Transfer,
    primaries: Primaries,
) -> PlanarBuf {
    let (hx, vy) = match sub {
        ChromaSubsampling::Yuv420 => (2, 2),
        ChromaSubsampling::Yuv422 => (2, 1),
        _ => (1, 1),
    };
    let mut p = PlanarBuf::new_zeroed(
        w,
        h,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(hx, vy),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(hx, vy),
        ],
        RowAlign::Tight,
    )
    .unwrap()
    .with_color(ColorSpace::rgb(
        primaries,
        transfer,
        SignalRange::Full,
        AlphaMode::None,
        None,
    ))
    .with_chroma_siting(ChromaSiting::Center)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow);

    let mut vm = p.try_as_view_mut().unwrap();
    for (pi, plane) in vm.planes_mut().iter_mut().enumerate() {
        for y in 0..plane.height() {
            for (x, v) in plane.row_mut(y).iter_mut().enumerate() {
                *v = (16 + ((x * 29 + y as usize * 53 + pi * 67) % 219)) as u8;
            }
        }
    }
    p
}

#[test]
fn planar_one_pass_simd_zero_bit_parity_across_targets_subsamplings_crops_and_banded_sinks() {
    let policy = ConvertPolicy::permissive();
    for sub in [
        ChromaSubsampling::Yuv420,
        ChromaSubsampling::Yuv422,
        ChromaSubsampling::Yuv444,
    ] {
        let parent = make_ycbcr_planar(39, 33, sub, Transfer::Srgb, Primaries::Bt709);
        for rect in [PixelRect::new(0, 0, 37, 29), PixelRect::new(1, 3, 37, 29)] {
            let view = parent.crop_view(rect).unwrap();
            let f32_ref_default =
                reconstruct_planar_f32(&view, &PlanarReconstructionOptions::default()).unwrap();
            let f32_ref_bilinear =
                reconstruct_planar_f32(&view, &PlanarReconstructionOptions::bilinear()).unwrap();

            for dst_fmt in [
                formats::RGB8_SRGB.clone(),
                formats::RGBA8_SRGB.clone(),
                formats::BGRA8_SRGB.clone(),
                formats::RGB16_SRGB.clone(),
                PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap(),
            ] {
                // Default options (Nearest) via unified ConvertExt
                let two_pass = f32_ref_default.convert_to(&dst_fmt, &policy).unwrap();
                let one_pass = view.convert_to(&dst_fmt, &policy).unwrap();
                assert_eq!(one_pass.format(), &dst_fmt);
                assert!(
                    one_pass.as_view().pixels_eq(&two_pass.as_view()),
                    "1-pass planar fusion (default) mismatch for {sub:?} rect={rect:?} dst={dst_fmt:?}"
                );

                // Explicit Bilinear options via ConvertPlan::convert_signal_with_options
                let two_pass_bi = f32_ref_bilinear.convert_to(&dst_fmt, &policy).unwrap();
                let one_pass_bi = ConvertPlan::convert_signal_with_options(
                    ImageSignalView::Planar(view.clone()),
                    &dst_fmt,
                    &policy,
                    PeakSource::Measured,
                    PlanarReconstructionOptions::bilinear(),
                    None,
                )
                .unwrap();
                assert_eq!(one_pass_bi.format(), &dst_fmt);
                assert!(
                    one_pass_bi.as_view().pixels_eq(&two_pass_bi.as_view()),
                    "1-pass planar fusion (bilinear) mismatch for {sub:?} rect={rect:?} dst={dst_fmt:?}"
                );

                // Also verify convert_into into a banded PixelBuf sink (both default and bilinear)!
                let mut banded_sink = PixelBuf::new_banded(
                    rect.width,
                    rect.height,
                    dst_fmt.clone(),
                    BandSizing::RowsPerBand(5),
                )
                .unwrap();
                view.convert_into(&mut banded_sink, &policy).unwrap();
                assert!(
                    banded_sink.as_view().pixels_eq(&two_pass.as_view()),
                    "1-pass banded sink (default) mismatch for {sub:?} rect={rect:?} dst={dst_fmt:?}"
                );
                ConvertPlan::convert_signal_into_with_options(
                    ImageSignalView::Planar(view.clone()),
                    &mut banded_sink,
                    &policy,
                    PeakSource::Measured,
                    PlanarReconstructionOptions::bilinear(),
                    None,
                )
                .unwrap();
                assert!(
                    banded_sink.as_view().pixels_eq(&two_pass_bi.as_view()),
                    "1-pass banded sink (bilinear) mismatch for {sub:?} rect={rect:?} dst={dst_fmt:?}"
                );
            }
        }
    }
}

#[test]
fn planar_one_pass_respects_policy_gates_and_non_round_depth_policies() {
    let planar = make_ycbcr_planar(
        24,
        20,
        ChromaSubsampling::Yuv420,
        Transfer::Srgb,
        Primaries::Bt709,
    );
    let view = planar.as_view();
    let f32_ref_default =
        reconstruct_planar_f32(&view, &PlanarReconstructionOptions::default()).unwrap();

    // DepthPolicy::Forbid (lossless) must refuse F32 -> U8 just like 2-pass!
    let err = view
        .convert_to(&formats::RGB8_SRGB, &ConvertPolicy::lossless())
        .unwrap_err();
    assert_eq!(*err.error(), ConvertError::DepthReductionForbidden);

    // DepthPolicy::Truncate and OrderedDither must bypass 1-pass and match 2-pass 0-bit exact.
    for depth in [DepthPolicy::Truncate, DepthPolicy::OrderedDither] {
        let pol = ConvertPolicy::permissive().with_depth(depth);
        let expected = f32_ref_default
            .convert_to(&formats::RGB8_SRGB, &pol)
            .unwrap();
        let got = view.convert_to(&formats::RGB8_SRGB, &pol).unwrap();
        assert!(
            got.as_view().pixels_eq(&expected.as_view()),
            "depth policy {depth:?} mismatch"
        );
    }

    // I420A (with alpha plane) -> RGB8 must still enforce AlphaPolicy!
    let mut pa = PlanarBuf::new_zeroed(
        16,
        12,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
            PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
        ],
        RowAlign::Tight,
    )
    .unwrap()
    .with_color(ColorSpace::SRGB_ALPHA)
    .with_chroma_siting(ChromaSiting::Center)
    .with_matrix_coefficients(MatrixCoefficients::BT709);
    for y in 0..12 {
        pa.planes_mut()[3].row_mut(y).fill(128);
    }
    let alpha_err = pa
        .convert_to(
            &formats::RGB8_SRGB,
            &ConvertPolicy::permissive().with_alpha(AlphaPolicy::Forbid),
        )
        .unwrap_err();
    assert_eq!(*alpha_err.error(), ConvertError::AlphaLossForbidden);
}

#[test]
fn unified_convert_ext_works_across_all_carriers_and_planar_buf_ext() {
    let policy = ConvertPolicy::permissive();
    let planar = make_ycbcr_planar(
        16,
        12,
        ChromaSubsampling::Yuv420,
        Transfer::Srgb,
        Primaries::Bt709,
    );

    // PlanarConvertExt directly on owned PlanarBuf
    let recon_from_buf = planar
        .reconstruct_to_buf(SampleLayout::RGB8, &PlanarReconstructionOptions::bilinear())
        .unwrap();
    let recon_from_view = planar
        .as_view()
        .reconstruct_to_buf(SampleLayout::RGB8, &PlanarReconstructionOptions::bilinear())
        .unwrap();
    assert!(
        recon_from_buf
            .as_view()
            .pixels_eq(&recon_from_view.as_view())
    );
    assert_eq!(
        planar.reconstructed_format(SampleLayout::RGB8).unwrap(),
        planar
            .as_view()
            .reconstructed_format(SampleLayout::RGB8)
            .unwrap()
    );

    // Unified ConvertExt / PixelConvertExt across PlanarBuf, PlanarView, ImageSignal*, Image*, Packed*
    let from_planar_buf = ConvertExt::convert_to(&planar, &formats::RGBA8_SRGB, &policy).unwrap();
    let from_planar_view =
        PixelConvertExt::convert_to(&planar.as_view(), &formats::RGBA8_SRGB, &policy).unwrap();
    assert!(
        from_planar_buf
            .as_view()
            .pixels_eq(&from_planar_view.as_view())
    );

    let layout_out = planar
        .convert_to_layout(SampleLayout::RGBA8, AlphaMode::Straight, &policy)
        .unwrap();
    assert_eq!(layout_out.format(), &formats::RGBA8_SRGB);
    assert!(layout_out.as_view().pixels_eq(&from_planar_buf.as_view()));

    let sig_view = ImageSignalView::Planar(planar.as_view());
    assert!(
        sig_view
            .to_rgba8()
            .unwrap()
            .as_view()
            .pixels_eq(&from_planar_buf.as_view())
    );
    let sig_owned = ImageSignal::Planar(planar.clone());
    assert!(
        sig_owned
            .to_rgba8()
            .unwrap()
            .as_view()
            .pixels_eq(&from_planar_buf.as_view())
    );

    let img = ImageBuf::from_primary(sig_owned);
    assert!(
        img.to_rgba8()
            .unwrap()
            .as_view()
            .pixels_eq(&from_planar_buf.as_view())
    );
    assert!(
        img.as_view()
            .to_rgba8()
            .unwrap()
            .as_view()
            .pixels_eq(&from_planar_buf.as_view())
    );

    // Packed carriers + &dyn PixelSource + &T
    let packed = from_planar_buf.clone();
    let dyn_src: &dyn PixelSource = &packed;
    let via_dyn = dyn_src.convert_to(&formats::BGRA8_SRGB, &policy).unwrap();
    let via_view = packed
        .as_view()
        .convert_to(&formats::BGRA8_SRGB, &policy)
        .unwrap();
    let via_band = packed
        .bands()
        .next()
        .unwrap()
        .convert_to(&formats::BGRA8_SRGB, &policy)
        .unwrap();
    assert!(via_dyn.as_view().pixels_eq(&via_view.as_view()));
    assert!(via_band.as_view().pixels_eq(&via_view.as_view()));

    // ConvertPlan::convert_image_into
    let mut dst_buf = PixelBuf::new(16, 12, formats::RGBA8_SRGB.clone()).unwrap();
    ConvertPlan::convert_image_into(&img.as_view(), &mut dst_buf, &policy).unwrap();
    assert!(dst_buf.as_view().pixels_eq(&from_planar_buf.as_view()));
}

#[cfg(feature = "hdr-transfers")]
#[test]
fn to_rgba8_and_helpers_handle_pq_and_hlg_hdr_without_missing_anchor_errors() {
    for (transfer, label) in [(Transfer::Pq, "PQ"), (Transfer::Hlg(HlgMode::Scene), "HLG")] {
        // Packed HDR source (16-bit BT.2020)
        let fmt = PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::rgb(
                Primaries::Bt2020,
                transfer,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let mut packed = PixelBuf::new(8, 6, fmt).unwrap();
        {
            let mut vm = packed.as_view_mut();
            for y in 0..6 {
                let row = vm.row_as_mut::<u16>(y).unwrap();
                for (i, v) in row.iter_mut().enumerate() {
                    *v = ((i * 2048 + y as usize * 4096) % 65535) as u16;
                }
            }
        }
        let rgba = packed
            .to_rgba8()
            .unwrap_or_else(|e| panic!("packed {label} to_rgba8 failed: {e}"));
        let bgra = packed
            .to_bgra8()
            .unwrap_or_else(|e| panic!("packed {label} to_bgra8 failed: {e}"));
        let rgb = packed
            .to_rgb8_if_opaque()
            .unwrap_or_else(|e| panic!("packed {label} to_rgb8_if_opaque failed: {e}"));
        let gray = packed
            .to_gray8_if_opaque()
            .unwrap_or_else(|e| panic!("packed {label} to_gray8_if_opaque failed: {e}"));
        assert_eq!(rgba.format(), &formats::RGBA8_SRGB);
        assert_eq!(bgra.format(), &formats::BGRA8_SRGB);
        assert_eq!(rgb.format(), &formats::RGB8_SRGB);
        assert_eq!(gray.format(), &formats::GRAY8_SRGB);

        // Planar HDR source (4:2:0 BT.2020)
        let planar = make_ycbcr_planar(
            16,
            12,
            ChromaSubsampling::Yuv420,
            transfer,
            Primaries::Bt2020,
        );
        let p_rgba = planar
            .to_rgba8()
            .unwrap_or_else(|e| panic!("planar {label} to_rgba8 failed: {e}"));
        assert_eq!(p_rgba.format(), &formats::RGBA8_SRGB);
    }
}

#[cfg(all(feature = "gainmap", feature = "hdr-transfers"))]
#[test]
fn gainmap_convert_plan_planar_options_and_sink_counterparts_and_refusal() {
    use zenpixels::GainMapMetadata;
    use zenpixels_convert::gainmap::{GainMapApplyConfig, apply_gain_map_with};

    let base = make_ycbcr_planar(
        16,
        12,
        ChromaSubsampling::Yuv420,
        Transfer::Srgb,
        Primaries::Bt709,
    );
    let gm_fmt = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut gm = PixelBuf::new(8, 6, gm_fmt).unwrap();
    for y in 0..6 {
        for (x, px) in gm.as_view_mut().row_mut(y).iter_mut().enumerate() {
            *px = ((x * 31 + y as usize * 41) % 256) as u8;
        }
    }
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    let base_clone = base.clone();
    let gm_clone = gm.clone();
    let img = ImageBuf::with_gain_map(base, gm, meta.clone(), Some(ColorSpace::BT2100_PQ)).unwrap();

    let policy = ConvertPolicy::codec_fit();
    // Unacknowledged gain map MUST still be refused via ConvertExt too!
    assert_eq!(
        *img.convert_to(&formats::RGBA8_SRGB, &policy)
            .unwrap_err()
            .error(),
        ConvertError::UnsupportedRoute
    );
    assert_eq!(
        *img.to_rgba8().unwrap_err().error(),
        ConvertError::UnsupportedRoute
    );

    let cfg = GainMapApplyConfig::from_headroom_stops(1.0);
    // Default convert_image_with_gain_map uses nearest() -> 0-bit identical to eager apply_gain_map_with
    let eager_hdr = apply_gain_map_with(&img.as_view(), &cfg, None).unwrap();
    let expected = eager_hdr.convert_to(&formats::RGBA8_SRGB, &policy).unwrap();

    let via_img = ConvertPlan::convert_image_with_gain_map(
        &img.as_view(),
        Some(&cfg),
        &formats::RGBA8_SRGB,
        &policy,
    )
    .unwrap();
    assert!(via_img.as_view().pixels_eq(&expected.as_view()));

    let mut sink = PixelBuf::new_banded(
        16,
        12,
        formats::RGBA8_SRGB.clone(),
        BandSizing::RowsPerBand(4),
    )
    .unwrap();
    ConvertPlan::convert_image_into_with_gain_map(&img.as_view(), Some(&cfg), &mut sink, &policy)
        .unwrap();
    assert!(sink.as_view().pixels_eq(&expected.as_view()));

    // Explicit Bilinear planar_options in convert_image_with_options flows through LazyGainMap
    // and differs from Nearest on subsampled chroma (proving it is not ignored!).
    let via_bilinear = ConvertPlan::convert_image_with_options(
        &img.as_view(),
        Some(&cfg),
        &formats::RGBA8_SRGB,
        &policy,
        PeakSource::Measured,
        PlanarReconstructionOptions::bilinear(),
        None,
    )
    .unwrap();
    let mut sink_bi = PixelBuf::new(16, 12, formats::RGBA8_SRGB.clone()).unwrap();
    ConvertPlan::convert_image_into_with_options(
        &img.as_view(),
        Some(&cfg),
        &mut sink_bi,
        &policy,
        PeakSource::Measured,
        PlanarReconstructionOptions::bilinear(),
        None,
    )
    .unwrap();
    assert!(sink_bi.as_view().pixels_eq(&via_bilinear.as_view()));
    assert!(
        !via_bilinear.as_view().pixels_eq(&via_img.as_view()),
        "Bilinear planar_options must actually reach LazyGainMap"
    );

    // GainMapView counterparts
    let gmv = zenpixels::GainMapView::new(
        base_clone.as_view(),
        gm_clone.as_view(),
        meta,
        Some(ColorSpace::BT2100_PQ),
    )
    .unwrap();
    let gm_bi = ConvertPlan::convert_gain_map_with_options(
        &gmv,
        &cfg,
        &formats::RGBA8_SRGB,
        &policy,
        PeakSource::Measured,
        PlanarReconstructionOptions::bilinear(),
        None,
    )
    .unwrap();
    assert!(gm_bi.as_view().pixels_eq(&via_bilinear.as_view()));
    let mut gm_sink = PixelBuf::new(16, 12, formats::RGBA8_SRGB.clone()).unwrap();
    ConvertPlan::convert_gain_map_into_with_options(
        &gmv,
        &cfg,
        &mut gm_sink,
        &policy,
        PeakSource::Measured,
        PlanarReconstructionOptions::bilinear(),
        None,
    )
    .unwrap();
    assert!(gm_sink.as_view().pixels_eq(&via_bilinear.as_view()));
}
