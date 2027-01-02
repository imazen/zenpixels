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

#[test]
fn untagged_pure_layout_swizzles_and_color_refusal() {
    use zenpixels_convert::{Color, PixelCow};

    let u_rgb_fmt =
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None)).unwrap();
    let u_bgra_opaque = PixelFormat::new(
        SampleLayout::BGRA8,
        ColorSpace::untagged(4, AlphaMode::Opaque),
    )
    .unwrap();
    let u_bgrx = PixelFormat::new(
        SampleLayout::BGRX8,
        ColorSpace::untagged(4, AlphaMode::Undefined),
    )
    .unwrap();

    // RGB8 Untagged -> BGRA8 Untagged (Opaque) swaps R/B and fills alpha = 255.
    let rgb = PixelBuf::from_bytes(vec![10, 20, 30, 40, 50, 60], 2, 1, u_rgb_fmt.clone()).unwrap();
    let bgra = rgb
        .convert_to(&u_bgra_opaque, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(bgra.format(), &u_bgra_opaque);
    assert_eq!(bgra.row(0), &[30, 20, 10, 255, 60, 50, 40, 255]);

    // RGBX8 Untagged (junk padding) -> BGRA8 Untagged (Opaque) canonicalizes alpha to 255.
    let u_rgbx_fmt = PixelFormat::new(
        SampleLayout::RGBX8,
        ColorSpace::untagged(4, AlphaMode::Undefined),
    )
    .unwrap();
    let rgbx = PixelBuf::from_bytes(vec![11, 22, 33, 77], 1, 1, u_rgbx_fmt).unwrap();
    let bgra_canon = rgbx
        .convert_to(&u_bgra_opaque, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(bgra_canon.row(0), &[33, 22, 11, 255]);

    // RGBA8 Untagged (Straight) -> BGRA8 Untagged (Straight) preserves alpha byte verbatim.
    let u_rgba_s = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    let u_bgra_s = PixelFormat::new(
        SampleLayout::BGRA8,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    let rgba = PixelBuf::from_bytes(vec![10, 20, 30, 128], 1, 1, u_rgba_s.clone()).unwrap();
    let swizzled = rgba
        .convert_to(&u_bgra_s, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(swizzled.row(0), &[30, 20, 10, 128]);

    // Wide U16 & F32 untagged byte-order swizzles work losslessly.
    let bgra16_layout = SampleLayout::new(SampleType::U16, zenpixels::ChannelOrder::Bgra);
    let u_rgba16 = PixelFormat::new(
        SampleLayout::RGBA16,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    let u_bgra16 =
        PixelFormat::new(bgra16_layout, ColorSpace::untagged(4, AlphaMode::Straight)).unwrap();
    let raw16: Vec<u8> = [100u16, 200, 300, 400]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let p16 = PixelBuf::from_bytes(raw16, 1, 1, u_rgba16).unwrap();
    let out16 = p16
        .convert_to(&u_bgra16, &ConvertPolicy::lossless())
        .unwrap();
    let want16: Vec<u8> = [300u16, 200, 100, 400]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    assert_eq!(out16.row(0), want16.as_slice());

    // Gray8 Untagged -> BGRA8 Untagged replicates gray and fills opaque alpha.
    let u_gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let gray = PixelBuf::from_bytes(vec![99], 1, 1, u_gray).unwrap();
    let gray_bgra = gray
        .adapt_to_layouts(&[SampleLayout::BGRA8], &ConvertPolicy::lossless())
        .unwrap();
    assert!(matches!(gray_bgra, PixelCow::Owned(_)));
    assert_eq!(gray_bgra.as_view().row(0), &[99, 99, 99, 255]);

    // adapt_to_layouts on RGB8 Untagged succeeds for BGRA8 and BGRX8.
    let adapted_bgrx = rgb
        .adapt_to_layouts(&[SampleLayout::BGRX8], &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(adapted_bgrx.as_view().format(), &u_bgrx);
    assert_eq!(
        adapted_bgrx.as_view().row(0),
        &[30, 20, 10, 255, 60, 50, 40, 255]
    );

    // Color conversions involving Untagged must fail with UntaggedColor (not generic UnsupportedRoute).
    assert_eq!(
        *rgb.to_rgba8().unwrap_err().error(),
        ConvertError::UntaggedColor
    );
    assert_eq!(
        *rgb.adapt_to(
            &[formats::RGBA8_SRGB.clone(), formats::RGB8_SRGB.clone()],
            &ConvertPolicy::codec_fit()
        )
        .unwrap_err()
        .error(),
        ConvertError::UntaggedColor
    );
    // RGB -> Gray luma requires color primaries/transfer, so Untagged refuses with UntaggedColor.
    assert_eq!(
        *rgb.adapt_to_layouts(&[SampleLayout::GRAY8], &ConvertPolicy::codec_fit())
            .unwrap_err()
            .error(),
        ConvertError::UntaggedColor
    );
    // Matte compositing on Untagged requires color space -> UntaggedColor.
    assert_eq!(
        *rgba
            .convert_to(
                &u_rgb_fmt,
                &ConvertPolicy::codec_fit().with_alpha(AlphaPolicy::CompositeOnto(Color::WHITE)),
            )
            .unwrap_err()
            .error(),
        ConvertError::UntaggedColor
    );
    // Straight -> Premultiplied on unproven Untagged alpha -> UntaggedColor.
    let u_rgba_pre = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::untagged(4, AlphaMode::Premultiplied),
    )
    .unwrap();
    assert_eq!(
        *rgba
            .convert_to(&u_rgba_pre, &ConvertPolicy::codec_fit())
            .unwrap_err()
            .error(),
        ConvertError::UntaggedColor
    );
    // Alpha drop without permission -> AlphaLossForbidden; with DiscardUnchecked -> succeeds.
    assert_eq!(
        *rgba
            .convert_to(&u_rgb_fmt, &ConvertPolicy::lossless())
            .unwrap_err()
            .error(),
        ConvertError::AlphaLossForbidden
    );
    let dropped = rgba
        .convert_to(
            &u_rgb_fmt,
            &ConvertPolicy::lossless().with_alpha(AlphaPolicy::DiscardUnchecked),
        )
        .unwrap();
    assert_eq!(dropped.row(0), &[10, 20, 30]);
}

#[test]
fn adapt_to_and_adapt_to_layouts_zero_copy_claims_and_carriers() {
    use zenpixels::{GridRegistration, GroupRole};
    use zenpixels_convert::{PixelCow, PixelPlan};

    let lossless = ConvertPolicy::lossless();

    // 1. Zero-copy Borrowed on exact match across packed carriers.
    let mut rgba_buf = PixelBuf::from_bytes(
        vec![10, 20, 30, 128, 40, 50, 60, 255],
        2,
        1,
        formats::RGBA8_SRGB.clone(),
    )
    .unwrap();
    let supported = [formats::BGRA8_SRGB.clone(), formats::RGBA8_SRGB.clone()];

    {
        let c_buf = rgba_buf.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_buf, PixelCow::Borrowed(_)));
        assert_eq!(c_buf.as_view().format(), &formats::RGBA8_SRGB);

        let c_cow = c_buf.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_cow, PixelCow::Borrowed(_)));

        let buf_ref: &PixelBuf = &rgba_buf;
        let c_ref = buf_ref.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_ref, PixelCow::Borrowed(_)));

        let view = rgba_buf.as_view();
        let c_view = view.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_view, PixelCow::Borrowed(_)));

        // PixelPlan::adapt preserves the underlying buffer lifetime from a temporary view!
        let c_temp_view = PixelPlan::adapt(rgba_buf.as_view(), &supported, &lossless).unwrap();
        assert!(matches!(c_temp_view, PixelCow::Borrowed(_)));

        let c_ref_plan = PixelPlan::adapt(&rgba_buf, &supported, &lossless).unwrap();
        assert!(matches!(c_ref_plan, PixelCow::Borrowed(_)));

        let band = rgba_buf.as_view().bands().next().unwrap();
        let c_band = band.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_band, PixelCow::Borrowed(_)));

        let dyn_src: &dyn PixelSource = &rgba_buf;
        let c_dyn = dyn_src.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_dyn, PixelCow::Owned(_)));
        assert!(c_dyn.as_view().pixels_eq(&rgba_buf.as_view()));
    }
    {
        let mut_view = rgba_buf.as_view_mut();
        let c_mut = mut_view.adapt_to(&supported, &lossless).unwrap();
        assert!(matches!(c_mut, PixelCow::Borrowed(_)));
    }

    // 2. Unverified AlphaMode::Opaque does NOT borrow (canonicalizes alpha to 255);
    //    verified all_opaque DOES borrow zero-copy.
    let rgba_opaque_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let unverified_opaque =
        PixelBuf::from_bytes(vec![10, 20, 30, 42], 1, 1, rgba_opaque_fmt.clone()).unwrap();
    let canon = unverified_opaque
        .adapt_to(core::slice::from_ref(&rgba_opaque_fmt), &lossless)
        .unwrap();
    assert!(matches!(canon, PixelCow::Owned(_)));
    assert_eq!(canon.as_view().row(0), &[10, 20, 30, 255]);

    let verified_opaque =
        PixelBuf::from_bytes(vec![10, 20, 30, 255], 1, 1, rgba_opaque_fmt.clone())
            .unwrap()
            .into_opaque_verified()
            .unwrap();
    let borrowed_opaque = verified_opaque
        .adapt_to(core::slice::from_ref(&rgba_opaque_fmt), &lossless)
        .unwrap();
    assert!(matches!(borrowed_opaque, PixelCow::Borrowed(_)));

    // 3. Attached claims merge automatically: opaque-verified RGBA8 adapts losslessly to RGB8.
    let verified_straight =
        PixelBuf::from_bytes(vec![1, 2, 3, 255], 1, 1, formats::RGBA8_SRGB.clone())
            .unwrap()
            .into_opaque_verified()
            .unwrap();
    let to_rgb = verified_straight
        .adapt_to(core::slice::from_ref(&formats::RGB8_SRGB), &lossless)
        .unwrap();
    assert_eq!(to_rgb.as_view().format(), &formats::RGB8_SRGB);
    assert_eq!(to_rgb.as_view().row(0), &[1, 2, 3]);

    // 4. Per-image-varying adapt_to_layouts(&[BGRA8, BGRA16]): preserves 16-bit & Display P3!
    let bgra16_layout = SampleLayout::new(SampleType::U16, zenpixels::ChannelOrder::Bgra);
    let p3_rgb16 = PixelFormat::new(
        SampleLayout::RGB16,
        ColorSpace::rgb_full(Primaries::DisplayP3, Transfer::Srgb),
    )
    .unwrap();
    let raw_p3: Vec<u8> = [1000u16, 2000, 3000]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let buf_p3 = PixelBuf::from_bytes(raw_p3, 1, 1, p3_rgb16).unwrap();
    let adapted_p3 = buf_p3
        .adapt_to_layouts(&[SampleLayout::BGRA8, bgra16_layout], &lossless)
        .unwrap();
    assert_eq!(adapted_p3.as_view().format().layout(), bgra16_layout);
    assert_eq!(
        adapted_p3.as_view().format().primaries(),
        Some(Primaries::DisplayP3)
    );
    assert_eq!(adapted_p3.as_view().format().alpha(), AlphaMode::Opaque);

    // 5. PlanarBuf / PlanarView adapt_to and adapt_to_layouts.
    //    YCbCr reconstruction is float-domain, so `lossless()` refuses U8 quantization and
    //    prefers F32, while `codec_fit()` permits U8/U16 rounding.
    let planar = make_ycbcr_planar(
        8,
        8,
        ChromaSubsampling::Yuv420,
        Transfer::Srgb,
        Primaries::Bt709,
    );
    assert_eq!(
        *planar
            .adapt_to(
                &[formats::BGRA8_SRGB.clone(), formats::RGBA8_SRGB.clone()],
                &lossless,
            )
            .unwrap_err()
            .error(),
        ConvertError::DepthReductionForbidden
    );
    let rgbaf32_srgb = PixelFormat::new(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA).unwrap();
    let p_lossless = planar
        .adapt_to(
            &[formats::BGRA8_SRGB.clone(), rgbaf32_srgb.clone()],
            &lossless,
        )
        .unwrap();
    assert!(matches!(p_lossless, PixelCow::Owned(_)));
    assert_eq!(p_lossless.as_view().format(), &rgbaf32_srgb);

    let codec_fit = ConvertPolicy::codec_fit();
    let p_adapt = planar
        .adapt_to(
            &[formats::BGRA8_SRGB.clone(), formats::RGBA8_SRGB.clone()],
            &codec_fit,
        )
        .unwrap();
    assert!(matches!(p_adapt, PixelCow::Owned(_)));
    assert_eq!(p_adapt.as_view().size(), (8, 8));
    let planar_view = planar.as_view();
    let p_layout = planar_view
        .adapt_to_layouts(&[SampleLayout::BGRA8], &codec_fit)
        .unwrap();
    assert_eq!(p_layout.as_view().format().layout(), SampleLayout::BGRA8);

    // 6. ImageBuf / ImageView: single-signal borrows zero-copy; auxiliary groups refuse until .primary().
    let single_img = ImageBuf::from_primary(rgba_buf.try_clone().unwrap());
    assert!(matches!(
        single_img.adapt_to(&supported, &lossless).unwrap(),
        PixelCow::Borrowed(_)
    ));
    assert!(matches!(
        single_img
            .as_view()
            .adapt_to(&supported, &lossless)
            .unwrap(),
        PixelCow::Borrowed(_)
    ));

    let depth_fmt = PixelFormat::new(
        SampleLayout::GRAY16,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let depth = PixelBuf::new(2, 1, depth_fmt).unwrap();
    let mut img_with_depth = ImageBuf::from_primary(rgba_buf.try_clone().unwrap());
    img_with_depth
        .add_group(
            GroupRole::depth(zenpixels::DepthKind::Disparity),
            GridRegistration::CoSited,
            depth,
        )
        .unwrap();

    assert_eq!(
        *img_with_depth
            .adapt_to(&supported, &lossless)
            .unwrap_err()
            .error(),
        ConvertError::AuxiliaryGroupsPresent
    );
    assert_eq!(
        *img_with_depth
            .as_view()
            .adapt_to_layouts(&[SampleLayout::BGRA8], &lossless)
            .unwrap_err()
            .error(),
        ConvertError::AuxiliaryGroupsPresent
    );
    // Calling .primary() explicitly drops auxiliaries and borrows zero-copy on hit!
    let prim = img_with_depth
        .primary()
        .adapt_to(&supported, &lossless)
        .unwrap();
    assert!(matches!(prim, PixelCow::Borrowed(_)));
    let prim_sig = img_with_depth.as_view().primary();
    let prim_view = prim_sig.adapt_to(&supported, &lossless).unwrap();
    assert!(matches!(prim_view, PixelCow::Borrowed(_)));

    // 7. PixelPlan::adapt moves owned PixelBuf zero-copy (same backing pointer) on identity.
    let owned = rgba_buf.try_clone().unwrap();
    let orig_ptr = owned.row(0).as_ptr();
    let moved = PixelPlan::adapt(owned, &supported, &lossless)
        .unwrap()
        .into_owned()
        .unwrap();
    assert_eq!(moved.row(0).as_ptr(), orig_ptr);

    let converted = PixelPlan::adapt(
        moved,
        core::slice::from_ref(&formats::BGRA8_SRGB),
        &lossless,
    )
    .unwrap()
    .into_owned()
    .unwrap();
    assert_eq!(converted.format(), &formats::BGRA8_SRGB);
    assert_eq!(converted.row(0), &[30, 20, 10, 128, 60, 50, 40, 255]);
}

#[test]
fn untagged_depth_changes_refused_and_unsupported_swizzles_distinguished() {
    use zenpixels::ChannelOrder;

    // 1. Generic(1) U8 -> U16 Untagged must NOT rescale scalar values by x257 under lossless().
    let g1_u8_fmt = PixelFormat::new(
        SampleLayout::new(SampleType::U8, ChannelOrder::Generic(1)),
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let g1_u16_fmt = PixelFormat::new(
        SampleLayout::new(SampleType::U16, ChannelOrder::Generic(1)),
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let g1 = PixelBuf::from_bytes(vec![1, 2], 2, 1, g1_u8_fmt).unwrap();
    assert_eq!(
        *g1.convert_to(&g1_u16_fmt, &ConvertPolicy::lossless())
            .unwrap_err()
            .error(),
        ConvertError::UntaggedColor
    );

    // 2. RGB16 Untagged -> RGB8 Untagged refused even under codec_fit() (never rescale unlabeled HDR/scalars).
    let u_rgb16 = PixelFormat::new(
        SampleLayout::RGB16,
        ColorSpace::untagged(3, AlphaMode::None),
    )
    .unwrap();
    let u_rgb8 =
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None)).unwrap();
    let u_rgbf32 = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::untagged(3, AlphaMode::None),
    )
    .unwrap();
    let buf16 = PixelBuf::new(2, 1, u_rgb16).unwrap();
    assert_eq!(
        *buf16
            .convert_to(&u_rgb8, &ConvertPolicy::codec_fit())
            .unwrap_err()
            .error(),
        ConvertError::UntaggedColor
    );
    let buf8 = PixelBuf::new(2, 1, u_rgb8.clone()).unwrap();
    assert_eq!(
        *buf8
            .convert_to(&u_rgbf32, &ConvertPolicy::lossless())
            .unwrap_err()
            .error(),
        ConvertError::UntaggedColor
    );

    // 3. Valid same-sample-type swizzle lacking a ByteFastPath kernel -> UnsupportedRoute (not UntaggedColor).
    let u_rgb_u32 = PixelFormat::new(
        SampleLayout::new(SampleType::U32, ChannelOrder::Rgb),
        ColorSpace::untagged(3, AlphaMode::None),
    )
    .unwrap();
    let u_bgr_u32 = PixelFormat::new(
        SampleLayout::new(SampleType::U32, ChannelOrder::Bgr),
        ColorSpace::untagged(3, AlphaMode::None),
    )
    .unwrap();
    let buf_u32 = PixelBuf::new(1, 1, u_rgb_u32).unwrap();
    assert_eq!(
        *buf_u32
            .convert_to(&u_bgr_u32, &ConvertPolicy::lossless())
            .unwrap_err()
            .error(),
        ConvertError::UnsupportedRoute
    );

    // 4. Incompatible Untagged channel family (RGB8 -> Generic(3)) -> UnsupportedRoute.
    let u_generic3 = PixelFormat::new(
        SampleLayout::new(SampleType::U8, ChannelOrder::Generic(3)),
        ColorSpace::untagged(3, AlphaMode::None),
    )
    .unwrap();
    assert_eq!(
        *buf8
            .convert_to(&u_generic3, &ConvertPolicy::lossless())
            .unwrap_err()
            .error(),
        ConvertError::UnsupportedRoute
    );
}

#[test]
fn adapt_to_layouts_caller_order_lossy_bit_ranking_and_untagged_error_priority() {
    use zenpixels::ChannelOrder;
    use zenpixels_convert::PixelPlan;

    let lossless = ConvertPolicy::lossless();
    let codec_fit = ConvertPolicy::codec_fit();
    let rgb = PixelBuf::from_bytes(vec![10, 20, 30], 1, 1, formats::RGB8_SRGB.clone()).unwrap();

    // P1-1: caller order wins among lossless layout candidates (matches zencodec::OutputRequest::Layouts).
    let bgra16 = SampleLayout::new(SampleType::U16, ChannelOrder::Bgra);
    let out1 = PixelPlan::adapt_layouts(
        rgb.as_view(),
        &[SampleLayout::BGRA8, SampleLayout::BGR8],
        &lossless,
    )
    .unwrap();
    assert_eq!(out1.format().layout(), SampleLayout::BGRA8);

    let out2 = rgb
        .adapt_to_layouts(&[SampleLayout::BGRA8, SampleLayout::RGB8], &lossless)
        .unwrap();
    assert_eq!(out2.format().layout(), SampleLayout::BGRA8);

    let out3 = rgb
        .adapt_to_layouts(&[bgra16, SampleLayout::BGRA8], &lossless)
        .unwrap();
    assert_eq!(out3.format().layout(), bgra16);

    // N2: lossy depth-reduction tie-break prefers higher retained precision (BGRA16 > BGRA8 for F32).
    let f32_srgb = PixelFormat::new(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA).unwrap();
    let f32_buf = PixelBuf::new(2, 1, f32_srgb).unwrap();
    let bgra16_srgb = PixelFormat::new(bgra16, ColorSpace::SRGB_ALPHA).unwrap();
    let a = PixelPlan::adapt(
        f32_buf.as_view(),
        &[formats::BGRA8_SRGB.clone(), bgra16_srgb.clone()],
        &codec_fit,
    )
    .unwrap();
    let b = PixelPlan::adapt(
        f32_buf.as_view(),
        &[bgra16_srgb.clone(), formats::BGRA8_SRGB.clone()],
        &codec_fit,
    )
    .unwrap();
    assert_eq!(a.format(), &bgra16_srgb);
    assert_eq!(b.format(), &bgra16_srgb);

    // N3: one stray Untagged candidate must not mask AlphaLossForbidden on a tagged source.
    let rgba =
        PixelBuf::from_bytes(vec![10, 20, 30, 128], 1, 1, formats::RGBA8_SRGB.clone()).unwrap();
    let u_rgb =
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None)).unwrap();
    let err = rgba
        .adapt_to(&[formats::RGB8_SRGB.clone(), u_rgb], &lossless)
        .unwrap_err();
    assert_eq!(*err.error(), ConvertError::AlphaLossForbidden);
}
