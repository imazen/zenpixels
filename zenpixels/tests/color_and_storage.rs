//! Core 0.5 tests covering algebraic `ColorSpace`, `PixelFormat` validation,
//! `Primaries::gamut_matrix_to`, `Cicp`, `BitPacking` (P010 / U10_LSB / RGB565 / RGB10A2),
//! `PixelView<'a>` chained lifetimes, `SampleClaims` invalidation, `BandedBuf`,
//! `PlanarBuf`, and `ImageBuf`.

use zenpixels::{
    AlphaMode, BandSizing, BitPacking, ChannelOrder, Cicp, CicpError, ColorError, ColorSpace,
    DiffuseWhite, FloatClaims, GainMapMetadata, HlgMode, HlgRendering, HlgRenderingParams,
    ImageBuf, InteropTarget, Nits, PixelBuf, PixelFormat, PixelRect, PixelSink, PixelSource,
    PlanarBuf, PlaneFormat, PlaneRole, Primaries, RowAlign, SampleClaims, SampleLayout, SampleType,
    SignalRange, Transfer,
};

#[test]
fn algebraic_color_space_and_spec_validation() {
    assert!(PixelFormat::RGB8_SRGB.validate().is_ok());
    assert!(PixelFormat::RGBA8_SRGB.validate().is_ok());
    assert!(PixelFormat::RGBX8_SRGB.validate().is_ok());
    assert!(PixelFormat::OKLAB_F32.validate().is_ok());
    assert!(PixelFormat::OKLABA_F32.validate().is_ok());
    assert!(PixelFormat::RGB16_BT2100_PQ.validate().is_ok());
    assert!(PixelFormat::RGB16_BT2100_HLG_1000.validate().is_ok());

    // Alpha / layout slot mismatch rejected.
    let bad_alpha = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB_ALPHA);
    assert_eq!(
        *bad_alpha.unwrap_err().error(),
        ColorError::AlphaLayoutMismatch
    );

    let bad_padding = PixelFormat::new(SampleLayout::RGBX8, ColorSpace::SRGB_ALPHA);
    assert_eq!(
        *bad_padding.unwrap_err().error(),
        ColorError::AlphaLayoutMismatch
    );

    // Narrow range requires integer samples.
    let bad_narrow = PixelFormat::RGBF32_LINEAR.with_range(SignalRange::Narrow);
    assert_eq!(
        *bad_narrow.unwrap_err().error(),
        ColorError::NarrowRangeRequiresInteger
    );

    // HLG Display requires full-range BT.2020.
    let bad_hlg = PixelFormat::RGB16_BT2100_HLG_1000.with_primaries(Primaries::Bt709);
    assert_eq!(
        *bad_hlg.unwrap_err().error(),
        ColorError::HlgDisplayRequiresBt2020Full
    );

    // Oklab requires F32 + Oklab channel order.
    let bad_oklab = PixelFormat::new(SampleLayout::RGBF32, ColorSpace::OKLAB);
    assert_eq!(
        *bad_oklab.unwrap_err().error(),
        ColorError::ColorLayoutMismatch
    );
}

#[test]
fn primaries_gamut_matrices_roundtrip_accurately() {
    let all = [
        Primaries::Bt709,
        Primaries::DisplayP3,
        Primaries::Bt2020,
        Primaries::AdobeRgb,
    ];
    for &a in &all {
        for &b in &all {
            let m_ab = a.gamut_matrix_to(b).unwrap();
            let m_ba = b.gamut_matrix_to(a).unwrap();
            let sample = [0.73f32, 0.41, 0.19];
            let mid = [
                m_ab[0][0] * sample[0] + m_ab[0][1] * sample[1] + m_ab[0][2] * sample[2],
                m_ab[1][0] * sample[0] + m_ab[1][1] * sample[1] + m_ab[1][2] * sample[2],
                m_ab[2][0] * sample[0] + m_ab[2][1] * sample[1] + m_ab[2][2] * sample[2],
            ];
            let back = [
                m_ba[0][0] * mid[0] + m_ba[0][1] * mid[1] + m_ba[0][2] * mid[2],
                m_ba[1][0] * mid[0] + m_ba[1][1] * mid[1] + m_ba[1][2] * mid[2],
                m_ba[2][0] * mid[0] + m_ba[2][1] * mid[1] + m_ba[2][2] * mid[2],
            ];
            for c in 0..3 {
                assert!(
                    (back[c] - sample[c]).abs() < 1e-5,
                    "{a:?}->{b:?}->{a:?} ch {c}: {} vs {}",
                    back[c],
                    sample[c]
                );
            }
            // D65 white [1, 1, 1] stays [1, 1, 1] across every gamut matrix.
            for row in m_ab {
                let sum = row[0] + row[1] + row[2];
                assert!((sum - 1.0).abs() < 1e-5, "{a:?}->{b:?} white row sum {sum}");
            }
        }
        assert!(a.gamut_matrix_to(Primaries::Unknown).is_none());
    }
}

#[test]
fn cicp_maps_rgb_and_refuses_ycbcr_matrix() {
    let cs = Cicp::SRGB.to_color_space(AlphaMode::None).unwrap();
    assert_eq!(cs, ColorSpace::SRGB);
    assert_eq!(cs.to_cicp_lossy(), Some(Cicp::SRGB));

    let pq = Cicp::BT2100_PQ_RGB.to_color_space(AlphaMode::None).unwrap();
    assert_eq!(pq, ColorSpace::BT2100_PQ);

    let hlg = Cicp::BT2100_HLG_RGB
        .to_color_space(AlphaMode::None)
        .unwrap();
    assert_eq!(hlg, ColorSpace::BT2100_HLG_SCENE);

    // Non-identity matrix_coefficients (MC=9, BT.2020 YCbCr) cannot become RGB directly!
    let ycbcr_cicp = Cicp::new(9, 16, 9, false);
    assert_eq!(
        *ycbcr_cicp
            .to_color_space(AlphaMode::None)
            .unwrap_err()
            .error(),
        CicpError::NonIdentityMatrix(9)
    );
}

#[test]
fn bit_packing_p010_u10_lsb_rgb565_and_rgb10a2() {
    // P010: 10-bit code in MSBs of u16
    assert_eq!(BitPacking::P010.max_code(SampleType::U16, 0), 1023);
    let packed = BitPacking::P010.pack_code(SampleType::U16, 0, 512);
    assert_eq!(packed, 512 << 6);
    assert_eq!(
        BitPacking::P010.extract_code(SampleType::U16, 0, packed),
        512
    );

    // 10-bit LSB (AVIF/HEVC)
    let lsb = BitPacking::U10_LSB.pack_code(SampleType::U16, 0, 1023);
    assert_eq!(lsb, 1023);
    assert_eq!(
        BitPacking::U10_LSB.extract_code(SampleType::U16, 0, lsb),
        1023
    );

    // RGB565 packed u16
    let mut word565 = 0u32;
    word565 |= BitPacking::RGB565.pack_code(SampleType::U16, 0, 31); // R=31
    word565 |= BitPacking::RGB565.pack_code(SampleType::U16, 1, 42); // G=42
    word565 |= BitPacking::RGB565.pack_code(SampleType::U16, 2, 17); // B=17
    assert_eq!(
        BitPacking::RGB565.extract_code(SampleType::U16, 0, word565),
        31
    );
    assert_eq!(
        BitPacking::RGB565.extract_code(SampleType::U16, 1, word565),
        42
    );
    assert_eq!(
        BitPacking::RGB565.extract_code(SampleType::U16, 2, word565),
        17
    );

    // RGB10A2 packed u32
    let mut word10 = 0u32;
    word10 |= BitPacking::RGB10A2.pack_code(SampleType::U32, 0, 700);
    word10 |= BitPacking::RGB10A2.pack_code(SampleType::U32, 1, 512);
    word10 |= BitPacking::RGB10A2.pack_code(SampleType::U32, 2, 1023);
    word10 |= BitPacking::RGB10A2.pack_code(SampleType::U32, 3, 3);
    assert_eq!(
        BitPacking::RGB10A2.extract_code(SampleType::U32, 0, word10),
        700
    );
    assert_eq!(
        BitPacking::RGB10A2.extract_code(SampleType::U32, 1, word10),
        512
    );
    assert_eq!(
        BitPacking::RGB10A2.extract_code(SampleType::U32, 2, word10),
        1023
    );
    assert_eq!(
        BitPacking::RGB10A2.extract_code(SampleType::U32, 3, word10),
        3
    );

    // SampleLayout with RGB565 validates cleanly as 2 bytes per pixel!
    assert_eq!(SampleLayout::RGB565.bytes_per_pixel(), 2);
    assert!(SampleLayout::RGB565.validate().is_ok());
    assert_eq!(SampleLayout::RGB10A2.bytes_per_pixel(), 4);
    assert!(SampleLayout::RGB10A2.validate().is_ok());
}

#[test]
fn view_chained_lifetimes_and_sample_claims_invalidation() {
    let mut buf = PixelBuf::new(8, 6, PixelFormat::RGBF32_LINEAR).unwrap();
    // Newly zeroed F32 buffer automatically carries UNIT_INTERVAL + FINITE + NON_NEGATIVE claims!
    assert!(buf.attached_claims().float.is_finite());
    assert!(buf.attached_claims().float.is_unit_interval());
    assert!(buf.attached_claims().all_grayscale);

    // Taking mutable view MUST invalidate cached SampleClaims.
    {
        let mut mv = buf.as_view_mut();
        mv.row_as_mut::<f32>(3).unwrap()[6] = 1.75; // pixel (2, 3) R channel
    }
    assert_eq!(buf.attached_claims(), SampleClaims::NONE);

    // Chained crop/sub_rows return slices tied to `'a` (not temporary view!).
    let row_slice: &[u8] = buf
        .as_view()
        .sub_rows(2, 3)
        .unwrap()
        .crop(PixelRect::new(2, 1, 3, 2))
        .unwrap()
        .row(0);
    let floats: &[f32] = bytemuck::cast_slice(row_slice);
    assert_eq!(floats[0], 1.75);

    // Re-measuring float claims detects >1.0 HDR values accurately.
    let measured = buf.as_view().measure_float_claims();
    assert!(measured.is_finite());
    assert!(measured.contains(FloatClaims::NON_NEGATIVE));
    assert!(!measured.is_unit_interval());
}

#[test]
fn banded_buf_planar_buf_and_dual_layer_hdr() {
    // PixelBuf::new_banded with tiny 64-byte band cap forces multiple bands and shares PixelSource/PixelSink.
    let mut banded =
        PixelBuf::new_banded(8, 10, PixelFormat::RGBA8_SRGB, BandSizing::MaxBandBytes(64)).unwrap();
    assert!(banded.band_count() >= 5);
    assert_eq!(banded.source_width(), 8);
    assert_eq!(banded.source_height(), 10);
    banded.sink_row_mut(7).unwrap()[0..4].copy_from_slice(&[11, 22, 33, 255]);
    assert_eq!(&banded.source_row(7)[0..4], &[11, 22, 33, 255]);

    // PlanarBuf P010 (Y 10-bit MSB + semi-planar CbCr 4:2:0 10-bit MSB)
    let p010 = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U16)
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
            .try_with_packing(BitPacking::P010)
            .unwrap()
            .with_subsampling(2, 2),
    ];
    let mut planar = PlanarBuf::new_zeroed(16, 12, &p010, RowAlign::Tight).unwrap();
    assert_eq!(planar.planes()[0].width(), 16);
    assert_eq!(planar.planes()[0].height(), 12);
    assert_eq!(planar.planes()[1].width(), 8);
    assert_eq!(planar.planes()[1].height(), 6);

    let y_val = BitPacking::P010.pack_code(SampleType::U16, 0, 940) as u16;
    planar.as_view_mut().planes_mut()[0].row_mut(2)[6..8].copy_from_slice(&y_val.to_ne_bytes());
    assert_eq!(
        planar.planes()[0]
            .as_view()
            .as_code_plane(0)
            .unwrap()
            .code(3, 2),
        Some(940)
    );

    // ImageBuf (ISO 21496-1 / UltraHDR)
    let base = PixelBuf::new(16, 16, PixelFormat::RGB8_SRGB).unwrap();
    let gain = PixelBuf::new(
        8,
        8,
        PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .unwrap(),
    )
    .unwrap();
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.3).unwrap();
    let dual = ImageBuf::with_gain_map(base, gain, meta, None).unwrap();
    assert_eq!(dual.primary().width(), 16);
    assert_eq!(dual.groups()[0].signal().width(), 8);
    assert!(
        (dual
            .gain_map()
            .unwrap()
            .metadata()
            .alternate_hdr_headroom()
            .to_f64()
            - 2.3)
            .abs()
            < 1e-4
    );

    // InteropTarget checks
    assert!(PixelFormat::RGB8_SRGB.supports_interop(InteropTarget::DynamicImage));
    assert!(!PixelFormat::GRAYF32_LINEAR.supports_interop(InteropTarget::DynamicImage));
    assert!(PixelFormat::GRAYF32_LINEAR.supports_interop(InteropTarget::ImageBuffer));
    assert!(
        !PixelFormat::new(SampleLayout::RGB565, ColorSpace::SRGB)
            .unwrap()
            .supports_interop(InteropTarget::Imgref)
    );

    // DiffuseWhite + HlgRendering invariants
    assert_eq!(DiffuseWhite::default(), DiffuseWhite::BT2408);
    let hlg_disp = HlgRendering::new(HlgRenderingParams::new(
        Nits::new_positive(2000.0).unwrap(),
        0.01,
        1.32,
    ))
    .unwrap();
    let cs = ColorSpace::BT2100_HLG_SCENE.with_transfer(Transfer::Hlg(HlgMode::Display(hlg_disp)));
    assert!(cs.is_hdr());
    assert_eq!(cs.to_cicp_lossy().unwrap().transfer_characteristics, 18);
    assert_eq!(ChannelOrder::Rgb.channels(), 3);
}

#[test]
fn descriptors_check_local_invariants_in_const_context() {
    use zenpixels::LayoutError;

    const ZERO_CHANNELS: Result<SampleLayout, LayoutError> =
        SampleLayout::try_new(SampleType::U8, ChannelOrder::Generic(0));
    const BAD_PACKING: Result<SampleLayout, LayoutError> =
        SampleLayout::RGB8.try_with_packing(BitPacking::P010);
    const RGB_U10: SampleLayout = match SampleLayout::RGB16.try_with_packing(BitPacking::U10_LSB) {
        Ok(layout) => layout,
        Err(_) => panic!("U16 accepts 10-bit packing"),
    };
    const VALID: PixelFormat = PixelFormat::new_const(RGB_U10, ColorSpace::SRGB);

    assert_eq!(ZERO_CHANNELS, Err(LayoutError::InvalidChannelCount));
    assert!(BAD_PACKING.is_err());
    assert!(
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U8)
            .try_with_packing(BitPacking::P010)
            .is_err()
    );
    #[cfg(panic = "unwind")]
    assert!(
        std::panic::catch_unwind(|| PixelFormat::new_const(
            SampleLayout::RGBX8,
            ColorSpace::SRGB_ALPHA
        ))
        .is_err()
    );
    assert_eq!(
        *PixelFormat::new(SampleLayout::RGBX8, ColorSpace::SRGB_ALPHA)
            .unwrap_err()
            .error(),
        ColorError::AlphaLayoutMismatch
    );
    assert_eq!(VALID.layout(), RGB_U10);
    assert_eq!(
        *PixelFormat::RGB8_SRGB
            .with_alpha(AlphaMode::Straight)
            .unwrap_err()
            .error(),
        ColorError::AlphaLayoutMismatch
    );
}

#[test]
fn origin_from_optional_tags_preserves_presence_and_bytes() {
    use std::sync::Arc;
    use zenpixels::{ColorOrigin, OriginKind};

    let bytes: Arc<[u8]> = Arc::from(&b"incomplete ICC"[..]);
    let cicp = Cicp::new(255, 255, 255, false);
    assert_eq!(ColorOrigin::from_icc_cicp(None, None), None);

    let icc_only = ColorOrigin::from_icc_cicp(Some(bytes.clone()), None).unwrap();
    assert_eq!(icc_only, ColorOrigin::from_icc(bytes.clone()));
    assert!(Arc::ptr_eq(icc_only.icc().unwrap(), &bytes));
    assert_eq!(icc_only.kind(), OriginKind::Icc);

    let cicp_only = ColorOrigin::from_icc_cicp(None, Some(cicp)).unwrap();
    assert_eq!(cicp_only, ColorOrigin::from_cicp(cicp));
    assert_eq!(cicp_only.kind(), OriginKind::Cicp);

    let both = ColorOrigin::from_icc_cicp(Some(bytes.clone()), Some(cicp)).unwrap();
    assert_eq!(both, ColorOrigin::from_icc_and_cicp(bytes.clone(), cicp));
    assert_eq!(both.kind(), OriginKind::IccAndCicp);
    assert!(Arc::ptr_eq(both.icc().unwrap(), &bytes));
    assert_eq!(both.cicp(), Some(cicp));

    let empty: Arc<[u8]> = Arc::from([]);
    let empty_origin = ColorOrigin::from_icc_cicp(Some(empty), None).unwrap();
    assert!(empty_origin.icc().unwrap().is_empty());
    assert_eq!(empty_origin.kind(), OriginKind::Icc);
    assert_eq!(ColorOrigin::gama_chrm().kind(), OriginKind::GamaChrm);
}
