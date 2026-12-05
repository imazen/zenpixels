//! Integration tests for PixelFormat/FormatCow, lossless H.273 CICP,
//! ICC structural validation, ClliCodes, Orientation on buffers/views/bands/planar,
//! sound Opaque construction/new_zeroed/retag, recovery constructors, and zero-copy planar APIs.

use std::sync::Arc;
use zenpixels::{
    AlphaMode, BandedBuf, BitPacking, BufFill, BufferError, ChannelOrder, Chromaticity, Cicp,
    ClliCodes, ColorError, ColorOrigin, ColorSpace, ContentLightLevel, DiffuseWhite,
    GainMapChannels, GainMapColorSpace, GainMapComponent, GainMapMetadata, Gamma, HdrMetadata,
    IccValidationError, ImageBuf, ImageView, Nits, Orientation, PixelBuf, PixelCow, PixelFormat,
    PixelRect, PixelSink, PixelSource, PixelView, PlanarBuf, PlanarView, PlaneBuf, PlaneFormat,
    PlaneRole, PlaneView, PlaneViewMut, Primaries, RenderingIntent, RowAlign, SampleLayout,
    SampleType, SignalRange, SignedFraction, Transfer, UnsignedFraction, WhitePoint,
    validate_icc_structure,
};

fn minimal_valid_icc(class: &[u8; 4]) -> Vec<u8> {
    let mut icc = vec![0u8; 132];
    icc[0..4].copy_from_slice(&132u32.to_be_bytes());
    icc[12..16].copy_from_slice(class);
    icc[16..20].copy_from_slice(b"RGB ");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[36..40].copy_from_slice(b"acsp");
    icc[128..132].copy_from_slice(&0u32.to_be_bytes()); // tag_count = 0
    icc
}

fn sample_gm_meta() -> GainMapMetadata {
    let comp = GainMapComponent::new(
        SignedFraction::try_new(0, 1).unwrap(),
        SignedFraction::try_new(2, 1).unwrap(),
        UnsignedFraction::try_new(1, 1).unwrap(),
        SignedFraction::try_new(1, 64).unwrap(),
        SignedFraction::try_new(1, 64).unwrap(),
    )
    .unwrap();
    GainMapMetadata::new(
        GainMapChannels::Shared(comp),
        UnsignedFraction::try_new(0, 1).unwrap(),
        UnsignedFraction::try_new(2, 1).unwrap(),
        GainMapColorSpace::Base,
    )
    .unwrap()
}

#[test]
fn pixelformat_static_slices_and_luminance_niches() {
    // 1. Static slice promotion via `const` and inline `const { ... }` on PixelFormat.
    const PROMOTED: &[PixelFormat] = &[PixelFormat::RGB8_SRGB, PixelFormat::RGBA8_SRGB];
    let promoted_in_fn: &'static [PixelFormat] = const {
        &[
            PixelFormat::RGB8_SRGB,
            PixelFormat::RGBA8_SRGB,
            PixelFormat::RGB16_BT2100_PQ,
        ]
    };
    assert_eq!(PROMOTED.len(), 2);
    assert_eq!(promoted_in_fn[0], PixelFormat::RGB8_SRGB);
    assert_eq!(promoted_in_fn[2], PixelFormat::RGB16_BT2100_PQ);

    // NonZeroU32 niches keep Option<DiffuseWhite>, Option<Nits>, Option<Gamma> at 4 bytes!
    assert_eq!(core::mem::size_of::<Option<DiffuseWhite>>(), 4);
    assert_eq!(core::mem::size_of::<Option<Nits>>(), 4);
    assert_eq!(core::mem::size_of::<Option<Gamma>>(), 4);
}

#[test]
fn speccow_zero_arc_bumps_across_views_crops_and_mut_views() {
    let profile: Arc<[u8]> = Arc::from(minimal_valid_icc(b"mntr"));
    let icc_spec = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::Icc {
            profile: Arc::clone(&profile),
            color_channels: 3,
            alpha: AlphaMode::None,
            intent: RenderingIntent::Perceptual,
        },
    )
    .unwrap();
    assert_eq!(Arc::strong_count(&profile), 2);

    let mut buf = PixelBuf::new(8, 8, icc_spec).unwrap();
    // `icc_spec` moved into `buf`; strong count stays 2 (`profile` + `buf.spec`).
    assert_eq!(Arc::strong_count(&profile), 2);

    {
        let view = buf.as_view();
        assert_eq!(Arc::strong_count(&profile), 2);
        let cropped = view.crop(PixelRect::new(1, 1, 4, 4)).unwrap();
        assert_eq!(Arc::strong_count(&profile), 2);
        let strip = cropped.sub_rows(1, 2).unwrap();
        assert_eq!(Arc::strong_count(&profile), 2);
        let cow = PixelCow::Borrowed(strip);
        let cow_view = cow.as_view();
        assert_eq!(Arc::strong_count(&profile), 2);
        assert_eq!(cow_view.height(), 2);
    }

    {
        let mut mv = buf.try_cow_view_mut().unwrap();
        assert_eq!(Arc::strong_count(&profile), 2);
        let sub = mv.crop_mut(PixelRect::new(0, 0, 4, 4)).unwrap();
        assert_eq!(Arc::strong_count(&profile), 2);
        let imm = sub.as_view();
        assert_eq!(Arc::strong_count(&profile), 2);
        assert_eq!(imm.width(), 4);
    }

    // Passing `&PixelFormat` to `PixelView::new` ALSO avoids any Arc bump!
    let raw = [0u8; 4 * 4 * 3];
    let borrowed = PixelView::new(&raw, 4, 4, 12, buf.format()).unwrap();
    assert_eq!(Arc::strong_count(&profile), 2);
    assert_eq!(borrowed.width(), 4);
}

#[test]
fn lossless_h273_cicp_all_primaries_transfers_projective_and_clli() {
    // All 11 ITU-T H.273 Table 2 colour_primaries codes round-trip 100% losslessly.
    for cp in [1u8, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22] {
        let p = Primaries::from_cicp(cp).expect("supported CP");
        assert_eq!(p.to_cicp(), Some(cp), "CP {cp} must round-trip losslessly");
        let mat = p.rgb_to_xyz_f64().expect("valid RGB->XYZ matrix");
        // Every row sum of RGB->XYZ must equal white XYZ (with Y_w == 1.0)!
        let sum_y = mat[1][0] + mat[1][1] + mat[1][2];
        assert!(
            (sum_y - 1.0).abs() < 1e-4,
            "CP {cp}: Y row sum {sum_y} should be 1.0"
        );
    }
    assert_eq!(Primaries::from_cicp(2), None);
    assert_eq!(
        Primaries::Bt470M.white_point(),
        Some((Chromaticity::C.x(), Chromaticity::C.y()))
    );
    assert_eq!(
        WhitePoint::C.xy(),
        (Chromaticity::C.x(), Chromaticity::C.y())
    );
    assert!(Primaries::Bt601.same_chromaticity(Primaries::Smpte240M));
    assert!(!Primaries::Bt709.same_chromaticity(Primaries::Bt601));

    // CIE 1931 XYZ (CP=10) has r_y == 0 and b_y == 0; projective solver produces identity matrix!
    let xyz_mat = Primaries::Xyz.rgb_to_xyz_f64().unwrap();
    for (i, row) in xyz_mat.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((val - want).abs() < 1e-6);
        }
    }

    // All 16 ITU-T H.273 Table 3 transfer_characteristics codes round-trip 100% losslessly.
    for tc in [1u8, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] {
        let t = Transfer::from_cicp(tc).expect("supported TC");
        assert_eq!(t.to_cicp(), Some(tc), "TC {tc} must round-trip losslessly");
    }
    assert!(Transfer::Bt709.same_curve(Transfer::Bt601));
    assert!(Transfer::Bt709.same_curve(Transfer::Bt2020_10bit));
    assert!(Transfer::Bt709.same_curve(Transfer::Bt2020_12bit));
    assert!(!Transfer::Bt709.same_curve(Transfer::Bt1361));

    // ColorSpace -> Cicp round-trip preserves exact codes (CP=6/TC=6 stays 6/6, not 1/1).
    let cicp_601 = Cicp::new(6, 6, 0, true);
    let cs_601 = ColorSpace::Rgb {
        primaries: Primaries::from_cicp(cicp_601.color_primaries).unwrap(),
        transfer: Transfer::from_cicp(cicp_601.transfer_characteristics).unwrap(),
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    };
    assert_eq!(cs_601.to_cicp_lossy(), Some(cicp_601));

    // ClliCodes lossless 0.0001-nit PNG cLLI wire carrier.
    let codes = ClliCodes::from_ten_thousandths(12_345_678, 2_502_500);
    let bytes = codes.to_be_bytes();
    let decoded = ClliCodes::from_be_bytes(bytes);
    assert_eq!(decoded, codes);
    assert!((decoded.max_cll_nits() - 1234.5678).abs() < 1e-6);
    assert!((decoded.max_fall_nits() - 250.25).abs() < 1e-6);
    let cll = decoded.semantic();
    assert_eq!(cll.max_content_light_level, 1235);
    assert_eq!(cll.max_frame_average_light_level, 250);

    // Checked `try_with_*` helpers detect no-op variants.
    assert!(
        PixelFormat::OKLAB_F32
            .try_with_primaries(Primaries::DisplayP3)
            .is_none()
    );
    assert!(
        PixelFormat::OKLAB_F32
            .try_with_transfer(Transfer::Srgb)
            .is_none()
    );
    assert!(
        PixelFormat::OKLAB_F32
            .try_with_range(SignalRange::Narrow)
            .is_none()
    );
    assert!(
        PixelFormat::OKLAB_F32
            .try_with_diffuse_white(DiffuseWhite::BT2408)
            .is_none()
    );
    assert!(
        PixelFormat::RGB8_SRGB
            .try_with_primaries(Primaries::DisplayP3)
            .is_some()
    );
    assert!(
        PixelFormat::GRAY8_SRGB
            .try_with_transfer(Transfer::Linear)
            .is_some()
    );
}

#[test]
fn icc_structural_validation_wired_into_imagespec() {
    // Truncated (<132B) rejected.
    assert_eq!(
        validate_icc_structure(&[0u8; 128]),
        Err(IccValidationError::TooShort)
    );
    // Bad magic rejected.
    let mut bad_magic = minimal_valid_icc(b"mntr");
    bad_magic[36..40].copy_from_slice(b"nope");
    assert_eq!(
        validate_icc_structure(&bad_magic),
        Err(IccValidationError::MissingSignature)
    );
    // Bad profile class rejected.
    let bad_class = minimal_valid_icc(b"xxxx");
    assert_eq!(
        validate_icc_structure(&bad_class),
        Err(IccValidationError::UnsupportedProfileClass)
    );
    // Declared size > bytes length rejected.
    let mut trunc = minimal_valid_icc(b"mntr");
    trunc[0..4].copy_from_slice(&512u32.to_be_bytes());
    assert_eq!(
        validate_icc_structure(&trunc),
        Err(IccValidationError::InvalidDeclaredSize)
    );
    // Tag span out of bounds rejected.
    let mut oob_tag = vec![0u8; 144];
    oob_tag[0..4].copy_from_slice(&144u32.to_be_bytes());
    oob_tag[12..16].copy_from_slice(b"mntr");
    oob_tag[36..40].copy_from_slice(b"acsp");
    oob_tag[128..132].copy_from_slice(&1u32.to_be_bytes()); // 1 tag
    oob_tag[132..136].copy_from_slice(b"desc");
    oob_tag[136..140].copy_from_slice(&140u32.to_be_bytes()); // offset 140
    oob_tag[140..144].copy_from_slice(&32u32.to_be_bytes()); // size 32 -> 172 > 144!
    assert_eq!(
        validate_icc_structure(&oob_tag),
        Err(IccValidationError::TagSpanOutOfBounds)
    );
    let bad_spec = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::Icc {
            profile: Arc::from(oob_tag),
            color_channels: 3,
            alpha: AlphaMode::None,
            intent: RenderingIntent::Perceptual,
        },
    );
    assert_eq!(
        *bad_spec.unwrap_err().error(),
        ColorError::InvalidIccProfile
    );

    // Valid profile passes.
    let ok_spec = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::Icc {
            profile: Arc::from(minimal_valid_icc(b"mntr")),
            color_channels: 3,
            alpha: AlphaMode::None,
            intent: RenderingIntent::Perceptual,
        },
    )
    .unwrap();
    assert!(ok_spec.validate().is_ok());
}

#[test]
fn active_icc_constructor_preserves_profile_alpha_and_intent() {
    for (sig, channels, layout, alpha) in [
        (b"RGB ", 3, SampleLayout::RGBA8, AlphaMode::Straight),
        (b"GRAY", 1, SampleLayout::GRAY8, AlphaMode::None),
        (b"CMYK", 4, SampleLayout::CMYK8, AlphaMode::None),
        (b"CMYK", 4, SampleLayout::CMYK8_INVERTED, AlphaMode::None),
    ] {
        let mut bytes = minimal_valid_icc(b"mntr");
        bytes[16..20].copy_from_slice(sig);
        let profile: Arc<[u8]> = Arc::from(bytes);
        let intent = RenderingIntent::RelativeColorimetric;
        let color = ColorSpace::from_icc(Arc::clone(&profile), alpha, intent).unwrap();
        let ColorSpace::Icc {
            profile: active,
            color_channels,
            alpha: actual_alpha,
            intent: actual_intent,
        } = &color
        else {
            panic!("expected authoritative ICC color");
        };
        assert!(Arc::ptr_eq(&profile, active));
        assert_eq!(*color_channels, channels);
        assert_eq!(*actual_alpha, alpha);
        assert_eq!(*actual_intent, intent);
        assert_eq!(PixelFormat::new(layout, color).unwrap().layout(), layout);
    }

    let mut unknown = minimal_valid_icc(b"mntr");
    unknown[16..20].copy_from_slice(b"bad!");
    for bytes in [unknown, minimal_valid_icc(b"link"), vec![0; 128]] {
        let error = ColorSpace::from_icc(
            Arc::from(bytes),
            AlphaMode::None,
            RenderingIntent::Perceptual,
        )
        .unwrap_err();
        assert_eq!(*error.error(), ColorError::InvalidIccProfile);
    }
}

#[test]
fn opaque_construction_white_fill_new_zeroed_retag_and_recovery() {
    // 1. `new` black-fills and sets Opaque alpha to MAX.
    let op_rgba8 = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let black = PixelBuf::new(2, 2, op_rgba8.clone()).unwrap();
    assert!(black.attached_claims().all_opaque);
    assert_eq!(black.as_view().row(0), &[0, 0, 0, 255, 0, 0, 0, 255]);

    // 2. `new_signal_white` fills reference signal white across Full, Narrow, Bitfields, Oklab, Xyz, CMYK.
    let white_rgba8 = PixelBuf::new_signal_white(2, 1, op_rgba8.clone()).unwrap();
    assert!(white_rgba8.attached_claims().all_opaque);
    assert_eq!(
        white_rgba8.as_view().row(0),
        &[255, 255, 255, 255, 255, 255, 255, 255]
    );

    let narrow_rgb8 = PixelFormat::RGB8_SRGB
        .with_range(SignalRange::Narrow)
        .unwrap();
    let white_narrow = PixelBuf::new_signal_white(2, 1, narrow_rgb8).unwrap();
    assert_eq!(
        white_narrow.as_view().row(0),
        &[235, 235, 235, 235, 235, 235]
    );

    let rgb10a2_spec = PixelFormat::new(
        SampleLayout::RGB10A2,
        ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let white_10a2 = PixelBuf::new_signal_white(1, 1, rgb10a2_spec.clone()).unwrap();
    let w10 = u32::from_ne_bytes(white_10a2.as_view().row(0).try_into().unwrap());
    assert_eq!(w10, 0xFFFF_FFFF);

    let white_oklab = PixelBuf::new_signal_white(1, 1, PixelFormat::OKLABA_F32).unwrap();
    let ok_px: &[f32] = white_oklab.as_view().row_as(0).unwrap();
    assert_eq!(ok_px, &[1.0, 0.0, 0.0, 1.0]);

    let white_cmyk = PixelBuf::new_signal_white(1, 1, PixelFormat::cmyk8(None).unwrap()).unwrap();
    assert_eq!(white_cmyk.as_view().row(0), &[0, 0, 0, 0]);

    // 3. `new_raw_zeroed` refuses `AlphaMode::Opaque` on alpha-bearing layouts, accepts `Undefined`.
    assert_eq!(
        *PixelBuf::new_raw_zeroed(4, 4, op_rgba8.clone())
            .unwrap_err()
            .error(),
        BufferError::UnverifiedOpaqueAlpha
    );
    assert_eq!(
        *PixelBuf::new_raw_zeroed(4, 4, rgb10a2_spec)
            .unwrap_err()
            .error(),
        BufferError::UnverifiedOpaqueAlpha
    );

    let straight_rgba8 = PixelFormat::RGBA8_SRGB;
    let mut fast = PixelBuf::new_raw_zeroed(2, 1, straight_rgba8).unwrap();
    assert_eq!(fast.as_view().row(0), &[0, 0, 0, 0, 0, 0, 0, 0]);

    // Filling with alpha != 255 fails `into_opaque_verified`.
    fast.as_view_mut()
        .row_mut(0)
        .copy_from_slice(&[10, 20, 30, 255, 40, 50, 60, 254]);
    let fast_clone = fast.clone();
    assert_eq!(
        *fast_clone.into_opaque_verified().unwrap_err().error(),
        BufferError::UnverifiedOpaqueAlpha
    );

    // `into_opaque_filled` repairs alpha to 255 and retags as Opaque.
    let filled = fast.clone().into_opaque_filled().unwrap();
    assert_eq!(filled.format().color().alpha(), AlphaMode::Opaque);
    assert!(filled.attached_claims().all_opaque);
    assert_eq!(filled.as_view().row(0), &[10, 20, 30, 255, 40, 50, 60, 255]);

    // Fixing alpha then calling `into_opaque_verified` succeeds zero-copy.
    fast.as_view_mut().row_mut(0)[7] = 255;
    let verified = fast.into_opaque_verified().unwrap();
    assert_eq!(verified.format().color().alpha(), AlphaMode::Opaque);
    assert!(verified.attached_claims().all_opaque);

    // `assume_opaque` retags in O(1) without scanning.
    let mut fast2 = PixelBuf::new_with_fill(
        2,
        1,
        PixelFormat::RGBA8_SRGB,
        RowAlign::Tight,
        BufFill::SignalWhite,
    )
    .unwrap();
    fast2 = fast2.assume_opaque().unwrap();
    assert_eq!(fast2.format().color().alpha(), AlphaMode::Opaque);
    assert!(fast2.attached_claims().all_opaque);

    // No-alpha layout rejects all three opaque retags.
    let rgb = PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB).unwrap();
    assert_eq!(
        *rgb.assume_opaque().unwrap_err().error(),
        BufferError::IncompatibleLayout
    );

    // 4. Recovery constructors return caller Vec untouched on error.
    let short_bytes = vec![7u8; 5];
    let ptr = short_bytes.as_ptr();
    let (err, recovered) =
        PixelBuf::from_bytes_recover(short_bytes, 4, 4, PixelFormat::RGB8_SRGB).unwrap_err();
    assert_eq!(*err.error(), BufferError::InsufficientData);
    assert_eq!(recovered.as_ptr(), ptr);

    let wrong_vec = vec![123u16; 12];
    let vptr = wrong_vec.as_ptr();
    let (err, recovered_v) =
        PixelBuf::from_typed_recover(wrong_vec, 2, 2, PixelFormat::RGB8_SRGB).unwrap_err();
    assert_eq!(*err.error(), BufferError::IncompatibleLayout);
    assert_eq!(recovered_v.as_ptr(), vptr);
}

#[test]
fn orientation_carriage_across_buffers_views_bands_planar_and_dual_layer() {
    let mut buf = PixelBuf::new(6, 4, PixelFormat::RGB8_SRGB)
        .unwrap()
        .with_orientation(Orientation::Rotate90);
    assert_eq!(buf.orientation(), Orientation::Rotate90);
    assert_eq!(buf.display_dimensions(), (4, 6));
    assert_eq!(buf.as_view().orientation(), Orientation::Rotate90);
    assert_eq!(buf.as_view().display_dimensions(), (4, 6));
    assert_eq!(
        buf.as_view()
            .crop(PixelRect::new(0, 0, 3, 2))
            .unwrap()
            .orientation(),
        Orientation::Rotate90
    );
    assert_eq!(buf.source_orientation(), Orientation::Rotate90);

    // PixelBufParts preserves orientation losslessly.
    let parts = buf.clone().into_parts();
    assert_eq!(parts.orientation, Orientation::Rotate90);
    let restored = PixelBuf::from_parts(parts).unwrap();
    assert_eq!(restored.orientation(), Orientation::Rotate90);

    // rotate_metadata composes in O(1).
    buf = buf.compose_orientation(Orientation::Rotate90);
    assert_eq!(buf.orientation(), Orientation::Rotate180);
    assert_eq!(buf.display_dimensions(), (6, 4));

    // BandedBuf propagates orientation to bands and back through into_buf.
    let banded = BandedBuf::from_buf(buf.clone(), zenpixels::BandSizing::MaxBandBytes(64)).unwrap();
    assert_eq!(banded.orientation(), Orientation::Rotate180);
    assert_eq!(
        banded.band_view(0).unwrap().orientation(),
        Orientation::Rotate180
    );
    let mut dst_band = BandedBuf::new(
        6,
        4,
        PixelFormat::RGB8_SRGB,
        zenpixels::BandSizing::MaxBandBytes(64),
    )
    .unwrap();
    dst_band.sink_set_orientation(Orientation::Rotate270);
    assert_eq!(dst_band.orientation(), Orientation::Rotate270);
    assert_eq!(
        dst_band.into_buf().unwrap().orientation(),
        Orientation::Rotate270
    );

    // ImageBuf orientation validation, inheritance, sync, and InvalidGainMapMetadata.
    let gm_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::Untagged {
            total_channels: 1,
            alpha: AlphaMode::None,
        },
    )
    .unwrap();
    let base_r90 = PixelBuf::new(4, 2, PixelFormat::RGB8_SRGB)
        .unwrap()
        .with_orientation(Orientation::Rotate90);
    let gm_id = PixelBuf::new(4, 2, gm_spec.clone()).unwrap();
    let meta = sample_gm_meta();

    // Misregistered layer orientations must fail!
    assert_eq!(
        *ImageBuf::with_gain_map(base_r90.clone(), gm_id.clone(), meta, None)
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    );

    // Matching layer orientations inherited by `ImageBuf::new` and synced on `rotate_metadata`.
    let gm_r90 = gm_id.clone().with_orientation(Orientation::Rotate90);
    let dual = ImageBuf::with_gain_map(base_r90.clone(), gm_r90.clone(), meta, None)
        .unwrap()
        .compose_orientation(Orientation::Rotate90);
    assert_eq!(dual.orientation(), Orientation::Rotate180);
    assert_eq!(dual.primary().orientation(), Orientation::Rotate180);
    assert_eq!(
        dual.groups()[0].raster().orientation(),
        Orientation::Rotate180
    );
    let dual_parts = dual.into_parts();
    let dual_rt = ImageBuf::from_parts(dual_parts.0, dual_parts.1).unwrap();
    assert_eq!(dual_rt.orientation(), Orientation::Rotate180);

    // Contradictory explicit orientation must fail via `from_parts`!
    let mut bad_parts = ImageBuf::with_gain_map(base_r90.clone(), gm_r90.clone(), meta, None)
        .unwrap()
        .into_parts();
    bad_parts.0 = bad_parts.0.with_orientation(Orientation::Rotate270);
    assert_eq!(
        *ImageBuf::from_parts(bad_parts.0, bad_parts.1)
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    );
    assert_eq!(
        *ImageView::with_gain_map(base_r90.as_view(), gm_id.as_view(), meta, None)
            .map(|image| image.with_orientation(Orientation::Rotate90))
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    );

    // Equal headrooms are rejected before invalid metadata can enter a carrier.
    let base = meta.base_hdr_headroom();
    assert!(meta.with_headrooms(base, base).is_none());
    assert!(GainMapMetadata::new(meta.channels(), base, base, meta.application_space()).is_none());
}

#[test]
fn planar_zero_copy_codec_apis_and_strict_role_validation() {
    // 1. Zero-copy typed sample plane construction + row_as + code_u32 + CodePlane bridge.
    let mut y_samples: Vec<u16> = vec![100, 200, 300, 400, 500, 600, 700, 800];
    let y_ptr = y_samples.as_ptr();
    let y_spec = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();

    {
        let mut pvm = PlaneViewMut::from_samples(&mut y_samples, 4, 2, y_spec).unwrap();
        assert_eq!(pvm.row_as::<u16>(0).unwrap(), &[100, 200, 300, 400]);
        pvm.row_as_mut::<u16>(1).unwrap()[0] = 512;
        let mut cp = pvm.into_code_plane_mut(0).unwrap();
        cp.set_code(3, 1, 1023).unwrap();
    }
    assert_eq!(y_samples[4], 512);
    assert_eq!(y_samples[7], 1023);

    let pv = PlaneView::from_samples(
        &y_samples,
        4,
        2,
        4usize * usize::from((y_spec).components()),
        y_spec,
    )
    .unwrap();
    assert_eq!(pv.data().as_ptr() as *const u16, y_ptr);
    assert_eq!(pv.row_as::<u16>(1).unwrap(), &[512, 600, 700, 1023]);
    assert_eq!(pv.code_u32(3, 1, 0), Some(1023));
    let cp = pv.as_code_plane(0).unwrap();
    assert_eq!(cp.code(3, 1), Some(1023));

    let owned = PlaneBuf::from_samples(y_samples, 4, 2, y_spec).unwrap();
    assert_eq!(owned.as_view().data().as_ptr() as *const u16, y_ptr);
    assert_eq!(owned.row_as::<u16>(0).unwrap(), &[100, 200, 300, 400]);

    // 2. PlanarBuf::new_aligned + auxiliary roles + plane_by_role + hdr/origin/orientation propagation.
    let specs = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ];
    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
    let origin = ColorOrigin::from_cicp(Cicp::SRGB);
    let pbuf = PlanarBuf::new_aligned(8, 6, &specs, RowAlign::Cache64)
        .unwrap()
        .with_hdr(hdr)
        .with_origin(origin.clone())
        .with_orientation(Orientation::Rotate270);
    assert_eq!(
        pbuf.plane_by_role(PlaneRole::Y).unwrap().stride_bytes() % 64,
        0
    );
    let mut image = ImageBuf::from_primary(pbuf.clone().into());
    for (role, sample) in [
        (
            zenpixels::GroupRole::Depth {
                kind: zenpixels::DepthKind::Linear,
            },
            SampleType::U16,
        ),
        (
            zenpixels::GroupRole::Matte {
                kind: zenpixels::MatteKind::Foreground,
            },
            SampleType::U8,
        ),
        (zenpixels::GroupRole::Thermal, SampleType::F32),
    ] {
        let format = PixelFormat::new(
            SampleLayout::new(sample, ChannelOrder::Gray),
            ColorSpace::Untagged {
                total_channels: 1,
                alpha: AlphaMode::None,
            },
        )
        .unwrap();
        image
            .add_group(
                role,
                zenpixels::GridRegistration::CoSited,
                PixelBuf::new(8, 6, format)
                    .unwrap()
                    .with_orientation(Orientation::Rotate270)
                    .into(),
            )
            .unwrap();
    }
    assert!(
        image
            .groups()
            .iter()
            .any(|g| matches!(g.role(), zenpixels::GroupRole::Depth { .. }))
    );
    assert!(
        image
            .groups()
            .iter()
            .any(|g| matches!(g.role(), zenpixels::GroupRole::Matte { .. }))
    );
    assert!(
        image
            .groups()
            .iter()
            .any(|g| matches!(g.role(), zenpixels::GroupRole::Thermal))
    );
    let pview = pbuf.as_view();
    assert_eq!(pview.hdr(), hdr);
    assert_eq!(pview.origin(), Some(&origin));
    assert_eq!(pview.orientation(), Orientation::Rotate270);
    assert_eq!(pview.display_dimensions(), (6, 8));
    assert!(pview.plane_by_role(PlaneRole::Cb).is_some());

    let cropped = pview.crop(PixelRect::new(2, 2, 4, 2)).unwrap();
    assert_eq!(cropped.hdr(), hdr);
    assert_eq!(cropped.origin(), Some(&origin));
    assert_eq!(cropped.orientation(), Orientation::Rotate270);

    // 3. Strict `validate_plane_role_set` rejections.
    let bad_sets: &[&[PlaneFormat]] = &[
        // Mix planar Cb with semi-planar CbCr
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
            PlaneFormat::new(PlaneRole::CbCr, SampleType::U8),
        ],
        // Mix CbCr and CrCb
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::CbCr, SampleType::U8),
            PlaneFormat::new(PlaneRole::CrCb, SampleType::U8),
        ],
        // Orphan Cb without Cr
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
        ],
        // Chroma without Y
        &[
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
        ],
        // Mix YCbCr with RGB
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::R, SampleType::U8),
            PlaneFormat::new(PlaneRole::G, SampleType::U8),
            PlaneFormat::new(PlaneRole::B, SampleType::U8),
        ],
        // Partial RGB (missing B)
        &[
            PlaneFormat::new(PlaneRole::R, SampleType::U8),
            PlaneFormat::new(PlaneRole::G, SampleType::U8),
        ],
        // Partial CMYK (missing Key)
        &[
            PlaneFormat::new(PlaneRole::Cyan, SampleType::U8),
            PlaneFormat::new(PlaneRole::Magenta, SampleType::U8),
            PlaneFormat::new(PlaneRole::Yellow, SampleType::U8),
        ],
        // Duplicate primary luma and alpha components.
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        ],
        &[
            PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
            PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
        ],
    ];
    for (idx, set) in bad_sets.iter().enumerate() {
        let err = PlanarBuf::new(4, 4, set).unwrap_err();
        assert_eq!(
            *err.error(),
            BufferError::IncompatibleLayout,
            "bad plane set #{idx} should fail with IncompatibleLayout"
        );
    }

    // Valid complete PlanarRgb (R + G + B + Alpha) succeeds!
    let rgb_planes = [
        PlaneFormat::new(PlaneRole::R, SampleType::F32),
        PlaneFormat::new(PlaneRole::G, SampleType::F32),
        PlaneFormat::new(PlaneRole::B, SampleType::F32),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
    ];
    let rgb_pbuf = PlanarBuf::new(4, 4, &rgb_planes).unwrap();
    assert_eq!(rgb_pbuf.planes().len(), 4);
    assert!(PlanarView::new(4, 4, rgb_pbuf.as_view().planes()).is_ok());
}

fn build_icc_with_raw_cicp(
    class: &[u8; 4],
    data_space: &[u8; 4],
    cicp_tag_bytes: &[u8],
) -> Vec<u8> {
    let tag_offset = 144usize;
    let total_len = tag_offset + cicp_tag_bytes.len();
    let mut data = vec![0u8; total_len];
    data[0..4].copy_from_slice(&(total_len as u32).to_be_bytes());
    data[8..12].copy_from_slice(&[4, 0x40, 0, 0]);
    data[12..16].copy_from_slice(class);
    data[16..20].copy_from_slice(data_space);
    data[20..24].copy_from_slice(b"XYZ ");
    data[36..40].copy_from_slice(b"acsp");
    data[128..132].copy_from_slice(&1u32.to_be_bytes());
    data[132..136].copy_from_slice(b"cicp");
    data[136..140].copy_from_slice(&(tag_offset as u32).to_be_bytes());
    data[140..144].copy_from_slice(&(cicp_tag_bytes.len() as u32).to_be_bytes());
    data[tag_offset..].copy_from_slice(cicp_tag_bytes);
    data
}

#[test]
fn icc1_cicptype_custom_primaries_amendment_and_annex1() {
    use zenpixels::{CicpError, CicpProjectionError, CicpTag, CustomPrimaries, IccColorSpace};

    // 1. Annex 1 A1.6 worked example: BT.709 (0.64,0.33), (0.30,0.60), (0.15,0.06), D65 (0.3127,0.3290)
    //    must reproduce the published D50-adapted matrix to < 1e-6 and sum to ICC PCS D50.
    const ANNEX1_BT709_D50: [[f64; 3]; 3] = [
        [0.4360413, 0.3851129, 0.1430458],
        [0.2224845, 0.7169051, 0.0606104],
        [0.0139202, 0.0970672, 0.7139126],
    ];
    const ICC_PCS_D50: [f64; 3] = [0.9642, 1.0, 0.8249];

    let bt709_d50 = Primaries::Bt709.to_icc_d50_matrix_f64().unwrap();
    let bt709_custom_d50 = Primaries::Bt709
        .to_custom()
        .unwrap()
        .to_icc_d50_matrix_f64()
        .unwrap();
    for r in 0..3 {
        let mut row_sum = 0.0;
        for c in 0..3 {
            assert!(
                (bt709_d50[r][c] - ANNEX1_BT709_D50[r][c]).abs() < 1e-6,
                "Annex 1 A1.6 mismatch at [{r}][{c}]: got {}, want {}",
                bt709_d50[r][c],
                ANNEX1_BT709_D50[r][c]
            );
            assert!((bt709_d50[r][c] - bt709_custom_d50[r][c]).abs() < 1e-12);
            row_sum += bt709_d50[r][c];
        }
        assert!(
            (row_sum - ICC_PCS_D50[r]).abs() < 1e-12,
            "row {r} sum {row_sum} != PCS D50 {}",
            ICC_PCS_D50[r]
        );
    }

    // 2. ACES AP0 negative blue y_B = -0.0770 (Annex 1 p.10 & §1 "The solution"),
    //    ACEScg (AP1), ProPhoto RGB, and Adobe RGB round-trip cleanly via 44-byte cicpType.
    for (name, cp) in [
        ("ACES_AP0", CustomPrimaries::ACES_AP0),
        ("ACES_CG", CustomPrimaries::ACES_CG),
        ("PROPHOTO_RGB", CustomPrimaries::PROPHOTO_RGB),
        ("ADOBE_RGB", Primaries::AdobeRgb.to_custom().unwrap()),
    ] {
        let s15 = cp.to_s15fixed16();
        let rt_cp = CustomPrimaries::from_s15fixed16(s15).expect(name);
        // Once quantized to s15Fixed16Number, round-trip through f32 and bytes is bit-exact!
        assert_eq!(rt_cp.to_s15fixed16(), s15, "{name}: s15Fixed16 idempotence");
        let ext = rt_cp.to_cicp_extension_bytes();
        assert_eq!(CustomPrimaries::from_cicp_extension_bytes(ext), Some(rt_cp));

        let d50 = rt_cp.to_icc_d50_matrix_f64().expect(name);
        for (r, &pcs_w) in ICC_PCS_D50.iter().enumerate() {
            let sum = d50[r][0] + d50[r][1] + d50[r][2];
            assert!(
                (sum - pcs_w).abs() < 1e-11,
                "{name}: D50 matrix row {r} sum {sum} != {pcs_w}"
            );
        }

        let tag = CicpTag::with_custom_primaries(rt_cp, 16, 0, true);
        assert_eq!(tag.encoded_len(), CicpTag::EXTENDED_TAG_LEN);
        assert_eq!(tag.cicp(), Cicp::new(2, 16, 0, true));
        assert_eq!(tag.custom_primaries(), Some(rt_cp));
        assert_eq!(tag.primaries(), None);
        assert_eq!(tag.effective_custom_primaries(), Some(rt_cp));

        let bytes = tag.to_tag_bytes_vec();
        assert_eq!(bytes.len(), 44);
        assert_eq!(&bytes[0..4], b"cicp");
        assert_eq!(&bytes[4..8], &[0, 0, 0, 0]);
        assert_eq!(bytes[8], 2);
        assert_eq!(bytes[9], 16);
        assert_eq!(bytes[10], 0);
        assert_eq!(bytes[11], 1);
        assert_eq!(CicpTag::from_tag_bytes(&bytes).unwrap(), tag);

        let mut stack = [0u8; 44];
        assert_eq!(tag.write_tag_bytes(&mut stack[..43]), None);
        assert_eq!(tag.write_tag_bytes(&mut stack), Some(44));
        assert_eq!(&stack[..], bytes.as_slice());

        // Project to ColorSpace::Rgb and back to CicpTag!
        let cs = tag.to_color_space(AlphaMode::None).unwrap();
        assert_eq!(cs.project_cicp_tag().unwrap(), tag);
        // Plain 4-byte Cicp projection refuses unmapped custom primaries.
        assert_eq!(
            cs.project_cicp(),
            Err(CicpProjectionError::UnmappedPrimaries)
        );

        // Works across Input (scnr), Display (mntr), and ColorSpace (spac) with NO matrix tags (§4.1 / NOTE 5)!
        for class in [b"scnr", b"mntr", b"spac"] {
            let icc = build_icc_with_raw_cicp(class, b"RGB ", &bytes);
            validate_icc_structure(&icc).unwrap();
            let parsed = CicpTag::from_icc(&icc).expect("from_icc");
            assert_eq!(parsed, tag);
            // Backward compatibility (§3): Cicp::from_icc sees the 4-byte base with CP=2!
            #[cfg(feature = "icc")]
            assert_eq!(Cicp::from_icc(&icc), Some(Cicp::new(2, 16, 0, true)));
        }
    }

    // Verify ACES AP0 blue y_B is strictly negative in s15Fixed16Number!
    let ap0_s15 = CustomPrimaries::ACES_AP0.to_s15fixed16();
    assert!(
        ap0_s15[5] < 0,
        "ACES AP0 y_B must be negative: {}",
        ap0_s15[5]
    );

    // 3. §4.3 NOTE 3: Every HAGC / SMPTE ST 2086 u16/50000 value (0..=50000) round-trips
    //    losslessly through s15Fixed16Number and back!
    for code in 0u16..=50_000 {
        let x = (code as f32) / 50_000.0;
        let c = Chromaticity::new_unbounded_primary(x, 0.5).unwrap();
        let (s15_x, _) = c.to_s15fixed16();
        let back = (((s15_x as f64) / 65536.0) * 50_000.0 + 0.5) as u16;
        assert_eq!(back, code, "HAGC code {code} failed s15Fixed16 round-trip");
    }

    // 4. §4.1 Scope: YCbr applies the extension; XYZ does NOT apply the extension!
    let ycbcr_tag = CicpTag::with_custom_primaries(CustomPrimaries::ACES_CG, 16, 9, false);
    let ycbcr_bytes = ycbcr_tag.to_tag_bytes_vec();
    let ycbcr_icc = build_icc_with_raw_cicp(b"spac", b"YCbr", &ycbcr_bytes);
    #[cfg(feature = "icc")]
    assert_eq!(
        IccColorSpace::from_icc(&ycbcr_icc),
        Some(IccColorSpace::Ycbcr)
    );
    let parsed_ycbcr = CicpTag::from_icc(&ycbcr_icc).unwrap();
    assert_eq!(parsed_ycbcr.cicp(), Cicp::new(2, 16, 9, false));
    assert!(parsed_ycbcr.custom_primaries().is_some());
    assert_eq!(
        *parsed_ycbcr
            .to_color_space(AlphaMode::None)
            .unwrap_err()
            .error(),
        CicpError::NonIdentityMatrix(9)
    );

    // XYZ data colour space (§4.1 NOTE): extension does not apply -> custom_primaries is None!
    let xyz_icc = build_icc_with_raw_cicp(b"mntr", b"XYZ ", &ycbcr_bytes);
    let parsed_xyz = CicpTag::from_icc(&xyz_icc).unwrap();
    assert_eq!(parsed_xyz.cicp(), Cicp::new(2, 16, 9, false));
    assert_eq!(parsed_xyz.custom_primaries(), None);

    // 5. §4.3 NOTE 1 & NOTE 2 + malformed tag rejections.
    // CP=2 with 12-byte tag -> Unspecified (no extension, NOTE 2).
    let base_unspec = CicpTag::from_cicp(Cicp::new(2, 13, 0, true));
    assert_eq!(base_unspec.encoded_len(), 12);
    assert!(base_unspec.to_extended_tag_bytes().is_none());
    let base_unspec_bytes = base_unspec.to_tag_bytes_vec();
    assert_eq!(base_unspec_bytes.len(), 12);
    let parsed_unspec = CicpTag::from_tag_bytes(&base_unspec_bytes).unwrap();
    assert_eq!(parsed_unspec.custom_primaries(), None);
    assert_eq!(
        *parsed_unspec
            .to_color_space(AlphaMode::None)
            .unwrap_err()
            .error(),
        CicpError::UnmappedPrimaries(2)
    );
    let unspec_icc = build_icc_with_raw_cicp(b"mntr", b"RGB ", &base_unspec_bytes);
    assert_eq!(CicpTag::from_icc(&unspec_icc), Some(base_unspec));

    // CP=2 with truncated extension (20 bytes < 44) -> rejected!
    assert_eq!(
        *CicpTag::from_tag_bytes(&ycbcr_bytes[..20])
            .unwrap_err()
            .error(),
        CicpError::MalformedTag
    );
    let trunc_icc = build_icc_with_raw_cicp(b"mntr", b"RGB ", &ycbcr_bytes[..20]);
    assert_eq!(CicpTag::from_icc(&trunc_icc), None);

    // CP != 2 (e.g. CP=1) with 44 bytes -> rejected per §4.3 NOTE 1!
    let mut bad_cp1 = ycbcr_bytes.clone();
    bad_cp1[8] = 1;
    assert_eq!(
        *CicpTag::from_tag_bytes(&bad_cp1).unwrap_err().error(),
        CicpError::MalformedTag
    );
    let bad_cp1_icc = build_icc_with_raw_cicp(b"mntr", b"RGB ", &bad_cp1);
    assert_eq!(CicpTag::from_icc(&bad_cp1_icc), None);

    // CP=2 with 44 bytes containing degenerate/collinear primaries (all zero) -> rejected!
    let mut degen = [0u8; 44];
    degen[0..4].copy_from_slice(b"cicp");
    degen[8] = 2;
    degen[9] = 13;
    degen[11] = 1;
    assert_eq!(
        *CicpTag::from_tag_bytes(&degen).unwrap_err().error(),
        CicpError::InvalidCustomPrimaries
    );
    let degen_icc = build_icc_with_raw_cicp(b"mntr", b"RGB ", &degen);
    assert_eq!(CicpTag::from_icc(&degen_icc), None);

    // ColorSpace::try_cicp_tag emits 12-byte base for standardized H.273 spaces, 44-byte for AdobeRgb+Linear,
    // and refuses HlgMode::Display / DiffuseWhite / non-H.273 Transfer::AdobeRgb.
    let srgb_tag = ColorSpace::SRGB.project_cicp_tag().unwrap();
    assert_eq!(srgb_tag.encoded_len(), 12);
    assert_eq!(srgb_tag.cicp(), Cicp::SRGB);

    let adobe_lin = ColorSpace::Rgb {
        primaries: Primaries::AdobeRgb,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    };
    let adobe_tag = adobe_lin.project_cicp_tag().unwrap();
    assert_eq!(adobe_tag.encoded_len(), 44);
    assert_eq!(adobe_tag.cicp(), Cicp::new(2, 8, 0, true));

    assert_eq!(
        ColorSpace::BT2100_HLG_1000.project_cicp_tag(),
        Err(CicpProjectionError::HlgDisplayRenderingLost)
    );
    assert_eq!(
        ColorSpace::SRGB
            .with_diffuse_white(DiffuseWhite::BT2408)
            .project_cicp_tag(),
        Err(CicpProjectionError::DiffuseWhiteLost)
    );
}

#[test]
fn view_and_buffer_sizeof_layout_budgets_and_ergonomics() {
    use core::mem::size_of;
    use zenpixels::{
        CicpTag, FormatCow, PixelViewMut, PlanarViewMut, PlaneBuf, PlaneFormat, PlaneView,
        PlaneViewMut, Primaries,
    };

    // Option 3 + Tier 1/2 compact stack footprints (on 64-bit targets; <= allows smaller 32-bit targets too).
    assert_eq!(size_of::<Primaries>(), 1, "Primaries must stay 1 byte");
    assert!(
        size_of::<ColorSpace>() <= 32,
        "ColorSpace grew to {}",
        size_of::<ColorSpace>()
    );
    assert!(
        size_of::<PixelFormat>() <= 48,
        "PixelFormat grew to {}",
        size_of::<PixelFormat>()
    );
    assert!(
        size_of::<FormatCow<'static>>() <= 16,
        "FormatCow grew to {}",
        size_of::<FormatCow<'static>>()
    );
    assert!(
        size_of::<PixelView<'static>>() <= 104,
        "PixelView grew to {}",
        size_of::<PixelView<'static>>()
    );
    assert!(
        size_of::<PixelViewMut<'static>>() <= 104,
        "PixelViewMut grew to {}",
        size_of::<PixelViewMut<'static>>()
    );
    assert!(
        // Fixed carrier overhead plus Slab's exact logical-byte prefix.
        size_of::<PixelBuf>() <= 120 + size_of::<zenpixels::Slab>(),
        "PixelBuf grew to {}",
        size_of::<PixelBuf>()
    );
    assert!(
        size_of::<BandedBuf>() <= 160,
        "BandedBuf grew to {}",
        size_of::<BandedBuf>()
    );
    assert!(
        size_of::<PlaneFormat>() <= 16,
        "PlaneFormat grew to {}",
        size_of::<PlaneFormat>()
    );
    assert!(
        size_of::<PlaneView<'static>>() <= 48,
        "PlaneView grew to {}",
        size_of::<PlaneView<'static>>()
    );
    assert!(
        size_of::<PlaneViewMut<'static>>() <= 48,
        "PlaneViewMut grew to {}",
        size_of::<PlaneViewMut<'static>>()
    );
    assert!(
        size_of::<PlaneBuf>() <= 48 + size_of::<zenpixels::Slab>(),
        "PlaneBuf grew to {}",
        size_of::<PlaneBuf>()
    );
    assert!(
        size_of::<PlanarBuf>() <= 88,
        "PlanarBuf grew to {}",
        size_of::<PlanarBuf>()
    );
    assert!(
        size_of::<PlanarView<'static>>() <= 320,
        "PlanarView grew to {}",
        size_of::<PlanarView<'static>>()
    );
    assert!(
        size_of::<PlanarViewMut<'static>>() <= 320,
        "PlanarViewMut grew to {}",
        size_of::<PlanarViewMut<'static>>()
    );
    assert!(
        size_of::<ImageView<'static>>() <= 464,
        "ImageView grew to {}",
        size_of::<ImageView<'static>>()
    );
    assert!(
        size_of::<ImageBuf>() <= 184,
        "ImageBuf grew to {}",
        size_of::<ImageBuf>()
    );
    // NonZeroU32 niches make Option<view/buf> zero-overhead!
    assert_eq!(
        size_of::<Option<PixelView<'static>>>(),
        size_of::<PixelView<'static>>()
    );
    assert_eq!(
        size_of::<Option<PlaneView<'static>>>(),
        size_of::<PlaneView<'static>>()
    );
    assert_eq!(size_of::<Option<PixelBuf>>(), size_of::<PixelBuf>());
    assert_eq!(size_of::<Option<PlaneBuf>>(), size_of::<PlaneBuf>());
    // CicpTag stays Copy + const + unboxed (40 B = 4 B Cicp + 36 B Option<CustomPrimaries>).
    assert_eq!(size_of::<CicpTag>(), 40);
    assert!(HdrMetadata::default().is_empty());

    // PixelView::height() & PixelViewMut::height() report row count.
    let mut buf = PixelBuf::new(5, 3, PixelFormat::RGB8_SRGB).unwrap();
    assert_eq!(buf.as_view().height(), 3);
    assert_eq!(buf.as_view_mut().height(), 3);

    // Descriptive whereat::At context on untyped Vec<i32> -> U8 IncompatibleLayout mismatch.
    let err = PixelBuf::from_typed(vec![0i32; 3], 1, 1, PixelFormat::RGB8_SRGB).unwrap_err();
    assert_eq!(*err.error(), BufferError::IncompatibleLayout);
    let diag = format!("{err:?}");
    assert!(
        diag.contains("i32") && diag.contains("U8"),
        "expected element/layout context in diagnostic, got: {diag}"
    );

    let view_err = PixelView::from_typed(&[0i32; 3], 1, 1, &PixelFormat::RGB8_SRGB).unwrap_err();
    assert_eq!(*view_err.error(), BufferError::IncompatibleLayout);
    let vdiag = format!("{view_err:?}");
    assert!(
        vdiag.contains("i32") && vdiag.contains("U8"),
        "expected element/layout context in PixelView diagnostic, got: {vdiag}"
    );
}

#[test]
fn display_p3_presets_share_static_formats() {
    use zenpixels::{FormatCow, formats};

    let presets = [
        (
            SampleLayout::RGB8,
            PixelFormat::RGB8_DISPLAY_P3,
            &formats::RGB8_DISPLAY_P3,
            AlphaMode::None,
        ),
        (
            SampleLayout::RGB16,
            PixelFormat::RGB16_DISPLAY_P3,
            &formats::RGB16_DISPLAY_P3,
            AlphaMode::None,
        ),
        (
            SampleLayout::RGBA8,
            PixelFormat::RGBA8_DISPLAY_P3,
            &formats::RGBA8_DISPLAY_P3,
            AlphaMode::Straight,
        ),
        (
            SampleLayout::RGBA16,
            PixelFormat::RGBA16_DISPLAY_P3,
            &formats::RGBA16_DISPLAY_P3,
            AlphaMode::Straight,
        ),
    ];
    for (layout, owned, static_format, alpha) in presets {
        assert_eq!(owned.layout(), layout);
        assert_eq!(&owned, static_format);
        assert_eq!(owned.color().project_cicp().unwrap(), Cicp::DISPLAY_P3);
        assert_eq!(owned.color().alpha(), alpha);

        assert!(matches!(
            FormatCow::from_owned(owned),
            FormatCow::Borrowed(format) if core::ptr::eq(format, static_format)
        ));
    }
    assert!(
        PixelFormat::RGB8_DISPLAY_P3
            .with_range(SignalRange::Narrow)
            .unwrap()
            .as_static_ref()
            .is_none()
    );
}

#[test]
fn option_1a_static_spec_refs_and_zero_alloc_view_construction() {
    extern crate alloc;
    use alloc::sync::Arc;
    use zenpixels::{FormatCow, PixelViewMut};

    // Static preset accessors match consts and round-trip via `as_static_ref`.
    assert_eq!(&zenpixels::formats::RGB8_SRGB, &PixelFormat::RGB8_SRGB);
    assert_eq!(&zenpixels::formats::RGBA8_SRGB, &PixelFormat::RGBA8_SRGB);
    assert_eq!(
        &zenpixels::formats::RGBF32_LINEAR,
        &PixelFormat::RGBF32_LINEAR
    );
    assert_eq!(&zenpixels::formats::GRAY8_SRGB, &PixelFormat::GRAY8_SRGB);
    assert!(PixelFormat::RGB8_SRGB.as_static_ref().is_some());

    // `FormatCow::from_owned` hits static refs with 0 heap allocations.
    assert!(matches!(
        FormatCow::from_owned(PixelFormat::RGB8_SRGB),
        FormatCow::Borrowed(_)
    ));
    assert!(matches!(
        FormatCow::from_owned(PixelFormat::RGBA8_SRGB),
        FormatCow::Borrowed(_)
    ));

    // Custom (non-preset) specs fall back to `FormatCow::Owned(Arc<PixelFormat>)` only via explicit APIs.
    let custom = PixelFormat::RGB8_SRGB
        .with_range(SignalRange::Narrow)
        .unwrap();
    assert!(custom.as_static_ref().is_none());
    assert!(matches!(
        FormatCow::from_owned(custom.clone()),
        FormatCow::Owned(_)
    ));
    assert!(matches!(
        FormatCow::from_arc(Arc::new(custom.clone())),
        FormatCow::Owned(_)
    ));

    // Borrowed `&'a PixelFormat` view constructors work directly with static preset refs.
    let mut bytes = [10u8, 20, 30, 40, 50, 60];
    {
        let view = PixelView::from_bytes(&bytes, 2, 1, &zenpixels::formats::RGB8_SRGB).unwrap();
        assert_eq!(view.row(0), &[10, 20, 30, 40, 50, 60]);
        let view_cow =
            PixelView::new_with_format_cow(&bytes, 2, 1, 6, FormatCow::from_owned(custom.clone()))
                .unwrap();
        assert_eq!(view_cow.format(), &custom);
    }
    let mut view_mut =
        PixelViewMut::new(&mut bytes, 2, 1, 6, &zenpixels::formats::RGB8_SRGB).unwrap();
    view_mut.row_mut(0)[0] = 99;
    drop(view_mut);
    let mut view_mut_cow =
        PixelViewMut::new_with_format_cow(&mut bytes, 2, 1, 6, FormatCow::from_owned(custom))
            .unwrap();
    view_mut_cow.row_mut(0)[1] = 88;
    assert_eq!(&bytes[..2], &[99, 88]);
}

#[test]
fn option_1_sample_stride_matrix_coefficients_and_crop_symmetry() {
    use zenpixels::{ChromaSiting, MatrixCoefficients, PlanarViewMut, SampleClaims, SampleStride};

    // 1. MatrixCoefficients 1-byte lossless newtype & Cicp::matrix() interop.
    assert_eq!(core::mem::size_of::<MatrixCoefficients>(), 1);
    assert_eq!(core::mem::size_of::<Option<MatrixCoefficients>>(), 2);
    assert_eq!(
        Cicp::BT2100_PQ_YCBCR_FULL.matrix(),
        MatrixCoefficients::BT2020_NCL
    );
    assert_eq!(MatrixCoefficients::BT709.code(), 1);
    assert_eq!(MatrixCoefficients::BT709.name(), Some("BT.709"));
    assert_eq!(format!("{}", MatrixCoefficients::BT709), "BT.709 (MC=1)");
    // Unknown / future codes round-trip losslessly.
    let unknown = MatrixCoefficients::from_code(200);
    assert_eq!(unknown.code(), 200);
    assert_eq!(unknown.name(), None);
    assert_eq!(format!("{unknown}"), "MatrixCoefficients(200)");
    assert_eq!(MatrixCoefficients::ICTCP.code(), 14);

    // 2. SampleStride + 4-arg tight `Plane*::from_samples` (1-comp Y & 2-comp CbCr) + 5-arg strided.
    let ss = SampleStride::new(6);
    assert_eq!(ss.samples(), 6);
    assert_eq!(format!("{ss}"), "6 samples");

    let cbcr_spec = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16).with_subsampling(2, 2);
    // 2x2 CbCr has 2 components per element -> tight stride = 2 * 2 = 4 u16 samples = 8 bytes.
    let mut cbcr_tight = vec![10u16, 20, 30, 40, 50, 60, 70, 80];
    {
        let mut pvm = PlaneViewMut::from_samples(&mut cbcr_tight, 2, 2, cbcr_spec).unwrap();
        assert_eq!(pvm.stride_bytes(), 8);
        assert_eq!(pvm.row_as::<u16>(1).unwrap(), &[50, 60, 70, 80]);
        pvm.row_as_mut::<u16>(0).unwrap()[1] = 25;
    }
    let pv_tight = PlaneView::from_samples(
        &cbcr_tight,
        2,
        2,
        2usize * usize::from((cbcr_spec).components()),
        cbcr_spec,
    )
    .unwrap();
    assert_eq!(pv_tight.stride_bytes(), 8);
    assert_eq!(pv_tight.row_as::<u16>(0).unwrap(), &[10, 25, 30, 40]);
    let pb_tight = PlaneBuf::from_samples(cbcr_tight, 2, 2, cbcr_spec).unwrap();
    assert_eq!(pb_tight.stride_bytes(), 8);

    // Padded strided plane (`stride = 6 u16 samples = 12 bytes`, width = 4, height = 2).
    let y_spec = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let mut y_padded = vec![
        1u16, 2, 3, 4, 99, 99, // row 0 + 2 pad samples
        5, 6, 7, 8, 99, 99, // row 1 + 2 pad samples
    ];
    {
        let mut pvm =
            PlaneViewMut::from_samples_strided(&mut y_padded, 4, 2, SampleStride(6), y_spec)
                .unwrap();
        assert_eq!(pvm.stride_bytes(), 12);
        assert_eq!(pvm.row_as::<u16>(0).unwrap(), &[1, 2, 3, 4]);
        let mut sub = pvm.sub_rows_mut(1, 1).unwrap();
        sub.row_as_mut::<u16>(0).unwrap()[0] = 50;
        let sub_owned = pvm.into_sub_rows(1, 1).unwrap();
        assert_eq!(sub_owned.row_as::<u16>(0).unwrap(), &[50, 6, 7, 8]);
    }
    let pv_strided =
        PlaneView::from_samples_strided(&y_padded, 4, 2, SampleStride(6), y_spec).unwrap();
    assert_eq!(
        pv_strided.sub_rows(1, 1).unwrap().row_as::<u16>(0).unwrap(),
        &[50, 6, 7, 8]
    );
    let mut pb_strided =
        PlaneBuf::from_samples_strided(y_padded, 4, 2, SampleStride(6), y_spec).unwrap();
    assert_eq!(
        pb_strided
            .crop_view(PixelRect::new(1, 0, 2, 2))
            .unwrap()
            .row_as::<u16>(1)
            .unwrap(),
        &[6, 7]
    );
    pb_strided
        .crop_view_mut(PixelRect::new(2, 0, 2, 1))
        .unwrap()
        .row_as_mut::<u16>(0)
        .unwrap()[1] = 44;
    assert_eq!(pb_strided.row_as::<u16>(0).unwrap(), &[1, 2, 3, 44]);

    // 3. Crop symmetry on `PixelBuf`: `sub_rows`, `crop_view_mut`, O(1) zero-copy `into_crop`.
    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 300)), None);
    let origin = ColorOrigin::from_cicp(Cicp::DISPLAY_P3);
    let u16_pixels: Vec<u16> = (0u16..(4 * 4 * 3)).collect();
    let base_ptr = u16_pixels.as_ptr() as usize;
    let mut gray_claims = SampleClaims::NONE;
    gray_claims.all_grayscale = true;
    let mut pbuf = PixelBuf::from_typed(u16_pixels, 4, 4, PixelFormat::RGB16_SRGB)
        .unwrap()
        .with_hdr(hdr)
        .with_origin(origin.clone())
        .with_orientation(Orientation::Rotate90);
    pbuf.assume_claims(gray_claims);

    assert_eq!(
        pbuf.sub_rows(1, 2).unwrap().row_as::<u16>(0).unwrap()[..3],
        [12, 13, 14]
    );
    // Out-of-bounds `crop_view_mut` fails without clearing cached `SampleClaims`.
    assert_eq!(
        *pbuf
            .crop_view_mut(PixelRect::new(3, 0, 2, 1))
            .unwrap_err()
            .error(),
        BufferError::OutOfBounds
    );
    assert!(pbuf.attached_claims().all_grayscale);

    // Valid `crop_view_mut` mutates in-place and clears cached `SampleClaims`.
    pbuf.crop_view_mut(PixelRect::new(1, 1, 2, 2))
        .unwrap()
        .row_as_mut::<u16>(0)
        .unwrap()[0] = 999;
    assert!(!pbuf.attached_claims().all_grayscale);
    assert_eq!(pbuf.as_view().row_as::<u16>(1).unwrap()[3], 999);

    // Re-assume claims, then O(1) zero-copy `into_crop` preserves pointer shift, alignment,
    // stride, claims, hdr, origin, orientation, and compacts cleanly via `into_tight_buf`.
    pbuf.assume_claims(gray_claims);
    let orig_stride = pbuf.stride_bytes();
    let cropped = pbuf.into_crop(PixelRect::new(1, 1, 2, 2)).unwrap();
    assert_eq!((cropped.width(), cropped.height()), (2, 2));
    assert_eq!(cropped.stride_bytes(), orig_stride);
    assert_eq!(cropped.byte_offset(), orig_stride + 6);
    assert_eq!(
        cropped.as_view().row(0).as_ptr() as usize,
        base_ptr + orig_stride + 6
    );
    assert_eq!(cropped.as_view().row_as::<u16>(0).unwrap()[0], 999);
    assert!(cropped.attached_claims().all_grayscale);
    assert_eq!(cropped.hdr(), hdr);
    assert_eq!(cropped.origin(), &origin);
    assert_eq!(cropped.orientation(), Orientation::Rotate90);

    let tight = cropped.into_tight_rows().unwrap();
    assert_eq!(tight.stride_bytes(), 2 * 6);
    assert_eq!(tight.as_view().row_as::<u16>(0).unwrap()[0], 999);
    assert!(tight.attached_claims().all_grayscale);

    // 4. Crop symmetry on `PlanarBuf`, `PlanarView`, `PlanarViewMut` (odd crop_origin on 4:2:0!).
    let pspecs = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ];
    let mut planar = PlanarBuf::new(6, 6, &pspecs)
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT709)
        .with_orientation(Orientation::FlipH);

    // `PlanarBuf::crop_view_mut` at odd origin (1, 1) with size (3, 3) on 4:2:0:
    // chroma spans indices 0..=1 (width 2, height 2) and records `crop_origin == (1, 1)`.
    {
        let mut cvm: PlanarViewMut<'_> = planar.crop_view_mut(PixelRect::new(1, 1, 3, 3)).unwrap();
        assert_eq!((cvm.width(), cvm.height()), (3, 3));
        assert_eq!(cvm.crop_origin(), (1, 1));
        assert_eq!(cvm.matrix_coefficients(), Some(MatrixCoefficients::BT709));
        assert_eq!(cvm.orientation(), Orientation::FlipH);
        assert_eq!(cvm.planes()[0].width(), 3);
        assert_eq!(cvm.planes()[1].width(), 2);
        assert_eq!(cvm.planes()[1].height(), 2);
        cvm.plane_mut(0).unwrap().row_mut(0)[0] = 200; // writes Y(1, 1)

        // Nested `crop_mut` advances `crop_origin` to (2, 2) (chroma rel offset (1, 1)).
        let mut inner = cvm.crop_mut(PixelRect::new(1, 1, 2, 2)).unwrap();
        assert_eq!(inner.crop_origin(), (2, 2));
        assert_eq!(inner.planes()[1].width(), 1);
        assert_eq!(inner.planes()[1].height(), 1);
        inner.plane_mut(1).unwrap().row_mut(0)[0] = 77; // writes Cb(1, 1)

        // `sub_rows_mut` and `into_sub_rows` preserve `crop_origin` shift.
        let mut strip = cvm.sub_rows_mut(1, 2).unwrap();
        assert_eq!(strip.crop_origin(), (1, 2));
        strip.plane_mut(0).unwrap().row_mut(0)[1] = 211; // writes Y(2, 2)
        let owned_strip = cvm.into_sub_rows(2, 1).unwrap();
        assert_eq!(owned_strip.crop_origin(), (1, 3));
        assert_eq!(owned_strip.height(), 1);
    }

    assert_eq!(planar.planes()[0].row(1)[1], 200);
    assert_eq!(planar.planes()[0].row(2)[2], 211);
    assert_eq!(planar.planes()[1].row(1)[1], 77);

    // `PlanarBuf::crop_view` + `PlanarView::sub_rows` see the mutations and metadata.
    let cv = planar.crop_view(PixelRect::new(1, 1, 3, 3)).unwrap();
    assert_eq!(cv.crop_origin(), (1, 1));
    assert_eq!(cv.planes()[0].row(0)[0], 200);
    let sv = cv.sub_rows(1, 2).unwrap();
    assert_eq!(sv.crop_origin(), (1, 2));
    assert_eq!(sv.planes()[0].row(0)[1], 211);
}

#[test]
fn option3_tier1_tier2_contracts_and_invariants() {
    extern crate alloc;
    use alloc::sync::Arc;
    use zenpixels::{
        BitPacking, CicpTag, CustomPrimaries, LayoutError, PixelStorage, PlaneBuf, PlaneComponents,
        SignalRange, Transfer,
    };

    // 1. Option 3: ColorSpace::RgbCustom round-trips, matrices, and const constructor rejection.
    let ap0_cs = ColorSpace::rgb_custom(
        CustomPrimaries::ACES_AP0,
        Transfer::Linear,
        SignalRange::Full,
        AlphaMode::Straight,
        None,
    );
    assert!(ap0_cs.is_rgb());
    assert_eq!(ap0_cs.primaries(), None);
    assert_eq!(ap0_cs.custom_primaries(), Some(&CustomPrimaries::ACES_AP0));
    assert_eq!(
        ap0_cs.effective_custom_primaries(),
        Some(CustomPrimaries::ACES_AP0)
    );
    #[cfg(panic = "unwind")]
    assert!(
        std::panic::catch_unwind(|| PixelFormat::new_const(SampleLayout::RGBAF32, ap0_cs.clone()))
            .is_err()
    );
    let converted = ColorSpace::SRGB.with_custom_primaries(CustomPrimaries::ACES_CG);
    assert_eq!(
        converted.custom_primaries(),
        Some(&CustomPrimaries::ACES_CG)
    );
    assert!(
        ColorSpace::GRAY_SRGB
            .try_with_custom_primaries(CustomPrimaries::ACES_CG)
            .is_none()
    );
    let gm = ap0_cs.gamut_matrix_to(&ColorSpace::LINEAR_SRGB).unwrap();
    for row in gm {
        assert!((row[0] + row[1] + row[2] - 1.0).abs() < 1e-4);
    }
    let tag = CicpTag::from_color_space(&ap0_cs).unwrap();
    assert_eq!(tag.custom_primaries(), Some(CustomPrimaries::ACES_AP0));
    assert_eq!(tag.to_color_space(AlphaMode::Straight).unwrap(), ap0_cs);

    // 2. Tier 1: BitPacking NonZeroU8 + canonicalization + NonCanonicalBitPacking rejection.
    assert!(BitPacking::lsb(0).is_none());
    assert!(BitPacking::msb(0).is_none());
    assert!(BitPacking::shifted(10, 0).is_none());
    assert!(BitPacking::shifted(0, 2).is_none());
    let non_canon = BitPacking::shifted(10, 6).unwrap();
    assert_eq!(
        non_canon.validate(SampleType::U16, 1).unwrap_err(),
        LayoutError::NonCanonicalBitPacking
    );
    assert_eq!(non_canon.canonicalize(SampleType::U16), BitPacking::P010);
    assert!(BitPacking::P010.validate(SampleType::U16, 1).is_ok());

    // 3. Tier 1: PlaneFormat subsampling NonZeroU8 + PlaneComponents arity.
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    assert!(y_fmt.try_with_subsampling(0, 2).is_none());
    assert!(y_fmt.try_with_subsampling(2, 0).is_none());
    assert_eq!(y_fmt.with_subsampling_420().subsampling_divisors(), (2, 2));
    assert_eq!(
        SampleLayout::new(
            SampleType::U8,
            ChannelOrder::Generic(PlaneComponents::Three.get())
        )
        .order()
        .channels(),
        3
    );

    // 4. Tier 2: PlaneBuf byte_offset + active-extent CoW (never copies a huge external slab!).
    let slab: Arc<[u8]> = Arc::from(vec![0x5Au8; 1024 * 1024]);
    let mut plane = PlaneBuf::from_external_with_byte_offset(
        Arc::clone(&slab),
        4096,
        2,
        2,
        4,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    assert_eq!(plane.byte_offset(), 4096);
    assert_eq!(plane.row(0), &[0x5A, 0x5A]);
    {
        let mut pvm = plane.try_cow_view_mut().unwrap();
        pvm.row_mut(0)[0] = 0x11;
    }
    assert_eq!(plane.byte_offset(), 0);
    assert_eq!(plane.row(0), &[0x11, 0x5A]);
    assert!(
        plane.storage().byte_len() <= 64,
        "PlaneBuf CoW copied whole external slab: {} bytes",
        plane.storage().byte_len()
    );
    assert_eq!(slab[4096], 0x5A);

    // 5. Tier 2: Unified height == 1 unaligned stride rejection across PixelView/PlaneView/PlaneBuf.
    let aligned_u16 = [0u16; 8];
    let raw_u16: &[u8] = bytemuck::cast_slice(&aligned_u16);
    assert_eq!(
        *PixelView::new(raw_u16, 1, 1, 7, &PixelFormat::RGB16_SRGB)
            .unwrap_err()
            .error(),
        BufferError::AlignmentViolation
    );
    assert_eq!(
        *PlaneView::new(
            raw_u16,
            1,
            1,
            3,
            PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        )
        .unwrap_err()
        .error(),
        BufferError::AlignmentViolation
    );
    assert_eq!(
        *PlaneBuf::from_storage(
            PixelStorage::W2(vec![0u16; 8].into()),
            1,
            1,
            3,
            PlaneFormat::new(PlaneRole::Y, SampleType::U16),
        )
        .unwrap_err()
        .error(),
        BufferError::AlignmentViolation
    );

    // 6. Tier 2: Independent auxiliary rasters retain dimensions and refuse spatial crops.
    let y_main = PlaneBuf::from_samples(
        vec![100u8; 16 * 12],
        16,
        12,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let primary = PlanarBuf::from_planes(16, 12, vec![y_main]).unwrap();
    let numeric = |sample| {
        PixelFormat::new(
            SampleLayout::new(sample, ChannelOrder::Gray),
            ColorSpace::Untagged {
                total_channels: 1,
                alpha: AlphaMode::None,
            },
        )
        .unwrap()
    };
    let gm_arb = PixelBuf::from_typed(vec![200u8; 7 * 5], 7, 5, numeric(SampleType::U8)).unwrap();
    let mut aux_planar = ImageBuf::with_gain_map(primary, gm_arb, sample_gm_meta(), None).unwrap();
    aux_planar
        .add_group(
            zenpixels::GroupRole::Data { id: 9, name: None },
            zenpixels::GridRegistration::Unregistered,
            PixelBuf::from_typed(vec![50u16; 3 * 4], 3, 4, numeric(SampleType::U16))
                .unwrap()
                .into(),
        )
        .unwrap();
    assert_eq!(aux_planar.groups()[0].raster().width(), 7);
    assert_eq!(aux_planar.groups()[0].raster().height(), 5);
    assert_eq!(aux_planar.groups()[1].raster().width(), 3);
    assert_eq!(
        aux_planar.groups()[0]
            .raster()
            .as_view()
            .interleaved()
            .unwrap()
            .row_as::<u8>(0)
            .unwrap(),
        &[200u8; 7]
    );
    assert_eq!(
        aux_planar.groups()[1]
            .raster()
            .as_view()
            .interleaved()
            .unwrap()
            .row_as::<u16>(0)
            .unwrap(),
        &[50u16; 3]
    );
    let view = aux_planar.as_view();
    let id_crop = view.crop(PixelRect::new(0, 0, 16, 12)).unwrap();
    assert_eq!(id_crop.groups()[0].raster().width(), 7);
    assert_eq!(
        *view.crop(PixelRect::new(0, 0, 8, 6)).unwrap_err().error(),
        BufferError::IncompatibleLayout
    );
    let pvm = aux_planar.as_view();
    assert_eq!(pvm.groups()[0].raster().width(), 7);
    assert_eq!(
        *pvm.crop(PixelRect::new(0, 0, 8, 6)).unwrap_err().error(),
        BufferError::IncompatibleLayout
    );
    let mut independent =
        ImageBuf::from_primary(PixelBuf::new(4, 4, numeric(SampleType::U8)).unwrap().into());
    independent
        .add_group(
            zenpixels::GroupRole::Depth {
                kind: zenpixels::DepthKind::Linear,
            },
            zenpixels::GridRegistration::Unregistered,
            PixelBuf::from_typed(vec![0u8; 6], 3, 2, numeric(SampleType::U8))
                .unwrap()
                .into(),
        )
        .unwrap();
    assert_eq!(independent.groups()[0].raster().size(), (3, 2));
    drop(id_crop);
    drop(pvm);
    drop(view);
    // Duplicate application identifiers are rejected just as duplicate extra planes were.
    assert_eq!(
        *aux_planar
            .add_group(
                zenpixels::GroupRole::Data { id: 9, name: None },
                zenpixels::GridRegistration::Unregistered,
                PixelBuf::new(3, 4, numeric(SampleType::U16))
                    .unwrap()
                    .into()
            )
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    );

    // 7. Tier 2: Plane-aware effective_alpha() & normalized PlanarView content hash!
    let yuv_no_alpha = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];
    let p_a = PlanarBuf::new(4, 4, &yuv_no_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB.with_range(SignalRange::Narrow));
    let p_b = PlanarBuf::new(4, 4, &yuv_no_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB)
        .with_range_override(SignalRange::Narrow);
    assert_eq!(p_a.effective_range(), Some(SignalRange::Narrow));
    assert_eq!(p_b.effective_range(), Some(SignalRange::Narrow));
    assert_eq!(p_a.effective_alpha(), None);
    assert_eq!(p_b.effective_alpha(), None);
    // Without an Alpha plane, SRGB vs SRGB_ALPHA must both report effective_alpha() == None.
    let p_no_a_srgb = PlanarBuf::new(4, 4, &yuv_no_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB);
    let p_no_a_rgba = PlanarBuf::new(4, 4, &yuv_no_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB_ALPHA);
    assert_eq!(p_no_a_srgb.effective_alpha(), None);
    assert_eq!(p_no_a_rgba.effective_alpha(), None);
    assert_eq!(p_no_a_rgba.as_view().effective_alpha(), None);

    // With an Alpha plane:
    let yuv_with_alpha = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
    ];
    let pa_unspec = PlanarBuf::new(4, 4, &yuv_with_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB);
    // Must NEVER report Some(AlphaMode::None) when an Alpha plane exists!
    assert_eq!(pa_unspec.effective_alpha(), None);
    let pa_color = PlanarBuf::new(4, 4, &yuv_with_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB_ALPHA);
    let pa_override = PlanarBuf::new(4, 4, &yuv_with_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB)
        .with_alpha_override(AlphaMode::Straight);
    assert_eq!(pa_color.effective_alpha(), Some(AlphaMode::Straight));
    assert_eq!(pa_override.effective_alpha(), Some(AlphaMode::Straight));
    let pa_premul = PlanarBuf::new(4, 4, &yuv_with_alpha)
        .unwrap()
        .with_color(ColorSpace::SRGB_ALPHA)
        .with_alpha_override(AlphaMode::Premultiplied);
    assert_eq!(pa_premul.effective_alpha(), Some(AlphaMode::Premultiplied));

    #[cfg(feature = "hash")]
    {
        use zenpixels::HashInclusions;
        // Same effective range via color vs override MUST hash identically!
        assert_eq!(
            p_a.as_view().hash_with(HashInclusions::PixelsAndColor),
            p_b.as_view().hash_with(HashInclusions::PixelsAndColor)
        );
        // Without an Alpha plane, SRGB vs SRGB_ALPHA hash equal.
        assert_eq!(
            p_no_a_srgb
                .as_view()
                .hash_with(HashInclusions::PixelsAndColor),
            p_no_a_rgba
                .as_view()
                .hash_with(HashInclusions::PixelsAndColor)
        );
        // Same effective alpha via color vs override MUST hash identically!
        assert_eq!(
            pa_color.as_view().hash_with(HashInclusions::PixelsAndColor),
            pa_override
                .as_view()
                .hash_with(HashInclusions::PixelsAndColor)
        );
        assert_ne!(
            pa_color.as_view().hash_with(HashInclusions::PixelsAndColor),
            pa_premul
                .as_view()
                .hash_with(HashInclusions::PixelsAndColor)
        );
    }
}
