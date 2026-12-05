//! Comprehensive regression tests for zenpixels 0.5 core invariants
//! (allocation alignment, zero-copy error recovery, strided gather, BandedBuf,
//! BitPacking, PixelFormat validation, ICC intent matching, ImageBuf,
//! sealed planes, and image-crate CICP interop).

extern crate alloc;
#[cfg(feature = "icc")]
use alloc::sync::Arc;

use zenpixels::{
    AlignedSamples, AlphaMode, BandSizing, BandedBuf, BitPacking, BufferError, ChannelOrder,
    ColorSpace, ExactDepth, F16Sample, FloatClaims, GainMapMetadata, HdrMetadata, HlgMode,
    ImageBuf, PixelBuf, PixelFormat, PixelSink, PixelSource, PixelStorage, PlanarBuf, PlanarView,
    PlaneBuf, PlaneFormat, PlaneRole, PlaneView, SampleClaims, SampleLayout, SampleType,
    SignalRange, Transfer,
};
#[cfg(feature = "icc")]
use zenpixels::{IccColorSpace, RenderingIntent};

#[test]
fn pixel_buf_clone_preserves_alignment_and_with_spec_checks_bpp() {
    let mut buf = PixelBuf::new(4, 2, PixelFormat::RGBAF32_LINEAR).unwrap();
    buf.as_view_mut().row_as_mut::<f32>(0).unwrap()[0] = 0.75;
    let cloned = buf.clone();
    assert_eq!(cloned.as_view().row_as::<f32>(0).unwrap()[0], 0.75);
    assert_eq!(cloned.format(), buf.format());

    // Aligned64 backing for wide RGBAF32 layout: Clone must also satisfy f32 alignment.
    let aligned_bytes = AlignedSamples::zeroed_bytes(4 * 2 * 16).unwrap();
    let from_aligned = PixelBuf::from_storage_parts(
        PixelStorage::Align64(aligned_bytes),
        0,
        4,
        2,
        4 * 16,
        PixelFormat::RGBAF32_LINEAR,
    )
    .unwrap();
    let cloned_aligned = from_aligned.clone();
    let row0 = cloned_aligned.as_view().row_as::<f32>(0).unwrap();
    assert_eq!(row0.len(), 16);

    // U8-backed wide layout (constructed from a Vec<u8> whose ptr happens to be 4-aligned
    // via slice offset): Clone must preserve sample alignment rather than allocating unaligned U8!
    let raw_u8 = vec![0u8; 4 * 2 * 16 + 16];
    let ptr_addr = raw_u8.as_ptr() as usize;
    let off = (16 - (ptr_addr % 16)) % 16;
    let from_u8 = PixelBuf::from_storage_parts(
        PixelStorage::W1(raw_u8),
        off,
        4,
        2,
        4 * 16,
        PixelFormat::RGBAF32_LINEAR,
    )
    .unwrap();
    let cloned_u8 = from_u8.clone();
    assert!(
        cloned_u8.as_view().row_as::<f32>(0).is_ok(),
        "cloning U8-backed F32 buffer must preserve F32 alignment"
    );

    // relabel_format must reject mismatched bytes_per_pixel (RGB8 -> RGBA8).
    let rgb = PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB).unwrap();
    assert!(
        rgb.relabel_format(PixelFormat::RGBA8_SRGB).is_err(),
        "relabel_format must reject mismatched bytes_per_pixel"
    );

    // relabel_format accepts identical bytes_per_pixel (RGB8 -> BGR8).
    let rgb2 = PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB).unwrap();
    let bgr_spec = PixelFormat::new(SampleLayout::BGR8, ColorSpace::SRGB).unwrap();
    let bgr = rgb2.relabel_format(bgr_spec).unwrap();
    assert_eq!(bgr.format().layout(), SampleLayout::BGR8);
}

#[test]
fn try_into_vec_zero_copy_preserves_self_on_error_and_strided_gather_preserves_all_bytes() {
    // 1. Padded-stride U8 RGB8 buffer: try_into_vec_zero_copy::<[u8; 3]> must fail
    // AND leave the returned PixelBuf completely intact (no premature truncation!).
    let raw = vec![
        10, 20, 30, 40, 50, 60, 0xEE, 0xFF, // row 0 (2 px = 6B, stride = 8B)
        70, 80, 90, 100, 110, 120, 0xEE, 0xFF, // row 1
    ];
    let buf =
        PixelBuf::from_storage_parts(PixelStorage::W1(raw), 0, 2, 2, 8, PixelFormat::RGB8_SRGB)
            .unwrap();
    let recovered = match buf.into_vec_zero_copy::<[u8; 3]>() {
        Ok(_) => panic!("strided buffer must not zero-copy cast to tight Vec<[u8; 3]>"),
        Err(b) => b,
    };
    assert_eq!(recovered.as_view().row(0), &[10, 20, 30, 40, 50, 60]);
    assert_eq!(recovered.as_view().row(1), &[70, 80, 90, 100, 110, 120]);

    // 2. Tight Vec<u8> -> Vec<u32> must fail (alignment mismatch) AND preserve self untouched!
    let tight_rgba = PixelBuf::from_typed(
        vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        2,
        2,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    let recovered2 = match tight_rgba.into_vec_zero_copy::<u32>() {
        Ok(_) => panic!("Vec<u8> must never zero-copy cast to Vec<u32> (alignment mismatch)"),
        Err(b) => b,
    };
    assert_eq!(recovered2.as_view().row(0), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(
        recovered2.as_view().row(1),
        &[9, 10, 11, 12, 13, 14, 15, 16]
    );

    // 3. Strided try_into_vec::<[u16; 2]> where row_bytes = 6 (not a multiple of 4!)
    // must sequentially gather ALL row bytes without dropping trailing bytes.
    // 2 rows x 6 bytes = 12 bytes = 3 elements of [u16; 2].
    let mut raw2 = Vec::new();
    for v in [1u16, 2, 3] {
        raw2.extend_from_slice(&v.to_ne_bytes());
    }
    raw2.extend_from_slice(&[0xAA, 0xBB]);
    for v in [4u16, 5, 6] {
        raw2.extend_from_slice(&v.to_ne_bytes());
    }
    raw2.extend_from_slice(&[0xCC, 0xDD]);
    let strided =
        PixelBuf::from_storage_parts(PixelStorage::W1(raw2), 0, 2, 2, 8, PixelFormat::RGB8_SRGB)
            .unwrap();
    let gathered: Vec<[u16; 2]> = strided.into_vec::<[u16; 2]>().unwrap();
    assert_eq!(gathered, vec![[1, 2], [3, 4], [5, 6]]);
}

#[cfg(panic = "unwind")]
#[test]
#[should_panic]
fn pixel_buf_source_row_panics_out_of_bounds_even_with_trailing_capacity() {
    let buf = PixelBuf::from_storage_parts(
        PixelStorage::W1(vec![0u8; 2 * 4 * 3]),
        0,
        2,
        1,
        6,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    let _ = PixelSource::source_row(&buf, 1);
}

#[cfg(panic = "unwind")]
#[test]
#[should_panic]
fn pixel_buf_sink_row_mut_panics_out_of_bounds_even_with_trailing_capacity() {
    let mut buf = PixelBuf::from_storage_parts(
        PixelStorage::W1(vec![0u8; 2 * 4 * 3]),
        0,
        2,
        1,
        6,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    let _ = PixelSink::sink_row_mut(&mut buf, 1);
}

#[test]
fn banded_buf_rejects_zero_band_bytes_and_tracks_facts_across_child_bands() {
    assert!(BandedBuf::new(4, 4, PixelFormat::RGBA8_SRGB, BandSizing::MaxBandBytes(0)).is_err());
    assert!(BandedBuf::new(4, 4, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(0)).is_err());

    let mut banded =
        BandedBuf::new(4, 4, PixelFormat::RGBA8_SRGB, BandSizing::MaxBandBytes(32)).unwrap();
    assert!(banded.band_count() >= 2);
    let fixed_rows =
        BandedBuf::new(4, 5, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(2)).unwrap();
    assert_eq!(fixed_rows.rows_per_band(), 2);
    assert_eq!(fixed_rows.band_count(), 3);

    // Attach claims via sink_finish -> propagates to parent AND child bands.
    let claims = SampleClaims::NONE.with_all_opaque(true);
    banded.sink_finish(claims, HdrMetadata::default());
    assert!(banded.attached_claims().all_opaque);
    assert!(banded.band_views().all(|b| b.attached_claims().all_opaque));

    // Mutating row 2 via PixelSink::sink_row_mut must clear parent and mutated child band claims
    // while leaving untouched bands' attached claims intact!
    let r = PixelSink::sink_row_mut(&mut banded, 2).unwrap();
    r[3] = 0;
    assert!(!banded.attached_claims().all_opaque);
    let mut y_acc = 0u32;
    for b in banded.band_views() {
        let bh = b.height();
        if 2 >= y_acc && 2 < y_acc + bh {
            assert!(
                !b.attached_claims().all_opaque,
                "child band containing mutated row 2 must have cleared claims"
            );
        } else {
            assert!(
                b.attached_claims().all_opaque,
                "untouched child band must preserve its attached claims"
            );
        }
        y_acc += bh;
    }
}

#[test]
fn bit_packing_validate_rejects_overlapping_masks_and_unused_nonzero_slots() {
    // Overlapping bitfields: ch0 = bits 0..10, ch1 = bits 8..18 (overlaps bits 8..10!)
    let overlap = BitPacking::Bitfields {
        bits: [10, 10, 10, 0],
        shifts: [0, 8, 20, 0],
    };
    assert!(overlap.validate(SampleType::U32, 3).is_err());

    // Unused channel slot (components = 3, but slot 3 has bits=2 / shift=30)
    let unused_nonzero = BitPacking::Bitfields {
        bits: [10, 10, 10, 2],
        shifts: [0, 10, 20, 30],
    };
    assert!(unused_nonzero.validate(SampleType::U32, 3).is_err());

    let unused_shift = BitPacking::Bitfields {
        bits: [10, 10, 10, 0],
        shifts: [0, 10, 20, 30],
    };
    assert!(unused_shift.validate(SampleType::U32, 3).is_err());

    // Valid RGB10A2 (4 components) still passes.
    assert!(BitPacking::RGB10A2.validate(SampleType::U32, 4).is_ok());
}

#[test]
fn image_spec_validate_rejects_hlg_display_on_gray_and_icc_signature_mismatch() {
    let gray_hlg_display = PixelFormat::new(
        SampleLayout::GRAYF32,
        ColorSpace::Gray {
            transfer: Transfer::Hlg(HlgMode::Display(
                zenpixels::HlgRendering::REFERENCE_1000_NIT,
            )),
            range: SignalRange::Full,
            alpha: AlphaMode::None,
            diffuse_white: None,
        },
    );
    assert!(
        gray_hlg_display.is_err(),
        "HLG Display OOTF is undefined on Gray"
    );

    // Minimal structurally valid 132-byte ICC header with 'GRAY' at 16..20, 'mntr' at 12..16,
    // 'acsp' at 36..40, declared size = 132, and tag count = 0.
    let mut gray_icc = vec![0u8; 132];
    gray_icc[0..4].copy_from_slice(&132u32.to_be_bytes());
    gray_icc[12..16].copy_from_slice(b"mntr");
    gray_icc[16..20].copy_from_slice(b"GRAY");
    gray_icc[36..40].copy_from_slice(b"acsp");
    #[cfg(feature = "icc")]
    assert_eq!(
        zenpixels::IccColorSpace::from_icc(&gray_icc),
        Some(IccColorSpace::Gray)
    );

    // Truncated 128-byte ICC (missing 4-byte tag count / zero declared size) MUST be rejected!
    let truncated_icc = vec![0u8; 128];
    let trunc_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::Icc {
            profile: Arc::from(truncated_icc.as_slice()),
            color_channels: 1,
            alpha: AlphaMode::None,
            intent: RenderingIntent::Perceptual,
        },
    );
    assert!(
        trunc_spec.is_err(),
        "truncated 128-byte ICC must fail structural validation"
    );

    // Gray ICC attached to RGB8 layout must be rejected!
    let mismatch = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::Icc {
            profile: Arc::from(gray_icc.as_slice()),
            color_channels: 3,
            alpha: AlphaMode::None,
            intent: RenderingIntent::Perceptual,
        },
    );
    assert!(
        mismatch.is_err(),
        "GRAY ICC profile must be rejected on 3-channel RGB layout"
    );

    // Matching Gray ICC on Gray8 layout succeeds.
    let matched = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::Icc {
            profile: Arc::from(gray_icc.as_slice()),
            color_channels: 1,
            alpha: AlphaMode::None,
            intent: RenderingIntent::Perceptual,
        },
    )
    .unwrap();
    assert!(matched.validate().is_ok());
}

#[cfg(feature = "icc")]
#[test]
fn icc_from_icc_for_intent_rejects_absolute_colorimetric() {
    let fake_icc = vec![0u8; 128];
    assert!(
        zenpixels::icc::IccIdentification::from_icc_for_intent(
            &fake_icc,
            RenderingIntent::AbsoluteColorimetric,
            zenpixels::icc::IccMatchTolerance::RelaxedTrc,
        )
        .is_none()
    );
}

#[cfg(feature = "image")]
#[test]
fn image_srgb_defaults_preserve_channel_roles() {
    use zenpixels::ChannelOrder;

    // `try_image_srgb_default_color` distinguishes Bgr (no alpha), Rgbx/Bgrx (Undefined),
    //    Rgba/Bgra (Straight), Gray/GrayAlpha, and refuses Cmyk / Generic!
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Rgb)
            .unwrap()
            .alpha(),
        AlphaMode::None
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Bgr)
            .unwrap()
            .alpha(),
        AlphaMode::None
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Rgba)
            .unwrap()
            .alpha(),
        AlphaMode::Straight
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Bgra)
            .unwrap()
            .alpha(),
        AlphaMode::Straight
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Rgbx)
            .unwrap()
            .alpha(),
        AlphaMode::Undefined
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Bgrx)
            .unwrap()
            .alpha(),
        AlphaMode::Undefined
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Gray),
        Some(ColorSpace::GRAY_SRGB)
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Cmyk),
        None
    );
    assert_eq!(
        PixelBuf::try_image_srgb_default_color(ChannelOrder::Generic(4)),
        None
    );
}

#[test]
fn stage_d_api_clarity_regressions() {
    use zenpixels::{Chromaticity, ColorOrigin, InPlaceTransformDecision, InPlaceTransformOutput};

    // `InPlaceTransformDecision::{Unchanged, Updated}` contract on `PixelBuf::transform_in_place`.
    let mut buf =
        PixelBuf::from_typed(vec![10u8, 20, 30, 255], 1, 1, PixelFormat::RGBA8_SRGB).unwrap();
    buf.transform_in_place(|_, _| InPlaceTransformDecision::Unchanged)
        .unwrap();
    assert_eq!(buf.format(), &PixelFormat::RGBA8_SRGB);

    buf.transform_in_place(|bytes, input| {
        bytes[3] = 255;
        InPlaceTransformDecision::Updated(InPlaceTransformOutput {
            stride_bytes: input.stride_bytes,
            format: PixelFormat::new(
                SampleLayout::RGBA8,
                ColorSpace::SRGB_ALPHA.with_alpha(AlphaMode::Opaque),
            )
            .unwrap(),
            origin: ColorOrigin::assumed(),
            claims: SampleClaims::NONE.with_all_opaque(true),
        })
    })
    .unwrap();
    assert_eq!(buf.format().color().alpha(), AlphaMode::Opaque);
    assert!(buf.attached_claims().all_opaque);

    // `Chromaticity::new_unbounded_primary` accepts imaginary AP0 primaries while `new` rejects them.
    assert!(Chromaticity::new(0.0001, -0.0770).is_none());
    assert!(Chromaticity::new_unbounded_primary(0.0001, -0.0770).is_some());

    // `HashInclusions::default()` is `PixelsAndColor` (facts-independent).
    #[cfg(feature = "hash")]
    {
        assert_eq!(
            zenpixels::HashInclusions::default(),
            zenpixels::HashInclusions::PixelsAndColor
        );
    }
}

#[test]
fn dual_layer_hdr_and_planes_enforce_invariants() {
    use core::num::NonZeroU32;
    use zenpixels::{
        ChannelOrder, Chromaticity, Cicp, CustomPrimaries, GainMapChannels, GainMapColorSpace,
        GainMapComponent, GainMapDirection, Gamma, Orientation, Primaries, SignedFraction,
        UnsignedFraction, WhitePoint,
    };

    let untagged_gm_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::Untagged {
            total_channels: 1,
            alpha: AlphaMode::None,
        },
    )
    .unwrap();
    let valid_base = PixelBuf::new(4, 4, PixelFormat::RGB8_SRGB).unwrap();
    let valid_gm = PixelBuf::new(2, 2, untagged_gm_spec.clone()).unwrap();
    let valid_meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    let hdr = ImageBuf::with_gain_map(valid_base, valid_gm, valid_meta, None)
        .unwrap()
        .with_orientation(Orientation::Rotate90);
    assert_eq!(hdr.primary().width(), 4);
    assert_eq!(hdr.groups()[0].raster().width(), 2);
    assert_eq!(hdr.orientation(), Orientation::Rotate90);
    let view = hdr.as_view();
    assert_eq!(view.primary().width(), 4);
    assert_eq!(view.groups()[0].raster().width(), 2);
    assert_eq!(view.orientation(), Orientation::Rotate90);
    drop(view);
    let parts = hdr.into_parts();
    assert_eq!(parts.0.height(), 4);
    assert_eq!(parts.1.as_slice()[0].raster().height(), 2);
    assert_eq!(parts.0.orientation(), Orientation::Rotate90);
    assert!(matches!(
        parts.1.as_slice()[0].role(),
        zenpixels::GroupRole::GainMap {
            alternate_color: None,
            ..
        }
    ));

    // Non-RGB/Gray/ICC base (CMYK) rejected; transfer-tagged gain map rejected; bitfields gain map rejected.
    let cmyk_base = PixelBuf::new(4, 4, PixelFormat::cmyk8(None).unwrap()).unwrap();
    let ok_gm = PixelBuf::new(2, 2, untagged_gm_spec.clone()).unwrap();
    assert!(
        ImageBuf::with_gain_map(
            cmyk_base,
            ok_gm,
            GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            None
        )
        .is_err()
    );

    let ok_base = PixelBuf::new(4, 4, PixelFormat::RGB8_SRGB).unwrap();
    let srgb_gm = PixelBuf::new(2, 2, PixelFormat::GRAY8_SRGB).unwrap();
    assert!(
        ImageBuf::with_gain_map(
            ok_base,
            srgb_gm,
            GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            None
        )
        .is_err(),
        "ISO 21496-1 gain map must be ColorSpace::Untagged (numeric, no transfer curve)"
    );

    let ok_base2 = PixelBuf::new(4, 4, PixelFormat::RGB8_SRGB).unwrap();
    let rgb565_gm = PixelBuf::new(
        2,
        2,
        PixelFormat::new(
            SampleLayout::RGB565,
            ColorSpace::Untagged {
                total_channels: 3,
                alpha: AlphaMode::None,
            },
        )
        .unwrap(),
    )
    .unwrap();
    assert!(
        ImageBuf::with_gain_map(
            ok_base2,
            rgb565_gm,
            GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            None
        )
        .is_err()
    );

    // Exact unreduced rationals preserved lossless without GCD reduction, and invalid metadata rejected.
    let unreduced = SignedFraction::new(2, NonZeroU32::new(4).unwrap());
    assert_eq!(unreduced.numerator, 2);
    assert_eq!(unreduced.denominator.get(), 4);
    assert!(
        GainMapComponent::new(
            SignedFraction::ZERO,
            SignedFraction::new(2, NonZeroU32::new(1).unwrap()),
            UnsignedFraction::ZERO,
            SignedFraction::ZERO,
            SignedFraction::ZERO,
        )
        .is_none()
    );
    assert!(
        GainMapComponent::new(
            SignedFraction::new(3, NonZeroU32::new(1).unwrap()),
            SignedFraction::new(1, NonZeroU32::new(1).unwrap()),
            UnsignedFraction::ONE,
            SignedFraction::ZERO,
            SignedFraction::ZERO,
        )
        .is_none()
    );
    // Reverse direction (HDR base -> SDR alternate) accepted!
    let rev = GainMapMetadata::new(
        GainMapChannels::Shared(
            GainMapComponent::new(
                SignedFraction::new(-2, NonZeroU32::new(1).unwrap()),
                SignedFraction::ZERO,
                UnsignedFraction::ONE,
                SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
                SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
            )
            .unwrap(),
        ),
        UnsignedFraction::new(2, NonZeroU32::new(1).unwrap()),
        UnsignedFraction::ZERO,
        GainMapColorSpace::Base,
    )
    .unwrap();
    assert_eq!(rev.direction(), Some(GainMapDirection::Reverse));

    // DCI-P3 (CICP CP 11) vs Display P3 (CICP CP 12) + Bradford adaptation + CustomPrimaries + Gamma + XYZ.
    assert_eq!(Primaries::DciP3.to_cicp(), Some(11));
    assert_eq!(Primaries::DisplayP3.to_cicp(), Some(12));
    assert_eq!(Cicp::DCI_P3_SRGB.color_primaries, 11);
    assert_eq!(Cicp::DCI_P3_CINEMA.color_primaries, 11);
    assert_eq!(Cicp::DCI_P3_CINEMA.transfer_characteristics, 17);
    let dci_to_srgb = Primaries::DciP3.gamut_matrix_to(Primaries::Bt709).unwrap();
    let dp3_to_srgb = Primaries::DisplayP3
        .gamut_matrix_to(Primaries::Bt709)
        .unwrap();
    // D65 white in DCI-P3 (adapted from DCI theater white) differs from Display P3 matrix!
    assert_ne!(dci_to_srgb, dp3_to_srgb);
    // White (1,1,1) in DCI-P3 maps to white (1,1,1) in sRGB under Bradford adaptation!
    for row in dci_to_srgb {
        let sum = row[0] + row[1] + row[2];
        assert!((sum - 1.0).abs() < 1e-4, "DCI-P3 white sum={sum}");
    }
    let prophoto = CustomPrimaries::new(
        (0.7347, 0.2653),
        (0.1596, 0.8404),
        (0.0366, 0.0001),
        Chromaticity::D50.xy(),
    )
    .unwrap();
    let pp_to_srgb = prophoto
        .gamut_matrix_to(Primaries::Bt709.to_custom().unwrap())
        .unwrap();
    for row in pp_to_srgb {
        let sum = row[0] + row[1] + row[2];
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "ProPhoto D50->D65 white sum={sum}"
        );
    }
    // A01: H.273 TC17 (SMPTE ST 428-1 DCI Cinema) has 52.37/48 white scale inside the curve,
    // distinct from pure Gamma::DCI_2_6 (power 2.6 with unit white).
    assert_eq!(Transfer::DciCinema.to_cicp(), Some(17));
    assert_eq!(Transfer::from_cicp(17), Some(Transfer::DciCinema));
    assert_eq!(Transfer::Gamma(Gamma::DCI_2_6).to_cicp(), None);
    assert_eq!(Transfer::Gamma(Gamma::GAMMA_1_8).to_cicp(), None);

    // ColorSpace::Xyz & CMYKA validation + U32 20-bit Lsb packing.
    let xyz_spec = PixelFormat::new(
        SampleLayout::XYZF32,
        ColorSpace::Xyz {
            white_point: WhitePoint::E,
            alpha: AlphaMode::None,
            diffuse_white: None,
        },
    )
    .unwrap();
    assert!(xyz_spec.validate().is_ok());
    let cmyka_spec = PixelFormat::new(
        SampleLayout::CMYKA8,
        ColorSpace::Cmyk {
            icc: None,
            inverted: false,
            alpha: AlphaMode::Straight,
        },
    )
    .unwrap();
    assert!(cmyka_spec.validate().is_ok());
    assert_eq!(ChannelOrder::Cmyka.channels(), 5);
    assert!(
        BitPacking::lsb(20)
            .unwrap()
            .validate(SampleType::U32, 3)
            .is_ok()
    );
    assert!(
        BitPacking::lsb(32)
            .unwrap()
            .validate(SampleType::U32, 3)
            .is_err()
    );

    // Sealed PlaneView & PlaneBuf validation, plus 5-plane CMYKA+Extra spillover (>4 inline).
    let y_spec = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    assert!(PlaneView::new(&[0u8; 4], 4, 2, 4, y_spec).is_err());
    let pv = PlaneView::new(&[0u8; 8], 4, 2, 4, y_spec).unwrap();
    let planar = PlanarView::new(4, 2, &[pv]).unwrap();
    assert_eq!(planar.planes().len(), 1);

    let op = PlaneBuf::from_storage(PixelStorage::W1(vec![0u8; 8]), 4, 2, 4, y_spec).unwrap();
    let pbuf = PlanarBuf::from_planes(4, 2, vec![op]).unwrap();
    assert_eq!(pbuf.planes().len(), 1);

    let six_specs = [
        PlaneFormat::new(PlaneRole::Cyan, SampleType::U8),
        PlaneFormat::new(PlaneRole::Magenta, SampleType::U8),
        PlaneFormat::new(PlaneRole::Yellow, SampleType::U8),
        PlaneFormat::new(PlaneRole::Key, SampleType::U8),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
    ];
    let primary = PlanarBuf::new(4, 2, &six_specs).unwrap();
    let mut six_buf = ImageBuf::from_primary(primary.into());
    six_buf
        .add_group(
            zenpixels::GroupRole::Data { id: 0, name: None },
            zenpixels::GridRegistration::CoSited,
            PixelBuf::from_typed(
                vec![0u16; 8],
                4,
                2,
                PixelFormat::new(
                    SampleLayout::GRAY16,
                    ColorSpace::Untagged {
                        total_channels: 1,
                        alpha: AlphaMode::None,
                    },
                )
                .unwrap(),
            )
            .unwrap()
            .into(),
        )
        .unwrap();
    assert_eq!(
        six_buf.primary().planes().unwrap().len() + six_buf.groups().len(),
        6
    );
    let six_view = six_buf.as_view();
    assert_eq!(
        six_view.primary().planes().unwrap().len() + six_view.groups().len(),
        6
    );
    assert!(matches!(
        six_view.groups()[0].role(),
        zenpixels::GroupRole::Data { id: 0, .. }
    ));
}

#[cfg(feature = "image")]
#[test]
fn image_crate_interop_propagates_p3_cicp_and_rejects_mismatches() {
    let p3_spec = PixelFormat::new(SampleLayout::RGB8, ColorSpace::DISPLAY_P3).unwrap();
    let mut buf = PixelBuf::new(2, 1, p3_spec).unwrap();
    buf.as_view_mut()
        .row_mut(0)
        .copy_from_slice(&[255, 0, 0, 0, 255, 0]);

    // Exporting RGBA PixelBuf into image::Rgb<u8> must fail!
    let rgba_buf = PixelBuf::new(2, 1, PixelFormat::RGBA8_SRGB).unwrap();
    assert!(rgba_buf.into_image_buffer::<image::Rgb<u8>>().is_err());

    // Exporting Display P3 RGB8 sets Display P3 CICP on the resulting ImageBuffer.
    let img = buf.into_image_buffer::<image::Rgb<u8>>().unwrap();
    assert_eq!(img.color_space(), image::metadata::Cicp::DISPLAY_P3);

    // from_rgb8_image_buffer rejects contradictory ColorSpace::SRGB on a Display P3 ImageBuffer!
    assert!(PixelBuf::from_rgb8_image_with_color(img.clone(), ColorSpace::SRGB).is_err());

    // from_rgb8_image preserves Display P3!
    let roundtripped = PixelBuf::from_rgb8_image(img).unwrap();
    assert_eq!(
        roundtripped.format().color().to_cicp_lossy(),
        Some(zenpixels::Cicp::DISPLAY_P3)
    );
    assert_eq!(roundtripped.as_view().row(0), &[255, 0, 0, 0, 255, 0]);

    // from_dynamic_image_with_color overrides untagged sRGB default on Rgb32F.
    let dyn_f32 = image::DynamicImage::ImageRgb32F(image::ImageBuffer::from_pixel(
        1,
        1,
        image::Rgb([0.5f32, 0.25, 0.125]),
    ));
    let linear_f32 =
        PixelBuf::from_dynamic_image_with_color(dyn_f32, ColorSpace::LINEAR_SRGB).unwrap();
    assert_eq!(linear_f32.format().color(), &ColorSpace::LINEAR_SRGB);
}

#[test]
fn f32_fact_reduction_matches_scalar_classification() {
    let witnesses = [
        -0.0,
        0.0,
        -1.0,
        1.0,
        1.25,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xffc0_0001),
    ];
    for witness in witnesses {
        let mut row = [0.5; 129];
        row[97] = witness;
        let claims = FloatClaims::measure_f32_slice(&row);
        assert_eq!(
            claims.contains(FloatClaims::NO_NAN),
            row.iter().all(|x| !x.is_nan())
        );
        assert_eq!(
            claims.contains(FloatClaims::NO_INFINITE),
            row.iter().all(|x| !x.is_infinite())
        );
        assert_eq!(
            claims.contains(FloatClaims::NO_SUBNORMALS),
            row.iter().all(|x| !x.is_subnormal())
        );
        assert_eq!(
            claims.contains(FloatClaims::NON_NEGATIVE),
            row.iter().all(|&x| x >= 0.0)
        );
        assert_eq!(
            claims.contains(FloatClaims::POSITIVE),
            row.iter().all(|&x| x > 0.0)
        );
        assert_eq!(
            claims.contains(FloatClaims::AT_MOST_ONE),
            row.iter().all(|&x| x <= 1.0)
        );
    }
}

#[test]
fn stage_c_float_claims_f16_and_exact_depth_helpers() {
    // Subnormal f32 in [0, 1] satisfies UNIT_INTERVAL, NOT NORMAL_UNIT_INTERVAL.
    let subnormal_f32 = f32::from_bits(1);
    let ff = FloatClaims::measure_f32_slice(&[0.0, subnormal_f32, 0.5, 1.0]);
    assert!(ff.is_unit_interval());
    assert!(!ff.is_normal_unit_interval());
    assert!(!ff.contains(FloatClaims::NO_SUBNORMALS));

    // Normal f32 in [0, 1] satisfies BOTH UNIT_INTERVAL and NORMAL_UNIT_INTERVAL.
    let ff_norm = FloatClaims::measure_f32_slice(&[0.0, 0.5, 1.0]);
    assert!(ff_norm.is_unit_interval());
    assert!(ff_norm.is_normal_unit_interval());

    // F16 measure_float_claims classifies normal, subnormal, >1.0, and NaN accurately.
    let f16_sub = F16Sample::from_bits(0x0001); // smallest positive f16 subnormal
    let f16_buf_sub = PixelBuf::from_typed(
        vec![F16Sample::ZERO, f16_sub, F16Sample::ONE],
        1,
        1,
        PixelFormat::RGBF16_LINEAR,
    )
    .unwrap();
    let f16_sub_claims = f16_buf_sub.as_view().measure_float_claims();
    assert!(f16_sub_claims.is_unit_interval());
    assert!(!f16_sub_claims.is_normal_unit_interval());

    let f16_buf_norm = PixelBuf::from_typed(
        vec![F16Sample::ZERO, F16Sample::from_f32(0.5), F16Sample::ONE],
        1,
        1,
        PixelFormat::RGBF16_LINEAR,
    )
    .unwrap();
    assert!(
        f16_buf_norm
            .as_view()
            .measure_float_claims()
            .is_normal_unit_interval()
    );

    let f16_nan = PixelBuf::from_typed(
        vec![
            F16Sample::from_bits(0x7E00),
            F16Sample::ZERO,
            F16Sample::ONE,
        ],
        1,
        1,
        PixelFormat::RGBF16_LINEAR,
    )
    .unwrap();
    assert!(!f16_nan.as_view().measure_float_claims().is_finite());

    // ExactDepth::new_opaque + SampleClaims::is_color_exact_at
    let d8 = ExactDepth::new_opaque(SampleType::U16, SignalRange::Full, 8).unwrap();
    assert_eq!(d8.color_bits(), 8);
    assert_eq!(d8.alpha_bits(), 16); // matches ExactDepth::measure on alpha-free U16 formats
    let sf = SampleClaims::NONE.with_depth(Some(d8));
    assert!(sf.is_color_exact_at(8));
    assert!(!sf.is_color_exact_at(4));
    assert!(!SampleClaims::NONE.is_color_exact_at(8));
}

#[test]
fn in_place_claims_and_mutate_with_claims_are_atomic_and_panic_safe() {
    use alloc::sync::Arc;
    use zenpixels::{
        AlphaMode, BufferError, ColorOrigin, ColorSpace, InPlaceTransformDecision,
        InPlaceTransformOutput, PixelBuf, PixelFormat, SampleClaims, SampleLayout,
    };

    // 4.1: InPlaceTransformInput carries starting claims; Unchanged restores claims; Updated commits new claims.
    let mut buf = PixelBuf::from_typed(
        vec![10u8, 20, 30, 255, 40, 50, 60, 255],
        2,
        1,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));

    buf.transform_in_place(|_bytes, input| {
        assert!(
            input.claims.all_opaque,
            "starting claims must be passed into transform_in_place"
        );
        InPlaceTransformDecision::Unchanged
    })
    .unwrap();
    assert!(
        buf.attached_claims().all_opaque,
        "Unchanged must preserve starting claims"
    );

    // Validation failure after mutating bytes MUST clear claims (never leave stale claims behind).
    let bad = buf.transform_in_place(|bytes, input| {
        bytes[3] = 0; // mutated!
        InPlaceTransformDecision::Updated(InPlaceTransformOutput {
            stride_bytes: 1, // too small -> fails validation
            format: input.format.clone(),
            origin: input.origin.clone(),
            claims: input.claims,
        })
    });
    assert!(matches!(
        bad.unwrap_err().error(),
        BufferError::StrideTooSmall
    ));
    assert_eq!(
        buf.attached_claims(),
        SampleClaims::NONE,
        "failed transform_in_place must not leave stale claims"
    );

    #[cfg(panic = "unwind")]
    {
        // Panic inside transform_in_place MUST clear claims (never leave stale claims behind).
        buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = buf.transform_in_place(|bytes, input| {
                assert!(input.claims.all_opaque);
                bytes[3] = 128;
                panic!("boom mid-transform");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(
            buf.attached_claims(),
            SampleClaims::NONE,
            "panicking transform_in_place must clear claims"
        );
    }

    // 4.2: mutate_with_claims receives (PixelViewMut, old_claims), works over External CoW, and commits returned claims.
    let ext_bytes: Arc<[u8]> = Arc::from([10u8, 20, 30, 128, 40, 50, 60, 200]);
    let mut ext_buf = PixelBuf::from_external(ext_bytes, 2, 1, 8, PixelFormat::RGBA8_SRGB).unwrap();
    ext_buf.assume_claims(SampleClaims::NONE.with_all_grayscale(false));

    ext_buf
        .mutate_with_claims(|mut view, old_claims| {
            assert!(!old_claims.all_opaque);
            for px in view.row_as_mut::<[u8; 4]>(0)? {
                px[3] = 255;
            }
            Ok(old_claims.with_all_opaque(true).with_binary_alpha(true))
        })
        .unwrap();
    assert!(ext_buf.attached_claims().all_opaque);
    assert!(ext_buf.attached_claims().binary_alpha);
    assert_eq!(ext_buf.row_as::<[u8; 4]>(0).unwrap()[0][3], 255);

    // Returning Err from mutate_with_claims clears claims safely.
    let err = ext_buf.mutate_with_claims(|mut view, old_claims| {
        assert!(old_claims.all_opaque);
        view.row_mut(0)[3] = 0;
        let _ = view.row_samples_mut::<u16>(0)?; // triggers IncompatibleLayout
        Ok(old_claims)
    });
    assert!(matches!(
        err.unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert_eq!(ext_buf.attached_claims(), SampleClaims::NONE);

    #[cfg(panic = "unwind")]
    {
        // Panicking inside mutate_with_claims clears claims safely.
        ext_buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ext_buf.mutate_with_claims(|mut view, old_claims| {
                assert!(old_claims.all_opaque);
                view.row_mut(0)[3] = 42;
                panic!("boom mid-mutate");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(ext_buf.attached_claims(), SampleClaims::NONE);
    }

    // Successful Updated commit preserves caller-provided claims & origin.
    let mut ok_buf =
        PixelBuf::from_typed(vec![1u8, 2, 3, 255], 1, 1, PixelFormat::RGBA8_SRGB).unwrap();
    ok_buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));
    ok_buf
        .transform_in_place(|_bytes, input| {
            assert!(input.claims.all_opaque);
            InPlaceTransformDecision::Updated(InPlaceTransformOutput {
                stride_bytes: input.stride_bytes,
                format: PixelFormat::new(
                    SampleLayout::RGBA8,
                    ColorSpace::SRGB_ALPHA.with_alpha(AlphaMode::Opaque),
                )
                .unwrap(),
                origin: ColorOrigin::assumed(),
                claims: input.claims.with_binary_alpha(true),
            })
        })
        .unwrap();
    assert!(ok_buf.attached_claims().all_opaque);
    assert!(ok_buf.attached_claims().binary_alpha);
}

#[test]
fn typed_and_sample_slice_accessors_cover_buf_view_mut_transmute_and_bitpacking() {
    use alloc::sync::Arc;
    use zenpixels::{
        AlphaMode, BitPacking, BitPackingAccess, BitPackingRead, BitPackingTransform, BufferError,
        ChannelOrder, ColorSpace, F16Sample, PixelBuf, PixelFormat, RowAlign, SampleClaims,
        SampleLayout, SampleType,
    };

    // 2.1, 2.2, 2.3 on native u16 RGB16 buffer (tightly packed)
    let mut buf = PixelBuf::from_typed(
        vec![
            100u16, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
        ],
        2,
        2,
        PixelFormat::RGB16_SRGB,
    )
    .unwrap();
    buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));

    assert!(buf.is_contiguous());
    assert_eq!(
        buf.row_as::<u16>(0).unwrap(),
        &[100, 200, 300, 400, 500, 600]
    );
    assert_eq!(
        buf.row_samples::<u16>(1).unwrap(),
        &[700, 800, 900, 1000, 1100, 1200]
    );
    assert_eq!(
        buf.row_as::<[u16; 3]>(0).unwrap(),
        &[[100, 200, 300], [400, 500, 600]]
    );
    assert_eq!(buf.as_contiguous_samples::<u16>().unwrap().len(), 12);
    assert_eq!(buf.as_contiguous_typed::<[u16; 3]>().unwrap().len(), 4);
    assert_eq!(buf.as_contiguous_typed::<u16>().unwrap().len(), 12);

    // Mismatched layout rejection MUST NOT clear cached SampleClaims!
    assert!(matches!(
        buf.try_cow_row_samples_mut::<u8>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert!(matches!(
        buf.try_cow_row_as_mut::<[u16; 4]>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert!(
        buf.attached_claims().all_opaque,
        "rejected mutable borrow must preserve claims"
    );

    // Explicit safe POD transmute allows viewing RGB16 as raw &[u8] or &[u32] when aligned.
    assert_eq!(buf.row_transmute::<u8>(0).unwrap().len(), 12);
    assert_eq!(buf.as_contiguous_transmute::<u8>().unwrap().len(), 24);

    // Mutate via PixelBuf::try_cow_contiguous_samples_mut and PixelViewMut::as_contiguous_typed_mut
    buf.try_cow_contiguous_samples_mut::<u16>().unwrap()[0] = 777;
    assert_eq!(buf.attached_claims(), SampleClaims::NONE);
    assert_eq!(buf.row_samples::<u16>(0).unwrap()[0], 777);

    {
        let mut vm = buf.try_cow_view_mut().unwrap();
        assert!(vm.is_contiguous());
        vm.as_contiguous_typed_mut::<[u16; 3]>().unwrap()[3] = [1, 2, 3];
        vm.as_contiguous_typed_mut::<[u16; 3]>().unwrap()[2] = [4, 5, 6];
        vm.as_contiguous_samples_mut::<u16>().unwrap()[3] = 888;
    }
    assert_eq!(
        buf.row_as::<[u16; 3]>(0).unwrap(),
        &[[777, 200, 300], [888, 500, 600]]
    );
    assert_eq!(buf.row_as::<[u16; 3]>(1).unwrap(), &[[4, 5, 6], [1, 2, 3]]);

    // Packed-word layout (RGB10A2): default row_as/row_samples FAIL; explicit PassThrough works.
    let packed = PixelBuf::new(
        2,
        1,
        PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        packed.row_samples::<u32>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert!(matches!(
        packed.row_as::<u32>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert_eq!(
        packed
            .row_as_with::<u32>(0, BitPackingAccess::PassThrough)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        packed
            .row_samples_with::<u32>(0, BitPackingAccess::PassThrough)
            .unwrap()
            .len(),
        2
    );
    // Even PassThrough still rejects wrong SampleType (u16 on U32 RGB10A2)!
    assert!(matches!(
        packed
            .row_samples_with::<u16>(0, BitPackingAccess::PassThrough)
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    ));

    // BitPacking::P010 (10-bit MSB-shifted in U16 container): Fail, PassThrough, Norm, and PrePost!
    let p010_fmt = PixelFormat::new(
        SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::SRGB,
    )
    .unwrap();
    // 10-bit code 100 << 6 = 6400, 200 << 6 = 12800, 300 << 6 = 19200
    let mut p010 =
        PixelBuf::from_samples(vec![100u16 << 6, 200 << 6, 300 << 6], 1, 1, p010_fmt).unwrap();
    p010.assume_claims(SampleClaims::NONE.with_all_opaque(true));

    // Default row_samples & row_as FAIL on P010 without clearing claims.
    assert!(matches!(
        p010.row_samples::<u16>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert!(matches!(
        p010.row_as::<[u16; 3]>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    ));
    assert!(p010.attached_claims().all_opaque);

    // Explicit PassThrough reads raw P010 words as-is.
    assert_eq!(
        p010.row_samples_with::<u16>(0, BitPackingAccess::PassThrough)
            .unwrap(),
        &[100 << 6, 200 << 6, 300 << 6]
    );

    // Read-only visit_rows_with_packing: Fail, PassThrough, and Norm lambda.
    assert!(matches!(
        p010.visit_rows_with_packing::<u16, _, _>(BitPackingRead::fail(), |_, _| Ok(()))
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    ));
    let mut visited_norm = Vec::new();
    p010.visit_rows_with_packing::<u16, _, _>(
        BitPackingRead::norm(|packing, row: &mut [u16]| {
            assert_eq!(packing, BitPacking::P010);
            for s in row {
                *s >>= 6; // P010 -> 10-bit LSB code
            }
        }),
        |_y, row| {
            visited_norm.extend_from_slice(row);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(visited_norm, vec![100, 200, 300]);

    // Mutable mutate_rows_with_packing: Fail preserves facts; PrePost normalizes, mutates, denormalizes.
    assert!(matches!(
        p010.mutate_rows_with_packing::<u16, _, _, _>(BitPackingTransform::fail(), |_, _| Ok(()))
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    ));
    assert!(p010.attached_claims().all_opaque);

    p010.mutate_rows_with_packing::<u16, _, _, _>(
        BitPackingTransform::pre_post(
            |_packing, row: &mut [u16]| {
                for s in row {
                    *s >>= 6;
                }
            },
            |_packing, row: &mut [u16]| {
                for s in row {
                    *s <<= 6;
                }
            },
        ),
        |_y, row| {
            for s in row {
                *s += 1;
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        p010.row_samples_with::<u16>(0, BitPackingAccess::PassThrough)
            .unwrap(),
        &[101 << 6, 201 << 6, 301 << 6]
    );

    #[cfg(panic = "unwind")]
    {
        // Panic inside PrePost MUST still run denorm so storage stays valid P010 (not shifted LSB)!
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = p010.mutate_rows_with_packing::<u16, _, _, _>(
                BitPackingTransform::pre_post(
                    |_p, row: &mut [u16]| {
                        for s in row {
                            *s >>= 6;
                        }
                    },
                    |_p, row: &mut [u16]| {
                        for s in row {
                            *s <<= 6;
                        }
                    },
                ),
                |_y, row| {
                    row[0] = 500;
                    panic!("boom mid-row");
                },
            );
        }));
        assert!(panicked.is_err());
        assert_eq!(
            p010.row_samples_with::<u16>(0, BitPackingAccess::PassThrough)
                .unwrap(),
            &[500 << 6, 201 << 6, 301 << 6],
            "denorm guard must restore P010 shift even on panic"
        );
    }

    // Padded rows reject contiguous accessors cleanly while preserving row accessors.
    let mut padded = PixelBuf::new_aligned(
        3,
        2,
        PixelFormat::RGB16_SRGB,
        RowAlign::from_bytes(64, SampleType::U16).unwrap(),
    )
    .unwrap();
    padded.assume_claims(SampleClaims::NONE.with_all_opaque(true));
    assert!(!padded.is_contiguous());
    assert!(matches!(
        padded.as_contiguous_samples::<u16>().unwrap_err().error(),
        BufferError::StrideNotPixelAligned
    ));
    assert!(matches!(
        padded
            .try_cow_contiguous_typed_mut::<u16>()
            .unwrap_err()
            .error(),
        BufferError::StrideNotPixelAligned
    ));
    assert!(padded.attached_claims().all_opaque);
    padded.try_cow_row_samples_mut::<u16>(1).unwrap()[0] = 42;
    assert_eq!(padded.row_samples::<u16>(1).unwrap()[0], 42);

    // External immutable storage CoW + rejected borrow check
    let raw: Arc<[u8]> = Arc::from(bytemuck::cast_slice::<u16, u8>(&[
        10u16, 20, 30, 40, 50, 60,
    ]));
    let mut ext = PixelBuf::from_external(raw, 2, 1, 12, PixelFormat::RGB16_SRGB).unwrap();
    ext.assume_claims(SampleClaims::NONE.with_all_opaque(true));
    assert!(ext.try_cow_row_samples_mut::<f32>(0).is_err());
    assert!(ext.attached_claims().all_opaque);
    ext.try_cow_row_as_mut::<u16>(0).unwrap()[1] = 99;
    assert_eq!(ext.row_samples::<u16>(0).unwrap()[1], 99);

    // Full rgb::Rgb<S>, Rgba<S>, Bgr<S>, Bgra<S>, Gray<S>, GrayAlpha<S> support via row_as!
    #[cfg(feature = "rgb")]
    {
        use rgb::{Bgr, Bgra, Gray, GrayAlpha, Rgb, Rgba};

        let mut rgb16 = PixelBuf::from_typed(
            vec![Rgb::new(10u16, 20, 30), Rgb::new(40, 50, 60)],
            2,
            1,
            PixelFormat::RGB16_SRGB,
        )
        .unwrap();
        assert_eq!(
            rgb16.row_as::<Rgb<u16>>(0).unwrap()[0],
            Rgb::new(10, 20, 30)
        );
        assert_eq!(rgb16.as_contiguous_typed::<Rgb<u16>>().unwrap().len(), 2);
        rgb16.try_cow_row_as_mut::<Rgb<u16>>(0).unwrap()[1] = Rgb::new(7, 8, 9);
        assert_eq!(rgb16.row_as::<Rgb<u16>>(0).unwrap()[1], Rgb::new(7, 8, 9));
        // Wrong channel order (Bgr<u16> on RGB16) rejected by row_as!
        assert!(matches!(
            rgb16.row_as::<Bgr<u16>>(0).unwrap_err().error(),
            BufferError::IncompatibleLayout
        ));
        // Explicit row_transmute permits intentional raw-POD reinterpretation.
        assert_eq!(rgb16.row_transmute::<Bgr<u16>>(0).unwrap()[0].b, 10);

        // Bgra<u8> rejects Rgba<u8> via row_as / as_contiguous_typed!
        let mut bgra8 = PixelBuf::from_typed(
            vec![Bgra {
                b: 1u8,
                g: 2,
                r: 3,
                a: 255,
            }],
            1,
            1,
            PixelFormat::BGRA8_SRGB,
        )
        .unwrap();
        assert!(bgra8.row_as::<Rgba<u8>>(0).is_err());
        assert_eq!(bgra8.as_view().row_as::<Bgra<u8>>(0).unwrap()[0].r, 3);
        bgra8
            .as_view_mut()
            .as_contiguous_typed_mut::<Bgra<u8>>()
            .unwrap()[0]
            .b = 99;
        assert_eq!(bgra8.row_as::<Bgra<u8>>(0).unwrap()[0].b, 99);

        // Extended sample types: Rgb<i16>, Rgb<f64>, Rgb<F16Sample>, Gray<u16>, GrayAlpha<u16>, GrayA<f32>
        let rgb_i16_fmt = PixelFormat::new(
            SampleLayout::new(SampleType::I16, ChannelOrder::Rgb),
            ColorSpace::Untagged {
                total_channels: 3,
                alpha: AlphaMode::None,
            },
        )
        .unwrap();
        let rgb_i16 =
            PixelBuf::from_typed(vec![Rgb::new(-5i16, 0, 1234)], 1, 1, rgb_i16_fmt).unwrap();
        assert_eq!(
            rgb_i16.row_as::<Rgb<i16>>(0).unwrap()[0],
            Rgb::new(-5, 0, 1234)
        );

        let rgb_f64_fmt = PixelFormat::new(
            SampleLayout::new(SampleType::F64, ChannelOrder::Rgb),
            PixelFormat::RGBF32_LINEAR.color().clone(),
        )
        .unwrap();
        let mut rgb_f64 =
            PixelBuf::from_typed(vec![Rgb::new(0.25f64, 0.5, 0.75)], 1, 1, rgb_f64_fmt).unwrap();
        rgb_f64.try_cow_contiguous_typed_mut::<Rgb<f64>>().unwrap()[0].g = 0.9;
        assert_eq!(rgb_f64.as_contiguous_typed::<Rgb<f64>>().unwrap()[0].g, 0.9);

        let rgb_f16 = PixelBuf::from_typed(
            vec![Rgb::new(F16Sample::ONE, F16Sample::ZERO, F16Sample::ONE)],
            1,
            1,
            PixelFormat::RGBF16_LINEAR,
        )
        .unwrap();
        assert_eq!(
            rgb_f16.row_as::<Rgb<F16Sample>>(0).unwrap()[0].r.to_bits(),
            F16Sample::ONE.to_bits()
        );

        let gray16 =
            PixelBuf::from_typed(vec![Gray::new(12345u16)], 1, 1, PixelFormat::GRAY16_SRGB)
                .unwrap();
        assert_eq!(gray16.row_as::<Gray<u16>>(0).unwrap()[0], Gray::new(12345));

        let ga16 = PixelBuf::from_typed(
            vec![GrayAlpha(100u16, 65535u16)],
            1,
            1,
            PixelFormat::new(
                SampleLayout::GRAYA16,
                ColorSpace::GRAY_SRGB.with_alpha(AlphaMode::Straight),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            ga16.row_as::<GrayAlpha<u16>>(0).unwrap()[0],
            GrayAlpha(100, 65535)
        );

        let gaf32 = PixelBuf::from_typed(
            vec![GrayAlpha(0.5f32, 1.0)],
            1,
            1,
            PixelFormat::new(
                SampleLayout::GRAYAF32,
                ColorSpace::GRAY_LINEAR.with_alpha(AlphaMode::Straight),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(gaf32.row_as::<GrayAlpha<f32>>(0).unwrap()[0].v, 0.5);
    }
}

#[test]
fn zero_atomic_metadata_borrowing_across_views_crops_banded_and_planar() {
    use zenpixels::{
        Cicp, ColorOrigin, ContentLightLevel, MasteringDisplay, Orientation, PixelCow, PixelRect,
        PixelView, PixelViewMut, PlanarBuf, PlaneFormat, PlaneRole, PlaneView,
    };

    let hdr = HdrMetadata::new(
        Some(ContentLightLevel::new(1000, 400)),
        Some(MasteringDisplay::HDR10_REFERENCE),
    );
    let origin = ColorOrigin::from_cicp(Cicp::BT2100_PQ_RGB);

    // 1. PixelBuf -> PixelView / crop / PixelViewMut / PixelCow borrow exact same pointers (0 Arc bumps)
    let mut buf = PixelBuf::new(4, 4, PixelFormat::RGB16_BT2100_PQ)
        .unwrap()
        .with_hdr(hdr)
        .with_origin(origin.clone())
        .with_orientation(Orientation::Rotate90);
    let buf_hdr_ptr = buf.hdr_ref().expect("hdr attached") as *const HdrMetadata;
    let buf_origin_ptr = buf.origin() as *const ColorOrigin;
    let buf_fmt_ptr = buf.format() as *const PixelFormat;

    {
        let view = buf.as_view();
        assert_eq!(view.hdr_ref().unwrap() as *const _, buf_hdr_ptr);
        assert_eq!(view.origin().unwrap() as *const _, buf_origin_ptr);
        assert_eq!(view.format() as *const _, buf_fmt_ptr);

        let crop = view.crop(PixelRect::new(1, 1, 2, 2)).unwrap();
        assert_eq!(crop.hdr_ref().unwrap() as *const _, buf_hdr_ptr);
        assert_eq!(crop.origin().unwrap() as *const _, buf_origin_ptr);
        assert_eq!(crop.format() as *const _, buf_fmt_ptr);

        let cow = PixelCow::Borrowed(crop);
        let cow_view = cow.as_view();
        assert_eq!(cow_view.hdr_ref().unwrap() as *const _, buf_hdr_ptr);
        assert_eq!(cow_view.format() as *const _, buf_fmt_ptr);
    }

    {
        let mut vm = buf.try_cow_view_mut().unwrap();
        assert_eq!(vm.hdr_ref().unwrap() as *const _, buf_hdr_ptr);
        assert_eq!(vm.format() as *const _, buf_fmt_ptr);
        assert_eq!(vm.as_view().hdr_ref().unwrap() as *const _, buf_hdr_ptr);
        let sub = vm.crop_mut(PixelRect::new(0, 0, 2, 2)).unwrap();
        assert_eq!(sub.hdr_ref().unwrap() as *const _, buf_hdr_ptr);
        assert_eq!(sub.format() as *const _, buf_fmt_ptr);
    }

    // 2. Stack-borrowed with_hdr_ref on PixelView / PixelViewMut (0 heap alloc, exact pointer!)
    let mut raw = [0u8; 12];
    let stack_hdr_ptr = &hdr as *const HdrMetadata;
    {
        let v = PixelView::from_bytes(&raw, 2, 2, &zenpixels::formats::RGB8_SRGB)
            .unwrap()
            .with_hdr_ref(&hdr);
        assert_eq!(v.hdr_ref().unwrap() as *const _, stack_hdr_ptr);
        assert_eq!(v.hdr(), hdr);
        // Empty HdrMetadata::default() stays None!
        let empty_hdr = HdrMetadata::default();
        let v_empty = v.with_hdr_ref(&empty_hdr);
        assert!(v_empty.hdr_ref().is_none());
    }
    {
        let vm = PixelViewMut::new(&mut raw, 2, 2, 6, &zenpixels::formats::RGB8_SRGB)
            .unwrap()
            .with_hdr_ref(&hdr);
        assert_eq!(vm.hdr_ref().unwrap() as *const _, stack_hdr_ptr);
        assert_eq!(vm.hdr(), hdr);
    }

    // 3. BandedBuf O(1) metadata + zero-atomic-op borrowing across all band_views / sub_row_views
    let banded = BandedBuf::new(
        4,
        6,
        PixelFormat::RGB16_BT2100_PQ,
        BandSizing::RowsPerBand(2),
    )
    .unwrap()
    .with_hdr(hdr)
    .with_origin(origin.clone())
    .with_orientation(Orientation::Rotate270);
    let b_hdr_ptr = banded.hdr_ref().unwrap() as *const HdrMetadata;
    let b_orig_ptr = banded.origin() as *const ColorOrigin;
    let b_fmt_ptr = banded.format() as *const PixelFormat;
    assert_eq!(banded.band_views().len(), 3);
    for bv in banded.band_views() {
        assert_eq!(bv.hdr_ref().unwrap() as *const _, b_hdr_ptr);
        assert_eq!(bv.origin().unwrap() as *const _, b_orig_ptr);
        assert_eq!(bv.format() as *const _, b_fmt_ptr);
        assert_eq!(bv.orientation(), Orientation::Rotate270);
    }
    for sv in banded.sub_row_views(1, 4).unwrap() {
        assert_eq!(sv.hdr_ref().unwrap() as *const _, b_hdr_ptr);
        assert_eq!(sv.format() as *const _, b_fmt_ptr);
    }

    // 4. PlanarBuf -> PlanarView / PlanarViewMut borrow exact same ColorSpace & HdrMetadata pointers
    let planes_fmt = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U16),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U16).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U16).with_subsampling(2, 2),
    ];
    let mut planar = PlanarBuf::new(4, 4, &planes_fmt)
        .unwrap()
        .with_color(ColorSpace::BT2100_PQ)
        .with_hdr(hdr)
        .with_origin(origin);
    let p_color_ptr = planar.color().unwrap() as *const ColorSpace;
    let p_hdr_ptr = planar.hdr_ref().unwrap() as *const HdrMetadata;
    {
        let pv = planar.as_view();
        assert_eq!(pv.color().unwrap() as *const _, p_color_ptr);
        assert_eq!(pv.hdr_ref().unwrap() as *const _, p_hdr_ptr);
        let pcrop = pv.crop(PixelRect::new(0, 0, 2, 2)).unwrap();
        assert_eq!(pcrop.color().unwrap() as *const _, p_color_ptr);
        assert_eq!(pcrop.hdr_ref().unwrap() as *const _, p_hdr_ptr);
    }
    {
        let mut pvm = planar.try_cow_view_mut().unwrap();
        assert_eq!(pvm.color().unwrap() as *const _, p_color_ptr);
        assert_eq!(pvm.hdr_ref().unwrap() as *const _, p_hdr_ptr);
        assert_eq!(pvm.as_view().hdr_ref().unwrap() as *const _, p_hdr_ptr);
        let sub = pvm.crop_mut(PixelRect::new(0, 0, 2, 2)).unwrap();
        assert_eq!(sub.color().unwrap() as *const _, p_color_ptr);
        assert_eq!(sub.hdr_ref().unwrap() as *const _, p_hdr_ptr);
    }

    // Stack-borrowed with_color_ref / with_hdr_ref on PlanarView
    let y_data = [0u16; 4];
    let p0 = PlaneView::from_samples(
        &y_data,
        2,
        2,
        2usize * usize::from((PlaneFormat::new(PlaneRole::Y, SampleType::U16)).components()),
        PlaneFormat::new(PlaneRole::Y, SampleType::U16),
    )
    .unwrap();
    let cs = ColorSpace::BT2100_PQ;
    let pv_stack = zenpixels::PlanarView::new(2, 2, &[p0])
        .unwrap()
        .with_color_ref(&cs)
        .with_hdr_ref(&hdr);
    assert_eq!(pv_stack.color().unwrap() as *const _, &cs as *const _);
    assert_eq!(pv_stack.hdr_ref().unwrap() as *const _, stack_hdr_ptr);
}

#[test]
fn banded_buf_bandwise_sample_claims_localized_mutation_parallel_send_and_cow() {
    use std::sync::Arc;
    use zenpixels::{ExactDepth, FloatClaims, SignalRange};

    // 1. Localized band mutation preserves untouched bands' attached SampleClaims
    let mut banded =
        BandedBuf::new(4, 6, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(2)).unwrap();
    assert_eq!(banded.band_count(), 3);
    let opaque_gray_8 = SampleClaims::NONE
        .with_all_opaque(true)
        .with_all_grayscale(true)
        .with_depth(ExactDepth::new(SampleType::U8, SignalRange::Full, 8, 1).unwrap());
    banded.assume_claims(opaque_gray_8);
    assert_eq!(banded.attached_claims(), opaque_gray_8);

    // Mutate band 1 with claims: make pixel translucent + non-gray, return updated band claims
    banded
        .mutate_band_with_claims(1, |mut view, old| {
            assert_eq!(old, opaque_gray_8);
            view.row_mut(0)[0..4].copy_from_slice(&[200, 10, 50, 128]);
            Ok(SampleClaims::NONE
                .with_all_opaque(false)
                .with_all_grayscale(false)
                .with_depth(ExactDepth::new(SampleType::U8, SignalRange::Full, 8, 8).unwrap()))
        })
        .unwrap();

    // Untouched bands 0 & 2 retain opaque_gray_8; band 1 & whole-image reflect the update!
    assert_eq!(banded.band_claims(0), Some(opaque_gray_8));
    assert_eq!(banded.band_claims(2), Some(opaque_gray_8));
    assert!(!banded.band_claims(1).unwrap().all_opaque);
    assert!(!banded.attached_claims().all_opaque);
    assert!(!banded.attached_claims().all_grayscale);
    assert_eq!(
        banded.attached_claims().depth,
        Some(ExactDepth::new(SampleType::U8, SignalRange::Full, 8, 8).unwrap())
    );

    // Restore band 1 back to opaque gray -> whole-image claims recover automatically!
    banded
        .mutate_band_with_claims(1, |mut view, old| {
            assert!(!old.all_opaque);
            view.row_mut(0)[0..4].copy_from_slice(&[100, 100, 100, 255]);
            Ok(opaque_gray_8)
        })
        .unwrap();
    assert_eq!(banded.attached_claims(), opaque_gray_8);

    // Error safety: failing closure leaves ONLY band 1 cleared; bands 0 & 2 keep their claims!
    let err = banded
        .mutate_band_with_claims(1, |mut view, _old| {
            let _ = view.row_as_mut::<u16>(0)?; // RGBA8 -> IncompatibleLayout
            Ok(opaque_gray_8)
        })
        .unwrap_err();
    assert_eq!(*err.error(), zenpixels::BufferError::IncompatibleLayout);
    assert_eq!(banded.band_claims(0), Some(opaque_gray_8));
    assert_eq!(banded.band_claims(1), Some(SampleClaims::NONE));
    assert_eq!(banded.band_claims(2), Some(opaque_gray_8));
    assert_eq!(banded.attached_claims(), SampleClaims::NONE);

    // Restore band 1 via assume_band_claims -> whole-image claims immediately restored!
    banded.assume_band_claims(1, opaque_gray_8).unwrap();
    assert_eq!(banded.attached_claims(), opaque_gray_8);

    #[cfg(panic = "unwind")]
    {
        // Panic safety: panic inside mutate_band_with_claims clears band 1 + summary, keeps bands 0 & 2!
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = banded.mutate_band_with_claims(1, |_view, _old| -> Result<SampleClaims, _> {
                panic!("simulated band failure");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(banded.band_claims(0), Some(opaque_gray_8));
        assert_eq!(banded.band_claims(1), Some(SampleClaims::NONE));
        assert_eq!(banded.band_claims(2), Some(opaque_gray_8));
        assert_eq!(banded.attached_claims(), SampleClaims::NONE);
    }

    // 2. Parallel multi-threaded mutation via with_bands_mut (proves BandMut<'_>: Send!)
    let mut f32_banded =
        BandedBuf::new(4, 6, PixelFormat::RGBF32_LINEAR, BandSizing::RowsPerBand(2)).unwrap();
    f32_banded.assume_claims(SampleClaims::from_float(FloatClaims::NORMAL_UNIT_INTERVAL));

    f32_banded
        .with_bands_mut(|bands| {
            assert_eq!(bands.len(), 3);
            let update_band = |band: &mut zenpixels::BandMut<'_>| {
                let idx = band.index();
                assert_eq!(band.start_y(), (idx as u32) * 2);
                assert!(band.starting_claims().float.is_normal_unit_interval());
                if idx == 2 {
                    // Band 2 writes extended HDR (>1.0) -> FINITE | NON_NEGATIVE (not AT_MOST_ONE)
                    for y in 0..band.view_mut().height() {
                        for v in band.view_mut().row_samples_mut::<f32>(y).unwrap() {
                            *v = 2.5;
                        }
                    }
                    band.commit_claims(SampleClaims::from_float(
                        FloatClaims::FINITE
                            | FloatClaims::NO_SUBNORMALS
                            | FloatClaims::NON_NEGATIVE
                            | FloatClaims::POSITIVE,
                    ));
                } else {
                    // Bands 0 & 1 left untouched -> keep starting claims!
                    band.keep_starting_claims();
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::scope(|s| {
                for band in bands.iter_mut() {
                    s.spawn(move || update_band(band));
                }
            });
            #[cfg(target_arch = "wasm32")]
            for band in bands.iter_mut() {
                update_band(band);
            }
        })
        .unwrap();

    // Band 0 & 1 stayed UNIT_INTERVAL; band 2 is FINITE | NON_NEGATIVE | POSITIVE;
    // whole-image meet is FINITE | NO_SUBNORMALS | NON_NEGATIVE (NOT AT_MOST_ONE)!
    assert!(f32_banded.band_claims(0).unwrap().float.is_unit_interval());
    assert!(f32_banded.band_claims(1).unwrap().float.is_unit_interval());
    assert!(!f32_banded.band_claims(2).unwrap().float.is_unit_interval());
    assert!(f32_banded.attached_claims().float.is_finite());
    assert!(
        f32_banded
            .attached_claims()
            .float
            .contains(FloatClaims::NON_NEGATIVE)
    );
    assert!(!f32_banded.attached_claims().float.is_unit_interval());

    // 3. External read-only PixelBuf moved zero-copy into 1-band BandedBuf properly CoW-promotes!
    let shared: Arc<[u8]> = Arc::from(vec![77u8; 4 * 2 * 3]);
    let ext_buf = PixelBuf::from_external(shared.clone(), 4, 2, 12, PixelFormat::RGB8_SRGB)
        .map_err(|(e, _)| e)
        .unwrap();
    let mut ext_banded = BandedBuf::from_buf(ext_buf, BandSizing::RowsPerBand(4)).unwrap();
    assert_eq!(ext_banded.band_count(), 1);
    assert_eq!(
        ext_banded.band_view(0).unwrap().as_strided_bytes().as_ptr(),
        shared.as_ptr()
    );
    ext_banded.try_cow_band_view_mut(0).unwrap().row_mut(0)[0] = 222;
    assert_eq!(ext_banded.row(0)[0], 222);
    assert_eq!(shared[0], 77, "CoW must never mutate shared external Arc");

    // Single-band into_buf preserves updated pixels and claims zero-copy!
    let back_buf = ext_banded.into_buf().unwrap();
    assert_eq!(back_buf.row(0)[0], 222);
}

#[test]
fn pixel_buf_parts_drops_claims_and_recovers_untouched_on_error() {
    use zenpixels::{ByteStorageMut, Cicp, ColorOrigin, ContentLightLevel, Orientation};

    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(800, 200)), None);
    let origin = ColorOrigin::from_cicp(Cicp::DISPLAY_P3);
    let mut buf = PixelBuf::from_bytes(vec![10, 20, 30, 255], 1, 1, PixelFormat::RGBA8_SRGB)
        .unwrap()
        .with_hdr(hdr)
        .with_origin(origin.clone())
        .with_orientation(Orientation::Rotate90);
    buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));
    assert!(buf.attached_claims().all_opaque);

    // Mutate backing storage after into_parts -> reconstructed PixelBuf must start with SampleClaims::NONE
    // while preserving descriptive metadata.
    let mut parts = buf.into_parts();
    parts.storage.as_bytes_mut()[3] = 0;
    let ptr_before = parts.storage.as_bytes().as_ptr();

    // Validation failure recovers allocation and metadata intact.
    parts.stride_bytes = 1;
    let (err, mut recovered) = PixelBuf::from_parts_recover(parts).unwrap_err();
    assert_eq!(*err.error(), BufferError::StrideTooSmall);
    assert_eq!(recovered.storage.as_bytes().as_ptr(), ptr_before);
    assert_eq!(recovered.hdr, hdr);
    assert_eq!(recovered.origin, origin);
    assert_eq!(recovered.orientation, Orientation::Rotate90);

    // Valid reconstruction drops pre-decomposition claims and keeps descriptive metadata.
    recovered.stride_bytes = 4;
    let rebuilt = PixelBuf::from_parts(recovered).unwrap();
    assert_eq!(rebuilt.attached_claims(), SampleClaims::NONE);
    assert_eq!(rebuilt.row(0), &[10, 20, 30, 0]);
    assert_eq!(rebuilt.hdr(), hdr);
    assert_eq!(rebuilt.origin(), &origin);
    assert_eq!(rebuilt.orientation(), Orientation::Rotate90);
}

#[test]
fn active_icc_validation_enforces_signature_and_channel_role_agreement() {
    use alloc::sync::Arc;
    use zenpixels::{ColorError, RenderingIntent};

    let make_minimal_icc = |sig: &[u8; 4]| -> Arc<[u8]> {
        let mut icc = vec![0u8; 132];
        let len = icc.len() as u32;
        icc[0..4].copy_from_slice(&len.to_be_bytes());
        icc[12..16].copy_from_slice(b"spac");
        icc[16..20].copy_from_slice(sig);
        icc[20..24].copy_from_slice(b"XYZ ");
        icc[36..40].copy_from_slice(b"acsp");
        Arc::from(icc)
    };

    // Explicitly constructed 1-channel YCbr ICC must be rejected!
    let ycbr_icc = make_minimal_icc(b"YCbr");
    let bad_ycbr_1ch = ColorSpace::Icc {
        profile: ycbr_icc.clone(),
        color_channels: 1,
        alpha: AlphaMode::None,
        intent: RenderingIntent::Perceptual,
    };
    assert_eq!(
        *PixelFormat::new(SampleLayout::GRAY8, bad_ycbr_1ch.clone())
            .unwrap_err()
            .error(),
        ColorError::ColorLayoutMismatch
    );
    assert_eq!(
        *PixelFormat::new(
            SampleLayout::new(SampleType::U8, ChannelOrder::Generic(1)),
            bad_ycbr_1ch
        )
        .unwrap_err()
        .error(),
        ColorError::ColorLayoutMismatch
    );

    // Valid 3-channel YCbr ICC via ColorSpace::from_icc with Generic(3) is accepted.
    let valid_ycbr =
        ColorSpace::from_icc(ycbr_icc, AlphaMode::None, RenderingIntent::Perceptual).unwrap();
    assert!(
        PixelFormat::new(
            SampleLayout::new(SampleType::U8, ChannelOrder::Generic(3)),
            valid_ycbr
        )
        .is_ok()
    );

    // Unknown active ICC signatures (e.g. 5CLR) must be rejected by both ColorSpace::from_icc
    // and explicit PixelFormat::new!
    let unknown_icc = make_minimal_icc(b"5CLR");
    assert_eq!(
        *ColorSpace::from_icc(
            unknown_icc.clone(),
            AlphaMode::None,
            RenderingIntent::Perceptual
        )
        .unwrap_err()
        .error(),
        ColorError::InvalidIccProfile
    );
    let explicit_unknown = ColorSpace::Icc {
        profile: unknown_icc,
        color_channels: 5,
        alpha: AlphaMode::None,
        intent: RenderingIntent::Perceptual,
    };
    assert_eq!(
        *PixelFormat::new(
            SampleLayout::new(SampleType::U8, ChannelOrder::Generic(5)),
            explicit_unknown
        )
        .unwrap_err()
        .error(),
        ColorError::InvalidIccProfile
    );

    // Valid XYZ and Lab active ICC profiles remain accepted.
    let xyz_icc = make_minimal_icc(b"XYZ ");
    let valid_xyz =
        ColorSpace::from_icc(xyz_icc, AlphaMode::None, RenderingIntent::Perceptual).unwrap();
    assert!(
        PixelFormat::new(
            SampleLayout::new(SampleType::F32, ChannelOrder::Xyz),
            valid_xyz
        )
        .is_ok()
    );
    let lab_icc = make_minimal_icc(b"Lab ");
    let valid_lab =
        ColorSpace::from_icc(lab_icc, AlphaMode::None, RenderingIntent::Perceptual).unwrap();
    assert!(
        PixelFormat::new(
            SampleLayout::new(SampleType::F32, ChannelOrder::Perceptual3),
            valid_lab
        )
        .is_ok()
    );
}
