use zenpixels_convert::{
    AlphaMode, BandSizing, BitPacking, ChannelOrder, ClaimVerificationError, ColorSpace,
    ExactDepth, ExactDepthError, F16Sample, FloatClaims, PixelBuf, PixelCheckError, PixelFormat,
    PixelRect, PixelScanExt as _, PixelView, RowAlign, SampleBounds, SampleClaims, SampleLayout,
    SampleType, SampleValidationError, SignalRange,
};

fn assert_invalid(
    result: Result<(), PixelCheckError>,
    reason: SampleValidationError,
    x: u32,
    y: u32,
) {
    let error = result.unwrap_err();
    assert_eq!(error.reason(), reason);
    assert_eq!(error.pixel(), PixelRect::new(x, y, 1, 1));
}

#[test]
fn format_accepts_extended_float_and_nominal_checks_active_strided_samples() {
    let samples = [
        0.0,
        0.5,
        1.0,
        0.5,
        f32::NAN,
        f32::INFINITY,
        -0.25,
        2.0,
        1.0,
        1.0,
    ];
    let spec = PixelFormat::RGBAF32_LINEAR;
    let view = PixelView::new(bytemuck::cast_slice(&samples), 1, 2, 24, &spec).unwrap();
    assert_eq!(view.check_samples(SampleBounds::Format), Ok(()));
    assert_invalid(
        view.check_samples(SampleBounds::Nominal),
        SampleValidationError::ColorOutOfRange,
        0,
        1,
    );

    let mut invalid = samples;
    invalid[9] = f32::NAN;
    let view = PixelView::new(bytemuck::cast_slice(&invalid), 1, 2, 24, &spec).unwrap();
    assert_invalid(
        view.check_samples(SampleBounds::Format),
        SampleValidationError::AlphaOutOfRange,
        0,
        1,
    );
}

#[test]
fn nominal_check_locates_bad_pixel_in_strided_crop() {
    const WIDTH: u32 = 19;
    const STRIDE: usize = 21;
    let mut samples = [[0.5f32; 4]; STRIDE * 2];
    samples[WIDTH as usize][0] = f32::NAN; // Row padding.
    samples[STRIDE + 17][2] = 1.25;
    let view = PixelView::new(
        bytemuck::cast_slice(&samples),
        WIDTH,
        2,
        STRIDE * 16,
        &zenpixels_convert::formats::RGBAF32_LINEAR,
    )
    .unwrap();
    let error = view.check_nominal_samples().unwrap_err();
    assert_eq!(error.reason(), SampleValidationError::ColorOutOfRange);
    assert_eq!(error.pixel(), PixelRect::new(17, 1, 1, 1));
    assert_eq!(
        error.to_string(),
        "color outside nominal range at pixel (17, 1)"
    );

    let crop = view.crop(PixelRect::new(12, 1, 7, 1)).unwrap();
    assert_eq!(
        crop.check_nominal_samples().unwrap_err().pixel(),
        PixelRect::new(5, 0, 1, 1)
    );
    assert!(
        view.crop(PixelRect::new(0, 0, 17, 2))
            .unwrap()
            .check_nominal_samples()
            .is_ok()
    );

    samples[STRIDE + 18][3] = f32::NAN;
    let view = PixelView::new(
        bytemuck::cast_slice(&samples),
        WIDTH,
        2,
        STRIDE * 16,
        &zenpixels_convert::formats::RGBAF32_LINEAR,
    )
    .unwrap();
    let crop = view.crop(PixelRect::new(12, 1, 7, 1)).unwrap();
    assert_invalid(
        crop.check_samples(SampleBounds::Format),
        SampleValidationError::AlphaOutOfRange,
        6,
        0,
    );
    assert_eq!(
        crop.check_samples(SampleBounds::Nominal),
        crop.check_nominal_samples()
    );
}

#[test]
fn rgbx_padding_and_untagged_payload_are_outside_color_validation() {
    let rgbx = PixelFormat::new(
        SampleLayout::new(SampleType::F32, ChannelOrder::Rgbx),
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let samples = [0.0f32, 0.5, 1.0, f32::NAN];
    let view = PixelView::from_samples(&samples, 1, 1, &rgbx).unwrap();
    assert_eq!(view.check_samples(SampleBounds::Nominal), Ok(()));
    assert!(view.measure_claims().float.is_unit_interval());
    assert_eq!(
        view.verify_claims(SampleClaims::from_float(FloatClaims::UNIT_INTERVAL)),
        Ok(())
    );

    let generic = PixelFormat::from_layout_assuming_color(SampleLayout::new(
        SampleType::F32,
        ChannelOrder::Generic(4),
    ))
    .unwrap();
    let view = PixelView::from_samples(&samples, 1, 1, &generic).unwrap();
    assert_eq!(view.check_samples(SampleBounds::Format), Ok(()));
}

#[test]
fn packed_narrow_codes_keep_headroom_and_check_opaque_alpha() {
    let layout = SampleLayout::RGBA16
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let spec = PixelFormat::new(
        layout,
        ColorSpace::SRGB
            .with_range(SignalRange::Narrow)
            .with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    // 64 and 940 are nominal endpoints. Low six bits are padding.
    let valid = [(64u16 << 6) | 9, 940 << 6, 64 << 6, u16::MAX];
    let view = PixelView::from_samples(&valid, 1, 1, &spec).unwrap();
    assert_eq!(view.check_samples(SampleBounds::Nominal), Ok(()));
    assert_eq!(
        view.verify_claims(SampleClaims::NONE.with_all_opaque(true)),
        Ok(())
    );
    let binary = SampleClaims::NONE.with_binary_alpha(true);
    assert_eq!(view.verify_claims(binary), Ok(()));

    let headroom = [1023u16 << 6, valid[1], valid[2], valid[3]];
    let view = PixelView::from_samples(&headroom, 1, 1, &spec).unwrap();
    assert_eq!(view.check_samples(SampleBounds::Format), Ok(()));
    assert_invalid(
        view.check_samples(SampleBounds::Nominal),
        SampleValidationError::ColorOutOfRange,
        0,
        0,
    );
    let poisoned = [valid[0], valid[1], valid[2], 255];
    let view = PixelView::from_samples(&poisoned, 1, 1, &spec).unwrap();
    assert!(matches!(
        view.verify_claims(binary),
        Err(ClaimVerificationError::NonBinaryAlpha { row: 0, .. })
    ));
    assert_invalid(
        view.check_samples(SampleBounds::Format),
        SampleValidationError::NonOpaqueAlpha,
        0,
        0,
    );

    let both_failures = [headroom, poisoned];
    let view = PixelView::from_samples(both_failures.as_flattened(), 2, 1, &spec).unwrap();
    let error = view.check_nominal_samples().unwrap_err();
    assert_eq!(error.reason(), SampleValidationError::NonOpaqueAlpha);
    assert_eq!(error.pixel(), PixelRect::new(1, 0, 1, 1));
}

#[test]
fn verification_reads_storage_even_when_attached_facts_claim_success() {
    let spec = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let mut buf = PixelBuf::from_typed(vec![8u8, 10, 15, 0], 1, 1, spec).unwrap();
    let assumed = SampleClaims::NONE.with_all_opaque(true);
    buf.assume_claims(assumed);
    assert!(buf.attached_claims().all_opaque);
    assert!(!buf.measure_claims().all_opaque);
    assert!(matches!(
        buf.verify_claims(buf.attached_claims()),
        Err(ClaimVerificationError::NonOpaqueAlpha { row: 0, .. })
    ));
    assert_invalid(
        buf.check_samples(SampleBounds::Format),
        SampleValidationError::NonOpaqueAlpha,
        0,
        0,
    );
}

#[test]
fn measuring_and_attaching_replaces_claims_and_mutation_invalidates_them() {
    let mut buf =
        PixelBuf::from_typed(vec![[17u8, 85, 153, 128]], 1, 1, PixelFormat::RGBA8_SRGB).unwrap();
    let stale = SampleClaims::NONE
        .with_all_opaque(true)
        .with_all_grayscale(true);
    buf.assume_claims(stale);
    let measured = buf.measure_claims();

    let mut view = buf.as_view();
    assert_eq!(view.measure_and_attach_claims(), measured);
    assert_eq!(view.attached_claims(), measured);
    assert_eq!(buf.attached_claims(), stale);

    assert_eq!(buf.measure_and_attach_claims(), measured);
    assert_eq!(buf.attached_claims(), measured);
    assert!(!measured.all_opaque);
    assert!(!measured.all_grayscale);
    assert!(measured.depth.is_some());
    assert_eq!(buf.verify_claims(buf.attached_claims()), Ok(()));

    buf.row_mut(0)[3] = 255;
    assert_eq!(buf.attached_claims(), SampleClaims::NONE);
    assert!(buf.measure_and_attach_claims().all_opaque);
    assert!(buf.attached_claims().all_opaque);
}

#[test]
fn grayscale_claim_checks_active_rows_independently_of_alpha() {
    const WIDTH: u32 = 17;
    const ROW_BYTES: usize = WIDTH as usize * 4;
    const STRIDE: usize = ROW_BYTES + 4;
    let mut pixels = [85u8; STRIDE + ROW_BYTES];
    // Chroma in the padding is irrelevant. Active alpha is intentionally translucent.
    pixels[ROW_BYTES..STRIDE].copy_from_slice(&[0, 255, 128, 0]);
    let spec = PixelFormat::RGBA8_SRGB;
    let grayscale = SampleClaims::NONE.with_all_grayscale(true);

    let view = PixelView::new(&pixels, WIDTH, 2, STRIDE, &spec).unwrap();
    assert_eq!(view.verify_claims(grayscale), Ok(()));
    let measured = view.measure_claims();
    assert!(measured.all_grayscale);
    assert!(!measured.all_opaque);

    // Alter the final active pixel to check the tail of a strided scan.
    let last_color = pixels.len() - 4;
    pixels[last_color] = 84;
    let view = PixelView::new(&pixels, WIDTH, 2, STRIDE, &spec).unwrap();
    assert_eq!(
        view.verify_claims(grayscale),
        Err(ClaimVerificationError::NotGrayscale)
    );
    assert!(!view.measure_claims().all_grayscale);
}

#[test]
fn exact_depth_verifies_the_requested_grid() {
    // This 16-bit value belongs to both the rounded 10-bit and 12-bit grids.
    let view =
        PixelView::from_samples(&[64u16], 1, 1, &zenpixels_convert::formats::GRAY16_SRGB).unwrap();
    for bits in [10, 12] {
        let depth = ExactDepth::new(SampleType::U16, SignalRange::Full, bits, 16).unwrap();
        assert_eq!(view.verify_claims(SampleClaims::from_depth(depth)), Ok(()));
    }
    let depth = ExactDepth::new(SampleType::U16, SignalRange::Full, 8, 16).unwrap();
    assert_eq!(
        view.verify_claims(SampleClaims::from_depth(depth)),
        Err(ClaimVerificationError::ExactDepthMismatch(depth))
    );
    let narrow = ExactDepth::new(SampleType::U16, SignalRange::Narrow, 8, 16).unwrap();
    assert_eq!(
        view.verify_claims(SampleClaims::from_depth(narrow)),
        Err(ClaimVerificationError::ExactDepthIncompatible(
            ExactDepthError::FormatMismatch
        ))
    );
}

#[test]
fn nonfinite_color_is_checked_at_half_and_double_precision() {
    let half = PixelFormat::new_const(
        SampleLayout::new(SampleType::F16, ChannelOrder::Gray),
        ColorSpace::GRAY_LINEAR,
    );
    let half_samples = [F16Sample::from_bits(0x7e00)];
    let view = PixelView::from_samples(&half_samples, 1, 1, &half).unwrap();
    assert_invalid(
        view.check_samples(SampleBounds::Format),
        SampleValidationError::NonFiniteColor,
        0,
        0,
    );
    let error = view
        .verify_claims(SampleClaims::from_float(FloatClaims::FINITE))
        .unwrap_err();
    let ClaimVerificationError::Float {
        required, observed, ..
    } = error
    else {
        panic!("expected a float fact failure, got {error}");
    };
    assert_eq!(required, FloatClaims::FINITE);
    assert!(!observed.contains(FloatClaims::NO_NAN));
    assert!(observed.contains(FloatClaims::NO_INFINITE));
    assert_eq!(error.to_string(), "unproven float properties: no NaN");

    let double = PixelFormat::new_const(
        SampleLayout::new(SampleType::F64, ChannelOrder::Gray),
        ColorSpace::GRAY_LINEAR,
    );
    let view = PixelView::from_samples(&[f64::INFINITY], 1, 1, &double).unwrap();
    assert_invalid(
        view.check_samples(SampleBounds::Format),
        SampleValidationError::NonFiniteColor,
        0,
        0,
    );
    let subnormal = [f64::from_bits(1)];
    let view = PixelView::from_samples(&subnormal, 1, 1, &double).unwrap();
    assert_eq!(
        view.verify_claims(SampleClaims::from_float(FloatClaims::UNIT_INTERVAL)),
        Ok(())
    );
    let error = view
        .verify_claims(SampleClaims::from_float(FloatClaims::NO_SUBNORMALS))
        .unwrap_err();
    let ClaimVerificationError::Float {
        required, observed, ..
    } = error
    else {
        panic!("expected a float fact failure, got {error}");
    };
    assert_eq!(required, FloatClaims::NO_SUBNORMALS);
    assert!(!observed.contains(FloatClaims::NO_SUBNORMALS));
}

#[test]
fn is_uniform_geometry_witness_positions_and_buf_view_parity() {
    // 1x1 is always uniform, even with NaN payload.
    let nan_buf = PixelBuf::from_typed(
        vec![f32::from_bits(0x7fc0_1234)],
        1,
        1,
        PixelFormat::new_const(
            SampleLayout::new(SampleType::F32, ChannelOrder::Gray),
            ColorSpace::GRAY_LINEAR,
        ),
    )
    .unwrap();
    assert!(nan_buf.is_uniform());
    assert!(nan_buf.as_view().is_uniform());

    // 1xN column and Nx1 row, plus SIMD-crossing widths.
    let formats = [
        PixelFormat::GRAY8_SRGB,
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
    ];
    for fmt in &formats {
        let bpp = fmt.layout().bytes_per_pixel();
        let px: Vec<u8> = (0..bpp).map(|c| 0x20 + (c as u8) * 31).collect();

        for &(w, h) in &[
            (1u32, 17u32),
            (17, 1),
            (2, 2),
            (3, 3),
            (7, 2),
            (8, 2),
            (9, 2),
            (15, 2),
            (16, 2),
            (17, 2),
            (31, 2),
            (32, 2),
            (33, 2),
            (64, 2),
            (73, 3),
        ] {
            let mut data = Vec::with_capacity(w as usize * h as usize * bpp);
            for _ in 0..(w as usize * h as usize) {
                data.extend_from_slice(&px);
            }
            let buf = PixelBuf::from_bytes(data.clone(), w, h, fmt.clone()).unwrap();
            assert!(buf.is_uniform(), "{fmt:?} {w}x{h} uniform buf");
            assert!(buf.as_view().is_uniform(), "{fmt:?} {w}x{h} uniform view");

            let witnesses = [
                (0u32, 0u32),
                ((w - 1).min(1), 0),
                (w - 1, 0),
                (0, (h - 1).min(1)),
                (w / 2, h / 2),
                (w - 1, h - 1),
            ];
            for (wx, wy) in witnesses {
                let mut mutated = data.clone();
                let idx = ((wy as usize) * (w as usize) + (wx as usize)) * bpp + (bpp - 1);
                mutated[idx] ^= 1;
                let mbuf = PixelBuf::from_bytes(mutated, w, h, fmt.clone()).unwrap();
                assert!(
                    !mbuf.is_uniform(),
                    "{fmt:?} {w}x{h} witness ({wx},{wy}) buf"
                );
                assert!(
                    !mbuf.as_view().is_uniform(),
                    "{fmt:?} {w}x{h} witness ({wx},{wy}) view"
                );
            }
        }
    }
}

#[test]
fn is_uniform_ignores_stride_padding_respects_crops_and_spans_bands() {
    // Strided view with varying garbage in trailing row padding.
    let w = 19u32;
    let h = 4u32;
    let row_bytes = w as usize * 3;
    let stride = row_bytes + 13;
    let mut raw = vec![0u8; stride * h as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = y * stride + x * 3;
            raw[off..off + 3].copy_from_slice(&[11, 22, 33]);
        }
        // Distinct garbage in every row's stride padding.
        for pad in 0..13 {
            raw[y * stride + row_bytes + pad] = ((y * 37 + pad * 19 + 5) & 0xFF) as u8;
        }
    }
    let view = PixelView::new(&raw, w, h, stride, PixelFormat::RGB8_SRGB).unwrap();
    assert!(view.is_uniform());

    // 1xN strided column crop (stride >> bpp).
    let col = view.crop(PixelRect::new(7, 0, 1, h)).unwrap();
    assert!(col.is_uniform());

    // Mutate one pixel inside (12, 2): whole view becomes non-uniform, crops excluding it stay uniform.
    raw[2 * stride + 12 * 3 + 1] = 23;
    let view = PixelView::new(&raw, w, h, stride, PixelFormat::RGB8_SRGB).unwrap();
    assert!(!view.is_uniform());
    assert!(view.crop(PixelRect::new(0, 0, 12, h)).unwrap().is_uniform());
    assert!(view.crop(PixelRect::new(0, 0, w, 2)).unwrap().is_uniform());
    assert!(!view.crop(PixelRect::new(10, 1, 5, 3)).unwrap().is_uniform());
    assert!(!view.crop(PixelRect::new(12, 0, 1, h)).unwrap().is_uniform());

    // Intrinsically banded PixelBuf with cache-line-aligned rows.
    let mut banded = PixelBuf::new_banded_aligned(
        35,
        9,
        PixelFormat::RGBA8_SRGB,
        RowAlign::Cache64,
        BandSizing::RowsPerBand(2),
    )
    .unwrap();
    assert!(banded.is_banded());
    assert_eq!(banded.band_count(), 5);
    for row in banded.rows_mut() {
        for px in row.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[90, 140, 210, 255]);
        }
    }
    assert!(banded.is_uniform());
    assert!(banded.as_view().is_uniform());

    // Differing pixel only in the final band's final pixel.
    let last_row = banded.row_mut(8);
    let last_len = last_row.len();
    last_row[last_len - 1] = 254;
    assert!(!banded.is_uniform());
    assert!(!banded.as_view().is_uniform());
}

#[test]
fn is_uniform_covers_all_sample_types_and_channel_orders() {
    let orders = [
        ChannelOrder::Gray,
        ChannelOrder::GrayAlpha,
        ChannelOrder::Rgb,
        ChannelOrder::Bgr,
        ChannelOrder::Rgba,
        ChannelOrder::Bgra,
        ChannelOrder::Cmyk,
        ChannelOrder::Cmyka,
        ChannelOrder::Generic(5),
    ];
    let samples = [
        SampleType::U8,
        SampleType::I8,
        SampleType::U16,
        SampleType::I16,
        SampleType::F16,
        SampleType::U32,
        SampleType::I32,
        SampleType::F32,
        SampleType::U64,
        SampleType::I64,
        SampleType::F64,
    ];

    for &sample in &samples {
        for &order in &orders {
            let layout = SampleLayout::new(sample, order);
            let fmt = PixelFormat::from_layout_assuming_color(layout).unwrap();
            let bpp = layout.bytes_per_pixel();
            let w = 13u32;
            let h = 3u32;
            let pattern: Vec<u8> = (0..bpp).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
            let mut bytes = Vec::with_capacity(w as usize * h as usize * bpp);
            for _ in 0..(w as usize * h as usize) {
                bytes.extend_from_slice(&pattern);
            }
            let mut buf = PixelBuf::from_bytes(bytes, w, h, fmt).unwrap();
            assert!(buf.is_uniform(), "uniform failed for {sample:?}/{order:?}");

            let row = buf.row_mut(h - 1);
            let len = row.len();
            row[len - 1] ^= 1;
            assert!(
                !buf.is_uniform(),
                "non-uniform failed for {sample:?}/{order:?}"
            );
        }
    }
}

#[test]
fn is_uniform_checks_opaque_stored_alpha_and_ignores_rgbx_bgrx_padding() {
    // Stored alpha on AlphaMode::Opaque is an active channel and is compared.
    let opaque_rgba = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let data = [10u8, 20, 30, 255, 10, 20, 30, 128];
    let view = PixelView::from_bytes(&data, 2, 1, &opaque_rgba).unwrap();
    assert!(!view.is_uniform());

    // Rgbx and Bgrx across all sample widths: varying garbage in slot 3 MUST be ignored.
    let pad_samples = [
        SampleType::U8,
        SampleType::I8,
        SampleType::U16,
        SampleType::I16,
        SampleType::F16,
        SampleType::U32,
        SampleType::I32,
        SampleType::F32,
        SampleType::U64,
        SampleType::I64,
        SampleType::F64,
    ];
    for &order in &[ChannelOrder::Rgbx, ChannelOrder::Bgrx] {
        for &sample in &pad_samples {
            let layout = SampleLayout::new(sample, order);
            let fmt = PixelFormat::from_layout_assuming_color(layout).unwrap();
            let elem_bytes = sample.byte_size();
            let bpp = layout.bytes_per_pixel();
            let active_bytes = 3 * elem_bytes;

            for &(w, h, extra_stride_pixels) in &[
                (1u32, 3u32, 0usize),
                (3, 2, 1),
                (8, 2, 0),
                (9, 2, 0),
                (17, 2, 1),
                (33, 2, 0),
            ] {
                let stride = (w as usize + extra_stride_pixels) * bpp;
                let mut raw = vec![0u8; stride * h as usize];
                let active_pattern: Vec<u8> = (0..active_bytes)
                    .map(|i| ((i * 17 + 3) & 0xFF) as u8)
                    .collect();
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let off = y * stride + x * bpp;
                        raw[off..off + active_bytes].copy_from_slice(&active_pattern);
                        // Distinct garbage in every pixel's padding slot (including NaN patterns for floats).
                        for b in 0..elem_bytes {
                            raw[off + active_bytes + b] =
                                ((y * 71 + x * 43 + b * 29 + 0x7F) & 0xFF) as u8;
                        }
                    }
                }
                let view = PixelView::new(&raw, w, h, stride, &fmt).unwrap();
                assert!(
                    view.is_uniform(),
                    "{order:?}/{sample:?} {w}x{h} stride+{extra_stride_pixels} should ignore padding"
                );

                // Flip 1 bit in an active channel at SIMD body or tail pixel -> must return false.
                let mut mutated = raw.clone();
                let target_x = if w > 9 { 8 } else { w as usize - 1 };
                let off = (h as usize - 1) * stride + target_x * bpp + (active_bytes - 1);
                mutated[off] ^= 1;
                let mview = PixelView::new(&mutated, w, h, stride, &fmt).unwrap();
                assert!(
                    !mview.is_uniform(),
                    "{order:?}/{sample:?} {w}x{h} active flip at ({target_x}, {})",
                    h - 1
                );
            }
        }
    }
}

#[test]
fn is_uniform_float_bitwise_equality_edges() {
    let gray_f32 = PixelFormat::new_const(
        SampleLayout::new(SampleType::F32, ChannelOrder::Gray),
        ColorSpace::GRAY_LINEAR,
    );
    let rgbx_f32 = PixelFormat::new(
        SampleLayout::new(SampleType::F32, ChannelOrder::Rgbx),
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let gray_f16 = PixelFormat::new_const(
        SampleLayout::new(SampleType::F16, ChannelOrder::Gray),
        ColorSpace::GRAY_LINEAR,
    );
    let gray_f64 = PixelFormat::new_const(
        SampleLayout::new(SampleType::F64, ChannelOrder::Gray),
        ColorSpace::GRAY_LINEAR,
    );

    // Identical NaN bit patterns -> true; differing NaN payloads -> false.
    let nan1 = f32::from_bits(0x7fc0_0001);
    let nan2 = f32::from_bits(0x7fc0_0002);
    assert!(
        PixelView::from_samples(&[nan1, nan1, nan1, nan1], 2, 2, &gray_f32)
            .unwrap()
            .is_uniform()
    );
    assert!(
        !PixelView::from_samples(&[nan1, nan1, nan1, nan2], 2, 2, &gray_f32)
            .unwrap()
            .is_uniform()
    );

    // +0.0 vs -0.0 differ bitwise; all -0.0 matches.
    assert!(
        !PixelView::from_samples(&[0.0f32, -0.0f32], 2, 1, &gray_f32)
            .unwrap()
            .is_uniform()
    );
    assert!(
        PixelView::from_samples(&[-0.0f32, -0.0f32, -0.0f32], 3, 1, &gray_f32)
            .unwrap()
            .is_uniform()
    );

    // RGBX F32 with differing NaN in padding vs differing -0.0 in active blue.
    let rgbx_same = [
        nan1,
        -0.0f32,
        f32::INFINITY,
        f32::NAN,
        nan1,
        -0.0f32,
        f32::INFINITY,
        f32::from_bits(0x7fc0_9999),
        nan1,
        -0.0f32,
        f32::INFINITY,
        123.0,
    ];
    assert!(
        PixelView::from_samples(&rgbx_same, 3, 1, &rgbx_f32)
            .unwrap()
            .is_uniform()
    );
    let mut rgbx_sign = rgbx_same;
    rgbx_sign[5] = 0.0f32;
    assert!(
        !PixelView::from_samples(&rgbx_sign, 3, 1, &rgbx_f32)
            .unwrap()
            .is_uniform()
    );

    // F16 & F64 +0.0 / -0.0 and identical NaN.
    let h_pos0 = F16Sample::from_bits(0x0000);
    let h_neg0 = F16Sample::from_bits(0x8000);
    let h_nan = F16Sample::from_bits(0x7e01);
    assert!(
        PixelView::from_samples(&[h_nan, h_nan, h_nan], 3, 1, &gray_f16)
            .unwrap()
            .is_uniform()
    );
    assert!(
        !PixelView::from_samples(&[h_pos0, h_neg0], 2, 1, &gray_f16)
            .unwrap()
            .is_uniform()
    );
    let d_nan = f64::from_bits(0x7ff8_0000_0000_0001);
    assert!(
        PixelView::from_samples(&[d_nan, d_nan], 2, 1, &gray_f64)
            .unwrap()
            .is_uniform()
    );
    assert!(
        !PixelView::from_samples(&[0.0f64, -0.0f64], 2, 1, &gray_f64)
            .unwrap()
            .is_uniform()
    );
}

#[test]
fn is_uniform_ignores_unused_bitpacking_bits_across_all_variants() {
    // 1. Lsb (U10_LSB on Gray U16 & RGBX U16, 6-bit on U8, 24-bit on U32).
    let gray_u10 = PixelFormat::new(
        SampleLayout::GRAY16
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap(),
        ColorSpace::GRAY_SRGB,
    )
    .unwrap();
    let mut words16: Vec<u16> = (0..37u16).map(|i| 513 | (i << 10)).collect();
    assert!(
        PixelView::from_samples(&words16, 37, 1, &gray_u10)
            .unwrap()
            .is_uniform()
    );
    words16[36] ^= 1;
    assert!(
        !PixelView::from_samples(&words16, 37, 1, &gray_u10)
            .unwrap()
            .is_uniform()
    );

    // U10_LSB on RGBX16: ignores BOTH high 6 bits of R/G/B AND entire X channel.
    let rgbx_u10 = PixelFormat::new(
        SampleLayout::new(SampleType::U16, ChannelOrder::Rgbx)
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap(),
        ColorSpace::SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let mut rgbx10: Vec<u16> = (0..9u16)
        .flat_map(|i| {
            [
                100 | (i << 10),
                200 | ((i + 1) << 10),
                300 | ((i + 2) << 10),
                i * 111,
            ]
        })
        .collect();
    assert!(
        PixelView::from_samples(&rgbx10, 9, 1, &rgbx_u10)
            .unwrap()
            .is_uniform()
    );
    rgbx10[8 * 4 + 2] ^= 1;
    assert!(
        !PixelView::from_samples(&rgbx10, 9, 1, &rgbx_u10)
            .unwrap()
            .is_uniform()
    );

    // U8 Lsb(6)
    let u8_lsb6 = PixelFormat::new(
        SampleLayout::RGB8
            .try_with_packing(BitPacking::lsb(6).unwrap())
            .unwrap(),
        ColorSpace::SRGB,
    )
    .unwrap();
    let mut b6 = vec![11u8, 22 | 0x40, 33 | 0x80, 11 | 0xC0, 22 | 0x80, 33 | 0x40];
    assert!(
        PixelView::from_samples(&b6, 2, 1, &u8_lsb6)
            .unwrap()
            .is_uniform()
    );
    b6[4] ^= 0x20;
    assert!(
        !PixelView::from_samples(&b6, 2, 1, &u8_lsb6)
            .unwrap()
            .is_uniform()
    );

    // U32 Lsb(24)
    let u32_lsb24 = PixelFormat::from_layout_assuming_color(
        SampleLayout::new(SampleType::U32, ChannelOrder::GrayAlpha)
            .try_with_packing(BitPacking::lsb(24).unwrap())
            .unwrap(),
    )
    .unwrap();
    let mut w32 = vec![0x11_223344u32, 0xAA_00FF00, 0x99_223344, 0x55_00FF00];
    assert!(
        PixelView::from_samples(&w32, 2, 1, &u32_lsb24)
            .unwrap()
            .is_uniform()
    );
    w32[3] ^= 1;
    assert!(
        !PixelView::from_samples(&w32, 2, 1, &u32_lsb24)
            .unwrap()
            .is_uniform()
    );

    // 2. Msb (P010 on Gray U16 & RGBA U16)
    let gray_p010 = PixelFormat::new(
        SampleLayout::GRAY16
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::GRAY_SRGB,
    )
    .unwrap();
    let mut p010: Vec<u16> = (0..35u16).map(|i| (777 << 6) | (i & 0x3F)).collect();
    assert!(
        PixelView::from_samples(&p010, 35, 1, &gray_p010)
            .unwrap()
            .is_uniform()
    );
    p010[17] ^= 1 << 6;
    assert!(
        !PixelView::from_samples(&p010, 35, 1, &gray_p010)
            .unwrap()
            .is_uniform()
    );

    // 3. Shifted (10-bit at bit offset 2 in U16: bits 0..2 and 12..16 ignored)
    let rgb_shifted = PixelFormat::new(
        SampleLayout::RGB16
            .try_with_packing(BitPacking::shifted(10, 2).unwrap())
            .unwrap(),
        ColorSpace::SRGB,
    )
    .unwrap();
    let mut sh = vec![
        (123u16 << 2) | 0b01 | (0x5 << 12),
        (456 << 2) | 0b10 | (0xA << 12),
        (789 << 2) | 0b11 | (0xF << 12),
        (123 << 2) | 0b11,
        (456 << 2) | (0x7 << 12),
        (789 << 2) | 0b01 | (0x3 << 12),
    ];
    assert!(
        PixelView::from_samples(&sh, 2, 1, &rgb_shifted)
            .unwrap()
            .is_uniform()
    );
    sh[5] ^= 1 << 2;
    assert!(
        !PixelView::from_samples(&sh, 2, 1, &rgb_shifted)
            .unwrap()
            .is_uniform()
    );

    // 4. Bitfields: full-word RGB565 & RGB10A2, plus partial-word RGB555, RGBX5551, RGBX10_2.
    let rgb565 = PixelFormat::new(SampleLayout::RGB565, ColorSpace::SRGB).unwrap();
    let mut w565 = vec![0x3AE7u16; 21];
    assert!(
        PixelView::from_bytes(bytemuck::cast_slice(&w565), 21, 1, &rgb565)
            .unwrap()
            .is_uniform()
    );
    w565[20] ^= 1;
    assert!(
        !PixelView::from_bytes(bytemuck::cast_slice(&w565), 21, 1, &rgb565)
            .unwrap()
            .is_uniform()
    );

    let rgb10a2 = PixelFormat::new(
        SampleLayout::RGB10A2,
        ColorSpace::SRGB.with_alpha(AlphaMode::Straight),
    )
    .unwrap();
    let mut w10a2 = vec![0xC123_4567u32; 11];
    assert!(
        PixelView::from_bytes(bytemuck::cast_slice(&w10a2), 11, 1, &rgb10a2)
            .unwrap()
            .is_uniform()
    );
    w10a2[10] ^= 1 << 30; // alpha bit
    assert!(
        !PixelView::from_bytes(bytemuck::cast_slice(&w10a2), 11, 1, &rgb10a2)
            .unwrap()
            .is_uniform()
    );

    // RGB555: bit 15 is unused padding.
    let rgb555_layout = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
        .try_with_packing(BitPacking::Bitfields {
            bits: [5, 5, 5, 0],
            shifts: [10, 5, 0, 0],
        })
        .unwrap();
    let rgb555 = PixelFormat::new(rgb555_layout, ColorSpace::SRGB).unwrap();
    let mut w555: Vec<u16> = (0..37u16).map(|i| 0x2A55 | ((i & 1) << 15)).collect();
    assert!(
        PixelView::from_bytes(bytemuck::cast_slice(&w555), 37, 1, &rgb555)
            .unwrap()
            .is_uniform()
    );
    w555[36] ^= 1 << 14;
    assert!(
        !PixelView::from_bytes(bytemuck::cast_slice(&w555), 37, 1, &rgb555)
            .unwrap()
            .is_uniform()
    );

    // RGBX5551: slot 3 (bit 15) is padding channel X.
    let rgbx5551_layout = SampleLayout::new(SampleType::U16, ChannelOrder::Rgbx)
        .try_with_packing(BitPacking::Bitfields {
            bits: [5, 5, 5, 1],
            shifts: [0, 5, 10, 15],
        })
        .unwrap();
    let rgbx5551 = PixelFormat::new(
        rgbx5551_layout,
        ColorSpace::SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let mut wx5551: Vec<u16> = (0..35u16).map(|i| 0x1234 | ((i & 1) << 15)).collect();
    assert!(
        PixelView::from_bytes(bytemuck::cast_slice(&wx5551), 35, 1, &rgbx5551)
            .unwrap()
            .is_uniform()
    );
    wx5551[16] ^= 1;
    assert!(
        !PixelView::from_bytes(bytemuck::cast_slice(&wx5551), 35, 1, &rgbx5551)
            .unwrap()
            .is_uniform()
    );

    // RGBX10_2: slot 3 (bits 30..32) is padding channel X.
    let rgbx10_2_layout = SampleLayout::new(SampleType::U32, ChannelOrder::Rgbx)
        .try_with_packing(BitPacking::RGB10A2)
        .unwrap();
    let rgbx10_2 = PixelFormat::new(
        rgbx10_2_layout,
        ColorSpace::SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let mut wx10_2: Vec<u32> = (0..13u32).map(|i| 0x1234_5678 | ((i & 3) << 30)).collect();
    assert!(
        PixelView::from_bytes(bytemuck::cast_slice(&wx10_2), 13, 1, &rgbx10_2)
            .unwrap()
            .is_uniform()
    );
    wx10_2[12] ^= 1 << 29;
    assert!(
        !PixelView::from_bytes(bytemuck::cast_slice(&wx10_2), 13, 1, &rgbx10_2)
            .unwrap()
            .is_uniform()
    );

    // Strided multi-row views (non-contiguous path) for masked 1-channel U16 and Bitfields.
    let stride_u16 = 21usize; // width 19 + 2 padding u16s per row
    let mut p010_strided = vec![0xFFFFu16; stride_u16 * 2];
    for y in 0..2 {
        for x in 0..19 {
            p010_strided[y * stride_u16 + x] = (333 << 6) | ((y * 19 + x) as u16 & 0x3F);
        }
    }
    assert!(
        PixelView::new(
            bytemuck::cast_slice(&p010_strided),
            19,
            2,
            stride_u16 * 2,
            &gray_p010,
        )
        .unwrap()
        .is_uniform()
    );
    p010_strided[stride_u16 + 18] ^= 1 << 6;
    assert!(
        !PixelView::new(
            bytemuck::cast_slice(&p010_strided),
            19,
            2,
            stride_u16 * 2,
            &gray_p010,
        )
        .unwrap()
        .is_uniform()
    );

    let mut w555_strided = vec![0xFFFFu16; stride_u16 * 2];
    for y in 0..2 {
        for x in 0..19 {
            w555_strided[y * stride_u16 + x] = 0x1555 | (((x + y) as u16 & 1) << 15);
        }
    }
    assert!(
        PixelView::new(
            bytemuck::cast_slice(&w555_strided),
            19,
            2,
            stride_u16 * 2,
            &rgb555,
        )
        .unwrap()
        .is_uniform()
    );
    w555_strided[stride_u16] ^= 1;
    assert!(
        !PixelView::new(
            bytemuck::cast_slice(&w555_strided),
            19,
            2,
            stride_u16 * 2,
            &rgb555,
        )
        .unwrap()
        .is_uniform()
    );

    let stride_u32 = 9usize; // width 7 + 2 padding u32s per row
    let mut wx10_strided = vec![0xDEAD_BEEFu32; stride_u32 * 2];
    for y in 0..2 {
        for x in 0..7 {
            wx10_strided[y * stride_u32 + x] = 0x0ABC_DEF0 | (((x + y) as u32 & 3) << 30);
        }
    }
    assert!(
        PixelView::new(
            bytemuck::cast_slice(&wx10_strided),
            7,
            2,
            stride_u32 * 4,
            &rgbx10_2,
        )
        .unwrap()
        .is_uniform()
    );
    wx10_strided[stride_u32 + 6] ^= 1;
    assert!(
        !PixelView::new(
            bytemuck::cast_slice(&wx10_strided),
            7,
            2,
            stride_u32 * 4,
            &rgbx10_2,
        )
        .unwrap()
        .is_uniform()
    );
}

#[test]
fn is_uniform_performs_zero_heap_allocations() {
    let rgba = PixelBuf::from_typed(
        vec![[10u8, 20, 30, 40]; 64 * 4],
        64,
        4,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    let rgbx8_fmt = PixelFormat::new(
        SampleLayout::RGBX8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let rgbx8 = PixelBuf::from_typed(vec![[10u8, 20, 30, 0]; 64 * 4], 64, 4, rgbx8_fmt).unwrap();
    let rgbx32_fmt = PixelFormat::new(
        SampleLayout::new(SampleType::F32, ChannelOrder::Rgbx),
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let rgbx32 =
        PixelBuf::from_typed(vec![[0.25f32, 0.5, 0.75, 0.0]; 33 * 2], 33, 2, rgbx32_fmt).unwrap();
    let p010_fmt = PixelFormat::new(
        SampleLayout::GRAY16
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::GRAY_SRGB,
    )
    .unwrap();
    let p010 = PixelBuf::from_samples(vec![512u16 << 6; 37 * 2], 37, 2, p010_fmt).unwrap();

    let allocs = allocation_counter::measure(|| {
        assert!(rgba.is_uniform());
        assert!(rgba.as_view().is_uniform());
        assert!(rgbx8.is_uniform());
        assert!(rgbx32.is_uniform());
        assert!(p010.is_uniform());
    });
    assert_eq!(
        allocs.count_total, 0,
        "is_uniform must not allocate (saw {} allocs / {} bytes)",
        allocs.count_total, allocs.bytes_total
    );
}
