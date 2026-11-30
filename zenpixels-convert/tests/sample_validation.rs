use zenpixels_convert::{
    AlphaMode, BitPacking, ChannelOrder, ColorSpace, ExactDepth, F16Sample, FloatFacts, PixelBuf,
    PixelFactsExt as _, PixelFormat, PixelRect, PixelView, SampleBounds, SampleFacts, SampleLayout,
    SampleType, SampleValidationError, SignalRange,
};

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
    assert_eq!(view.validate_samples(SampleBounds::Format), Ok(()));
    assert_eq!(
        view.validate_samples(SampleBounds::Nominal),
        Err(SampleValidationError::ColorOutOfRange(1))
    );

    let mut invalid = samples;
    invalid[9] = f32::NAN;
    let view = PixelView::new(bytemuck::cast_slice(&invalid), 1, 2, 24, &spec).unwrap();
    assert_eq!(
        view.validate_samples(SampleBounds::Format),
        Err(SampleValidationError::AlphaOutOfRange(1))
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
    let error = view.check_pixels_nominal().unwrap_err();
    assert_eq!(error.reason(), SampleValidationError::ColorOutOfRange(1));
    assert_eq!(error.pixel(), PixelRect::new(17, 1, 1, 1));
    assert_eq!(
        error.to_string(),
        "color outside nominal range at pixel (17, 1)"
    );

    let crop = view.crop(PixelRect::new(12, 1, 7, 1)).unwrap();
    assert_eq!(
        crop.check_pixels_nominal().unwrap_err().pixel(),
        PixelRect::new(5, 0, 1, 1)
    );
    assert!(
        view.crop(PixelRect::new(0, 0, 17, 2))
            .unwrap()
            .check_pixels_nominal()
            .is_ok()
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
    assert_eq!(view.validate_samples(SampleBounds::Nominal), Ok(()));
    assert!(view.measure_facts().float.is_unit_interval());
    assert_eq!(
        view.verify_facts(SampleFacts::from_float(FloatFacts::UNIT_INTERVAL)),
        Ok(())
    );

    let generic = PixelFormat::from_layout_assuming_color(SampleLayout::new(
        SampleType::F32,
        ChannelOrder::Generic(4),
    ))
    .unwrap();
    let view = PixelView::from_samples(&samples, 1, 1, &generic).unwrap();
    assert_eq!(view.validate_samples(SampleBounds::Format), Ok(()));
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
    assert_eq!(view.validate_samples(SampleBounds::Nominal), Ok(()));
    assert_eq!(
        view.verify_facts(SampleFacts::NONE.with_all_opaque(true)),
        Ok(())
    );
    let binary = SampleFacts::NONE.with_binary_alpha(true);
    assert_eq!(view.verify_facts(binary), Ok(()));

    let headroom = [1023u16 << 6, valid[1], valid[2], valid[3]];
    let view = PixelView::from_samples(&headroom, 1, 1, &spec).unwrap();
    assert_eq!(view.validate_samples(SampleBounds::Format), Ok(()));
    assert_eq!(
        view.validate_samples(SampleBounds::Nominal),
        Err(SampleValidationError::ColorOutOfRange(0))
    );
    let poisoned = [valid[0], valid[1], valid[2], 255];
    let view = PixelView::from_samples(&poisoned, 1, 1, &spec).unwrap();
    assert_eq!(
        view.verify_facts(binary),
        Err(SampleValidationError::UnprovenFacts)
    );
    assert_eq!(
        view.validate_samples(SampleBounds::Format),
        Err(SampleValidationError::NonOpaqueAlpha(0))
    );

    let both_failures = [headroom, poisoned];
    let view = PixelView::from_samples(both_failures.as_flattened(), 2, 1, &spec).unwrap();
    let error = view.check_pixels_nominal().unwrap_err();
    assert_eq!(error.reason(), SampleValidationError::NonOpaqueAlpha(0));
    assert_eq!(error.pixel(), PixelRect::new(1, 0, 1, 1));
}

#[test]
fn verification_reads_storage_even_when_attached_facts_claim_success() {
    let spec = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let mut buf = PixelBuf::from_typed(vec![8u8, 10, 15, 0], 1, 1, spec).unwrap();
    let assumed = SampleFacts::NONE.with_all_opaque(true);
    buf.assume_facts(assumed);
    assert!(buf.facts().all_opaque);
    assert!(!buf.measure_facts().all_opaque);
    assert_eq!(
        buf.verify_facts(assumed),
        Err(SampleValidationError::NonOpaqueAlpha(0))
    );
    assert_eq!(
        buf.validate_samples(SampleBounds::Format),
        Err(SampleValidationError::NonOpaqueAlpha(0))
    );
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
    let grayscale = SampleFacts::NONE.with_all_grayscale(true);

    let view = PixelView::new(&pixels, WIDTH, 2, STRIDE, &spec).unwrap();
    assert_eq!(view.verify_facts(grayscale), Ok(()));
    let measured = view.measure_facts();
    assert!(measured.all_grayscale);
    assert!(!measured.all_opaque);

    // Alter the final active pixel to check the tail of a strided scan.
    let last_color = pixels.len() - 4;
    pixels[last_color] = 84;
    let view = PixelView::new(&pixels, WIDTH, 2, STRIDE, &spec).unwrap();
    assert_eq!(
        view.verify_facts(grayscale),
        Err(SampleValidationError::UnprovenFacts)
    );
    assert!(!view.measure_facts().all_grayscale);
}

#[test]
fn exact_depth_verifies_the_requested_grid() {
    // This 16-bit value belongs to both the rounded 10-bit and 12-bit grids.
    let view =
        PixelView::from_samples(&[64u16], 1, 1, &zenpixels_convert::formats::GRAY16_SRGB).unwrap();
    for bits in [10, 12] {
        let depth = ExactDepth::new(SampleType::U16, SignalRange::Full, bits, 16).unwrap();
        assert_eq!(view.verify_facts(SampleFacts::from_depth(depth)), Ok(()));
    }
    let depth = ExactDepth::new(SampleType::U16, SignalRange::Full, 8, 16).unwrap();
    assert_eq!(
        view.verify_facts(SampleFacts::from_depth(depth)),
        Err(SampleValidationError::UnprovenFacts)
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
    assert_eq!(
        view.validate_samples(SampleBounds::Format),
        Err(SampleValidationError::NonFiniteColor(0))
    );
    assert_eq!(
        view.verify_facts(SampleFacts::from_float(FloatFacts::FINITE)),
        Err(SampleValidationError::UnprovenFacts)
    );

    let double = PixelFormat::new_const(
        SampleLayout::new(SampleType::F64, ChannelOrder::Gray),
        ColorSpace::GRAY_LINEAR,
    );
    let view = PixelView::from_samples(&[f64::INFINITY], 1, 1, &double).unwrap();
    assert_eq!(
        view.validate_samples(SampleBounds::Format),
        Err(SampleValidationError::NonFiniteColor(0))
    );
    let subnormal = [f64::from_bits(1)];
    let view = PixelView::from_samples(&subnormal, 1, 1, &double).unwrap();
    assert_eq!(
        view.verify_facts(SampleFacts::from_float(FloatFacts::UNIT_INTERVAL)),
        Ok(())
    );
    assert_eq!(
        view.verify_facts(SampleFacts::from_float(FloatFacts::NO_SUBNORMALS)),
        Err(SampleValidationError::UnprovenFacts)
    );
}
