//! Case coverage follows storage and interpretation, including formats without
//! a conversion kernel. Witnesses live at the end of a strided second row.

use std::sync::Arc;
use zenpixels_convert::{
    AlphaMode, BitPacking, BufFill, ChannelOrder, ColorSpace, CustomPrimaries, ExactDepth,
    FloatClaims, HlgMode, PixelBuf, PixelFormat, PixelRect, PixelScanExt as _, PixelView,
    Primaries, RenderingIntent, RowAlign, SampleBounds, SampleClaims, SampleLayout, SampleType,
    SampleValidationError, SignalRange, Transfer,
};

const WIDTH: u32 = 67;
const BAD: PixelRect = PixelRect::new(WIDTH - 1, 1, 1, 1);
const SAMPLES: [SampleType; 11] = [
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
const ORDERS: [ChannelOrder; 18] = [
    ChannelOrder::Gray,
    ChannelOrder::GrayAlpha,
    ChannelOrder::Rgb,
    ChannelOrder::Bgr,
    ChannelOrder::Rgba,
    ChannelOrder::Bgra,
    ChannelOrder::Rgbx,
    ChannelOrder::Bgrx,
    ChannelOrder::Oklab,
    ChannelOrder::OklabA,
    ChannelOrder::Cmyk,
    ChannelOrder::CmykInverted,
    ChannelOrder::Cmyka,
    ChannelOrder::CmykaInverted,
    ChannelOrder::Xyz,
    ChannelOrder::XyzA,
    ChannelOrder::Perceptual3,
    ChannelOrder::Perceptual4,
];
const PRESETS: [PixelFormat; 25] = [
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    PixelFormat::BGR8_SRGB,
    PixelFormat::BGRA8_SRGB,
    PixelFormat::RGBX8_SRGB,
    PixelFormat::BGRX8_SRGB,
    PixelFormat::RGB16_SRGB,
    PixelFormat::RGBA16_SRGB,
    PixelFormat::RGB8_DISPLAY_P3,
    PixelFormat::RGB16_DISPLAY_P3,
    PixelFormat::RGBA8_DISPLAY_P3,
    PixelFormat::RGBA16_DISPLAY_P3,
    PixelFormat::RGBF32_LINEAR,
    PixelFormat::RGBAF32_LINEAR,
    PixelFormat::RGBF16_LINEAR,
    PixelFormat::RGBAF16_LINEAR,
    PixelFormat::GRAY8_SRGB,
    PixelFormat::GRAYA8_SRGB,
    PixelFormat::GRAY16_SRGB,
    PixelFormat::GRAYF32_LINEAR,
    PixelFormat::RGB16_BT2100_PQ,
    PixelFormat::RGB16_BT2100_HLG_SCENE,
    PixelFormat::RGB16_BT2100_HLG_1000,
    PixelFormat::OKLAB_F32,
    PixelFormat::OKLABA_F32,
];

fn formats() -> Vec<PixelFormat> {
    let mut cases = Vec::from(PRESETS);
    for sample in SAMPLES {
        for order in ORDERS
            .into_iter()
            .chain((1..=16).map(ChannelOrder::Generic))
        {
            let format = PixelFormat::from_layout_assuming_color(SampleLayout::new(sample, order));
            let supported = match order {
                ChannelOrder::Xyz | ChannelOrder::XyzA => {
                    matches!(sample, SampleType::F16 | SampleType::F32)
                }
                ChannelOrder::Oklab
                | ChannelOrder::OklabA
                | ChannelOrder::Perceptual3
                | ChannelOrder::Perceptual4 => sample == SampleType::F32,
                _ => true,
            };
            assert_eq!(format.is_ok(), supported, "{sample:?} {order:?}");
            if let Ok(format) = format {
                if order.has_alpha_slot() {
                    cases.push(format.clone().with_alpha(AlphaMode::Opaque).unwrap());
                    cases.push(format.clone().with_alpha(AlphaMode::Premultiplied).unwrap());
                }
                cases.push(format);
            }
        }
    }

    for transfer in [Transfer::Pq, Transfer::Hlg(HlgMode::Scene)] {
        for sample in [SampleType::F16, SampleType::F32, SampleType::F64] {
            cases.push(
                PixelFormat::new(
                    SampleLayout::new(sample, ChannelOrder::Rgb),
                    ColorSpace::BT2100_PQ.with_transfer(transfer),
                )
                .unwrap(),
            );
        }
    }

    cases.push(
        PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::RgbCustom {
                primaries: Arc::new(CustomPrimaries::ACES_CG),
                transfer: Transfer::Linear,
                range: SignalRange::Full,
                alpha: AlphaMode::None,
                diffuse_white: None,
            },
        )
        .unwrap(),
    );

    // Structurally valid ICC framing suffices for testing numerical checks.
    let mut icc = [0u8; 132];
    icc[..4].copy_from_slice(&132u32.to_be_bytes());
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[36..40].copy_from_slice(b"acsp");
    let icc = ColorSpace::from_icc(
        Arc::from(icc),
        AlphaMode::None,
        RenderingIntent::RelativeColorimetric,
    )
    .unwrap();
    cases.push(PixelFormat::new(SampleLayout::RGBF32, icc).unwrap());
    cases
}

fn store_word(bytes: &mut [u8], word: u64) {
    match bytes.len() {
        1 => bytes[0] = word as u8,
        2 => bytes.copy_from_slice(&(word as u16).to_ne_bytes()),
        4 => bytes.copy_from_slice(&(word as u32).to_ne_bytes()),
        8 => bytes.copy_from_slice(&word.to_ne_bytes()),
        _ => unreachable!(),
    }
}

fn store_sample(image: &mut PixelBuf, pixel: PixelRect, component: usize, word: u64) {
    let layout = image.format().layout();
    let stride = layout.sample().byte_size();
    let start = pixel.x as usize * layout.bytes_per_pixel() + component * stride;
    store_word(&mut image.row_mut(pixel.y)[start..start + stride], word);
}

fn float_word(sample: SampleType, value: f32) -> u64 {
    match sample {
        SampleType::F16 => u64::from(half::f16::from_f32(value).to_bits()),
        SampleType::F32 => u64::from(value.to_bits()),
        SampleType::F64 => f64::from(value).to_bits(),
        _ => unreachable!(),
    }
}

fn witnesses(sample: SampleType) -> [u64; 16] {
    let sign = 1u64 << (sample.bits() - 1);
    let one = float_word(sample, 1.0);
    let infinity = float_word(sample, f32::INFINITY);
    let normal = match sample {
        SampleType::F16 => 0x0400,
        SampleType::F32 => u64::from(f32::MIN_POSITIVE.to_bits()),
        SampleType::F64 => f64::MIN_POSITIVE.to_bits(),
        _ => unreachable!(),
    };
    [
        0,
        sign,
        1,
        sign | 1,
        normal - 1,
        sign | (normal - 1),
        normal,
        one,
        one + 1,
        infinity - 1,
        sign | (infinity - 1),
        infinity,
        sign | infinity,
        infinity | 1,
        infinity | (normal >> 1),
        sign | infinity | (normal >> 1),
    ]
}

fn reference_float(sample: SampleType, word: u64) -> (f64, bool) {
    match sample {
        SampleType::F16 => {
            let v = half::f16::from_bits(word as u16);
            (v.to_f64(), v.classify() == std::num::FpCategory::Subnormal)
        }
        SampleType::F32 => {
            let v = f32::from_bits(word as u32);
            (f64::from(v), v.is_subnormal())
        }
        SampleType::F64 => {
            let v = f64::from_bits(word);
            (v, v.is_subnormal())
        }
        _ => unreachable!(),
    }
}

fn reference_flags(view: &PixelView<'_>) -> FloatClaims {
    let layout = view.format().layout();
    let sample = layout.sample();
    let channels = layout.channels() - usize::from(layout.order().has_padding_slot());
    let mut good = [true; 6];
    for y in 0..view.height() {
        for pixel in view.row(y).chunks_exact(layout.bytes_per_pixel()) {
            for bytes in pixel.chunks_exact(sample.byte_size()).take(channels) {
                let word = match bytes.len() {
                    2 => u64::from(u16::from_ne_bytes(bytes.try_into().unwrap())),
                    4 => u64::from(u32::from_ne_bytes(bytes.try_into().unwrap())),
                    8 => u64::from_ne_bytes(bytes.try_into().unwrap()),
                    _ => unreachable!(),
                };
                let (v, subnormal) = reference_float(sample, word);
                for (flag, holds) in good.iter_mut().zip([
                    !v.is_nan(),
                    !v.is_infinite(),
                    !subnormal,
                    v >= 0.0,
                    v > 0.0,
                    v <= 1.0,
                ]) {
                    *flag &= holds;
                }
            }
        }
    }
    let mut facts = FloatClaims::NONE;
    for (holds, flag) in good.into_iter().zip([
        FloatClaims::NO_NAN,
        FloatClaims::NO_INFINITE,
        FloatClaims::NO_SUBNORMALS,
        FloatClaims::NON_NEGATIVE,
        FloatClaims::POSITIVE,
        FloatClaims::AT_MOST_ONE,
    ]) {
        if holds {
            facts = facts.union(flag);
        }
    }
    facts
}

fn assert_nominal(view: &PixelView<'_>, expected: Option<SampleValidationError>) {
    let result = view.check_nominal_samples();
    assert_eq!(result, view.check_samples(SampleBounds::Nominal));
    assert_bounds_result(view, result, expected);
}

fn assert_format(view: &PixelView<'_>, expected: Option<SampleValidationError>) {
    assert_bounds_result(view, view.check_samples(SampleBounds::Format), expected);
}

fn assert_bounds_result(
    view: &PixelView<'_>,
    result: Result<(), zenpixels_convert::PixelCheckError>,
    expected: Option<SampleValidationError>,
) {
    assert_eq!(
        result.as_ref().err().map(|error| error.reason()),
        expected,
        "{:?}",
        view.format()
    );
    if let Err(error) = result {
        assert_eq!(error.pixel(), BAD, "{:?}", view.format());
    }
}

fn check_float(image: &mut PixelBuf) {
    let sample = image.format().layout().sample();
    let order = image.format().layout().order();
    let tagged = !matches!(image.format().color(), ColorSpace::Untagged { .. });
    let bounded_color = order.is_rgb_family() || order.is_gray_family() || order.is_cmyk_family();
    let bounded_color = bounded_color && !matches!(image.format().color(), ColorSpace::Icc { .. });

    if order.has_padding_slot() {
        store_sample(
            image,
            PixelRect::new(0, 0, 1, 1),
            order.channels() - 1,
            u64::MAX,
        );
    }
    for word in witnesses(sample) {
        store_sample(image, BAD, 0, word);
        let (value, _) = reference_float(sample, word);
        let view = image.as_view();
        assert_eq!(
            view.measure_claims().float,
            reference_flags(&view),
            "{:?}, {word:#x}",
            view.format()
        );
        let expected = if tagged && !value.is_finite() {
            Some(SampleValidationError::NonFiniteColor)
        } else {
            None
        };
        assert_format(&view, expected);
        let nominal = expected.or((bounded_color && !(0.0..=1.0).contains(&value))
            .then_some(SampleValidationError::ColorOutOfRange));
        assert_nominal(&view, nominal);
    }
    store_sample(image, BAD, 0, float_word(sample, 0.5));
    if order.has_alpha_slot() {
        let opaque = image.format().color().alpha() == AlphaMode::Opaque;
        for word in witnesses(sample) {
            store_sample(image, BAD, order.channels() - 1, word);
            let (value, _) = reference_float(sample, word);
            let view = image.as_view();
            let expected = if !(0.0..=1.0).contains(&value) {
                Some(SampleValidationError::AlphaOutOfRange)
            } else if opaque && value != 1.0 {
                Some(SampleValidationError::NonOpaqueAlpha)
            } else {
                None
            };
            assert_format(&view, expected);
            assert_nominal(&view, expected);
            assert_eq!(
                view.verify_claims(SampleClaims::NONE.with_binary_alpha(true))
                    .is_ok(),
                value == 0.0 || value == 1.0,
            );
        }
    }
}

#[test]
fn all_named_presets_full_carriers_and_channel_orders() {
    let cases = formats();
    // Guard the census so accidentally skipping a storage family fails the test.
    assert_eq!(cases.len(), 467);
    for format in cases {
        let layout = format.layout();
        let sample = layout.sample();
        let order = layout.order();
        let alpha = format.color().alpha();
        let mut image =
            PixelBuf::new_with_fill(WIDTH, 2, format, RowAlign::Cache64, BufFill::SignalWhite)
                .unwrap();
        assert_nominal(&image.as_view(), None);
        if sample.is_float() {
            check_float(&mut image);
        } else if order.has_alpha_slot() {
            let sign_bit = 1u64 << (sample.bits() - 1);
            store_sample(&mut image, BAD, order.channels() - 1, sign_bit);
            let expected = if alpha == AlphaMode::Opaque {
                Some(SampleValidationError::NonOpaqueAlpha)
            } else if sample.is_signed() {
                Some(SampleValidationError::AlphaOutOfRange)
            } else {
                None
            };
            assert_nominal(&image.as_view(), expected);
        }
    }
}

#[test]
fn narrow_codes_and_cicp_cover_footroom_and_headroom() {
    for (sample, bits, packing, shift) in [
        (SampleType::U8, 8, BitPacking::Full, 0),
        (SampleType::U16, 10, BitPacking::U10_LSB, 0),
        (SampleType::U16, 10, BitPacking::P010, 6),
        (SampleType::U16, 12, BitPacking::U12_LSB, 0),
        (SampleType::U16, 12, BitPacking::shifted(12, 2).unwrap(), 2),
        (SampleType::U16, 16, BitPacking::Full, 0),
    ] {
        for (transfer, transfer_code) in [(Transfer::Pq, 16), (Transfer::Hlg(HlgMode::Scene), 18)] {
            let color = ColorSpace::BT2100_PQ
                .with_transfer(transfer)
                .with_range(SignalRange::Narrow)
                .with_alpha(AlphaMode::Opaque);
            let layout = SampleLayout::new(sample, ChannelOrder::Rgba)
                .try_with_packing(packing)
                .unwrap();
            let format = PixelFormat::new(layout, color).unwrap();
            assert_eq!(
                format.color().project_cicp().unwrap().to_bytes(),
                [9, transfer_code, 0, 0]
            );
            let lo = 16u64 << (bits - 8);
            let hi = 235u64 << (bits - 8);
            let max = (1u64 << bits) - 1;
            let padding = ((1u64 << sample.bits()) - 1) ^ (max << shift);
            let mut image =
                PixelBuf::new_with_fill(WIDTH, 2, format, RowAlign::Cache64, BufFill::SignalWhite)
                    .unwrap();
            assert_nominal(&image.as_view(), None);
            for (code, valid) in [
                (lo - 1, false),
                (lo, true),
                (hi, true),
                (hi + 1, false),
                (max, false),
            ] {
                store_sample(&mut image, BAD, 1, (code << shift) | padding);
                let view = image.as_view();
                assert!(view.check_samples(SampleBounds::Format).is_ok());
                assert_nominal(
                    &view,
                    (!valid).then_some(SampleValidationError::ColorOutOfRange),
                );
            }
        }
    }

    let hlg = PixelFormat::RGB16_BT2100_HLG_1000;
    assert!(hlg.with_range(SignalRange::Narrow).is_err());
    assert!(
        PixelFormat::RGB16_BT2100_HLG_1000
            .with_primaries(Primaries::Bt709)
            .is_err()
    );
}

#[test]
fn packed_integer_constructors_and_checks_cover_all_word_widths() {
    for (sample, order, packing) in [
        (
            SampleType::U8,
            ChannelOrder::Rgba,
            BitPacking::shifted(5, 1).unwrap(),
        ),
        (
            SampleType::U16,
            ChannelOrder::Rgba,
            BitPacking::Bitfields {
                bits: [2, 2, 2, 2],
                shifts: [6, 4, 2, 0],
            },
        ),
        (SampleType::U16, ChannelOrder::Rgb, BitPacking::RGB565),
        (SampleType::U16, ChannelOrder::GrayAlpha, BitPacking::P010),
        (SampleType::U32, ChannelOrder::Rgba, BitPacking::RGB10A2),
        (
            SampleType::U32,
            ChannelOrder::Rgba,
            BitPacking::msb(31).unwrap(),
        ),
    ] {
        let layout = SampleLayout::new(sample, order)
            .try_with_packing(packing)
            .unwrap();
        let base = PixelFormat::from_layout_assuming_color(layout).unwrap();
        let format = if order.has_alpha_slot() {
            base.with_alpha(AlphaMode::Opaque).unwrap()
        } else {
            base
        };
        let mut image =
            PixelBuf::new_with_fill(WIDTH, 2, format, RowAlign::Cache64, BufFill::SignalWhite)
                .unwrap();
        assert_nominal(&image.as_view(), None);
        let opaque = SampleClaims::NONE.with_all_opaque(true);
        assert!(image.verify_claims(opaque).is_ok());
        if order.has_alpha_slot() {
            if packing.is_packed_word() {
                let size = sample.byte_size();
                let start = BAD.x as usize * size;
                store_word(&mut image.row_mut(BAD.y)[start..start + size], 0);
            } else {
                store_sample(&mut image, BAD, order.channels() - 1, 0);
            }
            assert_nominal(
                &image.as_view(),
                Some(SampleValidationError::NonOpaqueAlpha),
            );
        }
    }
}

#[test]
fn uniform_packing_covers_every_supported_width_and_shift() {
    let mut combinations = 0;
    for (sample, max_bits) in [
        (SampleType::U8, 8),
        (SampleType::U16, 16),
        (SampleType::U32, 31),
    ] {
        for bits in 1..=max_bits {
            for shift in 0..=sample.bits() - bits {
                let packing = if shift == 0 {
                    BitPacking::lsb(bits)
                } else if shift + bits == sample.bits() {
                    BitPacking::msb(bits)
                } else {
                    BitPacking::shifted(bits, shift)
                };
                let layout = SampleLayout::new(sample, ChannelOrder::Rgba)
                    .try_with_packing(packing.unwrap())
                    .unwrap();
                let format =
                    PixelFormat::new(layout, ColorSpace::SRGB.with_alpha(AlphaMode::Opaque))
                        .unwrap();
                let mut expected = [0u8; 4];
                let word = &mut expected[..sample.byte_size()];
                store_word(word, ((1u64 << bits) - 1) << shift);
                let white = PixelBuf::new_signal_white(1, 1, format.clone()).unwrap();
                let black = PixelBuf::new(1, 1, format).unwrap();
                assert_eq!(white.row(0), word.repeat(4), "{sample:?} {bits} {shift}");
                assert_eq!(&black.row(0)[3 * sample.byte_size()..], word);
                assert!(white.check_nominal_samples().is_ok());
                assert!(black.check_nominal_samples().is_ok());
                combinations += 1;
            }
        }
    }
    assert_eq!(combinations, 699);
}

fn minimum_depth(codes: &[u64], storage_bits: u8, narrow: bool) -> u8 {
    let max = (1u64 << storage_bits) - 1;
    (if narrow { 8 } else { 1 }..=storage_bits)
        .find(|&depth| {
            let levels = (1u64 << depth) - 1;
            codes.iter().all(|&v| {
                if narrow {
                    (v >> (storage_bits - depth)) << (storage_bits - depth) == v
                } else {
                    let code = (v * levels + max / 2) / max;
                    (code * max + levels / 2) / levels == v
                }
            })
        })
        .unwrap()
}

#[test]
fn exact_depth_agrees_with_scalar_on_all_grid_roles() {
    for (sample, range, depths) in [
        (SampleType::U8, SignalRange::Full, &[2, 3, 7][..]),
        (SampleType::U8, SignalRange::Narrow, &[8][..]),
        (SampleType::U16, SignalRange::Full, &[4, 8, 10][..]),
        (SampleType::U16, SignalRange::Narrow, &[8, 10, 12][..]),
    ] {
        for order in ORDERS[..8].iter().copied() {
            let layout = SampleLayout::new(sample, order);
            let format = PixelFormat::from_layout_assuming_color(layout)
                .unwrap()
                .with_range(range)
                .unwrap();
            let max = (1u64 << sample.bits()) - 1;
            for &depth in depths {
                let levels = (1u64 << depth) - 1;
                let mut image = PixelBuf::new_with_fill(
                    WIDTH,
                    2,
                    format.clone(),
                    RowAlign::Cache64,
                    BufFill::Black,
                )
                .unwrap();
                let mut color_words = Vec::new();
                let mut alpha_words = Vec::new();
                for y in 0..2 {
                    for x in 0..WIDTH {
                        for c in 0..order.channels() {
                            let is_last = c + 1 == order.channels();
                            let n = u64::from(x + y * WIDTH) * 73 + c as u64;
                            let v = if is_last && order.has_alpha_slot() {
                                let v = (n % 7 * max + 3) / 7;
                                alpha_words.push(v);
                                v
                            } else if is_last && order.has_padding_slot() {
                                1
                            } else {
                                let code = n % (levels + 1);
                                let v = if range == SignalRange::Narrow {
                                    code << (sample.bits() - depth)
                                } else {
                                    (code * max + levels / 2) / levels
                                };
                                color_words.push(v);
                                v
                            };
                            store_sample(&mut image, PixelRect::new(x, y, 1, 1), c, v);
                        }
                    }
                }
                let view = image.as_view();
                let measured = ExactDepth::measure(&view).unwrap();
                assert_eq!(
                    measured.color_bits(),
                    minimum_depth(&color_words, sample.bits(), range == SignalRange::Narrow)
                );
                let alpha_bits = if alpha_words.is_empty() {
                    sample.bits()
                } else {
                    minimum_depth(&alpha_words, sample.bits(), false)
                };
                assert_eq!(measured.alpha_bits(), alpha_bits);
                assert!(measured.holds_for(&view).unwrap());
            }
        }
    }
}

#[cfg(feature = "hdr-transfers")]
mod hdr {
    use super::*;
    use std::sync::Mutex;
    use zenpixels_convert::{
        ContentLightLevel, ConvertError, ConvertPolicy, DiffuseWhite, HdrMetadata, HlgRendering,
        HlgRenderingParams, ImagePlan, MasteringDisplay, Nits, PeakSource, PreparedMapper,
        Requirements, StripMapper, ToneMapContext, ToneMapper, measure_peak,
    };

    #[test]
    fn linear_peak_ignores_inf_nan_and_signed_zero_but_keeps_subnormals() {
        let white = DiffuseWhite::new(80.0).unwrap();
        let format = PixelFormat::RGBAF32_LINEAR.with_diffuse_white(white);
        let pixels = [
            [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0],
            [-0.0, -f32::from_bits(1), f32::from_bits(1), 1.0],
        ];
        let image = PixelBuf::from_typed(pixels.to_vec(), 2, 1, format).unwrap();
        let peak = measure_peak(&image, DiffuseWhite::BT2408, None).unwrap();
        assert_eq!(peak.to_bits(), 80);
        assert!(image.check_nominal_samples().is_err());

        for invalid in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(Nits::new_positive(invalid).is_none());
            assert!(DiffuseWhite::new(invalid).is_none());
        }
    }

    #[test]
    fn pq_peaks_use_absolute_codes_independently_of_the_white_anchor() {
        for (range, code) in [(SignalRange::Full, 65535u16), (SignalRange::Narrow, 60160)] {
            let format = PixelFormat::RGB16_BT2100_PQ.with_range(range).unwrap();
            let image = PixelBuf::from_typed(vec![[code, code, code]; 67], 67, 1, format).unwrap();
            assert!(image.check_nominal_samples().is_ok());
            for white in [DiffuseWhite::BT2408, DiffuseWhite::new(80.0).unwrap()] {
                let peak = measure_peak(&image, white, None).unwrap();
                assert!(
                    (peak - 10_000.0).abs() < 0.01,
                    "PQ endpoint {range:?} at {white:?}: {peak}"
                );
            }
        }
    }

    #[test]
    fn hlg_peak_depends_on_display_conditions_and_color() {
        let source = PixelBuf::from_typed(
            vec![[65535u16, 0, 0]; 67],
            67,
            1,
            PixelFormat::RGB16_BT2100_HLG_SCENE,
        )
        .unwrap();
        let white = DiffuseWhite::BT2408;
        let missing = measure_peak(&source, white, None).unwrap_err();
        assert_eq!(*missing.error(), ConvertError::HlgRenderingRequired);
        for display_peak in [1000.0, 2000.0] {
            let render = HlgRendering::new(HlgRenderingParams {
                peak: Nits::new_positive(display_peak).unwrap(),
                black_nits: -0.0,
                system_gamma: 1.2,
            })
            .unwrap();
            assert_eq!(render.black_nits().to_bits(), 0);
            assert_eq!(render.peak().nits(), display_peak);
            let peak = measure_peak(&source, white, Some(render)).unwrap();
            // BT.2100-3 Table 5. At full encoded red and zero G/B, scene
            // linear red is 1 and scene luminance is the BT.2020 red weight.
            let expected = f64::from(display_peak) * 0.2627f64.powf(0.2);
            assert!(
                (f64::from(peak) - expected).abs() < 0.5,
                "HLG red peak {peak}, expected {expected}"
            );
        }

        let display_image =
            PixelBuf::new_signal_white(67, 1, PixelFormat::RGB16_BT2100_HLG_1000).unwrap();
        let override_render = HlgRendering::new(HlgRenderingParams {
            peak: Nits::new_positive(2000.0).unwrap(),
            black_nits: 0.02,
            system_gamma: 1.3,
        })
        .unwrap();
        let peak = measure_peak(&display_image, white, Some(override_render)).unwrap();
        assert!(
            (peak - 1000.0).abs() < 0.05,
            "format's HLG rendering takes precedence: {peak}"
        );
    }

    #[derive(Debug, Default)]
    struct PeakProbe(Mutex<Option<f32>>);

    #[derive(Debug)]
    struct Identity;

    impl StripMapper for Identity {
        fn map_strip(&self, src: &[f32], dst: &mut [f32]) {
            dst.copy_from_slice(src);
        }
    }

    impl ToneMapper for PeakProbe {
        fn requirements(&self) -> Requirements {
            Requirements::SOURCE_PEAK_ONLY
        }

        fn prepare(
            &self,
            ctx: &ToneMapContext,
            _pulse: Option<&dyn zenpixels_convert::Pulse>,
        ) -> Result<PreparedMapper, whereat::At<ConvertError>> {
            *self.0.lock().unwrap() = Some(ctx.source_peak_nits);
            Ok(PreparedMapper::Streaming(Box::new(Identity)))
        }

        fn name(&self) -> &'static str {
            "source-peak-probe"
        }
    }

    #[test]
    fn measured_declared_and_fixed_peaks_are_distinct() {
        let white = DiffuseWhite::BT2408;
        let probe = Arc::new(PeakProbe::default());
        let policy = ConvertPolicy::display_sdr(white, Nits::new_positive(100.0).unwrap())
            .with_tone_mapper(probe.clone());
        let image =
            PixelBuf::from_typed(vec![[65535u16; 3]; 4], 4, 1, PixelFormat::RGB16_BT2100_PQ)
                .unwrap();
        let missing = ImagePlan::convert_with_peak(
            &image,
            PixelFormat::RGB8_SRGB,
            &policy,
            PeakSource::Declared,
        )
        .unwrap_err();
        assert_eq!(*missing.error(), ConvertError::MissingDeclaredPeak);
        let tagged = image.with_hdr(HdrMetadata::new(
            Some(ContentLightLevel::new(1200, 300)),
            Some(MasteringDisplay::HDR10_REFERENCE),
        ));
        for (source, expected) in [
            (PeakSource::Measured, 10_000.0),
            (PeakSource::Declared, 1200.0),
            (PeakSource::Fixed(Nits::new_positive(731.0).unwrap()), 731.0),
        ] {
            ImagePlan::convert_with_peak(&tagged, PixelFormat::RGB8_SRGB, &policy, source).unwrap();
            assert_eq!(*probe.0.lock().unwrap(), Some(expected), "{source:?}");
        }
    }
}
