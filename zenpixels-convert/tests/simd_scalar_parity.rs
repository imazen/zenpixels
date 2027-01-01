//! ZERO-TOLERANCE 0-BIT PARITY TESTS: `Accelerators::SCALAR` vs `Accelerators::ALL`.
//!
//! Every single SIMD accelerator in `zenpixels-convert 0.5` MUST produce
//! bit-for-bit identical output bytes to the pure scalar oracle across
//! non-aligned prime row widths (exercising SIMD bodies AND scalar tails).

use zenpixels_convert::{
    Accelerators, AlphaMode, AlphaPolicy, BitPacking, ChannelOrder, Color, ColorSpace,
    ConvertPolicy, DepthPolicy, F16Sample, GamutPolicy, Nits, PixelFormat, Primaries, RangePolicy,
    RowPlan, SampleLayout, SampleType, SignalRange, Transfer,
};
#[cfg(feature = "hdr-transfers")]
use zenpixels_convert::{DiffuseWhite, HlgMode, HlgRendering};

#[allow(clippy::too_many_arguments)]
fn assert_scalar_simd_bit_exact(
    label: &str,
    source_format: PixelFormat,
    destination_format: PixelFormat,
    base_policy: ConvertPolicy,
    src_bytes: &[u8],
    width: u32,
    y: u32,
    hdr_peak: Option<Nits>,
) {
    let p_scalar = base_policy.clone().with_accelerators(Accelerators::SCALAR);
    let p_simd = base_policy.with_accelerators(Accelerators::ALL);

    let plan_scalar = RowPlan::build(
        source_format.clone(),
        destination_format.clone(),
        &p_scalar,
        hdr_peak,
    )
    .unwrap_or_else(|e| panic!("{label}: scalar build failed: {e}"));
    let plan_simd = RowPlan::build(source_format, destination_format.clone(), &p_simd, hdr_peak)
        .unwrap_or_else(|e| panic!("{label}: simd build failed: {e}"));

    let dst_len = (width as usize) * destination_format.layout().bytes_per_pixel();
    let mut out_scalar = vec![0xA5u8; dst_len];
    let mut out_simd = vec![0x5Au8; dst_len];

    plan_scalar
        .convert_row_at(y, src_bytes, &mut out_scalar, width)
        .unwrap();
    plan_simd
        .convert_row_at(y, src_bytes, &mut out_simd, width)
        .unwrap();

    assert_eq!(
        out_scalar, out_simd,
        "0-bit SCALAR vs ALL parity mismatch on `{label}` (width={width}, y={y})"
    );
}

#[test]
fn parity_byte_layouts_and_u8_to_u16() {
    let width = 73u32; // crosses 64-px strip boundary + 9-px tail!
    let rgb8: Vec<u8> = (0..width as usize * 3)
        .map(|i| ((i * 37 + 11) % 256) as u8)
        .collect();
    let rgba8: Vec<u8> = (0..width as usize * 4)
        .map(|i| ((i * 53 + 7) % 256) as u8)
        .collect();
    let gray8: Vec<u8> = (0..width as usize)
        .map(|i| ((i * 19 + 3) % 256) as u8)
        .collect();

    let pol = ConvertPolicy::permissive();
    assert_scalar_simd_bit_exact(
        "RGB8->RGBA8",
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
        pol.clone(),
        &rgb8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB8->BGRA8",
        PixelFormat::RGB8_SRGB,
        PixelFormat::BGRA8_SRGB,
        pol.clone(),
        &rgb8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB8->BGR8",
        PixelFormat::RGB8_SRGB,
        PixelFormat::BGR8_SRGB,
        pol.clone(),
        &rgb8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBA8->RGB8",
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGB8_SRGB,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "BGRA8->RGB8",
        PixelFormat::BGRA8_SRGB,
        PixelFormat::RGB8_SRGB,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBA8->BGRA8",
        PixelFormat::RGBA8_SRGB,
        PixelFormat::BGRA8_SRGB,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBX8->RGBA8",
        PixelFormat::RGBX8_SRGB,
        PixelFormat::RGBA8_SRGB,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBX8->BGRA8",
        PixelFormat::RGBX8_SRGB,
        PixelFormat::BGRA8_SRGB,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "GRAY8->RGB8",
        PixelFormat::GRAY8_SRGB,
        PixelFormat::RGB8_SRGB,
        pol.clone(),
        &gray8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "GRAY8->RGBA8",
        PixelFormat::GRAY8_SRGB,
        PixelFormat::RGBA8_SRGB,
        pol.clone(),
        &gray8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB8->RGB16",
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGB16_SRGB,
        pol,
        &rgb8,
        width,
        0,
        None,
    );
}

#[test]
fn parity_srgb_gamut_f16_oklab_and_extended_floats() {
    let width = 71u32;
    // Extended float test row covering negatives, sub-0.04045 toe, midtones, >1.0 highlights!
    let mut f32_rgb = Vec::with_capacity(width as usize * 3);
    for i in 0..width as usize {
        let t = (i as f32) / (width as f32 - 1.0);
        f32_rgb.push(-0.25 + 1.75 * t);
        f32_rgb.push(0.01 + 0.98 * ((i * 7 % 71) as f32 / 70.0));
        f32_rgb.push(1.4 - 1.6 * t);
    }
    let f32_bytes: &[u8] = bytemuck::cast_slice(&f32_rgb);

    // sRGB <-> Linear (extended & clipped)
    assert_scalar_simd_bit_exact(
        "LinearF32->SrgbF32(extended)",
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap(),
        ConvertPolicy::working_linear().with_gamut(GamutPolicy::PreserveExtended),
        f32_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "SrgbF32->LinearF32(extended)",
        PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap(),
        PixelFormat::RGBF32_LINEAR,
        ConvertPolicy::working_linear().with_gamut(GamutPolicy::PreserveExtended),
        f32_bytes,
        width,
        0,
        None,
    );

    // Cross-gamut 3x3 (DisplayP3 <-> Bt709 <-> Bt2020 <-> AdobeRgb)
    let p3_srgb = PixelFormat::RGB8_DISPLAY_P3;
    let bt2020_u16 = PixelFormat::RGB16_SRGB
        .with_primaries(Primaries::Bt2020)
        .unwrap();
    let adobe_u16 = PixelFormat::RGB16_SRGB
        .with_primaries(Primaries::AdobeRgb)
        .unwrap()
        .with_transfer(Transfer::Gamma22)
        .unwrap();
    let rgb8: Vec<u8> = (0..width as usize * 3)
        .map(|i| ((i * 41 + 9) % 256) as u8)
        .collect();
    let rgb16: Vec<u16> = (0..width as usize * 3)
        .map(|i| ((i * 1973 + 511) % 65536) as u16)
        .collect();
    let rgb16_bytes: &[u8] = bytemuck::cast_slice(&rgb16);

    assert_scalar_simd_bit_exact(
        "P3U8->sRGBU8",
        p3_srgb.clone(),
        PixelFormat::RGB8_SRGB,
        ConvertPolicy::permissive(),
        &rgb8,
        width,
        1,
        None,
    );
    assert_scalar_simd_bit_exact(
        "Bt2020U16->sRGBU8(OrderedDither)",
        bt2020_u16.clone(),
        PixelFormat::RGB8_SRGB,
        ConvertPolicy::permissive().with_depth(DepthPolicy::OrderedDither),
        rgb16_bytes,
        width,
        3,
        None,
    );
    assert_scalar_simd_bit_exact(
        "AdobeRGB->DisplayP3(Truncate)",
        adobe_u16,
        p3_srgb.clone(),
        ConvertPolicy::permissive().with_depth(DepthPolicy::Truncate),
        rgb16_bytes,
        width,
        2,
        None,
    );

    // F16 <-> F32
    let f16s: Vec<F16Sample> = f32_rgb.iter().map(|&v| F16Sample::from_f32(v)).collect();
    let f16_bytes: &[u8] = bytemuck::cast_slice(&f16s);
    assert_scalar_simd_bit_exact(
        "RGBF16->RGBF32",
        PixelFormat::RGBF16_LINEAR,
        PixelFormat::RGBF32_LINEAR,
        ConvertPolicy::working_linear(),
        f16_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBF32->RGBF16",
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::RGBF16_LINEAR,
        ConvertPolicy::working_linear(),
        f32_bytes,
        width,
        0,
        None,
    );

    // Oklab SIMD vs scalar
    #[cfg(feature = "oklab")]
    {
        assert_scalar_simd_bit_exact(
            "P3U8->OKLABF32",
            p3_srgb.clone(),
            PixelFormat::OKLAB_F32,
            ConvertPolicy::working_linear(),
            &rgb8,
            width,
            0,
            None,
        );
        assert_scalar_simd_bit_exact(
            "OKLABF32->P3U8",
            PixelFormat::OKLAB_F32,
            p3_srgb,
            ConvertPolicy::permissive(),
            f32_bytes,
            width,
            0,
            None,
        );
    }
}

#[test]
fn parity_hlg_pq_narrow_matte_and_bitpacking() {
    let width = 69u32;
    let rgb16: Vec<u16> = (0..width as usize * 3)
        .map(|i| ((i * 2503 + 17) % 65536) as u16)
        .collect();
    let rgb16_bytes: &[u8] = bytemuck::cast_slice(&rgb16);

    // HLG BT.2100-3 display rendering (with non-zero black lift Lb = 0.05!)
    #[cfg(feature = "hdr-transfers")]
    {
        let hlg_lift = HlgRendering::new(zenpixels_convert::HlgRenderingParams::new(
            Nits::new_positive(1000.0).unwrap(),
            0.05,
            1.2,
        ))
        .unwrap();
        let hlg_spec = PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::BT2100_HLG_SCENE.with_transfer(Transfer::Hlg(HlgMode::Display(hlg_lift))),
        )
        .unwrap();
        let lin_2020 = PixelFormat::RGBF32_LINEAR
            .with_primaries(Primaries::Bt2020)
            .unwrap()
            .with_diffuse_white(DiffuseWhite::BT2408);
        assert_scalar_simd_bit_exact(
            "HLG(lift)->LinearF32",
            hlg_spec.clone(),
            lin_2020.clone(),
            ConvertPolicy::working_linear(),
            rgb16_bytes,
            width,
            0,
            None,
        );

        // PQ U16 -> sRGB U8 via BT.2446A
        #[cfg(feature = "bt2446a")]
        assert_scalar_simd_bit_exact(
            "PQ16->sRGB8(BT2446A)",
            PixelFormat::RGB16_BT2100_PQ,
            PixelFormat::RGB8_SRGB,
            ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap()),
            rgb16_bytes,
            width,
            0,
            Some(Nits::new_positive(1000.0).unwrap()),
        );
    }

    // Narrow <-> Full studio range + Matte composite + RGB565 / RGB10A2 / P010
    let rgba8: Vec<u8> = (0..width as usize * 4)
        .map(|i| ((i * 31 + 16) % 256) as u8)
        .collect();
    let narrow_spec = PixelFormat::RGB8_SRGB
        .with_range(SignalRange::Narrow)
        .unwrap();
    assert_scalar_simd_bit_exact(
        "Narrow->Full",
        narrow_spec.clone(),
        PixelFormat::RGB8_SRGB,
        ConvertPolicy::permissive().with_range(RangePolicy::Convert),
        &rgba8[..width as usize * 3],
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBA8->RGB8(Matte)",
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGB8_SRGB,
        ConvertPolicy::permissive().with_alpha(AlphaPolicy::CompositeOnto(Color::WHITE)),
        &rgba8,
        width,
        0,
        None,
    );
    let rgb565_spec = PixelFormat::new(SampleLayout::RGB565, ColorSpace::SRGB).unwrap();
    let rgb10a2_spec = PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap();
    let p010_rgb_spec = PixelFormat::new(
        SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::SRGB.with_alpha(AlphaMode::None),
    )
    .unwrap();
    assert_scalar_simd_bit_exact(
        "RGBA8->RGB10A2",
        PixelFormat::RGBA8_SRGB,
        rgb10a2_spec,
        ConvertPolicy::permissive(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB8->RGB565",
        PixelFormat::RGB8_SRGB,
        rgb565_spec,
        ConvertPolicy::permissive(),
        &rgba8[..width as usize * 3],
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB16->P010RGB",
        PixelFormat::RGB16_SRGB,
        p010_rgb_spec,
        ConvertPolicy::permissive(),
        rgb16_bytes,
        width,
        0,
        None,
    );
}

#[test]
fn parity_fast_rows_wide_layouts_premul_and_all_transfers() {
    let width = 73u32; // crosses 64-px strip + SIMD widths + prime tail!
    let rgb8: Vec<u8> = (0..width as usize * 3)
        .map(|i| ((i * 43 + 5) % 256) as u8)
        .collect();
    let rgba8: Vec<u8> = (0..width as usize * 4)
        .map(|i| ((i * 59 + 13) % 256) as u8)
        .collect();
    let rgb16: Vec<u16> = (0..width as usize * 3)
        .map(|i| ((i * 1973 + 17) % 65536) as u16)
        .collect();
    let rgba16: Vec<u16> = (0..width as usize * 4)
        .map(|i| ((i * 2503 + 29) % 65536) as u16)
        .collect();
    let mut f32_rgb = Vec::with_capacity(width as usize * 3);
    for i in 0..width as usize {
        let t = (i as f32) / (width as f32 - 1.0);
        // Includes negative, dark toe (< 0.02), midtones, super-white (> 1.0), and 0.0
        f32_rgb.push(if i == 0 { 0.0 } else { -0.2 + 1.5 * t });
        f32_rgb.push((i as f32 * 0.003).min(1.0));
        f32_rgb.push(if i == 1 { f32::NAN } else { 1.2 - 1.3 * t });
    }
    let mut f32_rgba = Vec::with_capacity(width as usize * 4);
    for i in 0..width as usize {
        f32_rgba.push(f32_rgb[i * 3]);
        f32_rgba.push(f32_rgb[i * 3 + 1]);
        f32_rgba.push(f32_rgb[i * 3 + 2]);
        f32_rgba.push((i as f32) / (width as f32 - 1.0));
    }

    let rgb16_bytes: &[u8] = bytemuck::cast_slice(&rgb16);
    let rgba16_bytes: &[u8] = bytemuck::cast_slice(&rgba16);
    let f32_rgb_bytes: &[u8] = bytemuck::cast_slice(&f32_rgb);
    let f32_rgba_bytes: &[u8] = bytemuck::cast_slice(&f32_rgba);

    let pol = ConvertPolicy::permissive();
    let pol_trunc = ConvertPolicy::permissive().with_depth(DepthPolicy::Truncate);
    let pol_ext = ConvertPolicy::working_linear().with_gamut(GamutPolicy::PreserveExtended);

    // Wide layouts & integer depth
    assert_scalar_simd_bit_exact(
        "RGBA16->RGB16",
        PixelFormat::RGBA16_SRGB,
        PixelFormat::RGB16_SRGB,
        pol.clone(),
        rgba16_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB16->RGBA16",
        PixelFormat::RGB16_SRGB,
        PixelFormat::RGBA16_SRGB,
        pol.clone(),
        rgb16_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBAF32->RGBF32",
        PixelFormat::RGBAF32_LINEAR,
        PixelFormat::RGBF32_LINEAR,
        pol.clone(),
        f32_rgba_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB16->RGB8(Round)",
        PixelFormat::RGB16_SRGB,
        PixelFormat::RGB8_SRGB,
        pol.clone(),
        rgb16_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB16->RGB8(Trunc)",
        PixelFormat::RGB16_SRGB,
        PixelFormat::RGB8_SRGB,
        pol_trunc.clone(),
        rgb16_bytes,
        width,
        0,
        None,
    );

    // Premul U8 fast paths
    let rgba8_premul = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB_ALPHA.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    assert_scalar_simd_bit_exact(
        "RGBA8_Straight->Premul",
        PixelFormat::RGBA8_SRGB,
        rgba8_premul.clone(),
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBA8_Premul->Straight",
        rgba8_premul,
        PixelFormat::RGBA8_SRGB,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );

    // Direct sRGB U8 <-> Linear F32 & F32 <-> U8/U16 depth
    let rgbf32_srgb = PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap();
    let rgbaf32_srgb = PixelFormat::new(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA).unwrap();
    assert_scalar_simd_bit_exact(
        "RGB8_sRGB->RGBF32_Lin",
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBF32_LINEAR,
        pol.clone(),
        &rgb8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBA8_sRGB->RGBAF32_Lin",
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGBAF32_LINEAR,
        pol.clone(),
        &rgba8,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBF32_Lin->RGB8_sRGB",
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::RGB8_SRGB,
        pol.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBAF32_Lin->RGBA8_sRGB",
        PixelFormat::RGBAF32_LINEAR,
        PixelFormat::RGBA8_SRGB,
        pol.clone(),
        f32_rgba_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBF32_sRGB->RGB8_sRGB(Round)",
        rgbf32_srgb.clone(),
        PixelFormat::RGB8_SRGB,
        pol.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBF32_sRGB->RGB8_sRGB(Trunc)",
        rgbf32_srgb.clone(),
        PixelFormat::RGB8_SRGB,
        pol_trunc,
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGBAF32_sRGB->RGBAF32_Lin",
        rgbaf32_srgb,
        PixelFormat::RGBAF32_LINEAR,
        pol.clone(),
        f32_rgba_bytes,
        width,
        0,
        None,
    );

    // BT.709 & Gamma 2.2 (clamped & extended)
    let rgbf32_bt709 = rgbf32_srgb.clone().with_transfer(Transfer::Bt709).unwrap();
    let rgbf32_g22 = rgbf32_srgb
        .clone()
        .with_transfer(Transfer::Gamma22)
        .unwrap();
    assert_scalar_simd_bit_exact(
        "BT709_F32->Lin(Clamped)",
        rgbf32_bt709.clone(),
        PixelFormat::RGBF32_LINEAR,
        pol.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "BT709_F32->Lin(Extended)",
        rgbf32_bt709.clone(),
        PixelFormat::RGBF32_LINEAR,
        pol_ext.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "Lin->BT709_F32(Extended)",
        PixelFormat::RGBF32_LINEAR,
        rgbf32_bt709,
        pol_ext.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "Gamma22_F32->Lin(Clamped)",
        rgbf32_g22.clone(),
        PixelFormat::RGBF32_LINEAR,
        pol.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "Gamma22_F32->Lin(Extended)",
        rgbf32_g22.clone(),
        PixelFormat::RGBF32_LINEAR,
        pol_ext.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "Lin->Gamma22_F32(Extended)",
        PixelFormat::RGBF32_LINEAR,
        rgbf32_g22,
        pol_ext.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );

    // Strip SIMD unpack/pack + gamut + gray
    let p3_f32_lin = PixelFormat::RGBF32_LINEAR
        .with_primaries(Primaries::DisplayP3)
        .unwrap();
    assert_scalar_simd_bit_exact(
        "P3_LinF32->sRGB_LinF32",
        p3_f32_lin,
        PixelFormat::RGBF32_LINEAR,
        pol.clone(),
        f32_rgb_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "P3_U16->sRGB_U16",
        PixelFormat::RGB16_DISPLAY_P3,
        PixelFormat::RGB16_SRGB,
        pol.clone(),
        rgb16_bytes,
        width,
        0,
        None,
    );
    assert_scalar_simd_bit_exact(
        "RGB8_sRGB->Gray8_sRGB",
        PixelFormat::RGB8_SRGB,
        PixelFormat::GRAY8_SRGB,
        pol.clone(),
        &rgb8,
        width,
        0,
        None,
    );

    // PQ & HLG Scene SIMD parity
    #[cfg(feature = "hdr-transfers")]
    {
        let lin_2020 = PixelFormat::RGBF32_LINEAR
            .with_primaries(Primaries::Bt2020)
            .unwrap()
            .with_diffuse_white(DiffuseWhite::BT2408);
        let pq_f32 = lin_2020.clone().with_transfer(Transfer::Pq).unwrap();
        let hlg_scene_f32 = lin_2020
            .clone()
            .with_transfer(Transfer::Hlg(HlgMode::Scene))
            .unwrap();
        assert_scalar_simd_bit_exact(
            "PQ_U16->Lin2020_F32",
            PixelFormat::RGB16_BT2100_PQ,
            lin_2020.clone(),
            ConvertPolicy::working_linear(),
            rgb16_bytes,
            width,
            0,
            None,
        );
        assert_scalar_simd_bit_exact(
            "Lin2020_F32->PQ_U16",
            lin_2020.clone(),
            PixelFormat::RGB16_BT2100_PQ,
            ConvertPolicy::working_linear(),
            f32_rgb_bytes,
            width,
            0,
            None,
        );
        assert_scalar_simd_bit_exact(
            "PQ_F32->Lin2020_F32",
            pq_f32.clone(),
            lin_2020.clone(),
            ConvertPolicy::working_linear(),
            f32_rgb_bytes,
            width,
            0,
            None,
        );
        assert_scalar_simd_bit_exact(
            "Lin2020_F32->PQ_F32",
            lin_2020.clone(),
            pq_f32,
            ConvertPolicy::working_linear(),
            f32_rgb_bytes,
            width,
            0,
            None,
        );
        let pol_hlg = pol_ext
            .clone()
            .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);
        assert_scalar_simd_bit_exact(
            "HLGScene_F32->Lin2020_F32",
            hlg_scene_f32.clone(),
            lin_2020.clone(),
            pol_hlg.clone(),
            f32_rgb_bytes,
            width,
            0,
            None,
        );
        assert_scalar_simd_bit_exact(
            "Lin2020_F32->HLGScene_F32",
            lin_2020,
            hlg_scene_f32,
            pol_hlg,
            f32_rgb_bytes,
            width,
            0,
            None,
        );
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn parity_gainmap_applier_all_modes_zero_bit() {
    use core::num::NonZeroU32;
    use zenpixels_convert::gainmap::{GainMapApplyConfig, GainMapResample};
    use zenpixels_convert::{
        GainMapChannels, GainMapColorSpace, GainMapComponent, GainMapMetadata, PixelBuf,
        SignedFraction, UnsignedFraction,
    };

    let make_base = |w: u32, h: u32, spec: PixelFormat| -> PixelBuf {
        let mut buf = PixelBuf::new(w, h, spec.clone()).unwrap();
        let bpp = spec.layout().bytes_per_pixel();
        let mut v = buf.as_view_mut();
        for y in 0..h {
            let row = v.row_mut(y);
            for (i, b) in row.iter_mut().enumerate() {
                *b = (((y as usize * 73 + i * 37 + 19) * 13) % 256) as u8;
            }
            if bpp == 4 {
                // Include varied alpha including 0, 128, 255
                for x in 0..w as usize {
                    row[x * 4 + 3] = match x % 4 {
                        0 => 0,
                        1 => 128,
                        2 => 255,
                        _ => ((x * 29 + y as usize * 17) % 256) as u8,
                    };
                }
            }
        }
        buf
    };

    let make_gm_u8 = |w: u32, h: u32, ch: usize| -> PixelBuf {
        let spec = if ch == 3 {
            PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None)).unwrap()
        } else {
            PixelFormat::new(
                SampleLayout::GRAY8,
                ColorSpace::untagged(1, AlphaMode::None),
            )
            .unwrap()
        };
        let mut buf = PixelBuf::new(w, h, spec).unwrap();
        let mut v = buf.as_view_mut();
        for y in 0..h {
            for (i, b) in v.row_mut(y).iter_mut().enumerate() {
                *b = ((y as usize * 53 + i * 41 + 7) % 256) as u8;
            }
        }
        buf
    };

    let make_gm_u16 = |w: u32, h: u32| -> PixelBuf {
        let spec = PixelFormat::new(
            SampleLayout::GRAY16,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .unwrap();
        let mut buf = PixelBuf::new(w, h, spec).unwrap();
        let mut v = buf.as_view_mut();
        for y in 0..h {
            let row = v.row_mut(y);
            for x in 0..w as usize {
                let code = ((y as usize * 2503 + x * 1973 + 17) % 65536) as u16;
                row[x * 2..x * 2 + 2].copy_from_slice(&code.to_ne_bytes());
            }
        }
        buf
    };

    let comp_g1 = GainMapComponent::new(
        SignedFraction::new(-1, NonZeroU32::new(2).unwrap()),
        SignedFraction::new(7, NonZeroU32::new(2).unwrap()),
        UnsignedFraction::ONE,
        SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
        SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
    )
    .unwrap();
    let comp_g22 = comp_g1
        .with_gamma(UnsignedFraction::new(11, NonZeroU32::new(5).unwrap()))
        .unwrap();
    let comp_b = GainMapComponent::new(
        SignedFraction::new(0, NonZeroU32::new(1).unwrap()),
        SignedFraction::new(3, NonZeroU32::new(1).unwrap()),
        UnsignedFraction::new(3, NonZeroU32::new(2).unwrap()),
        SignedFraction::new(1, NonZeroU32::new(32).unwrap()),
        SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
    )
    .unwrap();

    let meta_fwd_shared_g1 = GainMapMetadata::new(
        GainMapChannels::Shared(comp_g1),
        UnsignedFraction::ZERO,
        UnsignedFraction::new(3, NonZeroU32::new(1).unwrap()),
        GainMapColorSpace::Base,
    )
    .unwrap();
    let meta_fwd_shared_g22 = GainMapMetadata::new(
        GainMapChannels::Shared(comp_g22),
        UnsignedFraction::ZERO,
        UnsignedFraction::new(3, NonZeroU32::new(1).unwrap()),
        GainMapColorSpace::Base,
    )
    .unwrap();
    let meta_rev_perch = GainMapMetadata::new(
        GainMapChannels::PerChannel([comp_g1, comp_g22, comp_b]),
        UnsignedFraction::new(3, NonZeroU32::new(1).unwrap()),
        UnsignedFraction::ZERO,
        GainMapColorSpace::Base,
    )
    .unwrap();

    // Prime dimensions exercising AVX2 8-wide loops + scalar tails + edge taps + downscale!
    let base_rgb = make_base(37, 29, PixelFormat::RGB8_SRGB);
    let base_rgba = make_base(37, 29, PixelFormat::RGBA8_SRGB);
    let base_small = make_base(19, 13, PixelFormat::RGB8_SRGB);
    let gm_up_1 = make_gm_u8(11, 7, 1);
    let gm_up_3 = make_gm_u8(11, 7, 3);
    let gm_up_u16 = make_gm_u16(11, 7);
    let gm_1to1_1 = make_gm_u8(37, 29, 1);
    let gm_down_1 = make_gm_u8(41, 31, 1); // larger than 19x13 base!

    let cases = [
        (
            "up_1ch_shared_g1_rgb",
            &base_rgb,
            &gm_up_1,
            meta_fwd_shared_g1.clone(),
            2.2,
            None,
        ),
        (
            "up_1ch_shared_g22_rgba",
            &base_rgba,
            &gm_up_1,
            meta_fwd_shared_g22,
            2.2,
            None,
        ),
        (
            "up_1ch_perch_rev_rgba",
            &base_rgba,
            &gm_up_1,
            meta_rev_perch.clone(),
            0.8,
            None,
        ),
        (
            "up_3ch_perch_rev_rgb",
            &base_rgb,
            &gm_up_3,
            meta_rev_perch.clone(),
            1.2,
            None,
        ),
        (
            "up_3ch_shared_g1_rgba_f16",
            &base_rgba,
            &gm_up_3,
            meta_fwd_shared_g1.clone(),
            2.5,
            Some(PixelFormat::RGBAF16_LINEAR),
        ),
        (
            "up_u16_shared_g1_rgb",
            &base_rgb,
            &gm_up_u16,
            meta_fwd_shared_g1.clone(),
            1.75,
            None,
        ),
        (
            "1to1_lut_shared_g1_rgb",
            &base_rgb,
            &gm_1to1_1,
            meta_fwd_shared_g1.clone(),
            2.0,
            None,
        ),
        (
            "1to1_lut_perch_rev_rgba_srgb8",
            &base_rgba,
            &gm_1to1_1,
            meta_rev_perch.clone(),
            0.5,
            Some(PixelFormat::RGBA8_SRGB),
        ),
        (
            "downscale_gm_larger_than_base",
            &base_small,
            &gm_down_1,
            meta_fwd_shared_g1.clone(),
            2.5,
            None,
        ),
    ];

    for (label, base, gm, meta, headroom, destination_format) in cases {
        let dual =
            zenpixels_convert::GainMapView::new(base.as_view(), gm.as_view(), meta, None).unwrap();
        for resample in [
            GainMapResample::Nearest,
            GainMapResample::Bilinear,
            GainMapResample::Bicubic,
            GainMapResample::Mitchell,
            GainMapResample::Shepard,
        ] {
            let mut cfg_scalar = GainMapApplyConfig::from_headroom_stops(headroom)
                .with_resample(resample)
                .with_policy(
                    ConvertPolicy::working_linear().with_accelerators(Accelerators::SCALAR),
                );
            let mut cfg_all = GainMapApplyConfig::from_headroom_stops(headroom)
                .with_resample(resample)
                .with_policy(
                    ConvertPolicy::working_linear()
                        .with_accelerators(Accelerators::ALL.with_gainmap()),
                );
            if let Some(ds) = &destination_format {
                cfg_scalar = cfg_scalar.with_destination_format(ds.clone());
                cfg_all = cfg_all.with_destination_format(ds.clone());
            }

            let out_s =
                zenpixels_convert::gainmap::apply_gain_map_view_with(&dual, &cfg_scalar, None)
                    .unwrap();
            let out_a = zenpixels_convert::gainmap::apply_gain_map_view_with(&dual, &cfg_all, None)
                .unwrap();
            for y in 0..base.height() {
                assert_eq!(
                    out_s.as_view().row(y),
                    out_a.as_view().row(y),
                    "0-bit gainmap SCALAR vs ALL mismatch on `{label}` resample={resample:?} row={y}"
                );
            }
        }
    }
}

#[test]
fn web_hdr_preset_composition_and_zero_bit_parity() {
    use zenpixels_convert::accelerators;

    // Exact preset composition: WEB_HDR = WEB_SDR + HDR (+ GAINMAP when feature = "gainmap").
    let expected = {
        let base = Accelerators::WEB_SDR.merge_prefer_self(Accelerators::HDR);
        #[cfg(feature = "gainmap")]
        {
            base.with_gainmap()
        }
        #[cfg(not(feature = "gainmap"))]
        {
            base
        }
    };
    assert_eq!(Accelerators::WEB_HDR, expected);
    assert!(Accelerators::WEB_HDR.has_byte_layout());
    assert!(Accelerators::WEB_HDR.has_strip_simd());
    assert_ne!(Accelerators::WEB_HDR, Accelerators::WEB_SDR);
    assert_ne!(Accelerators::WEB_HDR, Accelerators::ROW_PIPELINE);
    assert_ne!(Accelerators::WEB_HDR, Accelerators::ALL);

    // Ensure enable_web_hdr() symbol compiles and returns cleanly (OnceBox first-call-wins).
    let _ = accelerators::enable_web_hdr();

    // 0-bit parity between SCALAR and WEB_HDR on sRGB U8, P3->sRGB, F16, PQ, and HLG!
    let width = 37u32;
    let rgb8: Vec<u8> = (0..width as usize * 3)
        .map(|i| ((i * 37 + 11) % 256) as u8)
        .collect();
    #[cfg(feature = "hdr-transfers")]
    let rgb16: Vec<u16> = (0..width as usize * 3)
        .map(|i| ((i * 2503 + 17) % 65536) as u16)
        .collect();
    let p3_srgb = PixelFormat::RGB8_DISPLAY_P3;
    #[cfg(feature = "hdr-transfers")]
    let lin_2020 = PixelFormat::RGBF32_LINEAR
        .with_primaries(Primaries::Bt2020)
        .unwrap()
        .with_diffuse_white(DiffuseWhite::BT2408);

    for (label, src_fmt, dst_fmt, policy, input) in [
        (
            "P3U8->sRGB8",
            p3_srgb,
            PixelFormat::RGB8_SRGB,
            ConvertPolicy::permissive(),
            rgb8.as_slice(),
        ),
        (
            "RGB8->RGBF16",
            PixelFormat::RGB8_SRGB,
            PixelFormat::RGBF16_LINEAR,
            ConvertPolicy::working_linear(),
            rgb8.as_slice(),
        ),
        #[cfg(feature = "hdr-transfers")]
        (
            "PQ16->Lin2020",
            PixelFormat::RGB16_BT2100_PQ,
            lin_2020.clone(),
            ConvertPolicy::working_linear(),
            bytemuck::cast_slice(&rgb16),
        ),
        #[cfg(feature = "hdr-transfers")]
        (
            "HLG16->Lin2020",
            PixelFormat::RGB16_BT2100_HLG_1000,
            lin_2020,
            ConvertPolicy::working_linear(),
            bytemuck::cast_slice(&rgb16),
        ),
    ] {
        let plan_s = RowPlan::build(
            &src_fmt,
            &dst_fmt,
            &policy.clone().with_accelerators(Accelerators::SCALAR),
            None,
        )
        .unwrap();
        let plan_w = RowPlan::build(
            &src_fmt,
            &dst_fmt,
            &policy.with_accelerators(Accelerators::WEB_HDR),
            None,
        )
        .unwrap();
        let dst_len = width as usize * dst_fmt.layout().bytes_per_pixel();
        let mut out_s = vec![0u8; dst_len];
        let mut out_w = vec![0u8; dst_len];
        plan_s.convert_row_at(0, input, &mut out_s, width).unwrap();
        plan_w.convert_row_at(0, input, &mut out_w, width).unwrap();
        assert_eq!(out_s, out_w, "SCALAR vs WEB_HDR mismatch on {label}");
    }
}

#[test]
fn parity_byte_fast_path_bgr_rgbx_gray_and_opaque_canonicalization() {
    use zenpixels::{
        AlphaMode, ChannelOrder, ColorSpace, PixelFormat, SampleClaims, SampleLayout, SampleType,
    };

    // Independent scalar reference oracle for same-color-space layout conversions.
    fn ref_convert_pixel(
        src: &[u8],
        src_ord: ChannelOrder,
        src_alpha: AlphaMode,
        dst_ord: ChannelOrder,
        dst_alpha: AlphaMode,
        sz: usize,
        opaque_bytes: &[u8],
    ) -> Vec<u8> {
        let mut r = vec![0u8; sz];
        let mut g = vec![0u8; sz];
        let mut b = vec![0u8; sz];
        let mut a = opaque_bytes.to_vec();
        match src_ord {
            ChannelOrder::Rgb => {
                r.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[sz..2 * sz]);
                b.copy_from_slice(&src[2 * sz..3 * sz]);
            }
            ChannelOrder::Bgr => {
                b.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[sz..2 * sz]);
                r.copy_from_slice(&src[2 * sz..3 * sz]);
            }
            ChannelOrder::Rgba => {
                r.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[sz..2 * sz]);
                b.copy_from_slice(&src[2 * sz..3 * sz]);
                a.copy_from_slice(&src[3 * sz..4 * sz]);
            }
            ChannelOrder::Bgra => {
                b.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[sz..2 * sz]);
                r.copy_from_slice(&src[2 * sz..3 * sz]);
                a.copy_from_slice(&src[3 * sz..4 * sz]);
            }
            ChannelOrder::Rgbx => {
                r.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[sz..2 * sz]);
                b.copy_from_slice(&src[2 * sz..3 * sz]);
            }
            ChannelOrder::Bgrx => {
                b.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[sz..2 * sz]);
                r.copy_from_slice(&src[2 * sz..3 * sz]);
            }
            ChannelOrder::Gray => {
                r.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[0..sz]);
                b.copy_from_slice(&src[0..sz]);
            }
            ChannelOrder::GrayAlpha => {
                r.copy_from_slice(&src[0..sz]);
                g.copy_from_slice(&src[0..sz]);
                b.copy_from_slice(&src[0..sz]);
                a.copy_from_slice(&src[sz..2 * sz]);
            }
            _ => unreachable!(),
        }
        let force_opaque = (src_alpha == AlphaMode::Opaque || dst_alpha == AlphaMode::Opaque)
            && (src_ord.has_alpha_slot() || src_ord.has_padding_slot())
            && dst_ord.has_alpha_slot();
        if force_opaque || dst_ord.has_padding_slot() {
            a.copy_from_slice(opaque_bytes);
        }
        let mut out = Vec::with_capacity(dst_ord.channels() * sz);
        match dst_ord {
            ChannelOrder::Rgb => {
                out.extend_from_slice(&r);
                out.extend_from_slice(&g);
                out.extend_from_slice(&b);
            }
            ChannelOrder::Bgr => {
                out.extend_from_slice(&b);
                out.extend_from_slice(&g);
                out.extend_from_slice(&r);
            }
            ChannelOrder::Rgba | ChannelOrder::Rgbx => {
                out.extend_from_slice(&r);
                out.extend_from_slice(&g);
                out.extend_from_slice(&b);
                out.extend_from_slice(&a);
            }
            ChannelOrder::Bgra | ChannelOrder::Bgrx => {
                out.extend_from_slice(&b);
                out.extend_from_slice(&g);
                out.extend_from_slice(&r);
                out.extend_from_slice(&a);
            }
            ChannelOrder::Gray => out.extend_from_slice(&r),
            ChannelOrder::GrayAlpha => {
                out.extend_from_slice(&r);
                out.extend_from_slice(&a);
            }
            _ => unreachable!(),
        }
        out
    }

    let u8_rgb_specs = [
        (ChannelOrder::Rgb, AlphaMode::None),
        (ChannelOrder::Bgr, AlphaMode::None),
        (ChannelOrder::Rgba, AlphaMode::Straight),
        (ChannelOrder::Bgra, AlphaMode::Straight),
        (ChannelOrder::Rgba, AlphaMode::Opaque),
        (ChannelOrder::Bgra, AlphaMode::Opaque),
        (ChannelOrder::Rgbx, AlphaMode::Undefined),
        (ChannelOrder::Bgrx, AlphaMode::Undefined),
    ];
    let u8_gray_specs = [
        (ChannelOrder::Gray, AlphaMode::None),
        (ChannelOrder::GrayAlpha, AlphaMode::Straight),
        (ChannelOrder::GrayAlpha, AlphaMode::Opaque),
    ];

    let widths = [1u32, 3, 7, 16, 31, 64, 73];

    // 1. All U8 RGB/BGR/RGBA/BGRA/RGBX/BGRX x all targets (including Opaque canonicalization).
    for &(so, sa) in &u8_rgb_specs {
        for &(do_, da) in &u8_rgb_specs {
            let src_fmt = PixelFormat::new(
                SampleLayout::new(SampleType::U8, so),
                ColorSpace::SRGB.with_alpha(sa),
            )
            .unwrap();
            let dst_fmt = PixelFormat::new(
                SampleLayout::new(SampleType::U8, do_),
                ColorSpace::SRGB.with_alpha(da),
            )
            .unwrap();
            let pol_base = ConvertPolicy::permissive();
            let plan_layout = RowPlan::build(
                &src_fmt,
                &dst_fmt,
                &pol_base.clone().with_accelerators(Accelerators::LAYOUT),
                None,
            )
            .unwrap();
            let plan_scalar = RowPlan::build(
                &src_fmt,
                &dst_fmt,
                &pol_base.clone().with_accelerators(Accelerators::SCALAR),
                None,
            )
            .unwrap();

            for &w in &widths {
                let s_bpp = src_fmt.bytes_per_pixel();
                let d_bpp = dst_fmt.bytes_per_pixel();
                // Include non-255 alpha/padding bytes (e.g. 0x55) to verify Opaque canonicalization!
                let src: Vec<u8> = (0..w as usize * s_bpp)
                    .map(|i| ((i * 53 + 17) & 0xFF) as u8)
                    .collect();
                let mut out_l = vec![0u8; w as usize * d_bpp];
                let mut out_s = vec![0u8; w as usize * d_bpp];
                plan_layout.convert_row(&src, &mut out_l, w).unwrap();
                plan_scalar.convert_row(&src, &mut out_s, w).unwrap();
                assert_eq!(
                    out_l, out_s,
                    "LAYOUT vs SCALAR U8 mismatch {so:?}({sa:?})->{do_:?}({da:?}) w={w}"
                );
                // Check against independent pixel oracle (ignoring byte 3 on RGBX<->BGRX which
                // preserves undefined padding via SwapRb4U8).
                let is_pad_swap = matches!(
                    (so, do_),
                    (ChannelOrder::Rgbx, ChannelOrder::Bgrx)
                        | (ChannelOrder::Bgrx, ChannelOrder::Rgbx)
                        | (ChannelOrder::Rgbx, ChannelOrder::Rgbx)
                        | (ChannelOrder::Bgrx, ChannelOrder::Bgrx)
                );
                for x in 0..w as usize {
                    let expected = ref_convert_pixel(
                        &src[x * s_bpp..(x + 1) * s_bpp],
                        so,
                        sa,
                        do_,
                        da,
                        1,
                        &[255],
                    );
                    let got = &out_l[x * d_bpp..(x + 1) * d_bpp];
                    if is_pad_swap {
                        assert_eq!(&got[..3], &expected[..3]);
                    } else {
                        assert_eq!(
                            got,
                            expected.as_slice(),
                            "oracle mismatch {so:?}({sa:?})->{do_:?}({da:?}) w={w} x={x}"
                        );
                    }
                }
            }
        }
    }

    // 2. All U8 Gray / GrayAlpha -> RGB/BGR/RGBA/BGRA/RGBX/BGRX/Gray/GrayAlpha.
    for &(so, sa) in &u8_gray_specs {
        let src_fmt = PixelFormat::new(
            SampleLayout::new(SampleType::U8, so),
            ColorSpace::GRAY_SRGB.with_alpha(sa),
        )
        .unwrap();
        let all_dsts = u8_rgb_specs.iter().chain(u8_gray_specs.iter());
        for &(do_, da) in all_dsts {
            let dst_cs = if matches!(do_, ChannelOrder::Gray | ChannelOrder::GrayAlpha) {
                ColorSpace::GRAY_SRGB.with_alpha(da)
            } else {
                ColorSpace::SRGB.with_alpha(da)
            };
            let dst_fmt = PixelFormat::new(SampleLayout::new(SampleType::U8, do_), dst_cs).unwrap();
            let pol_base = ConvertPolicy::permissive();
            let plan_layout = RowPlan::build(
                &src_fmt,
                &dst_fmt,
                &pol_base.clone().with_accelerators(Accelerators::LAYOUT),
                None,
            )
            .unwrap();
            let plan_scalar = RowPlan::build(
                &src_fmt,
                &dst_fmt,
                &pol_base.clone().with_accelerators(Accelerators::SCALAR),
                None,
            )
            .unwrap();
            for &w in &widths {
                let s_bpp = src_fmt.bytes_per_pixel();
                let d_bpp = dst_fmt.bytes_per_pixel();
                let src: Vec<u8> = (0..w as usize * s_bpp)
                    .map(|i| ((i * 71 + 23) & 0xFF) as u8)
                    .collect();
                let mut out_l = vec![0u8; w as usize * d_bpp];
                let mut out_s = vec![0u8; w as usize * d_bpp];
                plan_layout.convert_row(&src, &mut out_l, w).unwrap();
                plan_scalar.convert_row(&src, &mut out_s, w).unwrap();
                assert_eq!(
                    out_l, out_s,
                    "LAYOUT vs SCALAR Gray U8 mismatch {so:?}({sa:?})->{do_:?}({da:?}) w={w}"
                );
                for x in 0..w as usize {
                    let expected = ref_convert_pixel(
                        &src[x * s_bpp..(x + 1) * s_bpp],
                        so,
                        sa,
                        do_,
                        da,
                        1,
                        &[255],
                    );
                    assert_eq!(
                        &out_l[x * d_bpp..(x + 1) * d_bpp],
                        expected.as_slice(),
                        "Gray oracle mismatch {so:?}({sa:?})->{do_:?}({da:?}) w={w} x={x}"
                    );
                }
            }
        }
    }

    // 3. Critical invariant: unverified AlphaMode::Opaque MUST canonicalize alpha to 255,
    //    while proven SampleClaims::all_opaque may skip canonicalization (identity memcpy).
    let opaque_bgra = PixelFormat::new(
        SampleLayout::BGRA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let unverified_plan = RowPlan::build(
        &opaque_bgra,
        &opaque_bgra,
        &ConvertPolicy::lossless().with_accelerators(Accelerators::LAYOUT),
        None,
    )
    .unwrap();
    assert!(!unverified_plan.is_identity());
    let junk = [10u8, 20, 30, 77, 40, 50, 60, 0];
    let mut fixed = [0u8; 8];
    unverified_plan.convert_row(&junk, &mut fixed, 2).unwrap();
    assert_eq!(fixed, [10, 20, 30, 255, 40, 50, 60, 255]);

    let proven_plan = RowPlan::build(
        &opaque_bgra,
        &opaque_bgra,
        &ConvertPolicy::lossless()
            .with_source_claims(SampleClaims::NONE.with_all_opaque(true))
            .with_accelerators(Accelerators::LAYOUT),
        None,
    )
    .unwrap();
    assert!(proven_plan.is_identity());

    // 4. U16 / F16 / F32 BGR / BGRA / RGBX / BGRX / Gray fast paths match SCALAR and oracle.
    let wide_samples: &[(SampleType, &[u8])] = &[
        (SampleType::U16, &[0xFF, 0xFF]),
        (SampleType::F16, &0x3C00u16.to_ne_bytes()),
        (SampleType::F32, &1.0f32.to_ne_bytes()),
    ];
    let wide_pairs = [
        (
            ChannelOrder::Bgr,
            AlphaMode::None,
            ChannelOrder::Bgra,
            AlphaMode::Straight,
        ),
        (
            ChannelOrder::Bgr,
            AlphaMode::None,
            ChannelOrder::Rgba,
            AlphaMode::Straight,
        ),
        (
            ChannelOrder::Bgr,
            AlphaMode::None,
            ChannelOrder::Bgrx,
            AlphaMode::Undefined,
        ),
        (
            ChannelOrder::Bgra,
            AlphaMode::Straight,
            ChannelOrder::Bgr,
            AlphaMode::None,
        ),
        (
            ChannelOrder::Rgba,
            AlphaMode::Straight,
            ChannelOrder::Bgr,
            AlphaMode::None,
        ),
        (
            ChannelOrder::Bgra,
            AlphaMode::Straight,
            ChannelOrder::Bgrx,
            AlphaMode::Undefined,
        ),
        (
            ChannelOrder::Bgrx,
            AlphaMode::Undefined,
            ChannelOrder::Bgra,
            AlphaMode::Straight,
        ),
        (
            ChannelOrder::Bgra,
            AlphaMode::Straight,
            ChannelOrder::Rgbx,
            AlphaMode::Undefined,
        ),
        (
            ChannelOrder::Gray,
            AlphaMode::None,
            ChannelOrder::Bgr,
            AlphaMode::None,
        ),
        (
            ChannelOrder::Gray,
            AlphaMode::None,
            ChannelOrder::Bgra,
            AlphaMode::Straight,
        ),
    ];
    for &(sample, opaque_bytes) in wide_samples {
        let sz = sample.byte_size();
        for &(so, sa, do_, da) in &wide_pairs {
            let src_cs = if so == ChannelOrder::Gray {
                ColorSpace::GRAY_LINEAR.with_alpha(sa)
            } else {
                ColorSpace::LINEAR_SRGB.with_alpha(sa)
            };
            let dst_cs = ColorSpace::LINEAR_SRGB.with_alpha(da);
            let src_fmt = PixelFormat::new(SampleLayout::new(sample, so), src_cs).unwrap();
            let dst_fmt = PixelFormat::new(SampleLayout::new(sample, do_), dst_cs).unwrap();
            let plan_layout = RowPlan::build(
                &src_fmt,
                &dst_fmt,
                &ConvertPolicy::permissive().with_accelerators(Accelerators::LAYOUT),
                None,
            )
            .unwrap();
            let plan_scalar = RowPlan::build(
                &src_fmt,
                &dst_fmt,
                &ConvertPolicy::permissive().with_accelerators(Accelerators::SCALAR),
                None,
            )
            .unwrap();
            let w = 19u32;
            let s_bpp = src_fmt.bytes_per_pixel();
            let d_bpp = dst_fmt.bytes_per_pixel();
            let mut src = vec![0u8; w as usize * s_bpp];
            for (i, b) in src.iter_mut().enumerate() {
                // Keep F16/F32 exponent bits valid finite non-NaN patterns.
                *b = ((i * 19 + 11) & 0x3F) as u8;
            }
            let mut out_l = vec![0u8; w as usize * d_bpp];
            let mut out_s = vec![0u8; w as usize * d_bpp];
            plan_layout.convert_row(&src, &mut out_l, w).unwrap();
            plan_scalar.convert_row(&src, &mut out_s, w).unwrap();
            assert_eq!(out_l, out_s, "wide {sample:?} {so:?}->{do_:?} mismatch");
            for x in 0..w as usize {
                let expected = ref_convert_pixel(
                    &src[x * s_bpp..(x + 1) * s_bpp],
                    so,
                    sa,
                    do_,
                    da,
                    sz,
                    opaque_bytes,
                );
                assert_eq!(
                    &out_l[x * d_bpp..(x + 1) * d_bpp],
                    expected.as_slice(),
                    "wide oracle {sample:?} {so:?}->{do_:?} x={x}"
                );
            }
        }
    }
}

#[test]
fn parity_garb_u8_u16_depth_exhaustive_aligned_and_unaligned() {
    use zenpixels::{AlphaMode, ChannelOrder, ColorSpace, PixelFormat, SampleLayout, SampleType};
    use zenpixels_convert::DepthPolicy;

    // 1. Exhaustive 256-value U8 -> U16 (exact b * 257) across aligned + unaligned slices.
    {
        let plan_l = RowPlan::build(
            &PixelFormat::GRAY8_SRGB,
            &PixelFormat::GRAY16_SRGB,
            &ConvertPolicy::lossless().with_accelerators(Accelerators::LAYOUT),
            None,
        )
        .unwrap();
        let plan_s = RowPlan::build(
            &PixelFormat::GRAY8_SRGB,
            &PixelFormat::GRAY16_SRGB,
            &ConvertPolicy::lossless().with_accelerators(Accelerators::SCALAR),
            None,
        )
        .unwrap();

        let all_u8: Vec<u8> = (0u8..=255).collect();
        let mut out_l = vec![0u8; 256 * 2];
        let mut out_s = vec![0u8; 256 * 2];
        plan_l.convert_row(&all_u8, &mut out_l, 256).unwrap();
        plan_s.convert_row(&all_u8, &mut out_s, 256).unwrap();
        assert_eq!(out_l, out_s, "exhaustive U8->U16 LAYOUT vs SCALAR mismatch");
        for b in 0usize..256 {
            let expected = (u16::from(b as u8) * 257).to_ne_bytes();
            assert_eq!(
                &out_l[b * 2..b * 2 + 2],
                &expected,
                "U8->U16 mismatch at {b}"
            );
        }

        // Unaligned (+1 byte offset) + guard bytes across SIMD block & tail widths.
        for w in [0u32, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256] {
            let n = w as usize;
            let mut src_u = vec![0xA5u8; n + 2];
            src_u[1..1 + n].copy_from_slice(&all_u8[..n]);
            let mut dst_u = vec![0x5Au8; n * 2 + 2];
            plan_l
                .convert_row(&src_u[1..1 + n], &mut dst_u[1..1 + n * 2], w)
                .unwrap();
            assert_eq!(dst_u[0], 0x5A, "U8->U16 leading guard corrupted w={w}");
            assert_eq!(
                dst_u[1 + n * 2],
                0x5A,
                "U8->U16 trailing guard corrupted w={w}"
            );
            assert_eq!(
                &dst_u[1..1 + n * 2],
                &out_s[..n * 2],
                "unaligned U8->U16 mismatch w={w}"
            );
        }
    }

    // 2. Exhaustive 65,536-value U16 -> U8 Round (exact (v + 128) / 257) aligned + unaligned.
    {
        let plan_l = RowPlan::build(
            &PixelFormat::GRAY16_SRGB,
            &PixelFormat::GRAY8_SRGB,
            &ConvertPolicy::permissive()
                .with_depth(DepthPolicy::Round)
                .with_accelerators(Accelerators::LAYOUT),
            None,
        )
        .unwrap();
        let plan_s = RowPlan::build(
            &PixelFormat::GRAY16_SRGB,
            &PixelFormat::GRAY8_SRGB,
            &ConvertPolicy::permissive()
                .with_depth(DepthPolicy::Round)
                .with_accelerators(Accelerators::SCALAR),
            None,
        )
        .unwrap();

        let mut all_u16 = Vec::with_capacity(65_536 * 2);
        for v in 0u16..=65_535 {
            all_u16.extend_from_slice(&v.to_ne_bytes());
        }
        let mut out_l = vec![0u8; 65_536];
        let mut out_s = vec![0u8; 65_536];
        plan_l.convert_row(&all_u16, &mut out_l, 65_536).unwrap();
        plan_s.convert_row(&all_u16, &mut out_s, 65_536).unwrap();
        assert_eq!(
            out_l, out_s,
            "exhaustive 65,536-value U16->U8 Round LAYOUT vs SCALAR mismatch"
        );
        for v in 0u32..=65_535 {
            let expected = ((v + 128) / 257) as u8;
            assert_eq!(
                out_l[v as usize], expected,
                "U16->U8 Round oracle mismatch at v={v}"
            );
        }

        // Unaligned (+1 byte offset) + guard bytes across SIMD block & tail widths.
        for w in [0u32, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257] {
            let n = w as usize;
            let mut src_u = vec![0xA5u8; n * 2 + 2];
            // Include critical boundary values around 128, 129, 32895, 33025, 65407, 65535.
            for i in 0..n {
                let v = ((i as u32 * 257 + 127) & 0xFFFF) as u16;
                src_u[1 + i * 2..1 + i * 2 + 2].copy_from_slice(&v.to_ne_bytes());
            }
            let mut dst_l = vec![0x5Au8; n + 2];
            let mut dst_s = vec![0x5Au8; n + 2];
            plan_l
                .convert_row(&src_u[1..1 + n * 2], &mut dst_l[1..1 + n], w)
                .unwrap();
            plan_s
                .convert_row(&src_u[1..1 + n * 2], &mut dst_s[1..1 + n], w)
                .unwrap();
            assert_eq!(dst_l[0], 0x5A, "U16->U8 leading guard corrupted w={w}");
            assert_eq!(dst_l[1 + n], 0x5A, "U16->U8 trailing guard corrupted w={w}");
            assert_eq!(
                &dst_l[1..1 + n],
                &dst_s[1..1 + n],
                "unaligned U16->U8 Round mismatch w={w}"
            );
        }
    }

    // 3. Multi-channel layouts (GrayAlpha, RGB, BGR, RGBA, BGRA, RGBX) U8 <-> U16 Round parity.
    for &(ord, alpha) in &[
        (ChannelOrder::GrayAlpha, AlphaMode::Straight),
        (ChannelOrder::Rgb, AlphaMode::None),
        (ChannelOrder::Bgr, AlphaMode::None),
        (ChannelOrder::Rgba, AlphaMode::Straight),
        (ChannelOrder::Bgra, AlphaMode::Straight),
        (ChannelOrder::Rgbx, AlphaMode::Undefined),
    ] {
        let cs = if ord == ChannelOrder::GrayAlpha {
            ColorSpace::GRAY_SRGB.with_alpha(alpha)
        } else {
            ColorSpace::SRGB.with_alpha(alpha)
        };
        let fmt8 = PixelFormat::new(SampleLayout::new(SampleType::U8, ord), cs.clone()).unwrap();
        let fmt16 = PixelFormat::new(SampleLayout::new(SampleType::U16, ord), cs).unwrap();
        let ch = ord.channels();
        let w = 37u32;

        // U8 -> U16
        let src8: Vec<u8> = (0..w as usize * ch)
            .map(|i| ((i * 37 + 13) & 0xFF) as u8)
            .collect();
        let mut out16_l = vec![0u8; w as usize * ch * 2];
        let mut out16_s = vec![0u8; w as usize * ch * 2];
        RowPlan::build(
            &fmt8,
            &fmt16,
            &ConvertPolicy::lossless().with_accelerators(Accelerators::LAYOUT),
            None,
        )
        .unwrap()
        .convert_row(&src8, &mut out16_l, w)
        .unwrap();
        RowPlan::build(
            &fmt8,
            &fmt16,
            &ConvertPolicy::lossless().with_accelerators(Accelerators::SCALAR),
            None,
        )
        .unwrap()
        .convert_row(&src8, &mut out16_s, w)
        .unwrap();
        assert_eq!(
            out16_l, out16_s,
            "U8->U16 {ord:?} LAYOUT vs SCALAR mismatch"
        );

        // U16 -> U8 Round
        let mut src16 = Vec::with_capacity(w as usize * ch * 2);
        for i in 0..w as usize * ch {
            let v = ((i * 1999 + 128) & 0xFFFF) as u16;
            src16.extend_from_slice(&v.to_ne_bytes());
        }
        let mut out8_l = vec![0u8; w as usize * ch];
        let mut out8_s = vec![0u8; w as usize * ch];
        RowPlan::build(
            &fmt16,
            &fmt8,
            &ConvertPolicy::permissive()
                .with_depth(DepthPolicy::Round)
                .with_accelerators(Accelerators::LAYOUT),
            None,
        )
        .unwrap()
        .convert_row(&src16, &mut out8_l, w)
        .unwrap();
        RowPlan::build(
            &fmt16,
            &fmt8,
            &ConvertPolicy::permissive()
                .with_depth(DepthPolicy::Round)
                .with_accelerators(Accelerators::SCALAR),
            None,
        )
        .unwrap()
        .convert_row(&src16, &mut out8_s, w)
        .unwrap();
        assert_eq!(
            out8_l, out8_s,
            "U16->U8 Round {ord:?} LAYOUT vs SCALAR mismatch"
        );
    }
}
