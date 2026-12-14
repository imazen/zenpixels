#![cfg(feature = "cms-lcms")]
//! Integration, oracle, alpha, zero-allocation, and streaming-parity tests for
//! pure-Rust `Lcms` / `LcmsUnoptimized` support of non-full `BitPacking` layouts
//! (`RGB10A2`, `RGB565`, `BGR10A2`, `RGB10X2`, `U10_LSB`, `P010`, `U12_LSB`,
//! `Shifted`, `U8` sub-byte) with `ColorSpace::Icc` and `ColorSpace::Cmyk`.

extern crate alloc;

use alloc::sync::Arc;
use zenpixels_convert::icc_profiles::{self, SynthesizedIcc};
use zenpixels_convert::{
    AlphaMode, BitPacking, ChannelOrder, Cicp, CmsBackend, ColorSpace, ConvertPolicy, Lcms,
    LcmsUnoptimized, Negotiate, PeakSource, PixelBuf, PixelConvertExt, PixelFormat, PixelPlan,
    Primaries, RenderingIntent, RowAlign, RowPlan, SampleLayout, SampleType, SignalRange, Transfer,
};

// ============================================================================
// Gap #4: Lcms / LcmsUnoptimized non-full BitPacking + ColorSpace::Icc
// ============================================================================

#[cfg(feature = "cms-lcms")]
mod lcms_gap4_tests {
    use super::*;

    /// Non-substitutable RGB `A2B0` `mft2` CLUT ICC profile (17^3 -> Lab), with a distinct
    /// Display-P3-like chromatic matrix so substitution cannot match any analytic space.
    fn synthetic_rgb_clut_icc() -> Vec<u8> {
        const NODES: u32 = 17;
        const M: [[f64; 3]; 3] = [
            [0.5151, 0.2920, 0.1571],
            [0.2412, 0.6922, 0.0666],
            [-0.0010, 0.0419, 0.7844],
        ];
        const WHITE: [f64; 3] = [0.9642, 1.0, 0.8249];
        let lab_f = |t: f64| {
            let tc = t.max(0.0);
            if tc > 216.0 / 24389.0 {
                tc.cbrt()
            } else {
                (24389.0 / 27.0 * tc + 16.0) / 116.0
            }
        };
        let decode = |v: f64| {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        let mut lut = Vec::new();
        lut.extend_from_slice(b"mft2");
        lut.extend_from_slice(&[0; 4]);
        lut.extend_from_slice(&[3, 3, NODES as u8, 0]);
        for r in 0..3 {
            for c in 0..3 {
                let one: i32 = if r == c { 0x10000 } else { 0 };
                lut.extend_from_slice(&one.to_be_bytes());
            }
        }
        lut.extend_from_slice(&2u16.to_be_bytes());
        lut.extend_from_slice(&2u16.to_be_bytes());
        for _ in 0..3 {
            for v in [0u16, 0xFFFF] {
                lut.extend_from_slice(&v.to_be_bytes());
            }
        }
        for node in 0..NODES.pow(3) {
            let ch = |place: u32| {
                decode(f64::from(node / NODES.pow(place) % NODES) / f64::from(NODES - 1))
            };
            let rgb = [ch(2), ch(1), ch(0)];
            let fxyz = [0, 1, 2].map(|i| {
                let v = M[i][0] * rgb[0] + M[i][1] * rgb[1] + M[i][2] * rgb[2];
                lab_f(v / WHITE[i])
            });
            let l = 116.0 * fxyz[1] - 16.0;
            let a = 500.0 * (fxyz[0] - fxyz[1]);
            let b = 200.0 * (fxyz[1] - fxyz[2]);
            for v in [l * 652.8, (a + 128.0) * 256.0, (b + 128.0) * 256.0] {
                lut.extend_from_slice(&(v.round().clamp(0.0, 65535.0) as u16).to_be_bytes());
            }
        }
        for _ in 0..3 {
            for v in [0u16, 0xFFFF] {
                lut.extend_from_slice(&v.to_be_bytes());
            }
        }

        const TAG_START: usize = 128 + 4 + 12;
        let size = TAG_START + lut.len();
        let mut icc = vec![0u8; 128];
        icc[0..4].copy_from_slice(&(size as u32).to_be_bytes());
        icc[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
        icc[12..16].copy_from_slice(b"spac");
        icc[16..20].copy_from_slice(b"RGB ");
        icc[20..24].copy_from_slice(b"Lab ");
        icc[36..40].copy_from_slice(b"acsp");
        for (i, v) in [0x0000_F6D6u32, 0x0001_0000, 0x0000_D32D]
            .iter()
            .enumerate()
        {
            icc[68 + i * 4..72 + i * 4].copy_from_slice(&v.to_be_bytes());
        }
        icc.extend_from_slice(&1u32.to_be_bytes());
        icc.extend_from_slice(b"A2B0");
        icc.extend_from_slice(&(TAG_START as u32).to_be_bytes());
        icc.extend_from_slice(&(lut.len() as u32).to_be_bytes());
        icc.extend_from_slice(&lut);
        icc
    }

    fn make_rgb10a2_row(n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut bytes = Vec::with_capacity(n * 4);
        let mut f32s = Vec::with_capacity(n * 4);
        for i in 0..n {
            let r = ((i * 137 + 11) % 1024) as u32;
            let g = ((i * 251 + 29) % 1024) as u32;
            let b = ((i * 389 + 53) % 1024) as u32;
            let a = (i % 4) as u32;
            let word = r | (g << 10) | (b << 20) | (a << 30);
            bytes.extend_from_slice(&word.to_ne_bytes());
            f32s.extend_from_slice(&[
                r as f32 / 1023.0,
                g as f32 / 1023.0,
                b as f32 / 1023.0,
                a as f32 / 3.0,
            ]);
        }
        (bytes, f32s)
    }

    fn make_rgb565_row(n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut bytes = Vec::with_capacity(n * 2);
        let mut f32s = Vec::with_capacity(n * 3);
        for i in 0..n {
            let r = ((i * 7 + 3) % 32) as u16;
            let g = ((i * 13 + 5) % 64) as u16;
            let b = ((i * 11 + 1) % 32) as u16;
            let word = (r << 11) | (g << 5) | b;
            bytes.extend_from_slice(&word.to_ne_bytes());
            f32s.extend_from_slice(&[r as f32 / 31.0, g as f32 / 63.0, b as f32 / 31.0]);
        }
        (bytes, f32s)
    }

    #[test]
    fn gap4_lcms_supports_rgb10a2_rgb565_and_packed_formats_with_icc_and_matches_f32_reference() {
        let p3_icc: Arc<[u8]> = Arc::from(icc_profiles::DISPLAY_P3_V4);
        let clut_icc: Arc<[u8]> = Arc::from(synthetic_rgb_clut_icc());
        let profiles: &[(&str, Arc<[u8]>)] = &[
            ("DisplayP3_MatShaper", p3_icc.clone()),
            ("SyntheticRGB_CLUT", clut_icc.clone()),
        ];

        let policy_opt = ConvertPolicy::permissive()
            .with_cms(Arc::new(Lcms))
            .with_icc_substitution(false);
        let policy_unopt = ConvertPolicy::permissive()
            .with_cms(Arc::new(LcmsUnoptimized))
            .with_icc_substitution(false);

        let width = 130usize; // > 2 * CHUNK_PX (64) to exercise chunk loop & remainder
        let (rgb10a2_bytes, rgb10a2_f32) = make_rgb10a2_row(width);
        let (rgb565_bytes, rgb565_f32) = make_rgb565_row(width);

        for (pname, icc_arc) in profiles {
            let icc_rgba_cs = ColorSpace::icc(
                icc_arc.clone(),
                3,
                AlphaMode::Straight,
                RenderingIntent::RelativeColorimetric,
            );
            let icc_rgb_cs = ColorSpace::icc(
                icc_arc.clone(),
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            );

            let src_10a2 = PixelFormat::new(SampleLayout::RGB10A2, icc_rgba_cs.clone()).unwrap();
            let src_f32a = PixelFormat::new(SampleLayout::RGBAF32, icc_rgba_cs.clone()).unwrap();
            let src_565 = PixelFormat::new(SampleLayout::RGB565, icc_rgb_cs.clone()).unwrap();
            let src_f32 = PixelFormat::new(SampleLayout::RGBF32, icc_rgb_cs.clone()).unwrap();

            for dst_layout in [
                SampleLayout::RGBA8,
                SampleLayout::BGRA8,
                SampleLayout::RGBA16,
                SampleLayout::RGBAF16,
                SampleLayout::RGBAF32,
                SampleLayout::RGB10A2,
                SampleLayout::RGB565,
            ] {
                let dst_alpha = if dst_layout.order().has_alpha_slot() {
                    AlphaMode::Straight
                } else {
                    AlphaMode::None
                };
                let dst_srgb = PixelFormat::new(
                    dst_layout,
                    ColorSpace::rgb(
                        Primaries::Bt709,
                        Transfer::Srgb,
                        SignalRange::Full,
                        dst_alpha,
                        None,
                    ),
                )
                .unwrap();
                assert!(
                    Lcms.supports_formats(&src_10a2, &dst_srgb),
                    "{pname} -> {dst_layout:?}"
                );
                assert!(LcmsUnoptimized.supports_formats(&src_10a2, &dst_srgb));
                assert!(Lcms.supports_formats(&src_565, &dst_srgb));

                // Direct vs StagedF32 equivalence: RGB10A2 -> dst must match RGBAF32 -> dst
                // bit-for-bit on all Direct destinations!
                if dst_layout.packing().is_full() {
                    for (bname, pol) in [("Lcms", &policy_opt), ("LcmsUnopt", &policy_unopt)] {
                        let plan_packed = RowPlan::build(&src_10a2, &dst_srgb, pol, None).unwrap();
                        let plan_ref = RowPlan::build(&src_f32a, &dst_srgb, pol, None).unwrap();
                        let mut out_packed = vec![0u8; width * dst_layout.bytes_per_pixel()];
                        let mut out_ref = vec![0u8; width * dst_layout.bytes_per_pixel()];
                        plan_packed
                            .convert_row(&rgb10a2_bytes, &mut out_packed, width as u32)
                            .unwrap();
                        plan_ref
                            .convert_row(
                                bytemuck::cast_slice(&rgb10a2_f32),
                                &mut out_ref,
                                width as u32,
                            )
                            .unwrap();
                        assert_eq!(
                            out_packed, out_ref,
                            "{bname} {pname} RGB10A2 -> {dst_layout:?} diverged from RGBAF32 ref"
                        );

                        // Also RGB565 -> dst matches RGBF32 -> dst bit-for-bit!
                        let plan_565 = RowPlan::build(&src_565, &dst_srgb, pol, None).unwrap();
                        let plan_565_ref = RowPlan::build(&src_f32, &dst_srgb, pol, None).unwrap();
                        let mut out_565 = vec![0u8; width * dst_layout.bytes_per_pixel()];
                        let mut out_565_ref = vec![0u8; width * dst_layout.bytes_per_pixel()];
                        plan_565
                            .convert_row(&rgb565_bytes, &mut out_565, width as u32)
                            .unwrap();
                        plan_565_ref
                            .convert_row(
                                bytemuck::cast_slice(&rgb565_f32),
                                &mut out_565_ref,
                                width as u32,
                            )
                            .unwrap();
                        assert_eq!(
                            out_565, out_565_ref,
                            "{bname} {pname} RGB565 -> {dst_layout:?} diverged from RGBF32 ref"
                        );
                    }
                }
            }

            // Explicit alpha preservation check across all 4 values of 2-bit alpha (0, 1, 2, 3)
            // for BOTH matrix-shaper AND CLUT profiles across U8, U16, F16, F32, RGB10A2!
            let dst_rgba8 = PixelFormat::new(SampleLayout::RGBA8, ColorSpace::SRGB_ALPHA).unwrap();
            let dst_rgba16 =
                PixelFormat::new(SampleLayout::RGBA16, ColorSpace::SRGB_ALPHA).unwrap();
            let dst_rgbaf16 =
                PixelFormat::new(SampleLayout::RGBAF16, ColorSpace::SRGB_ALPHA).unwrap();
            let dst_rgbaf32 =
                PixelFormat::new(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA).unwrap();
            let dst_10a2 = PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap();

            // RGB10A2 -> RGBA8: alpha [0, 1, 2, 3] -> [0, 85, 170, 255]
            let p8 = RowPlan::build(&src_10a2, &dst_rgba8, &policy_opt, None).unwrap();
            let mut o8 = vec![0u8; width * 4];
            p8.convert_row(&rgb10a2_bytes, &mut o8, width as u32)
                .unwrap();
            for i in 0..width {
                let want_a = [0u8, 85, 170, 255][i % 4];
                assert_eq!(
                    o8[i * 4 + 3],
                    want_a,
                    "{pname} RGB10A2 -> RGBA8 px {i} alpha got {} want {want_a}",
                    o8[i * 4 + 3]
                );
            }

            // RGB10A2 -> RGBA16: alpha [0, 1, 2, 3] -> [0, 21845, 43690, 65535]
            let p16 = RowPlan::build(&src_10a2, &dst_rgba16, &policy_opt, None).unwrap();
            let mut o16 = vec![0u8; width * 8];
            p16.convert_row(&rgb10a2_bytes, &mut o16, width as u32)
                .unwrap();
            for i in 0..width {
                let got_a = u16::from_ne_bytes([o16[i * 8 + 6], o16[i * 8 + 7]]);
                let want_a = [0u16, 21845, 43690, 65535][i % 4];
                assert!(
                    got_a.abs_diff(want_a) <= 1,
                    "{pname} RGB10A2 -> RGBA16 px {i} alpha got {got_a} want {want_a}"
                );
            }

            // RGB10A2 -> RGBAF16: alpha preserved
            let pf16 = RowPlan::build(&src_10a2, &dst_rgbaf16, &policy_opt, None).unwrap();
            let mut of16 = vec![0u8; width * 8];
            pf16.convert_row(&rgb10a2_bytes, &mut of16, width as u32)
                .unwrap();
            for i in 0..width {
                let got_bits = u16::from_ne_bytes([of16[i * 8 + 6], of16[i * 8 + 7]]);
                let want_bits: u16 = match i % 4 {
                    0 => 0x0000, // 0.0
                    1 => 0x3555, // ~1/3
                    2 => 0x3955, // ~2/3
                    _ => 0x3C00, // 1.0
                };
                assert!(
                    got_bits.abs_diff(want_bits) <= 1,
                    "{pname} RGB10A2 -> RGBAF16 px {i} alpha bits got 0x{got_bits:04x} want 0x{want_bits:04x}"
                );
            }

            // RGB10A2 -> RGBAF32: exact float alpha
            let pf = RowPlan::build(&src_10a2, &dst_rgbaf32, &policy_opt, None).unwrap();
            let mut of = vec![0.0f32; width * 4];
            pf.convert_row(
                &rgb10a2_bytes,
                bytemuck::cast_slice_mut(&mut of),
                width as u32,
            )
            .unwrap();
            for i in 0..width {
                let want_a = (i % 4) as f32 / 3.0;
                assert!(
                    (of[i * 4 + 3] - want_a).abs() <= 1e-6,
                    "{pname} RGB10A2 -> RGBAF32 px {i} alpha got {} want {want_a}",
                    of[i * 4 + 3]
                );
            }

            // RGB10A2 -> RGB10A2 (both sides staged!): exact 2-bit alpha preserved
            let p10 = RowPlan::build(&src_10a2, &dst_10a2, &policy_opt, None).unwrap();
            let mut o10 = vec![0u8; width * 4];
            p10.convert_row(&rgb10a2_bytes, &mut o10, width as u32)
                .unwrap();
            for i in 0..width {
                let w = u32::from_ne_bytes(o10[i * 4..i * 4 + 4].try_into().unwrap());
                let got_a = w >> 30;
                assert_eq!(
                    got_a,
                    (i % 4) as u32,
                    "{pname} RGB10A2 -> RGB10A2 px {i} alpha got {got_a} want {}",
                    i % 4
                );
            }

            // RGBA8 (Direct) -> RGB10A2 (Staged dst): alpha [0, 85, 170, 255] -> [0, 1, 2, 3]
            let src_rgba8 = PixelFormat::new(SampleLayout::RGBA8, icc_rgba_cs.clone()).unwrap();
            let p8_to_10 = RowPlan::build(&src_rgba8, &dst_10a2, &policy_opt, None).unwrap();
            let mut in_rgba8 = Vec::with_capacity(width * 4);
            for i in 0..width {
                in_rgba8.extend_from_slice(&[
                    ((i * 19) % 256) as u8,
                    ((i * 41) % 256) as u8,
                    ((i * 67) % 256) as u8,
                    [0u8, 85, 170, 255][i % 4],
                ]);
            }
            let mut o_from8 = vec![0u8; width * 4];
            p8_to_10
                .convert_row(&in_rgba8, &mut o_from8, width as u32)
                .unwrap();
            for i in 0..width {
                let w = u32::from_ne_bytes(o_from8[i * 4..i * 4 + 4].try_into().unwrap());
                assert_eq!(
                    w >> 30,
                    (i % 4) as u32,
                    "{pname} RGBA8 -> RGB10A2 px {i} alpha got {} want {}",
                    w >> 30,
                    i % 4
                );
            }

            // RGBA16 (Direct) -> RGB10A2 (Staged dst)
            let src_rgba16 = PixelFormat::new(SampleLayout::RGBA16, icc_rgba_cs.clone()).unwrap();
            let p16_to_10 = RowPlan::build(&src_rgba16, &dst_10a2, &policy_opt, None).unwrap();
            let mut in_rgba16 = Vec::with_capacity(width * 8);
            for i in 0..width {
                for v in [
                    ((i * 257) % 65536) as u16,
                    ((i * 521) % 65536) as u16,
                    ((i * 787) % 65536) as u16,
                    [0u16, 21845, 43690, 65535][i % 4],
                ] {
                    in_rgba16.extend_from_slice(&v.to_ne_bytes());
                }
            }
            let mut o_from16 = vec![0u8; width * 4];
            p16_to_10
                .convert_row(&in_rgba16, &mut o_from16, width as u32)
                .unwrap();
            for i in 0..width {
                let w = u32::from_ne_bytes(o_from16[i * 4..i * 4 + 4].try_into().unwrap());
                assert_eq!(
                    w >> 30,
                    (i % 4) as u32,
                    "{pname} RGBA16 -> RGB10A2 px {i} alpha got {} want {}",
                    w >> 30,
                    i % 4
                );
            }
        }
    }

    #[test]
    fn gap4_lcms_non_full_packing_opaque_alpha_padding_lsb_msb_shifted_cmyk_negotiate_and_zero_alloc()
     {
        let p3_icc: Arc<[u8]> = Arc::from(icc_profiles::DISPLAY_P3_V4);
        let cmyk_icc: Arc<[u8]> = Arc::from(synthetic_cmyk_bidir_icc());
        let policy = ConvertPolicy::permissive()
            .with_cms(Arc::new(Lcms))
            .with_icc_substitution(false);

        // 1. AlphaMode::Opaque junk alpha canonicalization (alpha=0 in RGB10A2 -> 255 in RGBA8,
        //    and RGB565 -> RGB10A2 fills alpha=3).
        let src_10a2_opaque = PixelFormat::new(
            SampleLayout::RGB10A2,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::Opaque,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let dst_rgba8_straight =
            PixelFormat::new(SampleLayout::RGBA8, ColorSpace::SRGB_ALPHA).unwrap();
        let plan_op = RowPlan::build(&src_10a2_opaque, &dst_rgba8_straight, &policy, None).unwrap();
        let junk_word: u32 = 512 | (256 << 10) | (768 << 20); // alpha bits = 0 (junk)
        let mut out4 = [0u8; 4];
        plan_op
            .convert_row(&junk_word.to_ne_bytes(), &mut out4, 1)
            .unwrap();
        assert_eq!(
            out4[3], 255,
            "Opaque RGB10A2 junk alpha must canonicalize to 255"
        );

        let src_565 = PixelFormat::new(
            SampleLayout::RGB565,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let dst_10a2_straight =
            PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap();
        let plan_565_10 = RowPlan::build(&src_565, &dst_10a2_straight, &policy, None).unwrap();
        let px565: u16 = (20 << 11) | (40 << 5) | 10;
        let mut out_10 = [0u8; 4];
        plan_565_10
            .convert_row(&px565.to_ne_bytes(), &mut out_10, 1)
            .unwrap();
        assert_eq!(
            u32::from_ne_bytes(out_10) >> 30,
            3,
            "RGB565 -> RGB10A2 must fill opaque 2-bit alpha = 3"
        );

        // 2. BGR10A2 (custom Bitfields), RGB10X2 (padding), U10_LSB, P010, U12_LSB, Shifted,
        //    GrayAlpha10, CMYK12, CMYK12 Inverted.
        let bgr10a2 = SampleLayout::new(SampleType::U32, ChannelOrder::Bgra)
            .try_with_packing(BitPacking::RGB10A2)
            .unwrap();
        let rgb10x2 = SampleLayout::new(SampleType::U32, ChannelOrder::Rgbx)
            .try_with_packing(BitPacking::RGB10A2)
            .unwrap();
        let u12_rgb = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::U12_LSB)
            .unwrap();
        let shifted_rgb = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::shifted(10, 2).unwrap())
            .unwrap();
        let p010_rgb = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::P010)
            .unwrap();

        // RGB10X2 destination writes canonical padding bits (3) into X slot.
        let dst_10x2 = PixelFormat::new(
            rgb10x2,
            ColorSpace::rgb(
                Primaries::Bt709,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::Undefined,
                None,
            ),
        )
        .unwrap();
        let plan_x = RowPlan::build(&src_565, &dst_10x2, &policy, None).unwrap();
        let mut out_x = [0u8; 4];
        plan_x
            .convert_row(&px565.to_ne_bytes(), &mut out_x, 1)
            .unwrap();
        assert_eq!(u32::from_ne_bytes(out_x) >> 30, 3);

        // Round-trip DisplayP3 ICC through U12_LSB, Shifted(10,2), P010.
        let icc_rgb_cs = ColorSpace::icc(
            p3_icc.clone(),
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        );
        for layout in [u12_rgb, shifted_rgb, p010_rgb] {
            let fmt = PixelFormat::new(layout, icc_rgb_cs.clone()).unwrap();
            let mid = PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap();
            let fwd = RowPlan::build(&fmt, &mid, &policy, None).unwrap();
            let inv = RowPlan::build(&mid, &fmt, &policy, None).unwrap();
            let max_c = layout.packing().max_code(SampleType::U16, 0);
            let test_codes = [
                [0u32, 0, 0],
                [max_c / 4, max_c / 2, (3 * max_c) / 4],
                [max_c, max_c, max_c],
            ];
            let mut src_b = vec![0u8; test_codes.len() * 6];
            for (i, rgb) in test_codes.iter().enumerate() {
                for (c, &code) in rgb.iter().enumerate() {
                    let p = layout.packing().pack_code(SampleType::U16, c, code) as u16;
                    src_b[i * 6 + c * 2..i * 6 + c * 2 + 2].copy_from_slice(&p.to_ne_bytes());
                }
            }
            let mut mid_f = vec![0.0f32; test_codes.len() * 3];
            let mut rt_b = vec![0u8; src_b.len()];
            fwd.convert_row(&src_b, bytemuck::cast_slice_mut(&mut mid_f), 3)
                .unwrap();
            inv.convert_row(bytemuck::cast_slice(&mid_f), &mut rt_b, 3)
                .unwrap();
            for (i, rgb) in test_codes.iter().enumerate() {
                for (c, &want) in rgb.iter().enumerate() {
                    let w = u16::from_ne_bytes([rt_b[i * 6 + c * 2], rt_b[i * 6 + c * 2 + 1]]);
                    let got = layout
                        .packing()
                        .extract_code(SampleType::U16, c, u32::from(w));
                    assert!(
                        got.abs_diff(want) <= 1,
                        "{layout:?} px {i} ch {c}: got {got} want {want}"
                    );
                }
            }
        }

        // BGR10A2 swaps B and R properly vs RGB10A2.
        let src_bgr10a2 = PixelFormat::new(
            bgr10a2,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::Straight,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let src_rgb10a2 = PixelFormat::new(
            SampleLayout::RGB10A2,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::Straight,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let mut out_r = [0u8; 4];
        let mut out_b = [0u8; 4];
        let w_rgb: u32 = 800 | (400 << 10) | (100 << 20) | (2 << 30);
        let w_bgr: u32 = 100 | (400 << 10) | (800 << 20) | (2 << 30);
        RowPlan::build(&src_rgb10a2, &dst_rgba8_straight, &policy, None)
            .unwrap()
            .convert_row(&w_rgb.to_ne_bytes(), &mut out_r, 1)
            .unwrap();
        RowPlan::build(&src_bgr10a2, &dst_rgba8_straight, &policy, None)
            .unwrap()
            .convert_row(&w_bgr.to_ne_bytes(), &mut out_b, 1)
            .unwrap();
        assert_eq!(out_r, out_b, "BGR10A2 channel swap must match RGB10A2");

        // GrayAlpha10 with explicit sRGB Gray ICC preserves gray + alpha accurately.
        let SynthesizedIcc::Profile(gray_icc) = SynthesizedIcc::for_gray_cicp_explicit(Cicp::SRGB)
        else {
            panic!("explicit sRGB Gray ICC missing");
        };
        let graya10 = SampleLayout::new(SampleType::U16, ChannelOrder::GrayAlpha)
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap();
        let src_ga10 = PixelFormat::new(
            graya10,
            ColorSpace::icc(
                Arc::from(gray_icc.as_ref()),
                1,
                AlphaMode::Straight,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let dst_gaf32 = PixelFormat::new(
            SampleLayout::GRAYAF32,
            ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::Straight, None),
        )
        .unwrap();
        let plan_ga = RowPlan::build(&src_ga10, &dst_gaf32, &policy, None).unwrap();
        let ga_in: [u16; 4] = [0, 0, 512, 768];
        let mut ga_out = [0.0f32; 4];
        plan_ga
            .convert_row(
                bytemuck::cast_slice(&ga_in),
                bytemuck::cast_slice_mut(&mut ga_out),
                2,
            )
            .unwrap();
        assert!((ga_out[2] - 512.0 / 1023.0).abs() <= 1e-4);
        assert!((ga_out[3] - 768.0 / 1023.0).abs() <= 1e-6);

        // CMYK 12-bit LSB (normal and inverted) matches identically!
        let cmyk12 = SampleLayout::new(SampleType::U16, ChannelOrder::Cmyk)
            .try_with_packing(BitPacking::U12_LSB)
            .unwrap();
        let cmyk12_inv = SampleLayout::new(SampleType::U16, ChannelOrder::CmykInverted)
            .try_with_packing(BitPacking::U12_LSB)
            .unwrap();
        let src_c12 = PixelFormat::new(
            cmyk12,
            ColorSpace::cmyk(false, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let src_c12_inv = PixelFormat::new(
            cmyk12_inv,
            ColorSpace::cmyk(true, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let dst_rgb8 = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB).unwrap();
        let p_c12 = RowPlan::build(&src_c12, &dst_rgb8, &policy, None).unwrap();
        let p_c12i = RowPlan::build(&src_c12_inv, &dst_rgb8, &policy, None).unwrap();
        let normal_in: [u16; 4] = [500, 1200, 2800, 300];
        let inv_in: [u16; 4] = normal_in.map(|v| 4095 - v);
        let mut out_norm = [0u8; 3];
        let mut out_inv = [0u8; 3];
        p_c12
            .convert_row(bytemuck::cast_slice(&normal_in), &mut out_norm, 1)
            .unwrap();
        p_c12i
            .convert_row(bytemuck::cast_slice(&inv_in), &mut out_inv, 1)
            .unwrap();
        assert_eq!(
            out_norm, out_inv,
            "CMYK12 normal vs inverted must match bit-exact"
        );

        // Premultiplied alpha on RGB10A2 + ICC remains refused.
        let src_premul = PixelFormat::new(
            SampleLayout::RGB10A2,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::Premultiplied,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        assert!(!Lcms.supports_formats(&src_premul, &dst_rgba8_straight));

        // Negotiate accepts RGB10A2 + ICC -> RGB8 / RGB10A2 with Lcms (previously returned None
        // because Lcms::supports_formats rejected non-full packing), choosing RGB10A2 to keep alpha!
        let neg_res = Negotiate::select(
            &src_rgb10a2,
            &[dst_rgb8.clone(), dst_10a2_straight.clone()],
            &policy,
        )
        .unwrap();
        assert_eq!(neg_res.format(), &dst_10a2_straight);

        // Zero heap allocation per row across widths 1, 63, 64, 65, 130 (partial + multi-chunk).
        let plan_z = RowPlan::build(&src_rgb10a2, &dst_10a2_straight, &policy, None).unwrap();
        let (in_130, _) = make_rgb10a2_row(130);
        let mut out_130 = vec![0u8; 130 * 4];
        for &w in &[1usize, 63, 64, 65, 130] {
            let allocs = allocation_counter::measure(|| {
                plan_z
                    .convert_row(&in_130[..w * 4], &mut out_130[..w * 4], w as u32)
                    .unwrap();
            });
            assert_eq!(
                allocs.count_total, 0,
                "Lcms staged row width={w} allocated {} times",
                allocs.count_total
            );
        }

        // Streaming-vs-one-shot 0-bit parity on strided RGB10A2 ICC image!
        let (img_w, img_h) = (75u32, 17u32);
        let align_u32 = RowAlign::from_bytes(64, SampleType::U32).unwrap();
        let align_u8 = RowAlign::from_bytes(64, SampleType::U8).unwrap();
        let mut src_buf =
            PixelBuf::new_raw_zeroed_aligned(img_w, img_h, src_rgb10a2.clone(), align_u32).unwrap();
        {
            let mut vm = src_buf.as_view_mut();
            for y in 0..img_h {
                let (row_b, _) = make_rgb10a2_row(img_w as usize);
                vm.row_mut(y).copy_from_slice(&row_b);
            }
        }
        let one_shot = src_buf
            .as_view()
            .convert_to(&dst_rgba8_straight, &policy)
            .unwrap();
        let pplan = PixelPlan::build(
            &src_rgb10a2,
            &dst_rgba8_straight,
            &policy,
            PeakSource::Measured,
        )
        .unwrap();
        for strip_h in [1u32, 3, 7, 16] {
            let mut streamed = PixelBuf::new_raw_zeroed_aligned(
                img_w,
                img_h,
                dst_rgba8_straight.clone(),
                align_u8,
            )
            .unwrap();
            let mut y = 0;
            while y < img_h {
                let take = strip_h.min(img_h - y);
                let sv = src_buf.sub_rows(y, take).unwrap();
                let mut dv = streamed.sub_rows_mut(y, take).unwrap();
                pplan.execute_into(&sv, &mut dv).unwrap();
                y += take;
            }
            for ry in 0..img_h {
                assert_eq!(
                    streamed.as_view().row(ry),
                    one_shot.as_view().row(ry),
                    "Lcms RGB10A2 ICC strip_h={strip_h} row {ry} mismatch"
                );
            }
        }
    }

    /// Build a bidirectional CMYK ICC profile with both `A2B0` (CMYK->Lab) and `B2A0` (Lab->CMYK).
    fn synthetic_cmyk_bidir_icc() -> Vec<u8> {
        const GRID_A2B: u32 = 5;
        const GRID_B2A: u32 = 5;
        let make_a2b = || -> Vec<u8> {
            let mut lut = Vec::new();
            lut.extend_from_slice(b"mft2");
            lut.extend_from_slice(&[0; 4]);
            lut.extend_from_slice(&[4, 3, GRID_A2B as u8, 0]);
            for r in 0..3 {
                for c in 0..3 {
                    let one: i32 = if r == c { 0x10000 } else { 0 };
                    lut.extend_from_slice(&one.to_be_bytes());
                }
            }
            lut.extend_from_slice(&2u16.to_be_bytes());
            lut.extend_from_slice(&2u16.to_be_bytes());
            for _ in 0..4 {
                for v in [0u16, 0xFFFF] {
                    lut.extend_from_slice(&v.to_be_bytes());
                }
            }
            for node in 0..GRID_A2B.pow(4) {
                let ink =
                    |p: u32| f64::from(node / GRID_A2B.pow(p) % GRID_A2B) / f64::from(GRID_A2B - 1);
                let (c, m, y, k) = (ink(3), ink(2), ink(1), ink(0));
                let lit = 1.0 - k;
                let l = 100.0 * lit * (1.0 - 0.3 * c - 0.4 * m - 0.1 * y);
                let a = 60.0 * lit * (m - c);
                let b = 70.0 * lit * (y - 0.5 * (c + m));
                for v in [l * 652.8, (a + 128.0) * 256.0, (b + 128.0) * 256.0] {
                    lut.extend_from_slice(&(v.round().clamp(0.0, 65535.0) as u16).to_be_bytes());
                }
            }
            for _ in 0..3 {
                for v in [0u16, 0xFFFF] {
                    lut.extend_from_slice(&v.to_be_bytes());
                }
            }
            lut
        };
        let make_b2a = || -> Vec<u8> {
            let mut lut = Vec::new();
            lut.extend_from_slice(b"mft2");
            lut.extend_from_slice(&[0; 4]);
            lut.extend_from_slice(&[3, 4, GRID_B2A as u8, 0]);
            for r in 0..3 {
                for c in 0..3 {
                    let one: i32 = if r == c { 0x10000 } else { 0 };
                    lut.extend_from_slice(&one.to_be_bytes());
                }
            }
            lut.extend_from_slice(&2u16.to_be_bytes());
            lut.extend_from_slice(&2u16.to_be_bytes());
            for _ in 0..3 {
                for v in [0u16, 0xFFFF] {
                    lut.extend_from_slice(&v.to_be_bytes());
                }
            }
            for node in 0..GRID_B2A.pow(3) {
                let ch =
                    |p: u32| f64::from(node / GRID_B2A.pow(p) % GRID_B2A) / f64::from(GRID_B2A - 1);
                let (l, a, b) = (ch(2), ch(1) - 0.5, ch(0) - 0.5);
                let k = (1.0 - l).clamp(0.0, 1.0);
                let c = (0.5 - a).clamp(0.0, 1.0) * (1.0 - k);
                let m = (0.5 + a).clamp(0.0, 1.0) * (1.0 - k);
                let y = (0.5 + b).clamp(0.0, 1.0) * (1.0 - k);
                for v in [c, m, y, k] {
                    lut.extend_from_slice(&((v * 65535.0).round() as u16).to_be_bytes());
                }
            }
            for _ in 0..4 {
                for v in [0u16, 0xFFFF] {
                    lut.extend_from_slice(&v.to_be_bytes());
                }
            }
            lut
        };
        let a2b = make_a2b();
        let b2a = make_b2a();
        let a2b_off = 128 + 4 + 2 * 12;
        let a2b_pad = (a2b.len() + 3) & !3;
        let b2a_off = a2b_off + a2b_pad;
        let b2a_pad = (b2a.len() + 3) & !3;
        let size = b2a_off + b2a_pad;
        let mut icc = vec![0u8; 128];
        icc[0..4].copy_from_slice(&(size as u32).to_be_bytes());
        icc[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
        icc[12..16].copy_from_slice(b"prtr");
        icc[16..20].copy_from_slice(b"CMYK");
        icc[20..24].copy_from_slice(b"Lab ");
        icc[36..40].copy_from_slice(b"acsp");
        for (i, v) in [0x0000_F6D6u32, 0x0001_0000, 0x0000_D32D]
            .iter()
            .enumerate()
        {
            icc[68 + i * 4..72 + i * 4].copy_from_slice(&v.to_be_bytes());
        }
        icc.extend_from_slice(&2u32.to_be_bytes());
        icc.extend_from_slice(b"A2B0");
        icc.extend_from_slice(&(a2b_off as u32).to_be_bytes());
        icc.extend_from_slice(&(a2b.len() as u32).to_be_bytes());
        icc.extend_from_slice(b"B2A0");
        icc.extend_from_slice(&(b2a_off as u32).to_be_bytes());
        icc.extend_from_slice(&(b2a.len() as u32).to_be_bytes());
        icc.extend_from_slice(&a2b);
        icc.resize(b2a_off, 0);
        icc.extend_from_slice(&b2a);
        icc.resize(size, 0);
        icc
    }

    #[test]
    fn gap4_lcms_staged_all_orders_u8_bitwidths_and_bidir_cmyk_modes() {
        let p3_icc: Arc<[u8]> = Arc::from(icc_profiles::DISPLAY_P3_V4);
        let SynthesizedIcc::Profile(gray_icc) = SynthesizedIcc::for_gray_cicp_explicit(Cicp::SRGB)
        else {
            panic!("explicit sRGB Gray ICC missing");
        };
        let cmyk_icc: Arc<[u8]> = Arc::from(synthetic_cmyk_bidir_icc());
        let policy = ConvertPolicy::permissive()
            .with_cms(Arc::new(Lcms))
            .with_icc_substitution(false);

        // 1. SampleType::U8 non-full (6-bit LSB) src & dst round-trip
        let rgb_u6 = SampleLayout::new(SampleType::U8, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::lsb(6).unwrap())
            .unwrap();
        let src_u6 = PixelFormat::new(
            rgb_u6,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let dst_u6 = PixelFormat::new(rgb_u6, ColorSpace::SRGB).unwrap();
        let p_u6 = RowPlan::build(&src_u6, &dst_u6, &policy, None).unwrap();
        let mut out_u6 = [0u8; 6];
        p_u6.convert_row(&[0, 0, 0, 63, 63, 63], &mut out_u6, 2)
            .unwrap();
        assert_eq!(out_u6, [0, 0, 0, 63, 63, 63]);

        // 2. Gray10 (src & dst) and GrayAlpha10 (dst Straight & Opaque)
        let gray10 = SampleLayout::new(SampleType::U16, ChannelOrder::Gray)
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap();
        let graya10 = SampleLayout::new(SampleType::U16, ChannelOrder::GrayAlpha)
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap();
        let gray_icc_cs = ColorSpace::icc(
            Arc::from(gray_icc.as_ref()),
            1,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        );
        let src_g10 = PixelFormat::new(gray10, gray_icc_cs.clone()).unwrap();
        let dst_g10 = PixelFormat::new(
            gray10,
            ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::None, None),
        )
        .unwrap();
        let p_g10 = RowPlan::build(&src_g10, &dst_g10, &policy, None).unwrap();
        let mut g10_out = [0u16; 3];
        p_g10
            .convert_row(
                bytemuck::cast_slice(&[0u16, 512, 1023]),
                bytemuck::cast_slice_mut(&mut g10_out),
                3,
            )
            .unwrap();
        assert_eq!(g10_out[0], 0);
        assert!(g10_out[1].abs_diff(512) <= 1);
        assert_eq!(g10_out[2], 1023);

        // Gray10 (no alpha) -> GrayAlpha10 (fills opaque alpha = 1023)
        let dst_ga10 = PixelFormat::new(
            graya10,
            ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::Straight, None),
        )
        .unwrap();
        let mut ga10_fill = [0u16; 2];
        RowPlan::build(&src_g10, &dst_ga10, &policy, None)
            .unwrap()
            .convert_row(
                bytemuck::cast_slice(&[512u16]),
                bytemuck::cast_slice_mut(&mut ga10_fill),
                1,
            )
            .unwrap();
        assert!(ga10_fill[0].abs_diff(512) <= 1);
        assert_eq!(ga10_fill[1], 1023);

        // GrayAlphaF32 (Straight) -> GrayAlpha10 (preserves alpha)
        let src_gaf32 = PixelFormat::new(
            SampleLayout::GRAYAF32,
            ColorSpace::icc(
                Arc::from(gray_icc.as_ref()),
                1,
                AlphaMode::Straight,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let mut ga10_pres = [0u16; 2];
        RowPlan::build(&src_gaf32, &dst_ga10, &policy, None)
            .unwrap()
            .convert_row(
                bytemuck::cast_slice(&[0.5f32, 0.25]),
                bytemuck::cast_slice_mut(&mut ga10_pres),
                1,
            )
            .unwrap();
        assert!(ga10_pres[1].abs_diff(256) <= 1);

        // 3. BGR10 (src & dst) and BGR10A2 (dst Straight & Opaque)
        let bgr10 = SampleLayout::new(SampleType::U16, ChannelOrder::Bgr)
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap();
        let bgr10a2 = SampleLayout::new(SampleType::U32, ChannelOrder::Bgra)
            .try_with_packing(BitPacking::RGB10A2)
            .unwrap();
        let src_bgr10 = PixelFormat::new(
            bgr10,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let dst_bgr10 = PixelFormat::new(bgr10, ColorSpace::SRGB).unwrap();
        let mut bgr_out = [0u16; 3];
        RowPlan::build(&src_bgr10, &dst_bgr10, &policy, None)
            .unwrap()
            .convert_row(
                bytemuck::cast_slice(&[200u16, 500, 900]),
                bytemuck::cast_slice_mut(&mut bgr_out),
                1,
            )
            .unwrap();
        // Red (slot 2 in BGR) stays largest.
        assert!(bgr_out[2] > bgr_out[1] && bgr_out[1] > bgr_out[0]);

        let dst_bgr10a2_s = PixelFormat::new(bgr10a2, ColorSpace::SRGB_ALPHA).unwrap();
        let src_rgba8_p3 = PixelFormat::new(
            SampleLayout::RGBA8,
            ColorSpace::icc(
                p3_icc.clone(),
                3,
                AlphaMode::Straight,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let mut bgr10a2_out = [0u8; 4];
        RowPlan::build(&src_rgba8_p3, &dst_bgr10a2_s, &policy, None)
            .unwrap()
            .convert_row(&[220, 120, 40, 170], &mut bgr10a2_out, 1)
            .unwrap();
        let w = u32::from_ne_bytes(bgr10a2_out);
        assert_eq!(w >> 30, 2, "BGR10A2 straight alpha 170 -> 2");
        assert!(((w >> 20) & 0x3FF) > (w & 0x3FF), "BGR10A2 R slot > B slot");

        // BGR10A2 with fill_opaque_alpha (from RGB565 without alpha)
        let src_565 = PixelFormat::new(
            SampleLayout::RGB565,
            ColorSpace::icc(
                p3_icc,
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let mut bgr10a2_op = [0u8; 4];
        RowPlan::build(&src_565, &dst_bgr10a2_s, &policy, None)
            .unwrap()
            .convert_row(
                &((28u16 << 11) | (32 << 5) | 4).to_ne_bytes(),
                &mut bgr10a2_op,
                1,
            )
            .unwrap();
        assert_eq!(u32::from_ne_bytes(bgr10a2_op) >> 30, 3);

        // 4. Bidirectional CMYK (Direct U8/U8_INV/F32/F32_INV <-> StagedF32 RGB10A2 & CMYK12/CMYK12_INV)
        let dst_rgb10a2 = PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap();
        let src_rgb10a2 = PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap();
        let cmyk8 = PixelFormat::new(
            SampleLayout::CMYK8,
            ColorSpace::cmyk(false, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let cmyk8_inv = PixelFormat::new(
            SampleLayout::new(SampleType::U8, ChannelOrder::CmykInverted),
            ColorSpace::cmyk(true, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let cmykf = PixelFormat::new(
            SampleLayout::CMYKF32,
            ColorSpace::cmyk(false, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let cmykf_inv = PixelFormat::new(
            SampleLayout::new(SampleType::F32, ChannelOrder::CmykInverted),
            ColorSpace::cmyk(true, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let cmyk12 = PixelFormat::new(
            SampleLayout::new(SampleType::U16, ChannelOrder::Cmyk)
                .try_with_packing(BitPacking::U12_LSB)
                .unwrap(),
            ColorSpace::cmyk(false, AlphaMode::None, Some(cmyk_icc.clone())),
        )
        .unwrap();
        let cmyk12_inv = PixelFormat::new(
            SampleLayout::new(SampleType::U16, ChannelOrder::CmykInverted)
                .try_with_packing(BitPacking::U12_LSB)
                .unwrap(),
            ColorSpace::cmyk(true, AlphaMode::None, Some(cmyk_icc)),
        )
        .unwrap();

        // Direct CMYK8/CMYK8_INV/CMYKF32/CMYKF32_INV -> StagedF32 RGB10A2
        let mut o_c8 = [0u8; 4];
        let mut o_c8i = [0u8; 4];
        let mut o_cf = [0u8; 4];
        let mut o_cfi = [0u8; 4];
        RowPlan::build(&cmyk8, &dst_rgb10a2, &policy, None)
            .unwrap()
            .convert_row(&[51, 102, 153, 25], &mut o_c8, 1)
            .unwrap();
        RowPlan::build(&cmyk8_inv, &dst_rgb10a2, &policy, None)
            .unwrap()
            .convert_row(&[204, 153, 102, 230], &mut o_c8i, 1)
            .unwrap();
        assert_eq!(
            o_c8, o_c8i,
            "Direct CMYK8 vs Inverted -> RGB10A2 must match"
        );
        assert_eq!(u32::from_ne_bytes(o_c8) >> 30, 3);

        let cf_in = [0.2f32, 0.4, 0.6, 0.1];
        let cfi_in = cf_in.map(|v| 1.0 - v);
        RowPlan::build(&cmykf, &dst_rgb10a2, &policy, None)
            .unwrap()
            .convert_row(bytemuck::cast_slice(&cf_in), &mut o_cf, 1)
            .unwrap();
        RowPlan::build(&cmykf_inv, &dst_rgb10a2, &policy, None)
            .unwrap()
            .convert_row(bytemuck::cast_slice(&cfi_in), &mut o_cfi, 1)
            .unwrap();
        assert_eq!(
            o_cf, o_cfi,
            "Direct CMYKF32 vs Inverted -> RGB10A2 must match"
        );

        // StagedF32 RGB10A2 -> Direct CMYK8/CMYK8_INV/CMYKF32/CMYKF32_INV & StagedF32 CMYK12/CMYK12_INV
        let rgb_px: u32 = 700 | (450 << 10) | (200 << 20) | (3 << 30);
        let mut d_c8 = [0u8; 4];
        let mut d_c8i = [0u8; 4];
        RowPlan::build(&src_rgb10a2, &cmyk8, &policy, None)
            .unwrap()
            .convert_row(&rgb_px.to_ne_bytes(), &mut d_c8, 1)
            .unwrap();
        RowPlan::build(&src_rgb10a2, &cmyk8_inv, &policy, None)
            .unwrap()
            .convert_row(&rgb_px.to_ne_bytes(), &mut d_c8i, 1)
            .unwrap();
        assert_eq!(d_c8.map(|v| 255 - v), d_c8i);

        let mut d_cf = [0.0f32; 4];
        let mut d_cfi = [0.0f32; 4];
        RowPlan::build(&src_rgb10a2, &cmykf, &policy, None)
            .unwrap()
            .convert_row(
                &rgb_px.to_ne_bytes(),
                bytemuck::cast_slice_mut(&mut d_cf),
                1,
            )
            .unwrap();
        RowPlan::build(&src_rgb10a2, &cmykf_inv, &policy, None)
            .unwrap()
            .convert_row(
                &rgb_px.to_ne_bytes(),
                bytemuck::cast_slice_mut(&mut d_cfi),
                1,
            )
            .unwrap();
        for k in 0..4 {
            assert!((1.0 - d_cf[k] - d_cfi[k]).abs() <= 1e-6);
        }

        let mut d_c12 = [0u16; 4];
        let mut d_c12i = [0u16; 4];
        RowPlan::build(&src_rgb10a2, &cmyk12, &policy, None)
            .unwrap()
            .convert_row(
                &rgb_px.to_ne_bytes(),
                bytemuck::cast_slice_mut(&mut d_c12),
                1,
            )
            .unwrap();
        RowPlan::build(&src_rgb10a2, &cmyk12_inv, &policy, None)
            .unwrap()
            .convert_row(
                &rgb_px.to_ne_bytes(),
                bytemuck::cast_slice_mut(&mut d_c12i),
                1,
            )
            .unwrap();
        for k in 0..4 {
            assert!(d_c12[k].abs_diff(4095 - d_c12i[k]) <= 1);
        }

        // Unsupported non-full ChannelOrder (Generic(3) U10_LSB) is cleanly refused by Lcms.
        let gen10 = SampleLayout::new(SampleType::U16, ChannelOrder::Generic(3))
            .try_with_packing(BitPacking::U10_LSB)
            .unwrap();
        let gen_fmt = PixelFormat::new(gen10, ColorSpace::untagged(3, AlphaMode::None)).unwrap();
        assert!(!Lcms.supports_formats(&gen_fmt, &dst_rgb10a2));
    }
}
