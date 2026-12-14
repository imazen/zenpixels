//! Contract, oracle, parity, and regression tests for `zenpixels-convert` gaps #1–#3:
//! 1. Explicit sRGB RGB & Gray ICC export (`SynthesizedIcc::for_cicp_explicit` /
//!    `for_gray_cicp_explicit`) without changing `NotNeeded` defaults.
//! 2. Packed narrow-range BT.2020 HLG display rendering in `RowPlan`.
//! 3. Non-BT.2020 D65-white RGB HLG display rendering (`DisplayP3`, `Bt709`,
//!    `AdobeRgb`, custom D65) with strict refusal of `Gray`, `Unknown`, `Xyz`,
//!    and non-D65 white-point primaries.
//!
//! Gap #4 (`Lcms` / `LcmsUnoptimized` non-full `BitPacking` + `ColorSpace::Icc`)
//! lives in `lcms_packed_contracts.rs`.

extern crate alloc;

use alloc::borrow::Cow;
#[cfg(any(feature = "cms-lcms", feature = "cms-moxcms"))]
use alloc::sync::Arc;

#[cfg(feature = "hdr-transfers")]
use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
#[cfg(feature = "cms-lcms")]
use zenpixels_convert::Lcms;
#[cfg(any(feature = "cms-lcms", feature = "cms-moxcms"))]
use zenpixels_convert::RenderingIntent;
#[cfg(all(feature = "hdr-transfers", feature = "bt2446a"))]
use zenpixels_convert::formats;
use zenpixels_convert::icc_profiles::{self, SynthesizedIcc};
#[cfg(feature = "hdr-transfers")]
use zenpixels_convert::{
    Accelerators, BitPacking, ChannelOrder, ChromaSiting, ConvertError, ConvertPlan, DiffuseWhite,
    GamutPolicy, HlgMode, HlgRendering, HlgRenderingParams, ImageSignalView, LightLevelMethod,
    MatrixCoefficients, Nits, PixelBuf, PixelConvertExt, PixelPlan, PlanarBuf, PlaneFormat,
    PlaneRole, RangePolicy, RowAlign, SampleType, WhitePoint, measure_content_light_level,
};
#[cfg(any(
    feature = "hdr-transfers",
    feature = "cms-lcms",
    feature = "cms-moxcms"
))]
use zenpixels_convert::{
    AlphaMode, ColorSpace, ConvertPolicy, PixelFormat, Primaries, RowPlan, SampleLayout,
    SignalRange, Transfer,
};
use zenpixels_convert::{Cicp, ColorOrigin, OutputPlan, OutputSignaling, PeakSource};

// ============================================================================
// Gap #1: Explicit sRGB RGB & Gray ICC export
// ============================================================================

#[test]
fn gap1_explicit_srgb_rgb_and_gray_exports_preserve_default_not_needed() {
    // Existing defaults remain byte-identical and unchanged.
    assert_eq!(
        SynthesizedIcc::for_cicp(Cicp::SRGB),
        SynthesizedIcc::NotNeeded
    );
    assert_eq!(
        SynthesizedIcc::for_gray_cicp(Cicp::SRGB),
        SynthesizedIcc::NotNeeded
    );
    assert_eq!(
        icc_profiles::bundled_icc_profile(
            zenpixels_convert::Primaries::Bt709,
            zenpixels_convert::Transfer::Srgb,
        ),
        None
    );

    // OutputPlan signaling for sRGB stays unchanged: Auto omits ICC, CicpAndIcc still errors.
    let srgb_fmt = zenpixels_convert::formats::RGB8_SRGB.clone();
    let auto_plan = OutputPlan::build(
        srgb_fmt.clone(),
        srgb_fmt.clone(),
        &zenpixels_convert::ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::Auto,
    )
    .unwrap();
    let auto_sig = auto_plan
        .resolve_signaling(&ColorOrigin::assumed())
        .unwrap();
    assert_eq!(auto_sig.cicp(), Some(Cicp::SRGB));
    assert_eq!(auto_sig.icc(), None);

    let both_plan = OutputPlan::build(
        srgb_fmt.clone(),
        srgb_fmt,
        &zenpixels_convert::ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::CicpAndIcc,
    );
    let both_err = match both_plan {
        Err(e) => Err(e),
        Ok(p) => p.resolve_signaling(&ColorOrigin::assumed()).map(|_| ()),
    };
    assert!(
        both_err.is_err(),
        "OutputSignaling::CicpAndIcc must remain unchanged on sRGB"
    );

    // Explicit sRGB RGB export works regardless of `icc-db`.
    let SynthesizedIcc::Profile(Cow::Borrowed(rgb)) = SynthesizedIcc::for_cicp_explicit(Cicp::SRGB)
    else {
        panic!("expected borrowed explicit sRGB RGB ICC");
    };
    assert_eq!(&rgb[36..40], b"acsp");
    assert_eq!(&rgb[16..20], b"RGB ");
    assert_eq!(Cicp::from_icc(rgb), Some(Cicp::SRGB));
    assert!(rgb.windows(4).any(|w| w == b"desc"));
    assert!(rgb.windows(4).any(|w| w == b"cprt"));
    assert!(rgb.windows(4).any(|w| w == b"chad"));
    assert!(rgb.windows(4).any(|w| w == b"wtpt"));

    // Explicit sRGB Gray export works for CP=1 and CP=2 (D65 default) regardless of `icc-db`.
    for cp in [1u8, 2] {
        let SynthesizedIcc::Profile(Cow::Borrowed(gray)) =
            SynthesizedIcc::for_gray_cicp_explicit(Cicp::new(cp, 13, 0, true))
        else {
            panic!("expected borrowed explicit sRGB Gray ICC for CP={cp}");
        };
        assert_eq!(&gray[36..40], b"acsp");
        assert_eq!(&gray[16..20], b"GRAY");
        assert!(gray.windows(4).any(|w| w == b"desc"));
        assert!(gray.windows(4).any(|w| w == b"cprt"));
        assert!(gray.windows(4).any(|w| w == b"kTRC"));
    }

    // Unspecified code points, HLG, and XYZ must be refused (never silently relabeled as sRGB).
    for refused in [
        Cicp::new(2, 2, 0, true),
        Cicp::new(2, 13, 0, true),
        Cicp::new(1, 2, 0, true),
        Cicp::new(10, 13, 0, true),
        Cicp::BT2100_HLG_RGB,
    ] {
        assert_eq!(
            SynthesizedIcc::for_cicp_explicit(refused),
            SynthesizedIcc::Unsupported,
            "for_cicp_explicit must refuse {refused:?}"
        );
    }
    for refused_gray in [
        Cicp::new(1, 2, 0, true),
        Cicp::new(2, 2, 0, true),
        Cicp::BT2100_HLG_RGB,
    ] {
        assert_eq!(
            SynthesizedIcc::for_gray_cicp_explicit(refused_gray),
            SynthesizedIcc::Unsupported,
            "for_gray_cicp_explicit must refuse {refused_gray:?}"
        );
    }
}

#[cfg(feature = "cms-lcms")]
#[test]
fn gap1_explicit_srgb_exports_roundtrip_identity_in_lcms() {
    let SynthesizedIcc::Profile(rgb_icc) = SynthesizedIcc::for_cicp_explicit(Cicp::SRGB) else {
        panic!("explicit sRGB RGB ICC missing");
    };
    let SynthesizedIcc::Profile(gray_icc) = SynthesizedIcc::for_gray_cicp_explicit(Cicp::SRGB)
    else {
        panic!("explicit sRGB Gray ICC missing");
    };

    let policy = ConvertPolicy::permissive()
        .with_cms(Arc::new(Lcms))
        .with_icc_substitution(false);

    // 8-bit RGB ramp through ColorSpace::Icc(SRGB_EXPORT) -> RGB8_SRGB is exact 0-LSB.
    let icc_rgb = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::icc(
            Arc::from(rgb_icc.as_ref()),
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let dst_rgb = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB).unwrap();
    let plan = RowPlan::build(&icc_rgb, &dst_rgb, &policy, None).unwrap();
    let mut src = Vec::with_capacity(256 * 3);
    for i in 0..=255u8 {
        src.extend_from_slice(&[i, 255 - i, i.wrapping_mul(37)]);
    }
    let mut dst = vec![0u8; src.len()];
    plan.convert_row(&src, &mut dst, 256).unwrap();
    assert_eq!(
        dst, src,
        "Lcms explicit sRGB RGB ICC -> sRGB8 must be 0-LSB exact"
    );

    // f32 RGB round-trip: sRGB-encoded error <= 3e-4 (1 LSB of ICC s15Fixed16 colorant
    // quantization is ~1.5e-5 linear, amplified by sRGB's 12.92x linear toe slope near 0).
    // Exact black [0, 0, 0] and white [1, 1, 1] are exact within 2e-5.
    let icc_rgbf = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::icc(
            Arc::from(rgb_icc.as_ref()),
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let dst_rgbf = PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap();
    let plan_f = RowPlan::build(&icc_rgbf, &dst_rgbf, &policy, None).unwrap();
    let mut src_f: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    for i in 0..65 {
        let t = i as f32 / 64.0;
        src_f.extend_from_slice(&[t, 1.0 - t, (t * 0.7 + 0.15).min(1.0)]);
    }
    let mut dst_f = vec![0.0f32; src_f.len()];
    plan_f
        .convert_row(
            bytemuck::cast_slice(&src_f),
            bytemuck::cast_slice_mut(&mut dst_f),
            (src_f.len() / 3) as u32,
        )
        .unwrap();
    for c in 0..3 {
        assert!(dst_f[c].abs() <= 2e-5, "black drifted: {:?}", &dst_f[0..3]);
        assert!(
            (dst_f[3 + c] - 1.0).abs() <= 2e-5,
            "white drifted: {:?}",
            &dst_f[3..6]
        );
    }
    for (&s, &d) in src_f.iter().zip(&dst_f) {
        assert!(
            (s - d).abs() <= 3e-4,
            "Lcms explicit sRGB RGBF32 mismatch: src={s} dst={d}"
        );
    }

    // 8-bit Gray ramp through ColorSpace::Icc(SRGB_GRAY_EXPORT) -> GRAY8_SRGB is exact 0-LSB.
    let icc_gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::icc(
            Arc::from(gray_icc.as_ref()),
            1,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let dst_gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::None, None),
    )
    .unwrap();
    let plan_g = RowPlan::build(&icc_gray, &dst_gray, &policy, None).unwrap();
    let src_g: Vec<u8> = (0..=255u8).collect();
    let mut dst_g = vec![0u8; 256];
    plan_g.convert_row(&src_g, &mut dst_g, 256).unwrap();
    assert_eq!(
        dst_g, src_g,
        "Lcms explicit sRGB Gray ICC -> Gray8 must be 0-LSB exact"
    );
}

#[cfg(feature = "cms-moxcms")]
#[test]
fn gap1_explicit_srgb_exports_roundtrip_identity_in_moxcms() {
    use zenpixels_convert::MoxCms;
    let SynthesizedIcc::Profile(rgb_icc) = SynthesizedIcc::for_cicp_explicit(Cicp::SRGB) else {
        panic!("explicit sRGB RGB ICC missing");
    };
    let SynthesizedIcc::Profile(gray_icc) = SynthesizedIcc::for_gray_cicp_explicit(Cicp::SRGB)
    else {
        panic!("explicit sRGB Gray ICC missing");
    };

    let policy = ConvertPolicy::permissive()
        .with_cms(Arc::new(MoxCms))
        .with_icc_substitution(false);

    let icc_rgb = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::icc(
            Arc::from(rgb_icc.as_ref()),
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let dst_rgb = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB).unwrap();
    let plan = RowPlan::build(&icc_rgb, &dst_rgb, &policy, None).unwrap();
    let mut src = Vec::with_capacity(256 * 3);
    for i in 0..=255u8 {
        src.extend_from_slice(&[i, 255 - i, i.wrapping_mul(17)]);
    }
    let mut dst = vec![0u8; src.len()];
    plan.convert_row(&src, &mut dst, 256).unwrap();
    let max_diff = src
        .iter()
        .zip(&dst)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(
        max_diff <= 1,
        "MoxCms explicit sRGB RGB ICC max diff {max_diff}"
    );

    let icc_gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::icc(
            Arc::from(gray_icc.as_ref()),
            1,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let dst_gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::None, None),
    )
    .unwrap();
    let plan_g = RowPlan::build(&icc_gray, &dst_gray, &policy, None).unwrap();
    let src_g: Vec<u8> = (0..=255u8).collect();
    let mut dst_g = vec![0u8; 256];
    plan_g.convert_row(&src_g, &mut dst_g, 256).unwrap();
    let max_g = src_g
        .iter()
        .zip(&dst_g)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(max_g <= 1, "MoxCms explicit sRGB Gray ICC max diff {max_g}");
}

// ============================================================================
// Independent f64 ITU-R BT.2100-3 Table 5 & Table 9 + BT.2390 analytic oracle
// ============================================================================

#[cfg(feature = "hdr-transfers")]
mod bt2100_oracle {
    const HLG_A: f64 = 0.17883277;
    const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
    const BT2020_Y: [f64; 3] = [0.2627, 0.6780, 0.0593];

    fn hlg_c() -> f64 {
        0.5 - HLG_A * (4.0 * HLG_A).ln()
    }

    pub fn oetf_inv(e_prime: f64) -> f64 {
        let c = hlg_c();
        if e_prime.abs() <= 0.5 {
            e_prime * e_prime.abs() / 3.0
        } else {
            e_prime.signum() * (((e_prime.abs() - c) / HLG_A).exp() + HLG_B) / 12.0
        }
    }

    pub fn oetf(e: f64) -> f64 {
        let c = hlg_c();
        if e.abs() <= 1.0 / 12.0 {
            e.signum() * (3.0 * e.abs()).sqrt()
        } else {
            e.signum() * (HLG_A * (12.0 * e.abs() - HLG_B).ln() + c)
        }
    }

    /// ITU-R BT.2100-3 Table 9 narrow-range integer code -> nominal signal `E'`.
    pub fn narrow_code_to_signal(code: u32, bits: u8) -> f64 {
        let shift = u32::from(bits - 8);
        let lo = (16u32 << shift) as f64;
        let span = (219u32 << shift) as f64;
        (f64::from(code) - lo) / span
    }

    /// ITU-R BT.2100-3 Table 5 forward display EOTF in BT.2020.
    /// Returns display linear RGB relative to `white_nits` (`1.0 = white_nits`).
    pub fn hlg_display_bt2020(
        e_prime: [f64; 3],
        peak_nits: f64,
        black_nits: f64,
        gamma: f64,
        white_nits: f64,
        clip: bool,
    ) -> [f64; 3] {
        let beta = (3.0 * (black_nits / peak_nits).powf(1.0 / gamma)).sqrt();
        let e = e_prime.map(|v| {
            let lifted = if clip {
                ((1.0 - beta) * v.min(1.0) + beta).max(0.0)
            } else {
                (1.0 - beta) * v + beta
            };
            oetf_inv(lifted)
        });
        let ys = BT2020_Y[0] * e[0] + BT2020_Y[1] * e[1] + BT2020_Y[2] * e[2];
        let gain = if ys == 0.0 {
            0.0
        } else {
            (peak_nits / white_nits) * ys.abs().powf(gamma - 1.0)
        };
        [e[0] * gain, e[1] * gain, e[2] * gain]
    }

    /// Commutation reference for non-BT.2020 D65 primaries `P`:
    /// `OETF^-1(E'_P) -> M_{P -> BT2020} -> BT.2100_OOTF([0.2627, 0.6780, 0.0593])`.
    /// Returns BT.2020 display linear RGB relative to `white_nits`.
    pub fn hlg_display_via_bt2020_matrix(
        e_prime_p: [f64; 3],
        m_p_to_2020: [[f64; 3]; 3],
        peak_nits: f64,
        black_nits: f64,
        gamma: f64,
        white_nits: f64,
        clip: bool,
    ) -> [f64; 3] {
        let beta = (3.0 * (black_nits / peak_nits).powf(1.0 / gamma)).sqrt();
        let ep = e_prime_p.map(|v| {
            let lifted = if clip {
                ((1.0 - beta) * v.min(1.0) + beta).max(0.0)
            } else {
                (1.0 - beta) * v + beta
            };
            oetf_inv(lifted)
        });
        let e2020 = mat3_mul(m_p_to_2020, ep);
        let ys = BT2020_Y[0] * e2020[0] + BT2020_Y[1] * e2020[1] + BT2020_Y[2] * e2020[2];
        let gain = if ys == 0.0 {
            0.0
        } else {
            (peak_nits / white_nits) * ys.abs().powf(gamma - 1.0)
        };
        [e2020[0] * gain, e2020[1] * gain, e2020[2] * gain]
    }

    /// Commutation reference for inverse HLG from BT.2020 display linear RGB to D65 primaries `P`:
    /// `BT.2100_OOTF^-1([0.2627, 0.6780, 0.0593]) -> M_{BT2020 -> P} -> OETF_P`.
    pub fn hlg_inverse_via_bt2020_matrix(
        fd_2020_rel: [f64; 3],
        m_2020_to_p: [[f64; 3]; 3],
        peak_nits: f64,
        black_nits: f64,
        gamma: f64,
        white_nits: f64,
        clip: bool,
    ) -> [f64; 3] {
        let scale = peak_nits / white_nits;
        let beta = (3.0 * (black_nits / peak_nits).powf(1.0 / gamma)).sqrt();
        let fd = fd_2020_rel.map(|v| v / scale);
        let yd = BT2020_Y[0] * fd[0] + BT2020_Y[1] * fd[1] + BT2020_Y[2] * fd[2];
        let gain = if yd == 0.0 {
            0.0
        } else {
            yd.abs().powf((1.0 - gamma) / gamma)
        };
        let e2020 = [fd[0] * gain, fd[1] * gain, fd[2] * gain];
        let ep = mat3_mul(m_2020_to_p, e2020);
        ep.map(|v| {
            let sig = (oetf(v) - beta) / (1.0 - beta);
            if clip { sig.clamp(0.0, 1.0) } else { sig }
        })
    }

    pub fn mat3_mul(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    pub fn mat3_mul_mat(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            }
        }
        out
    }

    pub fn mat3_inv(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
        let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
        let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
        let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
        let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
        let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
        let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
        [
            [c00 / det, c10 / det, c20 / det],
            [c01 / det, c11 / det, c21 / det],
            [c02 / det, c12 / det, c22 / det],
        ]
    }

    /// Independent f64 RGB-to-XYZ matrix from CIE 1931 xy primaries and white point.
    pub fn rgb_to_xyz_from_xy(
        r: (f64, f64),
        g: (f64, f64),
        b: (f64, f64),
        w: (f64, f64),
    ) -> [[f64; 3]; 3] {
        let to_xyz = |(x, y): (f64, f64)| [x / y, 1.0, (1.0 - x - y) / y];
        let cr = to_xyz(r);
        let cg = to_xyz(g);
        let cb = to_xyz(b);
        let cols = [
            [cr[0], cg[0], cb[0]],
            [cr[1], cg[1], cb[1]],
            [cr[2], cg[2], cb[2]],
        ];
        let s = mat3_mul(mat3_inv(cols), to_xyz(w));
        [
            [cr[0] * s[0], cg[0] * s[1], cb[0] * s[2]],
            [cr[1] * s[0], cg[1] * s[1], cb[1] * s[2]],
            [cr[2] * s[0], cg[2] * s[1], cb[2] * s[2]],
        ]
    }
}

// ============================================================================
// Gap #2: Packed narrow-range BT.2020 HLG in RowPlan
// ============================================================================

#[cfg(feature = "hdr-transfers")]
#[test]
fn gap2_packed_narrow_bt2020_hlg_matches_bt2100_table9_and_table5_oracle() {
    let rendering = HlgRendering::REFERENCE_1000_NIT;
    let white = DiffuseWhite::BT2408; // 203 nits
    // Use PreserveExtended so HDR linear light > 1.0 (up to 1000/203 = 4.926) is not SDR-clipped.
    let policy = ConvertPolicy::working_linear()
        .with_hlg_rendering(rendering)
        .with_diffuse_white(white);

    let dst_lin = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::Straight,
            Some(white),
        ),
    )
    .unwrap();

    // Test 8-bit, 10-bit LSB, P010 (10-bit MSB), 12-bit LSB, and 16-bit narrow RGBA layouts.
    let layouts: &[(SampleLayout, u8, &str)] = &[
        (SampleLayout::RGBA8, 8, "RGBA8"),
        (
            SampleLayout::new(SampleType::U16, ChannelOrder::Rgba)
                .try_with_packing(BitPacking::U10_LSB)
                .unwrap(),
            10,
            "RGBA_U10_LSB",
        ),
        (
            SampleLayout::new(SampleType::U16, ChannelOrder::Rgba)
                .try_with_packing(BitPacking::P010)
                .unwrap(),
            10,
            "RGBA_P010",
        ),
        (
            SampleLayout::new(SampleType::U16, ChannelOrder::Rgba)
                .try_with_packing(BitPacking::U12_LSB)
                .unwrap(),
            12,
            "RGBA_U12_LSB",
        ),
        (SampleLayout::RGBA16, 16, "RGBA16"),
    ];

    // Normalized narrow-range samples: nominal black, dark, 50% (OETF inflection),
    // 75% (BT.2408 diffuse white), saturated R/G/B, mixed, nominal white.
    let samples_8b: &[[u8; 4]] = &[
        [16, 16, 16, 255],
        [48, 48, 48, 128],
        [125, 125, 125, 64],
        [180, 180, 180, 200],
        [235, 16, 16, 255],
        [16, 235, 16, 170],
        [16, 16, 235, 85],
        [210, 140, 80, 42],
        [235, 235, 235, 0],
    ];

    for &(layout, bits, name) in layouts {
        let src_fmt = PixelFormat::new(
            layout,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Hlg(HlgMode::Scene),
                SignalRange::Narrow,
                AlphaMode::Straight,
                Some(white),
            ),
        )
        .unwrap();
        let plan = RowPlan::build(&src_fmt, &dst_lin, &policy, None)
            .unwrap_or_else(|e| panic!("RowPlan::build failed for {name}: {e:?}"));

        let shift = u32::from(bits - 8);
        let bpp = layout.bytes_per_pixel();
        let sz = layout.sample().byte_size();
        let mut src_bytes = vec![0u8; samples_8b.len() * bpp];
        let mut codes = Vec::with_capacity(samples_8b.len());
        for (i, &[r8, g8, b8, a8]) in samples_8b.iter().enumerate() {
            let rc = u32::from(r8) << shift;
            let gc = u32::from(g8) << shift;
            let bc = u32::from(b8) << shift;
            let max_a = layout.packing().max_code(layout.sample(), 3);
            let ac = ((u32::from(a8) * max_a + 127) / 255).min(max_a);
            codes.push([rc, gc, bc, ac]);
            let base = i * bpp;
            for (c, code) in [rc, gc, bc, ac].into_iter().enumerate() {
                let packed = layout.packing().pack_code(layout.sample(), c, code);
                if sz == 1 {
                    src_bytes[base + c] = packed as u8;
                } else {
                    src_bytes[base + c * 2..base + c * 2 + 2]
                        .copy_from_slice(&(packed as u16).to_ne_bytes());
                }
            }
        }

        let mut dst_f32 = vec![0.0f32; samples_8b.len() * 4];
        plan.convert_row(
            &src_bytes,
            bytemuck::cast_slice_mut(&mut dst_f32),
            samples_8b.len() as u32,
        )
        .unwrap();

        let max_a = layout.packing().max_code(layout.sample(), 3) as f32;
        for (i, &[rc, gc, bc, ac]) in codes.iter().enumerate() {
            let ep = [
                bt2100_oracle::narrow_code_to_signal(rc, bits),
                bt2100_oracle::narrow_code_to_signal(gc, bits),
                bt2100_oracle::narrow_code_to_signal(bc, bits),
            ];
            let want = bt2100_oracle::hlg_display_bt2020(
                ep,
                f64::from(rendering.peak().nits()),
                f64::from(rendering.black_nits()),
                f64::from(rendering.system_gamma()),
                f64::from(white.nits()),
                true,
            );
            let got = &dst_f32[i * 4..i * 4 + 4];
            for ch in 0..3 {
                let err = (f64::from(got[ch]) - want[ch]).abs();
                let tol = 1e-4 + 1e-5 * want[ch].abs();
                assert!(
                    err <= tol,
                    "{name} px {i} ch {ch}: got {} want {} (err {err})",
                    got[ch],
                    want[ch]
                );
            }
            // Alpha must NOT be narrow-range scaled.
            let want_a = (ac as f32) / max_a;
            assert!(
                (got[3] - want_a).abs() <= 1e-6,
                "{name} px {i} alpha distorted: got {} want {want_a}",
                got[3]
            );
        }
    }
}

#[cfg(feature = "hdr-transfers")]
#[test]
fn gap2_narrow_bt2020_hlg_pluge_subblack_headroom_roundtrip_and_planar_p010_parity() {
    let white = DiffuseWhite::BT2408;

    // 1. PLUGE sub-black footroom with black_nits = 0.05 (ITU-R BT.2100-3 Table 5 Note 5h)
    //    and super-white headroom (> 940) under Clip vs PreserveExtended.
    let lifted = HlgRendering::new(HlgRenderingParams::new(
        Nits::new_positive(1000.0).unwrap(),
        0.05,
        1.2,
    ))
    .unwrap();
    let p010_rgb = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let src_fmt = PixelFormat::new(
        p010_rgb,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Narrow,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let dst_lin = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();

    // Codes: 40 (PLUGE sub-black), 64 (nominal black -> L_B = 0.05 nits),
    // 940 (nominal white = 1000 nits), 980 (super-white headroom).
    let test_codes = [40u32, 64, 940, 980];
    let mut src_bytes = vec![0u8; test_codes.len() * 6];
    for (i, &c) in test_codes.iter().enumerate() {
        let packed = (c << 6) as u16;
        for ch in 0..3 {
            src_bytes[i * 6 + ch * 2..i * 6 + ch * 2 + 2].copy_from_slice(&packed.to_ne_bytes());
        }
    }

    let policy_clip = ConvertPolicy::permissive()
        .with_hlg_rendering(lifted)
        .with_diffuse_white(white)
        .with_gamut(GamutPolicy::Clip);
    let plan_clip = RowPlan::build(&src_fmt, &dst_lin, &policy_clip, None).unwrap();
    let mut out_clip = vec![0.0f32; test_codes.len() * 3];
    plan_clip
        .convert_row(&src_bytes, bytemuck::cast_slice_mut(&mut out_clip), 4)
        .unwrap();

    // Sub-black code 40 must decode strictly between 0 and nominal black (0.05 / 203 nits)!
    let black_nits_rel = 0.05 / 203.0;
    assert!(
        out_clip[0] > 0.0 && f64::from(out_clip[0]) < black_nits_rel,
        "PLUGE code 40 must lie strictly in (0, L_B/white): got {}",
        out_clip[0]
    );
    assert!(
        (f64::from(out_clip[3]) - black_nits_rel).abs() < 1e-6,
        "nominal black code 64 must equal L_B/white ({black_nits_rel}), got {}",
        out_clip[3]
    );
    // Clip clamps code 980 to nominal white (code 940).
    assert!(
        (out_clip[9] - out_clip[6]).abs() <= 1e-5,
        "GamutPolicy::Clip must clamp headroom 980 to nominal white 940: {} vs {}",
        out_clip[9],
        out_clip[6]
    );

    // PreserveExtended preserves super-white headroom (> 1000 nits) AND full nominal peak (1000/203).
    let policy_ext = ConvertPolicy::working_linear()
        .with_hlg_rendering(lifted)
        .with_diffuse_white(white)
        .with_gamut(GamutPolicy::PreserveExtended);
    let plan_ext = RowPlan::build(&src_fmt, &dst_lin, &policy_ext, None).unwrap();
    let mut out_ext = vec![0.0f32; test_codes.len() * 3];
    plan_ext
        .convert_row(&src_bytes, bytemuck::cast_slice_mut(&mut out_ext), 4)
        .unwrap();
    assert!(
        (out_ext[6] - 1000.0 / 203.0).abs() <= 1e-3,
        "nominal white 940 under PreserveExtended should equal 1000/203 (~4.926), got {}",
        out_ext[6]
    );
    assert!(
        out_ext[9] > out_ext[6] * 1.15,
        "GamutPolicy::PreserveExtended must preserve super-white headroom: 980={} vs 940={}",
        out_ext[9],
        out_ext[6]
    );

    // Also test Narrow P010 HLG -> PQ F32 (HDR destination where Clip applies to HLG signal
    // without clamping linear light to 1.0!): code 940 == 1000 nits, code 980 clamps to 940.
    let dst_pq = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let plan_pq_clip = RowPlan::build(&src_fmt, &dst_pq, &policy_clip, None).unwrap();
    let plan_pq_ext = RowPlan::build(&src_fmt, &dst_pq, &policy_ext, None).unwrap();
    let mut pq_clip = vec![0.0f32; test_codes.len() * 3];
    let mut pq_ext = vec![0.0f32; test_codes.len() * 3];
    plan_pq_clip
        .convert_row(&src_bytes, bytemuck::cast_slice_mut(&mut pq_clip), 4)
        .unwrap();
    plan_pq_ext
        .convert_row(&src_bytes, bytemuck::cast_slice_mut(&mut pq_ext), 4)
        .unwrap();
    // 1000 nits in PQ is ~0.751827
    assert!(
        (pq_clip[6] - 0.751827).abs() <= 5e-4,
        "Narrow HLG 940 -> PQ should equal ~0.7518 (1000 nits), got {}",
        pq_clip[6]
    );
    assert!(
        (pq_clip[9] - pq_clip[6]).abs() <= 1e-5,
        "PQ Clip must clamp HLG headroom 980 to 1000 nits: {} vs {}",
        pq_clip[9],
        pq_clip[6]
    );
    assert!(
        pq_ext[9] > pq_ext[6] + 0.01,
        "PQ PreserveExtended must keep HLG headroom 980 above 1000 nits: {} vs {}",
        pq_ext[9],
        pq_ext[6]
    );

    // 2. Round-trip: Narrow P010 HLG -> Linear F32 -> Narrow P010 HLG (<= 1 code unit over 64..=940).
    let ref_policy = ConvertPolicy::working_linear()
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
        .with_diffuse_white(white);
    let fwd = RowPlan::build(&src_fmt, &dst_lin, &ref_policy, None).unwrap();
    let inv = RowPlan::build(&dst_lin, &src_fmt, &ref_policy, None).unwrap();
    let ramp_len = 940 - 64 + 1;
    let mut ramp_in = vec![0u8; ramp_len * 6];
    for i in 0..ramp_len {
        let packed = ((64 + i as u32) << 6) as u16;
        for ch in 0..3 {
            ramp_in[i * 6 + ch * 2..i * 6 + ch * 2 + 2].copy_from_slice(&packed.to_ne_bytes());
        }
    }
    let mut lin = vec![0.0f32; ramp_len * 3];
    let mut ramp_rt = vec![0u8; ramp_in.len()];
    fwd.convert_row(
        &ramp_in,
        bytemuck::cast_slice_mut(&mut lin),
        ramp_len as u32,
    )
    .unwrap();
    inv.convert_row(bytemuck::cast_slice(&lin), &mut ramp_rt, ramp_len as u32)
        .unwrap();
    let mut max_code_err = 0u32;
    for i in 0..ramp_len {
        let orig = 64 + i as u32;
        let got = u16::from_ne_bytes([ramp_rt[i * 6], ramp_rt[i * 6 + 1]]) >> 6;
        max_code_err = max_code_err.max(orig.abs_diff(u32::from(got)));
    }
    assert!(
        max_code_err <= 1,
        "Narrow P010 BT.2020 HLG round-trip max 10-bit code error = {max_code_err}"
    );

    // 3. Parity against planar P010 YCbCr BT.2020 narrow HLG (ConvertPlan) on neutral grays!
    let w = 256u32;
    let mut planar = PlanarBuf::new_zeroed(
        w,
        1,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U16)
                .try_with_packing(BitPacking::P010)
                .unwrap(),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U16)
                .try_with_packing(BitPacking::P010)
                .unwrap(),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U16)
                .try_with_packing(BitPacking::P010)
                .unwrap(),
        ],
        RowAlign::Tight,
    )
    .unwrap()
    .with_color(ColorSpace::rgb(
        Primaries::Bt2020,
        Transfer::Hlg(HlgMode::Scene),
        SignalRange::Full,
        AlphaMode::None,
        Some(white),
    ))
    .with_chroma_siting(ChromaSiting::Center)
    .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
    .with_range_override(SignalRange::Narrow);

    let mut packed_p010 = vec![0u8; w as usize * 6];
    {
        let mut vm = planar.try_as_view_mut().unwrap();
        let planes = vm.planes_mut();
        for x in 0..w as usize {
            let y10 = 64u16 + ((x * 876) / (w as usize - 1)) as u16;
            let y_p010 = (y10 << 6).to_ne_bytes();
            let c_p010 = (512u16 << 6).to_ne_bytes();
            planes[0].row_mut(0)[x * 2..x * 2 + 2].copy_from_slice(&y_p010);
            planes[1].row_mut(0)[x * 2..x * 2 + 2].copy_from_slice(&c_p010);
            planes[2].row_mut(0)[x * 2..x * 2 + 2].copy_from_slice(&c_p010);
            for ch in 0..3 {
                packed_p010[x * 6 + ch * 2..x * 6 + ch * 2 + 2].copy_from_slice(&y_p010);
            }
        }
    }
    let planar_out = ConvertPlan::convert_signal(
        ImageSignalView::Planar(planar.as_view()),
        &dst_lin,
        &ref_policy,
    )
    .unwrap();
    let mut packed_out = vec![0.0f32; w as usize * 3];
    fwd.convert_row(&packed_p010, bytemuck::cast_slice_mut(&mut packed_out), w)
        .unwrap();
    let planar_f32: &[f32] = bytemuck::cast_slice(planar_out.as_view().row(0));
    let mut max_diff = 0.0f32;
    for (&a, &b) in planar_f32.iter().zip(&packed_out) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff <= 1e-5,
        "Packed P010 narrow HLG vs Planar P010 narrow HLG neutral ramp max_diff = {max_diff}"
    );
}

#[cfg(feature = "hdr-transfers")]
#[test]
fn gap2_narrow_bt2020_hlg_refusals_cll_and_sdr_tonemap() {
    let white = DiffuseWhite::BT2408;
    let u10 = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    let src_narrow = PixelFormat::new(
        u10,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Narrow,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let dst_lin = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();

    // Missing HlgRendering still returns HlgRenderingRequired.
    let err =
        RowPlan::build(&src_narrow, &dst_lin, &ConvertPolicy::permissive(), None).unwrap_err();
    assert_eq!(err.error(), &ConvertError::HlgRenderingRequired);

    // RangePolicy::Forbid refuses narrow -> full with RangeConversionForbidden.
    let forbid_range = ConvertPolicy::permissive()
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
        .with_range(RangePolicy::Forbid);
    let err = RowPlan::build(&src_narrow, &dst_lin, &forbid_range, None).unwrap_err();
    assert_eq!(err.error(), &ConvertError::RangeConversionForbidden);

    // <8-bit packed narrow (RGB565) is refused cleanly with UnsupportedRoute.
    let rgb565_narrow = PixelFormat::new(
        SampleLayout::RGB565,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Narrow,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let ok_policy =
        ConvertPolicy::permissive().with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT);
    let err = RowPlan::build(&rgb565_narrow, &dst_lin, &ok_policy, None).unwrap_err();
    assert_eq!(err.error(), &ConvertError::UnsupportedRoute);

    // measure_content_light_level works on packed narrow BT.2020 HLG.
    let mut buf = PixelBuf::new_raw_zeroed(4, 2, src_narrow.clone()).unwrap();
    {
        let mut vm = buf.as_view_mut();
        for y in 0..2 {
            let row = vm.row_mut(y);
            for x in 0..4 {
                let code = if x == 0 && y == 0 { 940u16 } else { 502u16 };
                for c in 0..3 {
                    row[x * 6 + c * 2..x * 6 + c * 2 + 2].copy_from_slice(&code.to_ne_bytes());
                }
            }
        }
    }
    let cll = measure_content_light_level(
        &buf.as_view(),
        white,
        Some(HlgRendering::REFERENCE_1000_NIT),
        LightLevelMethod::MaxRgb,
    )
    .unwrap();
    assert!(
        (995..=1005).contains(&cll.max_content_light_level),
        "narrow BT.2020 HLG nominal white code 940 should measure ~1000 nits, got {}",
        cll.max_content_light_level
    );

    // Tone mapping packed narrow BT.2020 HLG -> sRGB8 succeeds with display_sdr_bt2408.
    #[cfg(feature = "bt2446a")]
    {
        let sdr_policy = ConvertPolicy::display_sdr_bt2408();
        let sdr = buf
            .as_view()
            .convert_to(&formats::RGB8_SRGB, &sdr_policy)
            .unwrap();
        assert_eq!(sdr.format(), &formats::RGB8_SRGB);
        let p0 = &sdr.as_view().row(0)[0..3];
        assert!(
            p0[0] >= 250 && p0[1] >= 250 && p0[2] >= 250,
            "peak white mapped to {p0:?}"
        );
    }
}

// ============================================================================
// Gap #3: Non-BT.2020 D65 RGB HLG display rendering & commutation oracle
// ============================================================================

#[cfg(feature = "hdr-transfers")]
#[test]
fn gap3_non_bt2020_d65_hlg_matches_bt2020_commutation_oracle_forward_and_inverse() {
    let white = DiffuseWhite::BT2408;
    let custom_d65 = zenpixels_convert::CustomPrimaries::new(
        (0.67, 0.32),
        (0.24, 0.68),
        (0.15, 0.06),
        WhitePoint::D65.xy(),
    )
    .unwrap();

    // Independent f64 BT.2020 RGB <-> XYZ matrices from ITU-R BT.2020 xy coordinates.
    let m2020_xyz = bt2100_oracle::rgb_to_xyz_from_xy(
        (0.708, 0.292),
        (0.170, 0.797),
        (0.131, 0.046),
        (0.3127, 0.3290),
    );
    let m2020_inv = bt2100_oracle::mat3_inv(m2020_xyz);

    type Mat3 = [[f64; 3]; 3];
    let spaces: Vec<(&str, ColorSpace, Mat3, Mat3)> = [
        Primaries::DisplayP3,
        Primaries::Bt709,
        Primaries::AdobeRgb,
        Primaries::Bt470Bg,
        Primaries::Bt601,
        Primaries::Smpte240M,
        Primaries::Ebu3213,
    ]
    .into_iter()
    .map(|p| {
        let cs = ColorSpace::rgb(
            p,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        );
        let ((rx, ry), (gx, gy), (bx, by)) = p.chromaticity().unwrap();
        let (wx, wy) = p.white_point().unwrap();
        let mp_xyz = bt2100_oracle::rgb_to_xyz_from_xy(
            (f64::from(rx), f64::from(ry)),
            (f64::from(gx), f64::from(gy)),
            (f64::from(bx), f64::from(by)),
            (f64::from(wx), f64::from(wy)),
        );
        let mp_inv = bt2100_oracle::mat3_inv(mp_xyz);
        let to_2020 = bt2100_oracle::mat3_mul_mat(m2020_inv, mp_xyz);
        let from_2020 = bt2100_oracle::mat3_mul_mat(mp_inv, m2020_xyz);
        let name = match p {
            Primaries::DisplayP3 => "DisplayP3",
            Primaries::Bt709 => "Bt709",
            Primaries::AdobeRgb => "AdobeRgb",
            Primaries::Bt470Bg => "Bt470Bg",
            Primaries::Bt601 => "Bt601",
            Primaries::Smpte240M => "Smpte240M",
            Primaries::Ebu3213 => "Ebu3213",
            _ => "other",
        };
        (name, cs, to_2020, from_2020)
    })
    .chain(core::iter::once({
        let cs = ColorSpace::rgb_custom(
            custom_d65,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        );
        let mp_xyz = bt2100_oracle::rgb_to_xyz_from_xy(
            (0.67, 0.32),
            (0.24, 0.68),
            (0.15, 0.06),
            (0.3127, 0.3290),
        );
        let mp_inv = bt2100_oracle::mat3_inv(mp_xyz);
        (
            "CustomD65",
            cs,
            bt2100_oracle::mat3_mul_mat(m2020_inv, mp_xyz),
            bt2100_oracle::mat3_mul_mat(mp_inv, m2020_xyz),
        )
    }))
    .collect();

    let bt2020_lin_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();

    // BT.2100-3 Table 5 Note 5f system gamma: 1.2 * 1.111^log2(Lw / 1000)
    let renderings = [
        HlgRendering::REFERENCE_1000_NIT,
        HlgRendering::new(HlgRenderingParams::new(
            Nits::new_positive(400.0).unwrap(),
            0.0,
            1.045,
        ))
        .unwrap(),
        HlgRendering::new(HlgRenderingParams::new(
            Nits::new_positive(4000.0).unwrap(),
            0.0,
            1.481,
        ))
        .unwrap(),
        HlgRendering::new(HlgRenderingParams::new(
            Nits::new_positive(1000.0).unwrap(),
            0.05,
            1.2,
        ))
        .unwrap(),
    ];

    let test_pixels: &[[f32; 3]] = &[
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.5, 0.5, 0.5],
        [0.75, 0.75, 0.75],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.9, 0.3, 0.1],
        [0.2, 0.85, 0.6],
        [0.4, 0.15, 0.95],
    ];

    for rendering in renderings {
        let policy = ConvertPolicy::working_linear()
            .with_hlg_rendering(rendering)
            .with_diffuse_white(white);

        for (name, cs, m_to_2020, m_from_2020) in &spaces {
            let hlg_fmt = PixelFormat::new(SampleLayout::RGBF32, cs.clone()).unwrap();

            // Forward commutation: Hlg(P) -> Linear(BT.2020)
            let fwd = RowPlan::build(&hlg_fmt, &bt2020_lin_fmt, &policy, None)
                .unwrap_or_else(|e| panic!("forward Hlg({name}) -> Linear(BT.2020) failed: {e:?}"));
            let src_flat: Vec<f32> = test_pixels.iter().copied().flatten().collect();
            let mut dst_lin = vec![0.0f32; src_flat.len()];
            fwd.convert_row(
                bytemuck::cast_slice(&src_flat),
                bytemuck::cast_slice_mut(&mut dst_lin),
                test_pixels.len() as u32,
            )
            .unwrap();

            for (i, &px) in test_pixels.iter().enumerate() {
                let want = bt2100_oracle::hlg_display_via_bt2020_matrix(
                    [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])],
                    *m_to_2020,
                    f64::from(rendering.peak().nits()),
                    f64::from(rendering.black_nits()),
                    f64::from(rendering.system_gamma()),
                    f64::from(white.nits()),
                    true,
                );
                for c in 0..3 {
                    let got = f64::from(dst_lin[i * 3 + c]);
                    let err = (got - want[c]).abs();
                    // Tolerance covers f32 gamut matrix + BT.2100's 4-digit luma rounding (~1.7e-6).
                    let tol = 2e-4 + 1e-4 * want[c].abs();
                    assert!(
                        err <= tol,
                        "Forward commutation {name} {rendering:?} px {px:?} ch {c}: got {got} want {} (err {err})",
                        want[c]
                    );
                }
            }

            // Inverse commutation: Linear(BT.2020) -> Hlg(P) using the in-gamut forward outputs!
            let inv = RowPlan::build(&bt2020_lin_fmt, &hlg_fmt, &policy, None)
                .unwrap_or_else(|e| panic!("inverse Linear(BT.2020) -> Hlg({name}) failed: {e:?}"));
            let mut dst_hlg = vec![0.0f32; src_flat.len()];
            inv.convert_row(
                bytemuck::cast_slice(&dst_lin),
                bytemuck::cast_slice_mut(&mut dst_hlg),
                test_pixels.len() as u32,
            )
            .unwrap();

            for (i, &orig) in test_pixels.iter().enumerate() {
                let lin_in = [
                    f64::from(dst_lin[i * 3]),
                    f64::from(dst_lin[i * 3 + 1]),
                    f64::from(dst_lin[i * 3 + 2]),
                ];
                let want = bt2100_oracle::hlg_inverse_via_bt2020_matrix(
                    lin_in,
                    *m_from_2020,
                    f64::from(rendering.peak().nits()),
                    f64::from(rendering.black_nits()),
                    f64::from(rendering.system_gamma()),
                    f64::from(white.nits()),
                    false,
                );
                for c in 0..3 {
                    let got = f64::from(dst_hlg[i * 3 + c]);
                    // Near exact zero, HLG OETF has infinite slope (`sqrt(3 * e)`), so a ~1e-8
                    // f32 matrix residual maps to ~2e-4 in encoded signal.
                    let inv_tol = if orig[c] == 0.0 { 1e-3 } else { 2e-4 };
                    assert!(
                        (got - want[c]).abs() <= inv_tol,
                        "Inverse commutation {name} {rendering:?} px {orig:?} ch {c}: got {got} want {}",
                        want[c]
                    );
                    assert!(
                        (got - f64::from(orig[c])).abs() <= 1e-3,
                        "Round-trip {name} {rendering:?} px {orig:?} ch {c}: got {got} orig {}",
                        orig[c]
                    );
                }
            }
        }
    }
}

#[cfg(feature = "hdr-transfers")]
#[test]
fn gap3_non_bt2020_hlg_narrow_scene_to_scene_and_strict_refusals() {
    let white = DiffuseWhite::BT2408;
    let policy = ConvertPolicy::working_linear()
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
        .with_diffuse_white(white);
    let dst_lin = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();

    // Combined Gap #2 + Gap #3: Display P3 Narrow 10-bit HLG -> Linear BT.2020 & sRGB8!
    let u10 = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    let p3_narrow_hlg = PixelFormat::new(
        u10,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Narrow,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let plan_p3n = RowPlan::build(&p3_narrow_hlg, &dst_lin, &policy, None).unwrap();
    let mut px = [0u8; 6];
    for c in 0..3 {
        px[c * 2..c * 2 + 2].copy_from_slice(&940u16.to_ne_bytes());
    }
    let mut out = [0.0f32; 3];
    plan_p3n
        .convert_row(&px, bytemuck::cast_slice_mut(&mut out), 1)
        .unwrap();
    for v in out {
        assert!(
            (v - 1000.0 / 203.0).abs() <= 1e-3,
            "DisplayP3 narrow HLG nominal white should reach 1000/203, got {out:?}"
        );
    }

    // Display P3 HLG -> SDR sRGB8 tone mapping works out of the box.
    #[cfg(feature = "bt2446a")]
    {
        let sdr_plan = RowPlan::build(
            &p3_narrow_hlg,
            &formats::RGB8_SRGB,
            &ConvertPolicy::display_sdr_bt2408(),
            None,
        )
        .unwrap();
        let mut rgb8 = [0u8; 3];
        sdr_plan.convert_row(&px, &mut rgb8, 1).unwrap();
        assert!(rgb8[0] >= 250 && rgb8[1] >= 250 && rgb8[2] >= 250);
    }

    // Scene-to-scene BT.2020 HLG -> Display P3 HLG requires NO HlgRendering and stays scene-referred.
    let bt2020_hlg = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let p3_hlg = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            Some(white),
        ),
    )
    .unwrap();
    let s2s = RowPlan::build(&bt2020_hlg, &p3_hlg, &ConvertPolicy::permissive(), None).unwrap();
    let neutral = [0.75f32, 0.75, 0.75];
    let mut out_s2s = [0.0f32; 3];
    s2s.convert_row(
        bytemuck::cast_slice(&neutral),
        bytemuck::cast_slice_mut(&mut out_s2s),
        1,
    )
    .unwrap();
    for v in out_s2s {
        assert!(
            (v - 0.75).abs() <= 1e-4,
            "scene-to-scene neutral drifted: {out_s2s:?}"
        );
    }

    // Missing HlgRendering on DisplayP3 HLG -> Linear returns HlgRenderingRequired.
    let err = RowPlan::build(&p3_hlg, &dst_lin, &ConvertPolicy::permissive(), None).unwrap_err();
    assert_eq!(err.error(), &ConvertError::HlgRenderingRequired);

    // Strict refusals: Gray, Unknown, Xyz, and non-D65 white-point primaries (DciP3, Bt470M,
    // GenericFilm, and D50 CustomPrimaries) MUST ALL be refused with UnsupportedRoute!
    let custom_d50 = zenpixels_convert::CustomPrimaries::new(
        (0.68, 0.32),
        (0.265, 0.69),
        (0.15, 0.06),
        WhitePoint::D50.xy(),
    )
    .unwrap();
    let refused_spaces: Vec<(&str, PixelFormat)> = vec![
        (
            "Gray",
            PixelFormat::new(
                SampleLayout::GRAYF32,
                ColorSpace::gray(
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "Unknown",
            PixelFormat::new(
                SampleLayout::RGBF32,
                ColorSpace::rgb(
                    Primaries::Unknown,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "Xyz",
            PixelFormat::new(
                SampleLayout::RGBF32,
                ColorSpace::rgb(
                    Primaries::Xyz,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "DciP3",
            PixelFormat::new(
                SampleLayout::RGBF32,
                ColorSpace::rgb(
                    Primaries::DciP3,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "Bt470M",
            PixelFormat::new(
                SampleLayout::RGBF32,
                ColorSpace::rgb(
                    Primaries::Bt470M,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "GenericFilm",
            PixelFormat::new(
                SampleLayout::RGBF32,
                ColorSpace::rgb(
                    Primaries::GenericFilm,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "CustomD50",
            PixelFormat::new(
                SampleLayout::RGBF32,
                ColorSpace::rgb_custom(
                    custom_d50,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::None,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
    ];

    for (label, fmt) in refused_spaces {
        let err_fwd = RowPlan::build(&fmt, &dst_lin, &policy, None).unwrap_err();
        assert_eq!(
            err_fwd.error(),
            &ConvertError::UnsupportedRoute,
            "forward {label} HLG must be refused with UnsupportedRoute, got {err_fwd:?}"
        );
        let err_inv = RowPlan::build(&dst_lin, &fmt, &policy, None).unwrap_err();
        assert_eq!(
            err_inv.error(),
            &ConvertError::UnsupportedRoute,
            "inverse {label} HLG must be refused with UnsupportedRoute, got {err_inv:?}"
        );
    }
}

#[cfg(feature = "hdr-transfers")]
#[test]
fn gap2_and_gap3_zero_bit_simd_tier_and_streaming_parity() {
    let white = DiffuseWhite::BT2408;
    let policy = ConvertPolicy::working_linear()
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
        .with_diffuse_white(white);
    let scalar_policy = policy.clone().with_accelerators(Accelerators::SCALAR);
    let simd_policy = policy.clone().with_accelerators(Accelerators::ALL);
    let u10 = SampleLayout::new(SampleType::U16, ChannelOrder::Rgba)
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();

    let cases = [
        (
            "BT2020_Narrow_U10",
            PixelFormat::new(
                u10,
                ColorSpace::rgb(
                    Primaries::Bt2020,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Narrow,
                    AlphaMode::Straight,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "DisplayP3_Narrow_U10",
            PixelFormat::new(
                u10,
                ColorSpace::rgb(
                    Primaries::DisplayP3,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Narrow,
                    AlphaMode::Straight,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
        (
            "Bt709_Full_U10",
            PixelFormat::new(
                u10,
                ColorSpace::rgb(
                    Primaries::Bt709,
                    Transfer::Hlg(HlgMode::Scene),
                    SignalRange::Full,
                    AlphaMode::Straight,
                    Some(white),
                ),
            )
            .unwrap(),
        ),
    ];
    let dst_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::Straight,
            Some(white),
        ),
    )
    .unwrap();

    let w = 73u32;
    let h = 19u32;
    let align_u16 = RowAlign::from_bytes(64, SampleType::U16).unwrap();
    let align_f32 = RowAlign::from_bytes(64, SampleType::F32).unwrap();
    let align_f32_128 = RowAlign::from_bytes(128, SampleType::F32).unwrap();

    for (name, src_fmt) in cases {
        let mut src_buf =
            PixelBuf::new_raw_zeroed_aligned(w, h, src_fmt.clone(), align_u16).unwrap();
        {
            let mut vm = src_buf.as_view_mut();
            for y in 0..h {
                let row = vm.row_mut(y);
                for x in 0..w as usize {
                    let r = ((x * 17 + y as usize * 31) % 1024) as u16;
                    let g = ((x * 43 + y as usize * 13) % 1024) as u16;
                    let b = ((x * 71 + y as usize * 29) % 1024) as u16;
                    let a = ((x * 11 + y as usize * 59) % 1024) as u16;
                    for (c, v) in [r, g, b, a].into_iter().enumerate() {
                        row[x * 8 + c * 2..x * 8 + c * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                    }
                }
            }
        }

        // 1. Scalar baseline via Accelerators::SCALAR
        let scalar_plan = RowPlan::build(&src_fmt, &dst_fmt, &scalar_policy, None).unwrap();
        let mut scalar_dst =
            PixelBuf::new_raw_zeroed_aligned(w, h, dst_fmt.clone(), align_f32).unwrap();
        {
            let sv = src_buf.as_view();
            let mut dv = scalar_dst.as_view_mut();
            for y in 0..h {
                scalar_plan
                    .convert_row_at(y, sv.row(y), dv.row_mut(y), w)
                    .unwrap();
            }
        }

        // 2. 0-bit parity across every reachable SIMD CPU token permutation!
        let _report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let plan = RowPlan::build(&src_fmt, &dst_fmt, &simd_policy, None).unwrap();
            let mut out = PixelBuf::new_raw_zeroed(w, h, dst_fmt.clone()).unwrap();
            let sv = src_buf.as_view();
            let mut dv = out.as_view_mut();
            for y in 0..h {
                plan.convert_row_at(y, sv.row(y), dv.row_mut(y), w).unwrap();
                assert_eq!(
                    dv.row(y),
                    scalar_dst.as_view().row(y),
                    "{name} SIMD tier mismatch on perm {perm} row {y}"
                );
            }
        });

        // 3. 0-bit streaming-vs-one-shot parity (PixelPlan + ConvertExt + strips 1, 3, 7, 16)
        let pixel_plan =
            PixelPlan::build(&src_fmt, &dst_fmt, &policy, PeakSource::Measured).unwrap();
        let mut full_dst =
            PixelBuf::new_raw_zeroed_aligned(w, h, dst_fmt.clone(), align_f32_128).unwrap();
        pixel_plan
            .execute_into(&src_buf.as_view(), &mut full_dst.as_view_mut())
            .unwrap();
        for y in 0..h {
            assert_eq!(full_dst.as_view().row(y), scalar_dst.as_view().row(y));
        }

        let lazy_oneshot = src_buf.as_view().convert_to(&dst_fmt, &policy).unwrap();
        for y in 0..h {
            assert_eq!(lazy_oneshot.as_view().row(y), scalar_dst.as_view().row(y));
        }

        for strip_h in [1u32, 3, 7, 16] {
            let mut streamed =
                PixelBuf::new_raw_zeroed_aligned(w, h, dst_fmt.clone(), align_f32).unwrap();
            let mut y = 0;
            while y < h {
                let take = strip_h.min(h - y);
                let src_strip = src_buf.sub_rows(y, take).unwrap();
                let mut dst_strip = streamed.sub_rows_mut(y, take).unwrap();
                pixel_plan.execute_into(&src_strip, &mut dst_strip).unwrap();
                y += take;
            }
            for row_y in 0..h {
                assert_eq!(
                    streamed.as_view().row(row_y),
                    scalar_dst.as_view().row(row_y),
                    "{name} strip_h={strip_h} mismatch on row {row_y}"
                );
            }
        }
    }
}
