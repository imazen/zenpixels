//! Targeted 0.5 pre-shipping review repair regressions:
//! - Detached `PixelBufParts` claim reset prevents `to_rgb8_if_opaque` from dropping edited transparency.
//! - Identical logical `AlphaMode::Opaque` canonicalization across `RowPlan`, `ImagePlan`, `OutputPlan`
//!   (including `F64`, `CMYKA`, `Icc`, `Untagged`, `U32`, `I16`, `RGB10A2`, `P010`), verified bypass,
//!   and bit-exact color/padding preservation.
//! - Active ICC `Lab`/`XYZ`/`YCbr` identity passthrough, `RgbCustom` conflicting CICP+TRC rejection and
//!   qualified positive control, and exact `OutputSignaling` modes (`IccOnly`, `CicpAndIcc`, `ExplicitIcc`,
//!   `PreserveOrigin`, `Auto`, `Strip`).
//! - `PlanarCapturePlan` destination metadata validation (matrix, range, alpha, photometry) before writes
//!   with untagged and override positive controls.

use std::sync::Arc;
use zenpixels::{
    AlphaMode, BitPacking, ByteStorageMut, ChannelOrder, ChromaSiting, Cicp, ColorOrigin,
    ColorSpace, CustomPrimaries, MatrixCoefficients, PeakSource, PixelBuf, PixelCow, PixelFormat,
    PixelRect, PixelViewMut, PlanarViewMut, PlaneFormat, PlaneRole, PlaneViewMut, Primaries,
    RenderingIntent, RowAlign, SampleClaims, SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpixels_convert::{
    CaptureScratch, ConvertError, ConvertPolicy, ImagePlan, OutputPlan, OutputSignaling,
    PixelConvertExt, PixelScanExt, PlanarCapturePlan, PlanarCaptureSpec, RowPlan,
};

fn build_minimal_icc(
    data_sig: &[u8; 4],
    pcs_sig: &[u8; 4],
    tags: &[(&[u8; 4], &[u8])],
) -> Arc<[u8]> {
    let tag_count = tags.len();
    let table_end = 132 + tag_count * 12;
    let mut payload_offsets = Vec::with_capacity(tag_count);
    let mut cur = table_end;
    for &(_, body) in tags {
        payload_offsets.push(cur);
        cur += body.len();
        cur = (cur + 3) & !3;
    }
    let mut out = vec![0u8; cur];
    let total_len = out.len() as u32;
    out[0..4].copy_from_slice(&total_len.to_be_bytes());
    out[8] = 4; // ICC v4.4
    out[9] = 0x40;
    out[12..16].copy_from_slice(b"mntr");
    out[16..20].copy_from_slice(data_sig);
    out[20..24].copy_from_slice(pcs_sig);
    out[36..40].copy_from_slice(b"acsp");
    out[128..132].copy_from_slice(&(tag_count as u32).to_be_bytes());
    for (i, (&(sig, body), &off)) in tags.iter().zip(&payload_offsets).enumerate() {
        let base = 132 + i * 12;
        out[base..base + 4].copy_from_slice(sig);
        out[base + 4..base + 8].copy_from_slice(&(off as u32).to_be_bytes());
        out[base + 8..base + 12].copy_from_slice(&(body.len() as u32).to_be_bytes());
        out[off..off + body.len()].copy_from_slice(body);
    }
    Arc::from(out)
}

fn xyz_tag(x: f64, y: f64, z: f64) -> [u8; 20] {
    let mut tag = [0u8; 20];
    tag[0..4].copy_from_slice(b"XYZ ");
    tag[8..12].copy_from_slice(&((x * 65536.0).round() as i32).to_be_bytes());
    tag[12..16].copy_from_slice(&((y * 65536.0).round() as i32).to_be_bytes());
    tag[16..20].copy_from_slice(&((z * 65536.0).round() as i32).to_be_bytes());
    tag
}

fn curv_gamma_tag(gamma_u8fixed8: u16) -> [u8; 14] {
    let mut tag = [0u8; 14];
    tag[0..4].copy_from_slice(b"curv");
    tag[8..12].copy_from_slice(&1u32.to_be_bytes());
    tag[12..14].copy_from_slice(&gamma_u8fixed8.to_be_bytes());
    tag
}

fn cicp_tag(cicp: Cicp) -> [u8; 12] {
    let mut tag = [0u8; 12];
    tag[0..4].copy_from_slice(b"cicp");
    tag[8] = cicp.color_primaries;
    tag[9] = cicp.transfer_characteristics;
    tag[10] = cicp.matrix_coefficients;
    tag[11] = u8::from(cicp.full_range);
    tag
}

#[test]
fn into_parts_from_parts_clears_opacity_claim_and_prevents_silent_alpha_drop() {
    let mut buf = PixelBuf::from_bytes(
        vec![10, 20, 30, 255, 40, 50, 60, 255],
        2,
        1,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    let claims = buf.measure_and_attach_claims();
    assert!(claims.all_opaque);
    assert!(buf.to_rgb8_if_opaque().is_ok());

    // Edit backing bytes after into_parts() to introduce transparency; from_parts() must start
    // with SampleClaims::NONE so to_rgb8_if_opaque refuses to drop the transparent pixel.
    let mut parts = buf.into_parts();
    parts.storage.as_bytes_mut()[3] = 0;
    let rebuilt = PixelBuf::from_parts(parts).unwrap();
    assert_eq!(rebuilt.attached_claims(), SampleClaims::NONE);
    let err = rebuilt.to_rgb8_if_opaque().unwrap_err();
    assert_eq!(*err.error(), ConvertError::AlphaLossForbidden);
}

#[test]
fn opaque_f64_and_wide_layouts_canonicalize_alpha_across_row_image_and_output_plans() {
    let op_rgba_f64 = PixelFormat::new(
        SampleLayout::new(SampleType::F64, ChannelOrder::Rgba),
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();

    // Include non-trivial bit-exact color payloads (-0.0, subnormal, high-precision f64)
    // paired with stored alpha 0.0 and trailing row padding sentinels!
    let subnormal = f64::from_bits(1);
    let px0 = [-0.0_f64, subnormal, 0.123_456_789_012_345_67_f64, 0.0_f64];
    let px1 = [1.75_f64, 0.25_f64, 0.5_f64, 0.0_f64];
    let mut raw_f64 = Vec::with_capacity(8);
    raw_f64.extend_from_slice(&px0);
    raw_f64.extend_from_slice(&px1);
    let src_buf = PixelBuf::from_samples(raw_f64, 2, 1, op_rgba_f64.clone()).unwrap();
    assert!(!src_buf.attached_claims().all_opaque);

    // 1. RowPlan: unverified Opaque F64 is NOT identity, fills alpha = 1.0, preserves color bits & padding!
    let row_plan =
        RowPlan::build(&op_rgba_f64, &op_rgba_f64, &ConvertPolicy::lossless(), None).unwrap();
    assert!(!row_plan.is_identity());
    assert!(row_plan.output_claims().all_opaque);
    let mut dst_padded = [0xA5u8; 2 * 32 + 16];
    row_plan
        .convert_row(src_buf.row(0), &mut dst_padded[..64], 2)
        .unwrap();
    let got_f64: [f64; 8] = core::array::from_fn(|i| {
        f64::from_ne_bytes(dst_padded[i * 8..(i + 1) * 8].try_into().unwrap())
    });
    assert_eq!(got_f64[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(got_f64[1].to_bits(), subnormal.to_bits());
    assert_eq!(got_f64[2].to_bits(), px0[2].to_bits());
    assert_eq!(got_f64[3].to_bits(), 1.0_f64.to_bits());
    assert_eq!(got_f64[4].to_bits(), px1[0].to_bits());
    assert_eq!(got_f64[5].to_bits(), px1[1].to_bits());
    assert_eq!(got_f64[6].to_bits(), px1[2].to_bits());
    assert_eq!(got_f64[7].to_bits(), 1.0_f64.to_bits());
    assert!(dst_padded[64..].iter().all(|&b| b == 0xA5));

    // 2. ImagePlan: execute & execute_into canonicalize unverified Opaque F64, preserving padded stride slack.
    let img_plan = ImagePlan::build(
        &op_rgba_f64,
        &op_rgba_f64,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
    )
    .unwrap();
    let out_buf = img_plan.execute(&src_buf).unwrap();
    assert!(out_buf.attached_claims().all_opaque);
    assert_eq!(out_buf.row_samples::<f64>(0).unwrap()[3], 1.0);
    assert_eq!(out_buf.row_samples::<f64>(0).unwrap()[7], 1.0);
    assert_eq!(
        out_buf.row_samples::<f64>(0).unwrap()[0].to_bits(),
        (-0.0_f64).to_bits()
    );

    // Strided destination padding beyond active row bytes remains untouched.
    let mut padded_storage = vec![0xCDu8; 128];
    let mut strided_dst = PixelViewMut::new(&mut padded_storage, 2, 1, 128, &op_rgba_f64).unwrap();
    img_plan.execute_into(&src_buf, &mut strided_dst).unwrap();
    assert_eq!(strided_dst.as_view().row_samples::<f64>(0).unwrap()[3], 1.0);
    assert!(padded_storage[64..].iter().all(|&b| b == 0xCD));

    // 3. OutputPlan: unverified Opaque F64 returns canonicalized Owned buffer; verified bypass returns Borrowed!
    let out_plan = OutputPlan::build(
        &op_rgba_f64,
        &op_rgba_f64,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::CicpOnly,
    )
    .unwrap();
    let ready_view = out_plan
        .execute_view(src_buf.as_view(), &ColorOrigin::assumed())
        .unwrap();
    assert!(matches!(ready_view.pixels(), PixelCow::Owned(_)));
    assert_eq!(
        ready_view.pixels().as_view().row_samples::<f64>(0).unwrap()[3],
        1.0
    );

    let ready_buf = out_plan.execute_buf(src_buf.clone()).unwrap();
    assert_eq!(
        ready_buf.pixels().as_view().row_samples::<f64>(0).unwrap()[3],
        1.0
    );

    // Verified bypass: when all_opaque is attached, RowPlan is identity and OutputPlan borrows zero-copy.
    let mut verified_buf = src_buf.clone();
    verified_buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));
    let verified_policy =
        ConvertPolicy::lossless().with_source_claims(SampleClaims::NONE.with_all_opaque(true));
    let verified_row_plan =
        RowPlan::build(&op_rgba_f64, &op_rgba_f64, &verified_policy, None).unwrap();
    assert!(verified_row_plan.is_identity());
    let ready_verified = out_plan
        .execute_view(verified_buf.as_view(), &ColorOrigin::assumed())
        .unwrap();
    assert!(matches!(ready_verified.pixels(), PixelCow::Borrowed(_)));
    // Verified bypass intentionally does not touch stored bytes.
    assert_eq!(
        ready_verified
            .pixels()
            .as_view()
            .row_samples::<f64>(0)
            .unwrap()[3],
        0.0
    );

    // 4. Other unverified identical Opaque layouts: CMYKA U8/F32, CmykaInverted U16, Icc, Untagged, U32, I16, RGB10A2, P010.
    // CMYKA U8
    let cmyka_u8 = PixelFormat::new(
        SampleLayout::new(SampleType::U8, ChannelOrder::Cmyka),
        ColorSpace::Cmyk {
            icc: None,
            inverted: false,
            alpha: AlphaMode::Opaque,
        },
    )
    .unwrap();
    let cmyka_src = PixelBuf::from_bytes(vec![11, 22, 33, 44, 0], 1, 1, cmyka_u8.clone()).unwrap();
    let cmyka_out = cmyka_src
        .convert_to(&cmyka_u8, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(cmyka_out.row(0), &[11, 22, 33, 44, 255]);
    assert!(cmyka_out.attached_claims().all_opaque);

    // CMYKA F32
    let cmyka_f32 = PixelFormat::new(
        SampleLayout::new(SampleType::F32, ChannelOrder::Cmyka),
        ColorSpace::Cmyk {
            icc: None,
            inverted: false,
            alpha: AlphaMode::Opaque,
        },
    )
    .unwrap();
    let cmyka_f32_src =
        PixelBuf::from_samples(vec![0.1_f32, 0.2, 0.3, 0.4, 0.0], 1, 1, cmyka_f32.clone()).unwrap();
    let cmyka_f32_out = cmyka_f32_src
        .convert_to(&cmyka_f32, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(
        cmyka_f32_out.row_samples::<f32>(0).unwrap(),
        &[0.1, 0.2, 0.3, 0.4, 1.0]
    );

    // CmykaInverted U16
    let cmyka_inv_u16 = PixelFormat::new(
        SampleLayout::new(SampleType::U16, ChannelOrder::CmykaInverted),
        ColorSpace::Cmyk {
            icc: None,
            inverted: true,
            alpha: AlphaMode::Opaque,
        },
    )
    .unwrap();
    let cmyka_inv_src =
        PixelBuf::from_samples(vec![100u16, 200, 300, 400, 7], 1, 1, cmyka_inv_u16.clone())
            .unwrap();
    let cmyka_inv_out = cmyka_inv_src
        .convert_to(&cmyka_inv_u16, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(
        cmyka_inv_out.row_samples::<u16>(0).unwrap(),
        &[100, 200, 300, 400, u16::MAX]
    );

    // Active ICC CMYKA U8 (without any CMS backend!)
    let cmyk_icc = build_minimal_icc(b"CMYK", b"Lab ", &[]);
    let icc_cmyka = PixelFormat::new(
        SampleLayout::new(SampleType::U8, ChannelOrder::Cmyka),
        ColorSpace::from_icc(cmyk_icc, AlphaMode::Opaque, RenderingIntent::Perceptual).unwrap(),
    )
    .unwrap();
    let icc_cmyka_src =
        PixelBuf::from_bytes(vec![5, 6, 7, 8, 12], 1, 1, icc_cmyka.clone()).unwrap();
    let icc_cmyka_out = icc_cmyka_src
        .convert_to(&icc_cmyka, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(icc_cmyka_out.row(0), &[5, 6, 7, 8, 255]);

    // Untagged RGBA8
    let untagged_rgba8 = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::Untagged {
            total_channels: 4,
            alpha: AlphaMode::Opaque,
        },
    )
    .unwrap();
    let untagged_src =
        PixelBuf::from_bytes(vec![9, 8, 7, 0], 1, 1, untagged_rgba8.clone()).unwrap();
    let untagged_out = untagged_src
        .convert_to(&untagged_rgba8, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(untagged_out.row(0), &[9, 8, 7, 255]);

    // Untagged I16 RGBA
    let untagged_i16 = PixelFormat::new(
        SampleLayout::new(SampleType::I16, ChannelOrder::Rgba),
        ColorSpace::Untagged {
            total_channels: 4,
            alpha: AlphaMode::Opaque,
        },
    )
    .unwrap();
    let i16_src =
        PixelBuf::from_samples(vec![-100i16, 0, 1234, -5], 1, 1, untagged_i16.clone()).unwrap();
    let i16_out = i16_src
        .convert_to(&untagged_i16, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(
        i16_out.row_samples::<i16>(0).unwrap(),
        &[-100, 0, 1234, i16::MAX]
    );

    // Packed-word RGB10A2 Opaque
    let op_10a2 = PixelFormat::new(
        SampleLayout::RGB10A2,
        ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let raw_10a2_word: u32 = 0x155 | (0x2AA << 10) | (0x333 << 20); // alpha bits = 0
    let src_10a2 =
        PixelBuf::from_bytes(raw_10a2_word.to_ne_bytes().to_vec(), 1, 1, op_10a2.clone()).unwrap();
    let out_10a2 = src_10a2
        .convert_to(&op_10a2, &ConvertPolicy::lossless())
        .unwrap();
    let got_10a2 = u32::from_ne_bytes(out_10a2.row(0).try_into().unwrap());
    assert_eq!(got_10a2, raw_10a2_word | (0b11 << 30));

    // P010 RGBA16 Opaque
    let op_p010 = PixelFormat::new(
        SampleLayout::RGBA16
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let src_p010 = PixelBuf::from_bytes(
        bytemuck::cast_slice(&[0x1240u16, 0x3480, 0x56C0, 0x0000]).to_vec(),
        1,
        1,
        op_p010.clone(),
    )
    .unwrap();
    let out_p010 = src_p010
        .convert_to(&op_p010, &ConvertPolicy::lossless())
        .unwrap();
    assert_eq!(
        bytemuck::cast_slice::<u8, u16>(out_p010.row(0)),
        &[0x1240u16, 0x3480, 0x56C0, 0xFFC0]
    );
}

#[test]
fn active_icc_lab_xyz_ycbr_identity_passthrough_and_rgb_custom_signaling() {
    // 1. Legitimate XYZ, Lab, and YCbr active ICC profiles pass through OutputPlan on identity.
    for (sig, layout) in [
        (
            b"XYZ ",
            SampleLayout::new(SampleType::F32, ChannelOrder::Xyz),
        ),
        (
            b"Lab ",
            SampleLayout::new(SampleType::F32, ChannelOrder::Perceptual3),
        ),
        (
            b"YCbr",
            SampleLayout::new(SampleType::U8, ChannelOrder::Generic(3)),
        ),
    ] {
        let icc = build_minimal_icc(sig, b"XYZ ", &[]);
        let color = ColorSpace::from_icc(icc.clone(), AlphaMode::None, RenderingIntent::Perceptual)
            .unwrap();
        let fmt = PixelFormat::new(layout, color).unwrap();
        let buf = PixelBuf::new(2, 2, fmt.clone())
            .unwrap()
            .with_origin(ColorOrigin::from_icc(icc.clone()));

        for mode in [
            OutputSignaling::Auto,
            OutputSignaling::IccOnly,
            OutputSignaling::PreserveOrigin,
            OutputSignaling::ExplicitIcc(icc.clone()),
        ] {
            let plan = OutputPlan::build(
                &fmt,
                &fmt,
                &ConvertPolicy::lossless(),
                PeakSource::Measured,
                mode,
            )
            .unwrap();
            let ready = plan.execute_buf(buf.clone()).unwrap();
            assert_eq!(ready.cicp(), None);
            assert_eq!(ready.icc(), Some(icc.as_ref()));
        }
    }

    // 2. RgbCustom rejects conflicting sRGB CICP tag + gamma 1.8 TRC profile!
    let srgb_custom_primaries = Primaries::Bt709.to_custom().unwrap();
    let rgb_custom_srgb = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb_custom(
            srgb_custom_primaries,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let m_d50 = srgb_custom_primaries.to_icc_d50_matrix_f64().unwrap();
    let r_xyz = xyz_tag(m_d50[0][0], m_d50[1][0], m_d50[2][0]);
    let g_xyz = xyz_tag(m_d50[0][1], m_d50[1][1], m_d50[2][1]);
    let b_xyz = xyz_tag(m_d50[0][2], m_d50[1][2], m_d50[2][2]);
    let gamma_18 = curv_gamma_tag((1.8 * 256.0_f64).round() as u16); // 1.8 != sRGB!
    let srgb_cicp = cicp_tag(Cicp::SRGB);
    let conflicting_icc = build_minimal_icc(
        b"RGB ",
        b"XYZ ",
        &[
            (b"rXYZ", &r_xyz),
            (b"gXYZ", &g_xyz),
            (b"bXYZ", &b_xyz),
            (b"rTRC", &gamma_18),
            (b"gTRC", &gamma_18),
            (b"bTRC", &gamma_18),
            (b"cicp", &srgb_cicp),
        ],
    );
    assert_eq!(
        *OutputPlan::build(
            &rgb_custom_srgb,
            &rgb_custom_srgb,
            &ConvertPolicy::lossless(),
            PeakSource::Measured,
            OutputSignaling::ExplicitIcc(conflicting_icc.clone()),
        )
        .unwrap_err()
        .error(),
        ConvertError::OutputSignalingMismatch
    );
    let preserve_plan = OutputPlan::build(
        &rgb_custom_srgb,
        &rgb_custom_srgb,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::PreserveOrigin,
    )
    .unwrap();
    assert_eq!(
        *preserve_plan
            .resolve_signaling(&ColorOrigin::from_icc(conflicting_icc.clone()))
            .unwrap_err()
            .error(),
        ConvertError::OutputSignalingMismatch
    );

    // That same arbitrary profile remains usable through explicit active ColorSpace::Icc!
    let active_custom_icc = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::from_icc(
            conflicting_icc.clone(),
            AlphaMode::None,
            RenderingIntent::Perceptual,
        )
        .unwrap(),
    )
    .unwrap();
    let active_plan = OutputPlan::build(
        &active_custom_icc,
        &active_custom_icc,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::ExplicitIcc(conflicting_icc.clone()),
    )
    .unwrap();
    assert_eq!(
        active_plan
            .resolve_signaling(&ColorOrigin::assumed())
            .unwrap()
            .icc(),
        Some(conflicting_icc.as_ref())
    );

    // 3. Qualified positive control for RgbCustom: Display P3 CustomPrimaries + Transfer::Srgb
    // accepts qualified MatrixTrcSubstitution P3 ICC profile.
    let p3_custom = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb_custom(
            CustomPrimaries::new(
                (0.680, 0.320),
                (0.265, 0.690),
                (0.150, 0.060),
                (0.3127, 0.3290),
            )
            .unwrap(),
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let qualified_p3_icc: Arc<[u8]> = Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V4);
    let ok_plan = OutputPlan::build(
        &p3_custom,
        &p3_custom,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::ExplicitIcc(qualified_p3_icc.clone()),
    )
    .unwrap();
    let sig = ok_plan.resolve_signaling(&ColorOrigin::assumed()).unwrap();
    assert_eq!(sig.cicp(), None);
    assert_eq!(sig.icc(), Some(qualified_p3_icc.as_ref()));

    // Matching transfer (sRGB) with wrong colorants (Display P3 profile on BT.709 RgbCustom) is rejected.
    assert_eq!(
        *OutputPlan::build(
            &rgb_custom_srgb,
            &rgb_custom_srgb,
            &ConvertPolicy::lossless(),
            PeakSource::Measured,
            OutputSignaling::ExplicitIcc(qualified_p3_icc),
        )
        .unwrap_err()
        .error(),
        ConvertError::OutputSignalingMismatch
    );
}

#[test]
fn output_signaling_exact_modes_icc_only_cicp_and_icc_and_auto() {
    // Display P3: Auto emits both CICP and ICC; CicpOnly emits CICP only; IccOnly emits ICC ONLY;
    // CicpAndIcc emits both; Strip emits neither.
    let p3 = PixelFormat::RGB8_DISPLAY_P3;

    let auto_sig = OutputPlan::build(
        &p3,
        &p3,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::Auto,
    )
    .unwrap()
    .resolve_signaling(&ColorOrigin::assumed())
    .unwrap();
    assert_eq!(auto_sig.cicp(), Some(Cicp::DISPLAY_P3));
    assert!(auto_sig.icc().is_some());

    let icc_only_sig = OutputPlan::build(
        &p3,
        &p3,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::IccOnly,
    )
    .unwrap()
    .resolve_signaling(&ColorOrigin::assumed())
    .unwrap();
    assert_eq!(icc_only_sig.cicp(), None, "IccOnly must not emit CICP");
    assert!(icc_only_sig.icc().is_some());

    let both_sig = OutputPlan::build(
        &p3,
        &p3,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::CicpAndIcc,
    )
    .unwrap()
    .resolve_signaling(&ColorOrigin::assumed())
    .unwrap();
    assert_eq!(both_sig.cicp(), Some(Cicp::DISPLAY_P3));
    assert!(both_sig.icc().is_some());

    let strip_sig = OutputPlan::build(
        &p3,
        &p3,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::Strip,
    )
    .unwrap()
    .resolve_signaling(&ColorOrigin::assumed())
    .unwrap();
    assert_eq!(strip_sig.cicp(), None);
    assert_eq!(strip_sig.icc(), None);

    // Adobe RGB has ICC but no CICP: IccOnly succeeds (None, Some), CicpAndIcc refuses!
    let adobe = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::Rgb {
            primaries: Primaries::AdobeRgb,
            transfer: Transfer::AdobeRgb,
            range: SignalRange::Full,
            alpha: AlphaMode::None,
            diffuse_white: None,
        },
    )
    .unwrap();
    let adobe_icc = OutputPlan::build(
        &adobe,
        &adobe,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::IccOnly,
    )
    .unwrap()
    .resolve_signaling(&ColorOrigin::assumed())
    .unwrap();
    assert_eq!(adobe_icc.cicp(), None);
    assert!(adobe_icc.icc().is_some());
    assert_eq!(
        *OutputPlan::build(
            &adobe,
            &adobe,
            &ConvertPolicy::lossless(),
            PeakSource::Measured,
            OutputSignaling::CicpAndIcc,
        )
        .unwrap_err()
        .error(),
        ConvertError::OutputSignalingUnavailable
    );

    // sRGB has CICP but no bundled ICC: Auto emits (Some(SRGB), None); CicpAndIcc refuses!
    let srgb = PixelFormat::RGB8_SRGB;
    let srgb_auto = OutputPlan::build(
        &srgb,
        &srgb,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::Auto,
    )
    .unwrap()
    .resolve_signaling(&ColorOrigin::assumed())
    .unwrap();
    assert_eq!(srgb_auto.cicp(), Some(Cicp::SRGB));
    assert_eq!(srgb_auto.icc(), None);
    assert_eq!(
        *OutputPlan::build(
            &srgb,
            &srgb,
            &ConvertPolicy::lossless(),
            PeakSource::Measured,
            OutputSignaling::CicpAndIcc,
        )
        .unwrap_err()
        .error(),
        ConvertError::OutputSignalingUnavailable
    );
}

#[test]
fn planar_capture_validates_declared_metadata_before_writes_and_allows_untagged_or_overrides() {
    let src = PixelBuf::new_signal_white(4, 4, PixelFormat::RGB8_SRGB).unwrap();
    let yuv_planes = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ];
    let spec_bt709_narrow = PlanarCaptureSpec::full_frame(
        4,
        4,
        yuv_planes,
        ChromaSiting::Left,
        Cicp::new(1, 13, 1, false), // BT.709 primaries, sRGB transfer, BT.709 matrix, Narrow range
    );
    let plan = PlanarCapturePlan::build(
        src.format(),
        spec_bt709_narrow,
        &ConvertPolicy::permissive(),
    )
    .unwrap();
    let mut scratch = CaptureScratch::owned();

    let make_sentinels = || (vec![0xAAu8; 16], vec![0xBBu8; 4], vec![0xCCu8; 4]);

    // 1. Conflicting matrix (BT.601 on BT.709 capture) -> rejected BEFORE any plane write!
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuv_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuv_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuv_planes[2]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT601);
        let err = plan
            .execute(src.as_view(), &mut dst, &mut scratch)
            .unwrap_err();
        assert_eq!(*err.error(), ConvertError::UnsupportedRoute);
        drop(dst);
        assert!(y.iter().all(|&b| b == 0xAA));
        assert!(cb.iter().all(|&b| b == 0xBB));
        assert!(cr.iter().all(|&b| b == 0xCC));
    }

    // 2. Conflicting effective range (Full ColorSpace::SRGB with no narrow override) -> rejected with unchanged sentinels!
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuv_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuv_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuv_planes[2]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_color(ColorSpace::SRGB);
        let err = plan
            .execute(src.as_view(), &mut dst, &mut scratch)
            .unwrap_err();
        assert_eq!(*err.error(), ConvertError::UnsupportedRoute);
        drop(dst);
        assert!(y.iter().all(|&b| b == 0xAA));
        assert!(cb.iter().all(|&b| b == 0xBB));
        assert!(cr.iter().all(|&b| b == 0xCC));
    }

    // 3. Conflicting photometry (Display P3 color on BT.709 capture) -> rejected with unchanged sentinels!
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuv_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuv_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuv_planes[2]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_color(ColorSpace::DISPLAY_P3)
        .with_range_override(SignalRange::Narrow);
        let err = plan
            .execute(src.as_view(), &mut dst, &mut scratch)
            .unwrap_err();
        assert_eq!(*err.error(), ConvertError::UnsupportedRoute);
        drop(dst);
        assert!(y.iter().all(|&b| b == 0xAA));
        assert!(cb.iter().all(|&b| b == 0xBB));
        assert!(cr.iter().all(|&b| b == 0xCC));
    }

    // 4. Untagged borrowed destination (only matching chroma_siting) succeeds!
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuv_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuv_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuv_planes[2]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left);
        plan.execute(src.as_view(), &mut dst, &mut scratch).unwrap();
        drop(dst);
        assert!(y.iter().all(|&b| b == 235));
        assert!(cb.iter().all(|&b| b == 128));
        assert!(cr.iter().all(|&b| b == 128));
    }

    // 5. Authoritative separate override (ColorSpace::SRGB + Narrow range override + BT709 matrix) succeeds!
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuv_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuv_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuv_planes[2]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_color(ColorSpace::SRGB)
        .with_range_override(SignalRange::Narrow)
        .with_matrix_coefficients(MatrixCoefficients::BT709);
        plan.execute(src.as_view(), &mut dst, &mut scratch).unwrap();
        drop(dst);
        assert!(y.iter().all(|&b| b == 235));
    }

    // 6. Conflicting effective alpha (Premultiplied override on Straight alpha capture) -> rejected with unchanged sentinels!
    let src_rgba = PixelBuf::new_signal_white(4, 4, PixelFormat::RGBA8_SRGB).unwrap();
    let yuva_planes = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
    ];
    let spec_yuva = PlanarCaptureSpec::full_frame(
        4,
        4,
        yuva_planes,
        ChromaSiting::Left,
        Cicp::new(1, 13, 1, false),
    )
    .with_alpha(AlphaMode::Straight);
    let plan_yuva =
        PlanarCapturePlan::build(src_rgba.format(), spec_yuva, &ConvertPolicy::permissive())
            .unwrap();
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut a = vec![0xDDu8; 16];
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuva_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuva_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuva_planes[2]).unwrap(),
                PlaneViewMut::new(&mut a, 4, 4, 4, yuva_planes[3]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_color(ColorSpace::SRGB)
        .with_range_override(SignalRange::Narrow)
        .with_alpha_override(AlphaMode::Premultiplied);
        let err = plan_yuva
            .execute(src_rgba.as_view(), &mut dst, &mut scratch)
            .unwrap_err();
        assert_eq!(*err.error(), ConvertError::UnsupportedRoute);
        drop(dst);
        assert!(y.iter().all(|&b| b == 0xAA));
        assert!(a.iter().all(|&b| b == 0xDD));
    }
    // Matching alpha override succeeds!
    {
        let (mut y, mut cb, mut cr) = make_sentinels();
        let mut a = vec![0xDDu8; 16];
        let mut dst = PlanarViewMut::new(
            4,
            4,
            vec![
                PlaneViewMut::new(&mut y, 4, 4, 4, yuva_planes[0]).unwrap(),
                PlaneViewMut::new(&mut cb, 2, 2, 2, yuva_planes[1]).unwrap(),
                PlaneViewMut::new(&mut cr, 2, 2, 2, yuva_planes[2]).unwrap(),
                PlaneViewMut::new(&mut a, 4, 4, 4, yuva_planes[3]).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_color(ColorSpace::SRGB)
        .with_range_override(SignalRange::Narrow)
        .with_alpha_override(AlphaMode::Straight);
        plan_yuva
            .execute(src_rgba.as_view(), &mut dst, &mut scratch)
            .unwrap();
        drop(dst);
        assert!(y.iter().all(|&b| b == 235));
        assert!(a.iter().all(|&b| b == 255));
    }

    // Sanity: verify RowAlign / PixelRect imports aren't needed if unused — exercise padded PixelBuf too.
    let padded_white =
        PixelBuf::new_aligned(4, 4, PixelFormat::RGB8_SRGB, RowAlign::Cache64).unwrap();
    let _cropped = padded_white
        .as_view()
        .crop(PixelRect::new(0, 0, 4, 4))
        .unwrap();
}
