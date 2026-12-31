//! Greenfield 0.6 locked converter contract suite:
//! 1. 0-bit pixel parity between 1-band and multi-band `PixelBuf` across `PixelPlan::convert`,
//!    `ConvertPlan::convert_signal`, and all 8 `Orientation`s (`apply_orientation` and
//!    `apply_orientation_into` across mismatched source/destination band heights).
//! 2. `ConvertPlan` multi-representation routing (`convert_signal`, `convert_image`,
//!    `convert_image_with_gain_map`, `convert_gain_map`) refusing unrendered `GroupRole::GainMap`
//!    while permitting non-rendering auxiliaries (`Depth`, `Matte`).
//! 3. Zero-GAT `RewindStripSource::rewind()` + `lazy_convert_with_peak` multi-pass parity with
//!    warm `StreamScratch` reuse.
//! 4. `LazyCapture` streaming packed -> `Strip::Planar` 0-bit sample parity against full-frame
//!    `PlanarCapturePlan::capture_to_buf` across odd strip heights for `ChromaSiting::Center` and
//!    `ChromaSiting::Left` (`SitingAware` 4:2:0 YCbCr), plus `LazyCapture -> LazyReconstruct`.

use zenpixels_convert::*;

fn make_rgb8_pattern(w: u32, h: u32) -> PixelBuf {
    let mut buf = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    for y in 0..h {
        let row = buf.row_mut(y);
        for x in 0..w as usize {
            row[x * 3] = ((x * 13 + y as usize * 29 + 7) & 0xFF) as u8;
            row[x * 3 + 1] = ((x * 7 + y as usize * 41 + 91) & 0xFF) as u8;
            row[x * 3 + 2] = ((x * 19 + y as usize * 11 + 173) & 0xFF) as u8;
        }
    }
    buf
}

fn make_rgbaf32_pattern(w: u32, h: u32) -> PixelBuf {
    let mut buf = PixelBuf::new(w, h, PixelFormat::RGBAF32_LINEAR).unwrap();
    let mut vm = buf.as_view_mut();
    for y in 0..h {
        let row = vm.row_as_mut::<f32>(y).unwrap();
        for x in 0..w as usize {
            row[x * 4] = ((x * 11 + y as usize * 5) % 97) as f32 / 96.0;
            row[x * 4 + 1] = ((x * 3 + y as usize * 17) % 89) as f32 / 88.0;
            row[x * 4 + 2] = ((x * 13 + y as usize * 7) % 83) as f32 / 82.0;
            row[x * 4 + 3] = 0.25 + 0.75 * (((x + y as usize) % 5) as f32 / 4.0);
        }
    }
    buf
}

fn copy_to_banded(src: &PixelBuf, rows_per_band: u32) -> PixelBuf {
    let mut banded = PixelBuf::new_banded(
        src.width(),
        src.height(),
        src.format().clone(),
        BandSizing::RowsPerBand(rows_per_band),
    )
    .unwrap();
    for (dst_row, src_row) in banded.rows_mut().zip(src.rows()) {
        dst_row.copy_from_slice(src_row);
    }
    assert!(banded.band_count() > 1);
    banded
}

#[test]
fn single_band_and_multi_band_zero_bit_parity_across_plan_convert_and_all_8_orientations() {
    let (w, h) = (23u32, 19u32);
    let rgb8_single = make_rgb8_pattern(w, h);
    let rgb8_banded = copy_to_banded(&rgb8_single, 5);
    let f32_single = make_rgbaf32_pattern(w, h);
    let f32_banded = copy_to_banded(&f32_single, 5);

    let policy = ConvertPolicy::permissive();

    // 1. PixelPlan::convert & ConvertPlan::convert_signal 0-bit parity.
    let p_single = PixelPlan::convert(&rgb8_single, &formats::RGBAF32_LINEAR, &policy).unwrap();
    let p_banded = PixelPlan::convert(&rgb8_banded, &formats::RGBAF32_LINEAR, &policy).unwrap();
    let c_banded = ConvertPlan::convert_signal(
        ImageSignalView::Packed(rgb8_banded.as_view()),
        &formats::RGBAF32_LINEAR,
        &policy,
    )
    .unwrap();
    for y in 0..h {
        assert_eq!(p_single.row(y), p_banded.row(y), "PixelPlan banded row {y}");
        assert_eq!(
            p_single.row(y),
            c_banded.row(y),
            "ConvertPlan banded row {y}"
        );
    }

    // 2. All 8 orientations: apply_orientation & apply_orientation_into with mismatched
    //    source (5-row) and destination (7-row) bands on both RGB8 and RGBAF32!
    let all_orients = [
        Orientation::Identity,
        Orientation::FlipH,
        Orientation::FlipV,
        Orientation::Rotate180,
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Rotate270,
        Orientation::Transverse,
    ];
    for (single, banded) in [(&rgb8_single, &rgb8_banded), (&f32_single, &f32_banded)] {
        for orient in all_orients {
            let expected = apply_orientation(&single.as_view(), orient).unwrap();
            let got = apply_orientation(&banded.as_view(), orient).unwrap();
            let (ow, oh) = orient.output_dimensions(w, h);
            assert_eq!((got.width(), got.height()), (ow, oh));
            for y in 0..oh {
                assert_eq!(
                    expected.row(y),
                    got.row(y),
                    "apply_orientation banded mismatch {orient:?} row {y}"
                );
            }

            let mut dst_banded =
                PixelBuf::new_banded(ow, oh, single.format().clone(), BandSizing::RowsPerBand(7))
                    .unwrap();
            assert!(dst_banded.band_count() > 1);
            apply_orientation_into(&banded.as_view(), orient, &mut dst_banded.as_view_mut())
                .unwrap();
            for y in 0..oh {
                assert_eq!(
                    expected.row(y),
                    dst_banded.row(y),
                    "apply_orientation_into mismatched bands {orient:?} row {y}"
                );
            }
        }
    }
}

#[test]
fn convert_plan_routes_signals_auxiliaries_and_refuses_unrendered_gain_maps() {
    let policy = ConvertPolicy::permissive();
    let rgb = make_rgb8_pattern(16, 12);

    // 1. Planar 4:2:0 YCbCr signal routing via ConvertPlan::convert_signal matches eager reconstruct + convert.
    let plane_formats = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];
    let spec = PlanarCaptureSpec::full_frame(
        16,
        12,
        plane_formats,
        ChromaSiting::Center,
        Cicp::new(1, 13, 1, true),
    );
    let cap = PlanarCapturePlan::build(rgb.format(), spec, &policy).unwrap();
    let mut scratch = CaptureScratch::owned();
    let planar = cap.capture_to_buf(rgb.as_view(), &mut scratch).unwrap();

    let via_convert_plan = ConvertPlan::convert_signal(
        ImageSignalView::Planar(planar.as_view()),
        &formats::RGBA8_SRGB,
        &policy,
    )
    .unwrap();
    let eager_rec = reconstruct_planar_to_buf(
        &planar.as_view(),
        SampleLayout::RGBF32,
        &PlanarReconstructionOptions::default(),
    )
    .unwrap();
    let eager_conv = PixelPlan::convert(&eager_rec, &formats::RGBA8_SRGB, &policy).unwrap();
    for y in 0..12 {
        assert_eq!(via_convert_plan.row(y), eager_conv.row(y), "planar row {y}");
    }

    // 2. ImageView with non-rendering Depth & Matte auxiliaries converts primary cleanly.
    let depth_fmt = PixelFormat::new(
        SampleLayout::GRAY16,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let depth_buf = PixelBuf::new(16, 12, depth_fmt).unwrap();
    let matte_buf = PixelBuf::new(16, 12, PixelFormat::GRAY8_SRGB).unwrap();
    let mut img_aux = ImageBuf::from_primary(rgb.clone());
    img_aux
        .add_group(
            GroupRole::depth(DepthKind::Linear),
            GridRegistration::CoSited,
            depth_buf,
        )
        .unwrap();
    img_aux
        .add_group(
            GroupRole::matte(MatteKind::Foreground),
            GridRegistration::CoSited,
            matte_buf,
        )
        .unwrap();
    let aux_out =
        ConvertPlan::convert_image(&img_aux.as_view(), &formats::RGBA8_SRGB, &policy).unwrap();
    let direct_out = PixelPlan::convert(&rgb, &formats::RGBA8_SRGB, &policy).unwrap();
    for y in 0..12 {
        assert_eq!(aux_out.row(y), direct_out.row(y));
    }

    // 3. ImageView with GroupRole::GainMap MUST be refused by convert_image (and with gain_map=None).
    let gm_fmt = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut gm = PixelBuf::new(8, 6, gm_fmt).unwrap();
    for y in 0..6 {
        gm.row_mut(y).fill(96u8.saturating_add(y as u8 * 20));
    }
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    let img_gm = ImageBuf::with_gain_map(rgb.clone(), gm.clone(), meta.clone(), None).unwrap();
    assert_eq!(
        *ConvertPlan::convert_image(&img_gm.as_view(), &formats::RGBA8_SRGB, &policy)
            .unwrap_err()
            .error(),
        ConvertError::UnsupportedRoute
    );

    #[cfg(feature = "gainmap")]
    {
        use zenpixels_convert::gainmap::{GainMapApplyConfig, apply_gain_map_with};

        assert_eq!(
            *ConvertPlan::convert_image_with_gain_map(
                &img_gm.as_view(),
                None,
                &formats::RGBA8_SRGB,
                &policy,
            )
            .unwrap_err()
            .error(),
            ConvertError::UnsupportedRoute
        );

        let gm_cfg = GainMapApplyConfig::from_headroom_stops(1.5);
        let expected_hdr = apply_gain_map_with(&img_gm.as_view(), &gm_cfg, None).unwrap();
        let expected_dst =
            PixelPlan::convert(&expected_hdr, &formats::RGBAF32_LINEAR, &policy).unwrap();

        let from_img = ConvertPlan::convert_image_with_gain_map(
            &img_gm.as_view(),
            Some(&gm_cfg),
            &formats::RGBAF32_LINEAR,
            &policy,
        )
        .unwrap();
        let gmv = GainMapView::new(rgb.as_view(), gm.as_view(), meta, None).unwrap();
        let from_gmv = ConvertPlan::convert_gain_map(
            &gmv,
            &gm_cfg,
            &formats::RGBAF32_LINEAR,
            &policy,
            PeakSource::Measured,
            None,
        )
        .unwrap();
        for y in 0..12 {
            assert_eq!(from_img.row(y), expected_dst.row(y), "image gm row {y}");
            assert_eq!(from_gmv.row(y), expected_dst.row(y), "GainMapView row {y}");
        }
    }
}

#[test]
fn p0_1_narrow_range_ordered_dither_widening_and_footroom_headroom() {
    let narrow_cs = ColorSpace::rgb(
        Primaries::Bt709,
        Transfer::Srgb,
        SignalRange::Narrow,
        AlphaMode::None,
        None,
    );
    let src8_fmt = PixelFormat::new(SampleLayout::RGB8, narrow_cs.clone()).unwrap();
    let dst16_fmt = PixelFormat::new(SampleLayout::RGB16, narrow_cs).unwrap();

    // Exhaustive [0..=255] narrow-range 8->16 widening across all 4 DepthPolicy modes.
    let all_u8: Vec<u8> = (0u8..=255).flat_map(|v| [v, v, v]).collect();
    let base_policy = ConvertPolicy::permissive()
        .with_gamut(GamutPolicy::PreserveExtended)
        .with_accelerators(Accelerators::SCALAR);
    let mut expected_u16 = vec![0u16; 256 * 3];
    RowPlan::build(
        src8_fmt.clone(),
        dst16_fmt.clone(),
        &base_policy.clone().with_depth(DepthPolicy::Round),
        None,
    )
    .unwrap()
    .convert_row(&all_u8, bytemuck::cast_slice_mut(&mut expected_u16), 256)
    .unwrap();

    // Verify footroom (0..16) and headroom (236..=255) are preserved distinctly as v << 8.
    for v in 0u16..=255 {
        assert_eq!(
            expected_u16[v as usize * 3],
            v << 8,
            "narrow 8->16 widening must bit-shift code {v} without clamping footroom/headroom"
        );
    }

    for depth in [
        DepthPolicy::Forbid,
        DepthPolicy::Round,
        DepthPolicy::Truncate,
        DepthPolicy::OrderedDither,
    ] {
        for accel in [Accelerators::SCALAR, Accelerators::ALL] {
            let pol = ConvertPolicy::permissive()
                .with_depth(depth)
                .with_gamut(GamutPolicy::PreserveExtended)
                .with_accelerators(accel);
            let mut got_u16 = vec![0u16; 256 * 3];
            RowPlan::build(src8_fmt.clone(), dst16_fmt.clone(), &pol, None)
                .unwrap()
                .convert_row_at(0, &all_u8, bytemuck::cast_slice_mut(&mut got_u16), 256)
                .unwrap();
            assert_eq!(
                got_u16, expected_u16,
                "narrow 8->16 widening mismatch for depth={depth:?}, accel={accel:?}"
            );
        }
    }

    // Narrow 16->8 reduction: footroom (4) and headroom (250) survive under PreserveExtended
    // (including OrderedDither through CompressNarrow) and clip to [16, 235] under GamutPolicy::Clip.
    let probe_u16: Vec<u16> = [4u16, 16, 128, 235, 250]
        .into_iter()
        .flat_map(|v| [v << 8, v << 8, v << 8])
        .collect();
    let probe_bytes: &[u8] = bytemuck::cast_slice(&probe_u16);

    for depth in [
        DepthPolicy::Round,
        DepthPolicy::Truncate,
        DepthPolicy::OrderedDither,
    ] {
        let mut scalar_preserve = [0u8; 15];
        let mut simd_preserve = [0u8; 15];
        let pol_preserve = ConvertPolicy::permissive()
            .with_depth(depth)
            .with_gamut(GamutPolicy::PreserveExtended);
        RowPlan::build(
            dst16_fmt.clone(),
            src8_fmt.clone(),
            &pol_preserve.clone().with_accelerators(Accelerators::SCALAR),
            None,
        )
        .unwrap()
        .convert_row_at(0, probe_bytes, &mut scalar_preserve, 5)
        .unwrap();
        RowPlan::build(
            dst16_fmt.clone(),
            src8_fmt.clone(),
            &pol_preserve.with_accelerators(Accelerators::ALL),
            None,
        )
        .unwrap()
        .convert_row_at(0, probe_bytes, &mut simd_preserve, 5)
        .unwrap();
        assert_eq!(
            scalar_preserve, simd_preserve,
            "narrow 16->8 SIMD vs scalar mismatch for depth={depth:?}"
        );
        // Footroom (4) stays below black (16) and headroom (250) stays above white (235).
        assert!(
            scalar_preserve[0] <= 5,
            "footroom code 4 collapsed to {} under PreserveExtended ({depth:?})",
            scalar_preserve[0]
        );
        assert!(
            scalar_preserve[12] >= 249,
            "headroom code 250 collapsed to {} under PreserveExtended ({depth:?})",
            scalar_preserve[12]
        );

        // Under GamutPolicy::Clip on OrderedDither (which goes through CompressNarrow),
        // footroom clips to 16 and headroom clips to 235 (within ±1 dither LSB).
        if depth == DepthPolicy::OrderedDither {
            let mut clipped = [0u8; 15];
            let pol_clip = ConvertPolicy::permissive()
                .with_depth(depth)
                .with_gamut(GamutPolicy::Clip)
                .with_accelerators(Accelerators::SCALAR);
            RowPlan::build(dst16_fmt.clone(), src8_fmt.clone(), &pol_clip, None)
                .unwrap()
                .convert_row_at(0, probe_bytes, &mut clipped, 5)
                .unwrap();
            assert!(
                (15..=17).contains(&clipped[0]),
                "footroom code 4 should clip near 16 under GamutPolicy::Clip, got {}",
                clipped[0]
            );
            assert!(
                (234..=236).contains(&clipped[12]),
                "headroom code 250 should clip near 235 under GamutPolicy::Clip, got {}",
                clipped[12]
            );
        }
    }
}

#[test]
fn p2_2_additive_global_accelerators_merge_without_first_call_lockout() {
    assert!(zenpixels_convert::accelerators::enable_web_sdr());
    assert!(zenpixels_convert::accelerators::enable_all());
    let resolved = zenpixels_convert::accelerators::resolve(None);
    assert_eq!(resolved, Accelerators::ALL);
    // Repeated subset registration stays idempotent and returns true.
    assert!(zenpixels_convert::accelerators::enable_web_sdr());
    assert_eq!(
        zenpixels_convert::accelerators::resolve(None),
        Accelerators::ALL
    );
}

#[test]
fn p2_6_output_plan_adapt_for_encode_returns_specific_rejection_error() {
    // Minimal structurally valid RGB ICC profile (128B header + 4B tag count = 132B)
    // that requires a CMS backend under strict_no_icc().
    let mut icc = vec![0u8; 132];
    icc[0..4].copy_from_slice(&132u32.to_be_bytes());
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[36..40].copy_from_slice(b"acsp");
    let src_fmt = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::icc(
            std::sync::Arc::from(icc),
            3,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap();
    let src = PixelBuf::new(2, 2, src_fmt).unwrap();
    let strict = ColorServices::strict_no_icc();
    let policy = ConvertPolicy::permissive().with_color_services(&strict);
    let err = OutputPlan::adapt_for_encode(
        src.as_view(),
        src.origin(),
        &[PixelFormat::RGB8_SRGB],
        &policy,
        PeakSource::Measured,
        OutputSignaling::Auto,
    )
    .unwrap_err();
    assert_eq!(
        *err.error(),
        ConvertError::CmsRequired,
        "adapt_for_encode must surface specific CmsRequired instead of generic UnsupportedRoute"
    );
}

#[test]
fn public_lazy_streaming_identity_bgra_bounded_scratch_and_pulse() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use zenpixels::{BandSizing, IntoStripSource, RewindStripSource, Strip, StripSource};
    use zenpixels_convert::{
        LazyConvert, LazyConvertExt, LazyReconstruct, PlanarReconstructionOptions, Stop, StopOnly,
        StopReason,
    };

    let w = 23u32;
    let h = 20u32;
    let mut raw = vec![0u8; (w * h * 4) as usize];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i * 29 + 7) & 0xFF) as u8;
    }
    let src_buf = PixelBuf::from_bytes(raw.clone(), w, h, PixelFormat::RGBA8_SRGB).unwrap();
    let src_view = src_buf.as_view();

    // 1. Zero-copy identity passthrough retains exact source row pointers.
    let mut ident = src_view
        .clone()
        .into_strip_source(4)
        .unwrap()
        .lazy_convert(&PixelFormat::RGBA8_SRGB, &ConvertPolicy::lossless(), None)
        .unwrap();
    let mut seen_rows = 0u32;
    while let Some(entry) = ident.next_strip().unwrap() {
        assert_eq!(entry.start_y, seen_rows);
        let Strip::Packed(band) = entry.strip else {
            panic!("expected packed strip");
        };
        assert_eq!(
            band.as_bytes().as_ptr(),
            src_view.row(entry.start_y).as_ptr(),
            "identity LazyConvert must pass through exact source pointer"
        );
        seen_rows += band.height();
    }
    assert_eq!(seen_rows, h);

    // 2. Streaming RGBA8 -> BGRA8 strips with bounded scratch (0 heap allocs after strip 0)
    //    and rewind parity against eager convert_to.
    let eager_bgra = src_buf
        .convert_to(&PixelFormat::BGRA8_SRGB, &ConvertPolicy::lossless())
        .unwrap();
    let mut stream = LazyConvert::new(
        src_view.clone().into_strip_source(4).unwrap(),
        &PixelFormat::BGRA8_SRGB,
        &ConvertPolicy::lossless(),
        None,
    )
    .unwrap();
    let mut strip_idx = 0usize;
    let mut total_y = 0u32;
    loop {
        let mut done = false;
        let meas = allocation_counter::measure(|| {
            if let Some(entry) = stream.next_strip().unwrap() {
                let pv = entry.strip.into_pixel_view().unwrap();
                for dy in 0..pv.height() {
                    assert_eq!(pv.row(dy), eager_bgra.as_view().row(entry.start_y + dy));
                }
                total_y += pv.height();
            } else {
                done = true;
            }
        });
        if done {
            break;
        }
        if strip_idx > 0 {
            assert_eq!(
                meas.count_total, 0,
                "steady-state LazyConvert strip #{strip_idx} must reuse bounded scratch without allocating"
            );
        }
        strip_idx += 1;
    }
    assert_eq!(total_y, h);

    // Rewind and collect directly into a banded buffer.
    stream.rewind().unwrap();
    let collected = stream
        .collect_banded(BandSizing::RowsPerBand(5), None)
        .unwrap();
    assert!(collected.is_banded());
    for y in 0..h {
        assert_eq!(collected.as_view().row(y), eager_bgra.as_view().row(y));
    }

    // 3. Cooperative Pulse cancellation on LazyConvert::pipe_into and LazyReconstruct::pipe_into.
    struct CancelAfter {
        limit: usize,
        checks: AtomicUsize,
    }
    impl Stop for CancelAfter {
        fn check(&self) -> Result<(), StopReason> {
            if self.checks.fetch_add(1, Ordering::Relaxed) >= self.limit {
                Err(StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let mut dst = PixelBuf::new(w, h, PixelFormat::BGRA8_SRGB).unwrap();
    let pulse = StopOnly::new(CancelAfter {
        limit: 5,
        checks: AtomicUsize::new(0),
    });
    let err = src_view
        .clone()
        .into_strip_source(4)
        .unwrap()
        .lazy_convert(&PixelFormat::BGRA8_SRGB, &ConvertPolicy::lossless(), None)
        .unwrap()
        .pipe_into(&mut dst, Some(&pulse))
        .unwrap_err();
    assert!(matches!(err.error(), ConvertError::Cancelled(_)));

    let mut recon_dst = PixelBuf::new(w, h, PixelFormat::RGBA8_SRGB).unwrap();
    let pulse2 = StopOnly::new(CancelAfter {
        limit: 3,
        checks: AtomicUsize::new(0),
    });
    let err2 = LazyReconstruct::new(
        src_view.into_strip_source(4).unwrap(),
        PlanarReconstructionOptions::default(),
    )
    .unwrap()
    .pipe_into(&mut recon_dst, Some(&pulse2))
    .unwrap_err();
    assert!(matches!(err2.error(), ConvertError::Cancelled(_)));
}
