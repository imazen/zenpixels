//! Allocation gates (zero-alloc `RowPlan::convert_row`, O(1) streaming HDR peak
//! measurement with ZERO full-image F32 temp buffer), `BandedBuf` parity,
//! `ImageBuf` ISO 21496-1 gain map roundtrips, and YCbCr P010 reconstruction.

#[cfg(any(
    feature = "gainmap",
    all(feature = "hdr-transfers", feature = "bt2446a")
))]
use zenpixels_convert::DiffuseWhite;
#[cfg(feature = "gainmap")]
use zenpixels_convert::GainMapMetadata;
#[cfg(any(
    feature = "gainmap",
    all(feature = "hdr-transfers", feature = "bt2446a")
))]
use zenpixels_convert::PixelBuf;
#[cfg(feature = "gainmap")]
use zenpixels_convert::gainmap::{GainMapApplyConfig, apply_gain_map_with, extract_gain_map};
use zenpixels_convert::{
    AlphaMode, BitPacking, ColorSpace, ConvertPolicy, PixelFormat, PlanarBuf,
    PlanarReconstructionOptions, PlaneFormat, PlaneRole, Primaries, RowPlan, SampleType,
    SignalRange, Transfer, YcbcrMatrix, reconstruct_planar_f32,
};

#[test]
fn row_plan_convert_row_allocates_zero_bytes() {
    let plan = RowPlan::build(
        PixelFormat::RGB8_SRGB
            .with_primaries(Primaries::DisplayP3)
            .unwrap(),
        PixelFormat::RGB8_SRGB,
        &ConvertPolicy::permissive(),
        None,
    )
    .unwrap();
    let src = vec![128u8; 256 * 3];
    let mut dst = vec![0u8; 256 * 3];

    let info = allocation_counter::measure(|| {
        for y in 0..8 {
            plan.convert_row_at(y, &src, &mut dst, 256).unwrap();
        }
    });
    assert_eq!(
        info.count_total, 0,
        "RowPlan::convert_row must perform ZERO heap allocations (uses 1 KiB stack StripBuf!)"
    );
}

#[cfg(all(feature = "hdr-transfers", feature = "bt2446a"))]
#[test]
fn hdr_to_sdr_measured_peak_streams_without_full_image_allocation_and_matches_banded() {
    use zenpixels_convert::{
        BandSizing, ContentLightLevel, ConvertError, HdrMetadata, LightLevelMethod,
        MasteringDisplay, Nits, PeakSource, PixelPlan, PixelSink, PixelSource,
        measure_content_light_level,
    };
    let (w, h) = (128u32, 128u32); // 128x128 RGBF32 would be 196,608 B
    let mut hdr_buf = PixelBuf::new(w, h, PixelFormat::RGB16_BT2100_PQ).unwrap();
    let mut hdr_banded = PixelBuf::new_banded(
        w,
        h,
        PixelFormat::RGB16_BT2100_PQ,
        BandSizing::MaxBandBytes(16 * 1024),
    )
    .unwrap();
    assert!(hdr_banded.band_count() >= 4);

    // Fill both with identical HDR PQ ramp (peak ~1000 nits ≈ PQ code 0.7518 * 65535 ≈ 49270)
    for y in 0..h {
        let row_dst = hdr_buf.as_view_mut().row_mut(y).len();
        let mut tmp = vec![0u16; row_dst / 2];
        for x in 0..w as usize {
            let v = (((x * 380 + y as usize * 15) % 49270) as u16).max(500);
            tmp[x * 3] = v;
            tmp[x * 3 + 1] = v / 2;
            tmp[x * 3 + 2] = v / 4;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&tmp);
        hdr_buf.as_view_mut().row_mut(y).copy_from_slice(bytes);
        hdr_banded.sink_row_mut(y).unwrap().copy_from_slice(bytes);
    }

    let policy =
        ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
    let plan = PixelPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        PeakSource::Measured,
    )
    .unwrap();

    let mut out_buf = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    let mut out_banded = PixelBuf::new_banded(
        w,
        h,
        PixelFormat::RGB8_SRGB,
        BandSizing::MaxBandBytes(8 * 1024),
    )
    .unwrap();

    // Measure allocations during execute_into (PeakSource::Measured on PQ U16):
    // MUST NOT allocate a full-image F32 intermediate (196 KiB)!
    let alloc_info = allocation_counter::measure(|| {
        plan.execute_into(&hdr_buf, &mut out_buf).unwrap();
    });
    assert!(
        alloc_info.bytes_max < 32 * 1024,
        "streaming HDR peak measurement allocated {} bytes (must stay O(1), well under 32 KiB!)",
        alloc_info.bytes_max
    );

    // BandedBuf produces 0-bit identical pixels to contiguous PixelBuf!
    plan.execute_into(&hdr_banded, &mut out_banded).unwrap();
    for y in 0..h {
        assert_eq!(out_buf.as_view().row(y), out_banded.source_row(y));
    }

    // PeakSource::Declared uses MaxCLL or ST 2086 mastering display, refuses if both absent.
    let plan_decl = PixelPlan::build(
        PixelFormat::RGB16_BT2100_PQ,
        PixelFormat::RGB8_SRGB,
        &policy,
        PeakSource::Declared,
    )
    .unwrap();
    let err = plan_decl.execute(&hdr_buf).unwrap_err();
    assert_eq!(*err.error(), ConvertError::MissingDeclaredPeak);

    let with_cll = hdr_buf.clone().with_hdr(HdrMetadata::new(
        Some(ContentLightLevel::new(1000, 250)),
        Some(MasteringDisplay::HDR10_REFERENCE),
    ));
    assert!(plan_decl.execute(&with_cll).is_ok());

    // CLL measurement agrees with ~1000-nit peak!
    let cll = measure_content_light_level(
        &hdr_buf,
        DiffuseWhite::BT2408,
        None,
        LightLevelMethod::MaxRgb,
    )
    .unwrap();
    assert!(
        (900..=1100).contains(&cll.max_content_light_level),
        "measured MaxCLL should be ~1000 nits, got {}",
        cll.max_content_light_level
    );
}

#[cfg(feature = "gainmap")]
#[test]
fn dual_layer_hdr_gain_map_extract_and_apply_roundtrip() {
    let (w, h) = (16u32, 12u32);
    let mut sdr = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    let mut hdr = PixelBuf::new(
        w,
        h,
        PixelFormat::RGBF32_LINEAR.with_diffuse_white(DiffuseWhite::BT2408),
    )
    .unwrap();

    // Base = sRGB mid-gray (~0.214 linear), HDR = 4x brighter (~0.856 linear = 2.0 stops boost)
    for y in 0..h {
        for px in sdr.as_view_mut().row_mut(y).as_chunks_mut::<3>().0 {
            px.copy_from_slice(&[128, 128, 128]);
        }
        let lin_sdr = linear_srgb::precise::srgb_to_linear(128.0 / 255.0);
        for px in hdr
            .as_view_mut()
            .row_as_mut::<f32>(y)
            .unwrap()
            .as_chunks_mut::<3>()
            .0
        {
            px.copy_from_slice(&[lin_sdr * 4.0, lin_sdr * 4.0, lin_sdr * 4.0]);
        }
    }

    let meta = GainMapMetadata::sdr_to_hdr_stops(2.5).unwrap();
    let dual = extract_gain_map(&sdr.as_view(), &hdr.as_view(), meta).unwrap();

    // At headroom = 0.0 stops -> exact SDR base luminance!
    let at_sdr = apply_gain_map_with(
        &dual.as_view(),
        &GainMapApplyConfig::from_headroom_stops(0.0),
        None,
    )
    .unwrap();
    let expected_sdr = linear_srgb::precise::srgb_to_linear(128.0 / 255.0);
    let got_sdr = at_sdr.as_view().row_as::<f32>(0).unwrap()[0];
    assert!(
        (got_sdr - expected_sdr).abs() < 1e-4,
        "at headroom 0: got {got_sdr}, want {expected_sdr}"
    );

    // At headroom = 2.5 stops -> reconstructed 4x HDR luminance!
    let at_hdr = apply_gain_map_with(
        &dual.as_view(),
        &GainMapApplyConfig::from_headroom_stops(2.5),
        None,
    )
    .unwrap();
    let got_hdr = at_hdr.as_view().row_as::<f32>(0).unwrap()[0];
    assert!(
        (got_hdr - expected_sdr * 4.0).abs() < 0.02,
        "at full headroom: got {got_hdr}, want {}",
        expected_sdr * 4.0
    );
}

#[test]
fn ycbcr_p010_and_8bit_420_to_rgb_f32() {
    // 10-bit P010 semi-planar 4:2:0 narrow-range BT.2020 pure white: Y=940, Cb=512, Cr=512 -> RGB=(1,1,1)
    let specs = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U16)
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
            .try_with_packing(BitPacking::P010)
            .unwrap()
            .with_subsampling(2, 2),
    ];
    let mut planar = PlanarBuf::new_zeroed(8, 6, &specs, zenpixels_convert::RowAlign::Tight)
        .unwrap()
        .with_color(ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ))
        .with_matrix_coefficients(YcbcrMatrix::Bt2020.to_matrix_coefficients());
    let y_packed = BitPacking::P010.pack_code(SampleType::U16, 0, 940) as u16;
    let c_packed = BitPacking::P010.pack_code(SampleType::U16, 0, 512) as u16;
    {
        let mut pvm = planar.try_as_view_mut().unwrap();
        let planes = pvm.planes_mut();
        for y in 0..6 {
            let r = planes[0].row_mut(y);
            for x in 0..8 {
                r[x * 2..x * 2 + 2].copy_from_slice(&y_packed.to_ne_bytes());
            }
        }
        for y in 0..3 {
            let r = planes[1].row_mut(y);
            for x in 0..4 {
                r[x * 4..x * 4 + 2].copy_from_slice(&c_packed.to_ne_bytes());
                r[x * 4 + 2..x * 4 + 4].copy_from_slice(&c_packed.to_ne_bytes());
            }
        }
    }

    let rgb =
        reconstruct_planar_f32(&planar.as_view(), &PlanarReconstructionOptions::nearest()).unwrap();
    let px = rgb.as_view().row_as::<f32>(0).unwrap();
    assert!((px[0] - 1.0).abs() < 1e-4 && (px[1] - 1.0).abs() < 1e-4 && (px[2] - 1.0).abs() < 1e-4);
    assert!(matches!(
        rgb.format().color(),
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            ..
        }
    ));
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_streaming_row_cache_efficiency_zero_alloc_and_banded_parity() {
    use std::cell::Cell;
    use zenpixels_convert::gainmap::{
        GainMapApplier, GainMapApplyConfig, GainMapResample, apply_gain_map_view_with,
    };
    use zenpixels_convert::{AlphaMode, BandSizing, GainMapView, PixelSource, SampleLayout};

    let (w, h) = (32u32, 32u32);
    let (gm_w, gm_h) = (8u32, 8u32);

    let mut base = PixelBuf::new(w, h, PixelFormat::RGBA8_SRGB).unwrap();
    {
        let mut bv = base.as_view_mut();
        for y in 0..h {
            let row = bv.row_mut(y);
            for x in 0..w as usize {
                row[x * 4] = ((x * 7 + y as usize * 5) % 256) as u8;
                row[x * 4 + 1] = ((x * 11 + y as usize * 3 + 40) % 256) as u8;
                row[x * 4 + 2] = ((x * 13 + y as usize * 9 + 90) % 256) as u8;
                row[x * 4 + 3] = ((x * 17 + 64) % 256) as u8;
            }
        }
    }
    let gm_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut gm = PixelBuf::new(gm_w, gm_h, gm_spec.clone()).unwrap();
    for y in 0..gm_h {
        for (x, b) in gm.as_view_mut().row_mut(y).iter_mut().enumerate() {
            *b = ((y as usize * 31 + x * 23 + 17) % 256) as u8;
        }
    }
    let meta = GainMapMetadata::sdr_to_hdr_stops(3.0).unwrap();
    let dual = GainMapView::new(base.as_view(), gm.as_view(), meta, None).unwrap();

    // 1. Sequential Bilinear pull fetches each ¼-res gain-map row AT MOST ONCE (8 total fetches for 32 output rows)!
    let cfg_bi =
        GainMapApplyConfig::from_headroom_stops(2.5).with_resample(GainMapResample::Bilinear);
    let mut applier = GainMapApplier::for_gain_map_view(&dual, &cfg_bi).unwrap();
    let bpp = applier.destination_format().layout().bytes_per_pixel();
    let mut seq_rows: Vec<Vec<u8>> = Vec::new();
    let fetches = Cell::new(0u32);
    let gm_view = gm.as_view();
    for y in 0..h {
        let mut dst = vec![0u8; w as usize * bpp];
        applier
            .apply_row_with_provider(
                y,
                base.as_view().row(y),
                |gy| {
                    fetches.set(fetches.get() + 1);
                    Ok(gm_view.row(gy))
                },
                &mut dst,
            )
            .unwrap();
        seq_rows.push(dst);
    }
    assert_eq!(
        fetches.get(),
        gm_h,
        "Bilinear sequential pull must fetch each gain-map row exactly once ({gm_h}), got {}",
        fetches.get()
    );

    // 2. Non-monotonic & shuffled row access (including Bicubic 4-tap!) must match sequential 0-bit
    //    (proving safe active-range cache eviction never clobbers a tap needed by the current row!).
    for resample in [
        GainMapResample::Bilinear,
        GainMapResample::Bicubic,
        GainMapResample::Shepard,
    ] {
        let cfg = GainMapApplyConfig::from_headroom_stops(2.5).with_resample(resample);
        let ref_buf = apply_gain_map_view_with(&dual, &cfg, None).unwrap();
        let mut app = GainMapApplier::for_gain_map_view(&dual, &cfg).unwrap();
        let mut dst = vec![0u8; w as usize * bpp];

        // Reverse order then pseudo-random order
        for y in (0..h).rev() {
            app.apply_row(y, base.as_view().row(y), &gm_view, &mut dst)
                .unwrap();
            assert_eq!(
                &dst[..],
                ref_buf.as_view().row(y),
                "reverse row {y} mismatch for {resample:?}"
            );
        }
        let shuffled = [17u32, 0, 31, 5, 18, 16, 1, 30, 15, 19, 14, 2, 29, 8, 9, 10];
        for y in shuffled {
            app.apply_row(y, base.as_view().row(y), &gm_view, &mut dst)
                .unwrap();
            assert_eq!(
                &dst[..],
                ref_buf.as_view().row(y),
                "shuffled row {y} mismatch for {resample:?}"
            );
        }

        // 3. Zero heap allocations per apply_row call after construction!
        let allocs = allocation_counter::measure(|| {
            for y in 0..h {
                app.apply_row(y, base.as_view().row(y), &gm_view, &mut dst)
                    .unwrap();
            }
        });
        assert_eq!(
            allocs.count_total, 0,
            "GainMapApplier::apply_row ({resample:?}) must perform ZERO heap allocations, did {}",
            allocs.count_total
        );
    }

    // 4. Banded PixelBuf streaming via apply_into matches single-slab PixelBuf 0-bit!
    let mut banded = PixelBuf::new_banded(
        w,
        h,
        applier.destination_format().clone(),
        BandSizing::MaxBandBytes(4096),
    )
    .unwrap();
    assert!(banded.band_count() >= 4);
    applier
        .apply_into(&base, &gm_view, &mut banded, None)
        .unwrap();
    for y in 0..h {
        assert_eq!(banded.source_row(y), &seq_rows[y as usize][..]);
    }

    // 5. Fused destination_format (RGBAF16, RGBA8 sRGB, and RGB16 PQ when enabled) matches 2-step convert!
    let ref_lin = apply_gain_map_view_with(&dual, &cfg_bi, None).unwrap();
    for target in [PixelFormat::RGBAF16_LINEAR, PixelFormat::RGBA8_SRGB] {
        let cfg_fused = cfg_bi.clone().with_destination_format(target.clone());
        let fused = apply_gain_map_view_with(&dual, &cfg_fused, None).unwrap();
        let two_step = zenpixels_convert::PixelPlan::convert(
            &ref_lin.as_view(),
            target.clone(),
            &ConvertPolicy::working_linear(),
        )
        .unwrap();
        for y in 0..h {
            assert_eq!(
                fused.as_view().row(y),
                two_step.as_view().row(y),
                "fused destination_format {target:?} diverged from 2-step at row {y}"
            );
        }
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_resampling_unit_weights_clamping_and_adversarial_guard() {
    use core::num::NonZeroU32;
    use zenpixels_convert::{
        AlphaMode, GainMapChannels, GainMapColorSpace, GainMapComponent, GainMapView, SampleLayout,
        SignedFraction, UnsignedFraction,
        gainmap::{
            GainMapApplyConfig, GainMapResample, apply_gain_map_view_with,
            display_boost_to_headroom_stops, full_reconstruction_headroom_stops, signed_weight,
        },
    };

    // Helper checks
    assert_eq!(display_boost_to_headroom_stops(1.0), 0.0);
    assert_eq!(display_boost_to_headroom_stops(0.5), 0.0);
    assert_eq!(display_boost_to_headroom_stops(f32::NAN), 0.0);
    assert!((display_boost_to_headroom_stops(4.0) - 2.0).abs() < 1e-6);

    let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    assert!((full_reconstruction_headroom_stops(&meta) - 2.0).abs() < 1e-6);
    assert_eq!(signed_weight(&meta, 0.0), Some(0.0));
    assert_eq!(signed_weight(&meta, 1.0), Some(0.5));
    assert_eq!(signed_weight(&meta, 4.0), Some(1.0));
    assert_eq!(signed_weight(&meta, f32::NAN), None);

    // 1. Constant gain map (all 128) on odd prime dimensions must reconstruct constant across ALL pixels
    //    (interior + all 4 borders) for Bilinear, Bicubic, and Mitchell (unit-sum weight proof!).
    let mut base = PixelBuf::new(23, 19, PixelFormat::RGB8_SRGB).unwrap();
    for y in 0..19 {
        base.as_view_mut().row_mut(y).fill(180);
    }
    let gm_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut gm_const = PixelBuf::new(7, 5, gm_spec.clone()).unwrap();
    for y in 0..5 {
        gm_const.as_view_mut().row_mut(y).fill(128);
    }
    let dual_const =
        GainMapView::new(base.as_view(), gm_const.as_view(), meta.clone(), None).unwrap();
    for resample in [
        GainMapResample::Bilinear,
        GainMapResample::Bicubic,
        GainMapResample::Mitchell,
        GainMapResample::Shepard,
    ] {
        let out = apply_gain_map_view_with(
            &dual_const,
            &GainMapApplyConfig::from_headroom_stops(2.0).with_resample(resample),
            None,
        )
        .unwrap();
        let ref_v = out.as_view().row_as::<f32>(0).unwrap()[0];
        for y in 0..19 {
            for &v in out.as_view().row_as::<f32>(y).unwrap() {
                assert!(
                    (v - ref_v).abs() < 1e-5,
                    "constant gain map drifted at {resample:?}: {v} vs {ref_v}"
                );
            }
        }
    }

    // 2. Sharp step edge (0 left, 255 right) with Bicubic/Mitchell must clamp overshoot to [0, 1]
    //    so reconstructed luminance stays strictly within [base_at_min, base_at_max]!
    let mut gm_step = PixelBuf::new(8, 8, gm_spec.clone()).unwrap();
    {
        let mut gv = gm_step.as_view_mut();
        for y in 0..8 {
            let r = gv.row_mut(y);
            for (x, px) in r.iter_mut().enumerate().take(8) {
                *px = if x < 4 { 0 } else { 255 };
            }
        }
    }
    let dual_step = GainMapView::new(base.as_view(), gm_step.as_view(), meta, None).unwrap();
    let lin_180 = linear_srgb::precise::srgb_to_linear(180.0 / 255.0);
    let k = 1.0 / 64.0;
    let min_expected = lin_180 - 1e-4;
    let max_expected = (lin_180 + k) * 4.0 - k + 1e-4;
    for resample in [GainMapResample::Bicubic, GainMapResample::Mitchell] {
        let out = apply_gain_map_view_with(
            &dual_step,
            &GainMapApplyConfig::from_headroom_stops(2.0).with_resample(resample),
            None,
        )
        .unwrap();
        for y in 0..19 {
            for &v in out.as_view().row_as::<f32>(y).unwrap() {
                assert!(
                    v >= min_expected && v <= max_expected,
                    "{resample:?} overshoot escaped [min, max]: {v} not in [{min_expected}, {max_expected}]"
                );
            }
        }
    }

    // 3. Adversarial ±40-stop metadata must be clamped to ±30 stops (finite output, no Inf/NaN).
    let adv_comp = GainMapComponent::new(
        SignedFraction::new(-40, NonZeroU32::new(1).unwrap()),
        SignedFraction::new(40, NonZeroU32::new(1).unwrap()),
        UnsignedFraction::ONE,
        SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
        SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
    )
    .unwrap();
    let adv_meta = GainMapMetadata::new(
        GainMapChannels::Shared(adv_comp),
        UnsignedFraction::ZERO,
        UnsignedFraction::new(40, NonZeroU32::new(1).unwrap()),
        GainMapColorSpace::Base,
    )
    .unwrap();
    let dual_adv = GainMapView::new(base.as_view(), gm_step.as_view(), adv_meta, None).unwrap();
    let out_adv = apply_gain_map_view_with(
        &dual_adv,
        &GainMapApplyConfig::from_headroom_stops(40.0).with_resample(GainMapResample::Bilinear),
        None,
    )
    .unwrap();
    for y in 0..19 {
        for &v in out_adv.as_view().row_as::<f32>(y).unwrap() {
            assert!(
                v.is_finite(),
                "adversarial ±40-stop metadata produced non-finite {v}"
            );
        }
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_row_extractor_streaming_and_contract_33() {
    use zenpixels_convert::SampleLayout;
    use zenpixels_convert::gainmap::{GainMapExtractConfig, GainMapRowExtractor};

    // Configure grid [0, 4] stops with alternate_hdr_headroom = 2.0 stops, then feed 3.0-stop pixels:
    // contract #33: `metadata()` keeps exact grid, `build_metadata_widening_headroom()` widens
    // alternate_hdr_headroom to ~3.0 stops while leaving min_gain/max_gain untouched!
    let cfg = GainMapExtractConfig::default()
        .with_gain_range_stops(0.0, 4.0)
        .with_headroom_stops(0.0, 2.0)
        .with_offsets(0.0, 0.0);
    let mut ext = GainMapRowExtractor::from_config(&cfg, Primaries::Bt709).unwrap();
    assert_eq!(ext.observed_gain_stops(), None);

    // 4-channel RGBA linear input: pixel 0 = 1x (0 stops), pixel 1 = 8x (3.0 stops)
    let base_rgba = [0.25f32, 0.25, 0.25, 0.5, 0.25, 0.25, 0.25, 1.0];
    let hdr_rgba = [0.25f32, 0.25, 0.25, 0.5, 2.0, 2.0, 2.0, 1.0];
    let mut gm_row = [0u8; 2];
    ext.encode_row_linear_f32(
        &base_rgba,
        &hdr_rgba,
        zenpixels_convert::gainmap::LinearInputChannels::Rgba,
        SampleLayout::GRAY8,
        &mut gm_row,
    )
    .unwrap();

    assert_eq!(gm_row[0], 0);
    // 3.0 / 4.0 * 255 = 191.25 -> 191
    assert!((i32::from(gm_row[1]) - 191).abs() <= 1, "got {}", gm_row[1]);

    let (obs_min, obs_max) = ext.observed_gain_stops().unwrap();
    assert!(obs_min.abs() < 1e-4 && (obs_max - 3.0).abs() < 1e-4);

    let exact_meta = ext.metadata();
    assert!((exact_meta.alternate_hdr_headroom().to_f32() - 2.0).abs() < 1e-5);
    assert!((exact_meta.channel(0).max_gain_stops().to_f32() - 4.0).abs() < 1e-5);

    let widened = ext.build_metadata_widening_headroom();
    assert!(
        (widened.alternate_hdr_headroom().to_f32() - 3.0).abs() < 1e-3,
        "contract #33 should widen alternate headroom to ~3.0, got {}",
        widened.alternate_hdr_headroom().to_f32()
    );
    // Grid bounds MUST remain exact (4.0) so quantized bytes stay faithful!
    assert!((widened.channel(0).max_gain_stops().to_f32() - 4.0).abs() < 1e-5);

    // 3-channel Reverse mode (HDR base -> SDR alternate): log2(sdr/hdr) negated -> positive stops
    let rev_cfg = GainMapExtractConfig::default()
        .with_multi_channel(true)
        .with_gain_range_stops(0.0, 3.0)
        .with_headroom_stops(3.0, 0.0)
        .with_offsets(0.0, 0.0);
    let mut rev_ext = GainMapRowExtractor::from_config(&rev_cfg, Primaries::DisplayP3).unwrap();
    let hdr_base = [2.0f32, 1.0, 0.5];
    let sdr_alt = [0.5f32, 0.5, 0.5]; // ratios: 1/4 (-2 stops -> +2), 1/2 (-1 -> +1), 1 (0)
    let mut rev_row = [0u8; 3];
    rev_ext
        .encode_row_linear_f32(
            &hdr_base,
            &sdr_alt,
            zenpixels_convert::gainmap::LinearInputChannels::Rgb,
            SampleLayout::RGB8,
            &mut rev_row,
        )
        .unwrap();
    assert!(
        (i32::from(rev_row[0]) - 170).abs() <= 1,
        "R: {}",
        rev_row[0]
    ); // 2/3 * 255 = 170
    assert!((i32::from(rev_row[1]) - 85).abs() <= 1, "G: {}", rev_row[1]); // 1/3 * 255 = 85
    assert_eq!(rev_row[2], 0);
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_extract_only_subsampling_content_fit_10bit_alternate_and_stop() {
    use zenpixels_convert::{
        ConvertError, GainMapColorSpace, Stop, StopOnly, StopReason,
        gainmap::{
            CONTENT_FIT_MIN_SPAN_STOPS, GainMapApplyConfig, GainMapDownsample,
            GainMapExtractConfig, GainMapResample, extract_gain_map_only,
        },
    };

    use core::sync::atomic::{AtomicU32, Ordering};
    struct CancelAfter(AtomicU32);
    impl Stop for CancelAfter {
        fn check(&self) -> Result<(), StopReason> {
            let prev = self.0.load(Ordering::Relaxed);
            if prev == 0 {
                Err(StopReason::Cancelled)
            } else {
                self.0.store(prev - 1, Ordering::Relaxed);
                Ok(())
            }
        }
    }

    let (w, h) = (32u32, 24u32);
    let mut sdr = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    let mut hdr = PixelBuf::new(
        w,
        h,
        PixelFormat::RGBF32_LINEAR.with_diffuse_white(DiffuseWhite::BT2408),
    )
    .unwrap();
    let lin_128 = linear_srgb::precise::srgb_to_linear(128.0 / 255.0);
    {
        let mut sv = sdr.as_view_mut();
        let mut hv = hdr.as_view_mut();
        for y in 0..h {
            sv.row_mut(y).fill(128);
            let hr = hv.row_as_mut::<f32>(y).unwrap();
            for x in 0..w as usize {
                // Left half = 1x (0 stops), right half = 4x (2.0 stops)
                let boost = if x < (w as usize) / 2 { 1.0 } else { 4.0 };
                hr[x * 3] = lin_128 * boost;
                hr[x * 3 + 1] = lin_128 * boost;
                hr[x * 3 + 2] = lin_128 * boost;
            }
        }
    }

    // 1. Subsampled ¼-res extraction (Box, Bilinear, Point) -> 8x6 gain map + roundtrip apply!
    for ds in [
        GainMapDownsample::Box,
        GainMapDownsample::Bilinear,
        GainMapDownsample::Point,
    ] {
        let cfg = GainMapExtractConfig::ultrahdr().with_downsample(ds);
        let (gm_buf, meta) =
            extract_gain_map_only(&sdr.as_view(), &hdr.as_view(), &cfg, None).unwrap();
        assert_eq!((gm_buf.width(), gm_buf.height()), (8, 6));
        let dual = zenpixels_convert::GainMapView::new(
            sdr.as_view(),
            gm_buf.as_view(),
            meta.clone(),
            None,
        )
        .unwrap();
        let rec = zenpixels_convert::gainmap::apply_gain_map_view_with(
            &dual,
            &GainMapApplyConfig::from_headroom_stops(meta.alternate_hdr_headroom().to_f32())
                .with_resample(GainMapResample::Bilinear),
            None,
        )
        .unwrap();
        // Far left (x=0) should be ~1x, far right (x=31) should be ~4x!
        let r0 = rec.as_view().row_as::<f32>(12).unwrap();
        assert!((r0[0] - lin_128).abs() < 0.02, "{ds:?} left={}", r0[0]);
        assert!(
            (r0[31 * 3] - lin_128 * 4.0).abs() < 0.05,
            "{ds:?} right={}",
            r0[31 * 3]
        );
    }

    // 2. 2-pass content_fit narrows a wide [0, 5]-stop grid down to the observed ~[0, 2]-stop range!
    let cfg_fit = GainMapExtractConfig::default()
        .with_gain_range_stops(0.0, 5.0)
        .with_headroom_stops(0.0, 5.0)
        .with_offsets(0.0, 0.0)
        .with_content_fit(true);
    let (_gm_fit, meta_fit) =
        extract_gain_map_only(&sdr.as_view(), &hdr.as_view(), &cfg_fit, None).unwrap();
    assert!(
        (meta_fit.channel(0).min_gain_stops().to_f32() - 0.0).abs() < 1e-3,
        "min={}",
        meta_fit.channel(0).min_gain_stops().to_f32()
    );
    assert!(
        (meta_fit.channel(0).max_gain_stops().to_f32() - 2.0).abs() < 1e-2,
        "content_fit should narrow 5.0 grid to ~2.0 stops, got {}",
        meta_fit.channel(0).max_gain_stops().to_f32()
    );

    // Uniform image with content_fit enforces CONTENT_FIT_MIN_SPAN_STOPS!
    let mut hdr_flat = PixelBuf::new(
        8,
        8,
        PixelFormat::RGBF32_LINEAR.with_diffuse_white(DiffuseWhite::BT2408),
    )
    .unwrap();
    let mut sdr_flat = PixelBuf::new(8, 8, PixelFormat::RGB8_SRGB).unwrap();
    for y in 0..8 {
        sdr_flat.as_view_mut().row_mut(y).fill(128);
        hdr_flat
            .as_view_mut()
            .row_as_mut::<f32>(y)
            .unwrap()
            .fill(lin_128);
    }
    let (_, meta_flat) =
        extract_gain_map_only(&sdr_flat.as_view(), &hdr_flat.as_view(), &cfg_fit, None).unwrap();
    let span = meta_flat.channel(0).max_gain_stops().to_f32()
        - meta_flat.channel(0).min_gain_stops().to_f32();
    assert!(
        span >= CONTENT_FIT_MIN_SPAN_STOPS - 1e-5,
        "uniform content_fit span {span} must be >= {CONTENT_FIT_MIN_SPAN_STOPS}"
    );

    // 3. 10-bit BitPacking::U10_LSB U16 gain map round-trip!
    let cfg_10 = GainMapExtractConfig::default()
        .with_sample_storage(SampleType::U16, BitPacking::U10_LSB)
        .with_gain_range_stops(0.0, 2.5)
        .with_headroom_stops(0.0, 2.5);
    let (gm_10, meta_10) =
        extract_gain_map_only(&sdr.as_view(), &hdr.as_view(), &cfg_10, None).unwrap();
    assert_eq!(gm_10.format().layout().sample(), SampleType::U16);
    assert_eq!(gm_10.format().layout().packing(), BitPacking::U10_LSB);
    // Verify top 6 bits are strictly zero on every 10-bit code!
    for y in 0..h {
        for &code in gm_10
            .as_view()
            .row_as_with::<u16>(y, zenpixels_convert::BitPackingAccess::PassThrough)
            .unwrap()
        {
            assert!(code <= 1023, "10-bit Lsb gain code overflowed: {code}");
        }
    }
    let dual_10 =
        zenpixels_convert::GainMapView::new(sdr.as_view(), gm_10.as_view(), meta_10, None).unwrap();
    let rec_10 = zenpixels_convert::gainmap::apply_gain_map_view_with(
        &dual_10,
        &GainMapApplyConfig::from_headroom_stops(2.5),
        None,
    )
    .unwrap();
    let p_right = rec_10.as_view().row_as::<f32>(0).unwrap()[31 * 3];
    assert!(
        (p_right - lin_128 * 4.0).abs() < 0.005,
        "10-bit gain map should reconstruct within 0.005, got {p_right} vs {}",
        lin_128 * 4.0
    );

    // 4. GainMapColorSpace::Alternate (sRGB base + Display P3 HDR alternate)!
    let p3_hdr_spec = PixelFormat::RGBF32_LINEAR
        .with_primaries(Primaries::DisplayP3)
        .unwrap()
        .with_diffuse_white(DiffuseWhite::BT2408);
    let mut hdr_p3 = PixelBuf::new(8, 8, p3_hdr_spec.clone()).unwrap();
    {
        let mut hv = hdr_p3.as_view_mut();
        for y in 0..8 {
            let r = hv.row_as_mut::<f32>(y).unwrap();
            for x in 0..8 {
                // Pure Display P3 saturated HDR red (outside sRGB gamut!)
                r[x * 3] = 2.0;
                r[x * 3 + 1] = 0.25;
                r[x * 3 + 2] = 0.25;
            }
        }
    }
    let cfg_alt = GainMapExtractConfig::default()
        .with_multi_channel(true)
        .with_application_space(GainMapColorSpace::Alternate)
        .with_gain_range_stops(-1.0, 4.0)
        .with_headroom_stops(0.0, 4.0);
    let (gm_alt, meta_alt) =
        extract_gain_map_only(&sdr_flat.as_view(), &hdr_p3.as_view(), &cfg_alt, None).unwrap();
    let dual_alt = zenpixels_convert::GainMapView::new(
        sdr_flat.as_view(),
        gm_alt.as_view(),
        meta_alt,
        Some(p3_hdr_spec.color().clone()),
    )
    .unwrap();
    let rec_alt = zenpixels_convert::gainmap::apply_gain_map_view_with(
        &dual_alt,
        &GainMapApplyConfig::from_headroom_stops(4.0),
        None,
    )
    .unwrap();
    assert!(matches!(
        rec_alt.format().color(),
        ColorSpace::Rgb {
            primaries: Primaries::DisplayP3,
            transfer: Transfer::Linear,
            ..
        }
    ));
    let px_alt = rec_alt.as_view().row_as::<f32>(0).unwrap();
    assert!(
        (px_alt[0] - 2.0).abs() < 0.04
            && (px_alt[1] - 0.25).abs() < 0.02
            && (px_alt[2] - 0.25).abs() < 0.02,
        "Alternate P3 gain map reconstructed {px_alt:?}, expected [2.0, 0.25, 0.25]"
    );

    // 5. Cooperative how_far::Pulse cancellation on both apply and extract!
    let cancel_ext = CancelAfter(AtomicU32::new(3));
    let pulse_ext = StopOnly::borrowed(&cancel_ext);
    let err_ext = extract_gain_map_only(
        &sdr.as_view(),
        &hdr.as_view(),
        &GainMapExtractConfig::default(),
        Some(&pulse_ext),
    )
    .unwrap_err();
    assert_eq!(
        *err_ext.error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );

    let cancel_app = CancelAfter(AtomicU32::new(3));
    let pulse_app = StopOnly::borrowed(&cancel_app);
    let err_app = zenpixels_convert::gainmap::apply_gain_map_view_with(
        &dual_10,
        &GainMapApplyConfig::from_headroom_stops(2.5),
        Some(&pulse_app),
    )
    .unwrap_err();
    assert_eq!(
        *err_app.error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_orientation_models_bake_passthrough_require_identity_and_dual_layer_rotate() {
    use zenpixels_convert::{
        AlphaMode, ConvertError, ImageBuf, Orientation, SampleLayout, apply_orientation,
        gainmap::{
            GainMapApplier, GainMapApplyConfig, GainMapOrientation, GainMapResample,
            apply_gain_map_oriented, apply_gain_map_with, bake_image_orientation,
            bake_image_orientation_after,
        },
    };

    // Asymmetric non-square 24x16 base + ¼-res 6x4 gain map with distinct spatial gradient so
    // any misalignment, swapped axis, or wrong dihedral composition fails loudly!
    let (w, h) = (24u32, 16u32);
    let (gm_w, gm_h) = (6u32, 4u32);
    let mut base = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    {
        let mut bv = base.as_view_mut();
        for y in 0..h {
            let row = bv.row_mut(y);
            for x in 0..w as usize {
                row[x * 3] = (20 + x * 9) as u8;
                row[x * 3 + 1] = (30 + y as usize * 13) as u8;
                row[x * 3 + 2] = ((x * 5 + y as usize * 7) % 240) as u8;
            }
        }
    }
    let gm_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut gm = PixelBuf::new(gm_w, gm_h, gm_spec).unwrap();
    {
        let mut gv = gm.as_view_mut();
        for y in 0..gm_h {
            let row = gv.row_mut(y);
            for (x, b) in row.iter_mut().enumerate() {
                *b = (16 + x * 35 + y as usize * 40) as u8;
            }
        }
    }
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.5).unwrap();
    let base_dual = ImageBuf::with_gain_map(base, gm, meta, None).unwrap();

    // 1. O(1) EXIF passthrough metadata rotate composes `then(delta)` on both owned & borrowed views.
    let meta_rot = base_dual
        .clone()
        .compose_orientation(Orientation::Rotate90)
        .compose_orientation(Orientation::FlipH);
    assert_eq!(
        meta_rot.orientation(),
        Orientation::Rotate90.then(Orientation::FlipH)
    );
    assert_eq!(meta_rot.display_dimensions(), (h, w));
    assert_eq!(
        base_dual
            .as_view()
            .compose_orientation(Orientation::Rotate270)
            .display_dimensions(),
        (h, w)
    );

    // 2. Test all 8 dihedral orientations across ALL orientation models!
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
    for orient in all_orients {
        let dual = base_dual.clone().with_orientation(orient);
        let view = dual.as_view();
        let (ow, oh) = orient.output_dimensions(w, h);

        // Model A: Passthrough -> stored-frame coordinates (zero transpose) + preserved pending orient.
        let cfg_pass = GainMapApplyConfig::from_headroom_stops(2.0)
            .with_resample(GainMapResample::Bilinear)
            .with_orientation(GainMapOrientation::Passthrough);
        let (stored_buf, out_orient) = apply_gain_map_oriented(&view, &cfg_pass, None).unwrap();
        assert_eq!((stored_buf.width(), stored_buf.height()), (w, h));
        assert_eq!(out_orient, orient);

        // A07: Pixel-only `apply_gain_map_with` MUST refuse `Passthrough` on non-Identity
        // orientations (since it cannot return the pending EXIF transform), while accepting Identity.
        let px_only_pass = apply_gain_map_with(&view, &cfg_pass, None);
        if orient == Orientation::Identity {
            let buf = px_only_pass.unwrap();
            assert_eq!(buf.as_view().row(0), stored_buf.as_view().row(0));
        } else {
            assert_eq!(
                *px_only_pass.unwrap_err().error(),
                ConvertError::UnsupportedRoute,
                "apply_gain_map_with must refuse Passthrough on non-Identity {orient:?}"
            );
        }

        // Streaming applier reports pending orientation faithfully.
        let applier = GainMapApplier::for_view(&view, &cfg_pass).unwrap();
        assert_eq!(applier.pending_orientation(), orient);

        // Model B: Bake (default) -> upright display dimensions + Orientation::Identity,
        // 0-bit identical to apply_orientation(&stored_buf, orient)!
        let cfg_bake = GainMapApplyConfig::from_headroom_stops(2.0)
            .with_resample(GainMapResample::Bilinear)
            .with_orientation(GainMapOrientation::Bake);
        let (baked_buf, baked_orient) = apply_gain_map_oriented(&view, &cfg_bake, None).unwrap();
        assert_eq!((baked_buf.width(), baked_buf.height()), (ow, oh));
        assert_eq!(baked_orient, Orientation::Identity);

        let expected_baked = apply_orientation(&stored_buf.as_view(), orient).unwrap();
        for y in 0..oh {
            assert_eq!(
                baked_buf.as_view().row(y),
                expected_baked.as_view().row(y),
                "Bake mismatch vs Passthrough+orient for {orient:?} row {y}"
            );
        }

        // High-level apply_gain_map_with defaults to Bake too!
        let hl_baked = apply_gain_map_with(
            &dual.as_view(),
            &GainMapApplyConfig::from_headroom_stops(2.0),
            None,
        )
        .unwrap();
        assert_eq!((hl_baked.width(), hl_baked.height()), (ow, oh));
        for y in 0..oh {
            assert_eq!(hl_baked.as_view().row(y), baked_buf.as_view().row(y));
        }

        // Model C: RequireIdentity refuses non-Identity and accepts Identity.
        let cfg_req = GainMapApplyConfig::from_headroom_stops(2.0)
            .with_orientation(GainMapOrientation::RequireIdentity);
        let req_res = apply_gain_map_oriented(&view, &cfg_req, None);
        let app_res = GainMapApplier::for_view(&view, &cfg_req);
        if orient == Orientation::Identity {
            assert!(req_res.is_ok());
            assert!(app_res.is_ok());
        } else {
            assert_eq!(
                *req_res.unwrap_err().error(),
                ConvertError::UnsupportedRoute
            );
            assert_eq!(
                *app_res.unwrap_err().error(),
                ConvertError::UnsupportedRoute
            );
        }

        // Model D: Coordinated pixel baking of BOTH base + gain_map (`bake_image_orientation`)
        // keeps subsampled ¼-res layers strictly aligned under pixel-center siting!
        let dual_baked = bake_image_orientation(&view).unwrap();
        assert_eq!(dual_baked.orientation(), Orientation::Identity);
        assert_eq!(
            (
                dual_baked.primary().as_packed().unwrap().width(),
                dual_baked.primary().as_packed().unwrap().height()
            ),
            (ow, oh)
        );
        let (gm_ow, gm_oh) = orient.output_dimensions(gm_w, gm_h);
        assert_eq!(
            (
                dual_baked
                    .gain_map()
                    .unwrap()
                    .gain_map()
                    .as_packed()
                    .unwrap()
                    .width(),
                dual_baked
                    .gain_map()
                    .unwrap()
                    .gain_map()
                    .as_packed()
                    .unwrap()
                    .height()
            ),
            (gm_ow, gm_oh)
        );
        let rec_from_baked = apply_gain_map_with(
            &dual_baked.as_view(),
            &GainMapApplyConfig::from_headroom_stops(2.0),
            None,
        )
        .unwrap();
        for y in 0..oh {
            let r1 = baked_buf.as_view().row_as::<f32>(y).unwrap();
            let r2 = rec_from_baked.as_view().row_as::<f32>(y).unwrap();
            for (i, (&a, &b)) in r1.iter().zip(r2.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "bake_image_orientation diverged from post-bake for {orient:?} row {y} idx {i}: {a} vs {b}"
                );
            }
        }
    }

    // Model E: `bake_image_orientation_after` composes pending orientation + additional delta physically!
    let pre_rot = base_dual.clone().with_orientation(Orientation::Rotate90);
    let phys_rot180 =
        bake_image_orientation_after(&pre_rot.as_view(), Orientation::Rotate90).unwrap();
    assert_eq!(phys_rot180.orientation(), Orientation::Identity);
    assert_eq!(
        (
            phys_rot180.primary().as_packed().unwrap().width(),
            phys_rot180.primary().as_packed().unwrap().height()
        ),
        (w, h)
    );
    let expected_180 = bake_image_orientation(
        &base_dual
            .clone()
            .with_orientation(Orientation::Rotate180)
            .as_view(),
    )
    .unwrap();
    for y in 0..h {
        assert_eq!(
            phys_rot180.primary().as_packed().unwrap().as_view().row(y),
            expected_180.primary().as_packed().unwrap().as_view().row(y)
        );
    }
    for y in 0..gm_h {
        assert_eq!(
            phys_rot180
                .gain_map()
                .unwrap()
                .gain_map()
                .as_packed()
                .unwrap()
                .row(y),
            expected_180
                .gain_map()
                .unwrap()
                .gain_map()
                .as_packed()
                .unwrap()
                .row(y)
        );
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_codex_p1_regressions_and_edge_cases() {
    use core::num::NonZeroU32;
    use zenpixels_convert::{
        Accelerators, AlphaMode, ChannelOrder, ConvertError, GainMapChannels, GainMapColorSpace,
        GainMapComponent, GainMapView, SampleLayout, SignedFraction, UnsignedFraction,
        gainmap::{
            GainMapApplier, GainMapApplyConfig, GainMapExtractConfig, GainMapLayer,
            GainMapResample, GainMapRowExtractor, GainMapTarget, apply_gain_map_view_with,
            signed_weight, signed_weight_for_target,
        },
    };
    use zenpixels_convert::{Stop, StopOnly, StopReason};

    // P1 #1: Close distinct valid rationals (identical in f64) MUST NOT produce 0/0 = NaN,
    // and ALL.with_gainmap() == SCALAR must stay 0-bit identical!
    let close_meta = GainMapMetadata::new(
        GainMapChannels::Shared(
            GainMapComponent::new(
                SignedFraction::ZERO,
                SignedFraction::new(2, NonZeroU32::new(1).unwrap()),
                UnsignedFraction::ONE,
                SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
                SignedFraction::new(1, NonZeroU32::new(64).unwrap()),
            )
            .unwrap(),
        ),
        UnsignedFraction::new(4_278_189_824, NonZeroU32::new(4_278_190_079).unwrap()),
        UnsignedFraction::new(4_278_189_826, NonZeroU32::new(4_278_190_081).unwrap()),
        GainMapColorSpace::Base,
    )
    .unwrap();
    let w_at_1 = signed_weight(&close_meta, 1.0).unwrap();
    assert!(w_at_1.is_finite() && w_at_1 == 1.0, "got {w_at_1}");
    let w_at_0 = signed_weight(&close_meta, 0.0).unwrap();
    assert!(w_at_0.is_finite() && w_at_0 == 0.0, "got {w_at_0}");
    let w_at_base_f32 =
        signed_weight(&close_meta, close_meta.base_hdr_headroom().to_f32()).unwrap();
    assert!(w_at_base_f32.is_finite(), "got {w_at_base_f32}");
    assert_eq!(
        signed_weight_for_target(&close_meta, GainMapTarget::AlternateRendition),
        Some(1.0)
    );
    assert_eq!(
        signed_weight_for_target(&close_meta, GainMapTarget::BaseRendition),
        Some(0.0)
    );

    // The next f32 stop after 1.0 is strictly between these headrooms.
    // Rounding the product before subtraction makes that display look
    // exactly equal to either base endpoint.
    let hb = UnsignedFraction::new(2_147_483_905, NonZeroU32::new(2_147_483_649).unwrap());
    let ha = UnsignedFraction::new(2_155_872_512, NonZeroU32::new(2_155_872_255).unwrap());
    // Exact-rational expectations from reference/iso_headroom_weight.py,
    // rounded to binary32 once. Exercise both sides of the 1.0 binade.
    let cases = [
        (hb, ha, 1.0f32.next_up(), [0x3f00_3fe0, 0xbeff_8040]),
        (
            close_meta.base_hdr_headroom(),
            close_meta.alternate_hdr_headroom(),
            1.0f32.next_down(),
            [0x3f00_0000, 0xbf00_0000],
        ),
    ];
    for (low, high, display, expected) in cases {
        let forward = close_meta.clone().with_headrooms(low, high).unwrap();
        let reverse = close_meta.clone().with_headrooms(high, low).unwrap();
        let actual = [forward, reverse]
            .each_ref()
            .map(|metadata| signed_weight(metadata, display).unwrap().to_bits());
        assert_eq!(actual, expected, "display headroom {display:?}");
    }

    let base = PixelBuf::new(13, 5, PixelFormat::RGB8_SRGB).unwrap();
    let gm_spec = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let mut gm = PixelBuf::new(4, 3, gm_spec.clone()).unwrap();
    gm.as_view_mut().row_mut(0).fill(200);
    let dual = GainMapView::new(base.as_view(), gm.as_view(), close_meta, None).unwrap();
    let out_s = apply_gain_map_view_with(
        &dual,
        &GainMapApplyConfig::alternate_rendition()
            .with_policy(ConvertPolicy::working_linear().with_accelerators(Accelerators::SCALAR)),
        None,
    )
    .unwrap();
    let out_v = apply_gain_map_view_with(
        &dual,
        &GainMapApplyConfig::alternate_rendition().with_policy(
            ConvertPolicy::working_linear().with_accelerators(Accelerators::ALL.with_gainmap()),
        ),
        None,
    )
    .unwrap();
    for y in 0..5 {
        assert_eq!(out_s.as_view().row(y), out_v.as_view().row(y));
    }

    // P1 #2: Short provider row returns Err(DimensionMismatch), provider Err propagates,
    // and apply_into rejects mismatched base.source_format()!
    let mut applier =
        GainMapApplier::for_gain_map_view(&dual, &GainMapApplyConfig::from_headroom_stops(1.0))
            .unwrap();
    let mut dst_row = vec![0u8; 13 * 12];
    let short_err = applier
        .apply_row_with_provider(
            0,
            base.as_view().row(0),
            |_gy| Ok(&[0u8; 1][..]),
            &mut dst_row,
        )
        .unwrap_err();
    assert_eq!(*short_err.error(), ConvertError::DimensionMismatch);

    let prop_err = applier
        .apply_row_with_provider(
            0,
            base.as_view().row(0),
            |_gy| Err(whereat::at(ConvertError::Cancelled(StopReason::Cancelled))),
            &mut dst_row,
        )
        .unwrap_err();
    assert_eq!(
        *prop_err.error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );

    let wrong_base = PixelBuf::new(13, 5, PixelFormat::BGR8_SRGB).unwrap();
    let mut dst_buf = PixelBuf::new(13, 5, applier.destination_format().clone()).unwrap();
    let spec_err = applier
        .apply_into(&wrong_base, &gm.as_view(), &mut dst_buf, None)
        .unwrap_err();
    assert_eq!(*spec_err.error(), ConvertError::DimensionMismatch);

    // P1 #3: Extreme downscale (65536x1 -> 1x1) rejected cleanly with UnsupportedRoute (no DoS/truncation),
    // and pre-cancelled Stop fails BEFORE allocating PixelBuf!
    let huge_err = GainMapApplier::new(
        GainMapLayer::new(PixelFormat::RGB8_SRGB, 1, 1),
        GainMapLayer::new(gm_spec.clone(), 65_536, 1),
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
        &GainMapApplyConfig::from_headroom_stops(2.0).with_resample(GainMapResample::Bilinear),
    )
    .unwrap_err();
    assert_eq!(*huge_err.error(), ConvertError::UnsupportedRoute);

    struct AlwaysStop;
    impl Stop for AlwaysStop {
        fn check(&self) -> Result<(), StopReason> {
            Err(StopReason::Cancelled)
        }
    }
    let stop_pulse = StopOnly::borrowed(&AlwaysStop);
    let allocs = allocation_counter::measure(|| {
        let err = apply_gain_map_view_with(
            &dual,
            &GainMapApplyConfig::from_headroom_stops(1.0),
            Some(&stop_pulse),
        )
        .unwrap_err();
        assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::Cancelled));
    });
    assert!(
        allocs.bytes_max < 4096,
        "pre-cancelled apply_gain_map_with allocated {} bytes before checking stop!",
        allocs.bytes_max
    );

    // P1 #4: GainMapRowExtractor rejects F32, BGR, invalid bit packing, and mismatched lengths!
    let mut ext1 = GainMapRowExtractor::from_config(
        &GainMapExtractConfig::default()
            .with_gain_range_stops(0.0, 4.0)
            .with_headroom_stops(0.0, 4.0)
            .with_offsets(0.0, 0.0),
        Primaries::Bt709,
    )
    .unwrap();
    let mut buf16 = [0u8; 16];
    assert!(
        ext1.encode_row_linear_f32(
            &[0.5, 0.5, 0.5],
            &[1.0, 1.0, 1.0],
            zenpixels_convert::gainmap::LinearInputChannels::Rgb,
            SampleLayout::GRAYF32,
            &mut buf16
        )
        .is_err(),
        "F32 gain map must be rejected by GainMapRowExtractor"
    );
    assert!(
        ext1.encode_row_linear_f32(
            &[0.5, 0.5, 0.5],
            &[1.0, 1.0],
            zenpixels_convert::gainmap::LinearInputChannels::Rgb,
            SampleLayout::GRAY8,
            &mut buf16
        )
        .is_err(),
        "mismatched base/alt slice lengths must be rejected"
    );
    // Zero and oversized code widths are refused at construction.
    assert!(BitPacking::lsb(0).is_none());
    assert!(
        SampleLayout::GRAY8
            .try_with_packing(BitPacking::U10_LSB)
            .is_err()
    );
    let mut ext3 = GainMapRowExtractor::from_config(
        &GainMapExtractConfig::default().with_multi_channel(true),
        Primaries::Bt709,
    )
    .unwrap();
    assert!(
        ext3.encode_row_linear_f32(
            &[0.5, 0.5, 0.5],
            &[1.0, 1.0, 1.0],
            zenpixels_convert::gainmap::LinearInputChannels::Rgb,
            SampleLayout::BGR8,
            &mut buf16
        )
        .is_err(),
        "BGR8 gain map order must be rejected"
    );

    // P1 #5: Near-black linear inputs (2^-22 -> 2^-21) and negative offsets extract exact stops!
    let b_tiny = 2.0f32.powi(-22);
    let a_tiny = 2.0f32.powi(-21);
    let mut gm_out = [0u8; 1];
    ext1.encode_row_linear_f32(
        &[b_tiny, b_tiny, b_tiny],
        &[a_tiny, a_tiny, a_tiny],
        zenpixels_convert::gainmap::LinearInputChannels::Rgb,
        SampleLayout::GRAY8,
        &mut gm_out,
    )
    .unwrap();
    // 1.0 stop / 4.0 stops * 255 = 63.75 -> 64 (would have been 0 with 1e-6 floor!)
    assert!(
        (i32::from(gm_out[0]) - 64).abs() <= 1,
        "near-black 2^-22->2^-21 extracted code {}, expected ~64",
        gm_out[0]
    );

    let mut ext_neg = GainMapRowExtractor::from_config(
        &GainMapExtractConfig::default()
            .with_gain_range_stops(0.0, 4.0)
            .with_headroom_stops(0.0, 4.0)
            .with_offsets(-0.1, -0.1),
        Primaries::Bt709,
    )
    .unwrap();
    // (1.7 - 0.1) / (0.5 - 0.1) = 1.6 / 0.4 = 4.0 -> +2.0 stops -> 128
    ext_neg
        .encode_row_linear_f32(
            &[0.5, 0.5, 0.5],
            &[1.7, 1.7, 1.7],
            zenpixels_convert::gainmap::LinearInputChannels::Rgb,
            SampleLayout::GRAY8,
            &mut gm_out,
        )
        .unwrap();
    assert!(
        (i32::from(gm_out[0]) - 128).abs() <= 1,
        "negative-offset extraction produced code {}, expected ~128",
        gm_out[0]
    );

    // A09 + B07: Newly allocated AlphaMode::Opaque buffer initializes stored alpha to 255,
    // and non-black RGB pixels reconstruct faithfully when targeting RGBF32 under ForbidLoss!
    let mut opaque_base = PixelBuf::new(
        8,
        4,
        PixelFormat::RGBA8_SRGB
            .with_alpha(AlphaMode::Opaque)
            .unwrap(),
    )
    .unwrap();
    for y in 0..4 {
        for px in opaque_base.as_view().row(y).as_chunks::<4>().0 {
            assert_eq!(
                px,
                &[0, 0, 0, 255],
                "AlphaMode::Opaque must zero-init alpha=255"
            );
        }
    }
    for y in 0..4 {
        for px in opaque_base.as_view_mut().row_mut(y).as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[180, 120, 60, 255]);
        }
    }
    let opaque_dual = GainMapView::new(
        opaque_base.as_view(),
        gm.as_view(),
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
    )
    .unwrap();
    let rgb_out = apply_gain_map_view_with(
        &opaque_dual,
        &GainMapApplyConfig::from_headroom_stops(2.0)
            .with_destination_format(PixelFormat::RGBF32_LINEAR),
        None,
    )
    .unwrap();
    assert_eq!(rgb_out.format().layout().order(), ChannelOrder::Rgb);
    let out_px = rgb_out.as_view().row_as::<f32>(0).unwrap();
    assert!(
        out_px[0] > out_px[1] && out_px[1] > out_px[2] && out_px[2] > 0.01,
        "reconstructed RGB must reflect non-black base [180,120,60], got {:?}",
        &out_px[0..3]
    );

    // P2: Dynamic denominator avoids clamping values > 2147.48 in to_metadata().
    let big_meta = GainMapExtractConfig::default()
        .with_gain_range_stops(0.0, 3000.1)
        .with_headroom_stops(0.0, 3000.1)
        .to_metadata()
        .unwrap();
    assert!(
        (big_meta.channel(0).max_gain_stops().to_f32() - 3000.1).abs() < 1e-2,
        "expected ~3000.1, got {}",
        big_meta.channel(0).max_gain_stops().to_f32()
    );
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_extraction_preserves_bytes_when_ignoring_straight_alpha() {
    use zenpixels_convert::gainmap::{GainMapExtractConfig, extract_gain_map_only};
    use zenpixels_convert::{Stop, StopOnly, StopReason};

    struct ActiveStop;
    impl Stop for ActiveStop {
        fn check(&self) -> Result<(), StopReason> {
            Ok(())
        }
    }
    let pulse = StopOnly::borrowed(&ActiveStop);

    let mut base_rgb = PixelBuf::new(65, 17, PixelFormat::RGB8_SRGB).unwrap();
    let mut base_rgba = PixelBuf::new(65, 17, PixelFormat::RGBA8_SRGB).unwrap();
    let mut alt_rgb = PixelBuf::new(65, 17, PixelFormat::RGBF16_LINEAR).unwrap();
    let mut alt_rgba = PixelBuf::new(65, 17, PixelFormat::RGBAF16_LINEAR).unwrap();
    for y in 0..17 {
        for x in 0..65 {
            for c in 0..3 {
                let byte = ((x * 37 + y as usize * 31 + c * 11) % 255) as u8;
                base_rgb.row_mut(y)[3 * x + c] = byte;
                base_rgba.row_mut(y)[4 * x + c] = byte;
                let half = (0x2800 + (x * 39 + y as usize * 29 + c * 17) % 0x1600) as u16;
                let rgb_i = 6 * x + 2 * c;
                let rgba_i = 8 * x + 2 * c;
                alt_rgb.row_mut(y)[rgb_i..rgb_i + 2].copy_from_slice(&half.to_ne_bytes());
                alt_rgba.row_mut(y)[rgba_i..rgba_i + 2].copy_from_slice(&half.to_ne_bytes());
            }
            base_rgba.row_mut(y)[4 * x + 3] = (x * 3) as u8;
            alt_rgba.row_mut(y)[8 * x + 6..8 * x + 8].copy_from_slice(&0x3800u16.to_ne_bytes());
        }
    }

    for content_fit in [false, true] {
        let cfg = GainMapExtractConfig::ultrahdr()
            .with_multi_channel(true)
            .with_content_fit(content_fit)
            .with_policy(
                ConvertPolicy::working_linear()
                    .with_accelerators(zenpixels_convert::Accelerators::WEB_HDR),
            );
        let (rgb, rgb_metadata) =
            extract_gain_map_only(&base_rgb.as_view(), &alt_rgb.as_view(), &cfg, Some(&pulse))
                .unwrap();
        let (rgba, rgba_metadata) =
            extract_gain_map_only(&base_rgba.as_view(), &alt_rgba.as_view(), &cfg, None).unwrap();
        assert_eq!(rgb_metadata, rgba_metadata);
        for y in 0..rgb.height() {
            assert_eq!(rgb.row(y), rgba.row(y));
        }
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_rgb_quantizes_gamma_corrected_stops_to_nearest_u8() {
    use zenpixels_convert::SampleLayout;
    use zenpixels_convert::gainmap::{
        GainMapExtractConfig, GainMapRowExtractor, LinearInputChannels,
    };

    let cfg = GainMapExtractConfig::ultrahdr()
        .with_multi_channel(true)
        .with_gain_range_stops(0.0, 4.0)
        .with_gamma(2.0)
        .with_offsets(0.0, 0.0);
    let metadata = cfg.to_metadata().unwrap();
    let mut extractor = GainMapRowExtractor::from_config(&cfg, Primaries::Bt709).unwrap();
    let mut encoded = [0; 6];
    extractor
        .encode_row_linear_f32(
            &[1.0; 6],
            &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
            LinearInputChannels::Rgb,
            SampleLayout::RGB8,
            &mut encoded,
        )
        .unwrap();
    // Ultra HDR v1.1 rounds floor(255 * clamp(stops / 4, 0, 1)^2 + 0.5).
    assert_eq!(encoded, [0, 16, 64, 143, 255, 255]);
    assert_eq!(extractor.metadata(), metadata);
}

#[cfg(feature = "gainmap")]
#[test]
fn content_fit_cached_gains_match_streamed_for_degenerate_ratios() {
    use zenpixels_convert::gainmap::{GainMapExtractConfig, extract_gain_map_only};
    use zenpixels_convert::{Stop, StopOnly, StopReason};

    struct ActiveStop;
    impl Stop for ActiveStop {
        fn check(&self) -> Result<(), StopReason> {
            Ok(())
        }
    }

    let pulse = StopOnly::borrowed(&ActiveStop);
    let width = 23;
    let height = 17;
    let mut base = PixelBuf::new(width, height, PixelFormat::RGBF32_LINEAR).unwrap();
    let mut alt = PixelBuf::new(width, height, PixelFormat::RGBF32_LINEAR).unwrap();
    let cells = [
        (0.25_f32, 0.5_f32),
        (0.0, 0.25),
        (0.25, 0.0),
        (0.0, 0.0),
        (-0.25, -0.5),
        (-0.5, 0.25),
    ];
    for y in 0..height {
        for x in 0..width as usize {
            for c in 0..3 {
                let cell = (x / 4 + y as usize / 4 + c) % cells.len();
                let (b, a) = cells[cell];
                let off = (x * 3 + c) * 4;
                base.row_mut(y)[off..off + 4].copy_from_slice(&b.to_ne_bytes());
                alt.row_mut(y)[off..off + 4].copy_from_slice(&a.to_ne_bytes());
            }
        }
    }
    for (base_headroom, alt_headroom) in [(0.0, 2.0), (2.0, 0.0)] {
        let config = GainMapExtractConfig::ultrahdr()
            .with_scale_factor(4)
            .with_content_fit(true)
            .with_multi_channel(true)
            .with_offsets(0.0, 0.0)
            .with_gain_range_stops(-2.0, 3.0)
            .with_headroom_stops(base_headroom, alt_headroom);
        let (cached, cm) =
            extract_gain_map_only(&base.as_view(), &alt.as_view(), &config, None).unwrap();
        let (streamed, sm) =
            extract_gain_map_only(&base.as_view(), &alt.as_view(), &config, Some(&pulse)).unwrap();
        assert_eq!(cm, sm);
        for y in 0..cached.height() {
            assert_eq!(cached.row(y), streamed.row(y));
        }
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn orientation_bake_keeps_channel_identity_and_exact_values() {
    use zenpixels::{
        ChannelKind, GridRegistration, GroupRole, ImageBuf, Orientation, SampleLayout,
    };
    use zenpixels_convert::gainmap::bake_image_orientation;

    let mut image = ImageBuf::from_primary(PixelBuf::new(3, 1, PixelFormat::RGB8_SRGB).unwrap());
    let format = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    for index in [37, 9] {
        let mut map = PixelBuf::new(3, 1, format.clone()).unwrap();
        map.row_mut(0).copy_from_slice(&[index, 0, 255]);
        image
            .add_group(
                GroupRole::channel(index.into(), ChannelKind::Thermal, Some("T".into())),
                GridRegistration::CoSited,
                map,
            )
            .unwrap();
    }
    let baked =
        bake_image_orientation(&image.as_view().with_orientation(Orientation::Rotate180)).unwrap();
    assert_eq!(baked.group_count(), 2);
    for (group, index) in baked.groups().iter().zip([37_u8, 9]) {
        assert_eq!(
            group.role(),
            &GroupRole::channel(index.into(), ChannelKind::Thermal, Some("T".into()))
        );
        assert_eq!(group.signal().as_packed().unwrap().row(0), &[255, 0, index]);
    }
}
