//! Exact eager/lazy witnesses, allocation bounds, and cooperative cancellation.
use how_far::{Child, Execution, PhaseSpec, PlanError, Report};
use zenpixels_convert::*;

fn fixture(w: u32, h: u32) -> PlanarBuf {
    let mut p = PlanarBuf::new(
        w,
        h,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_chroma_siting(ChromaSiting::Center)
    .with_matrix_coefficients(MatrixCoefficients::BT709);
    let mut view = p.as_view_mut();
    for (i, plane) in view.planes_mut().iter_mut().enumerate() {
        for y in 0..plane.height() {
            for (x, v) in plane.row_mut(y).iter_mut().enumerate() {
                *v = ((x * 37 + y as usize * 71 + i * 53) % 256) as u8;
            }
        }
    }
    p
}
#[test]
fn bilinear_420_real_edges_and_odd_origin_are_bit_exact() {
    let parent = fixture(39, 33);
    for rect in [PixelRect::new(0, 0, 37, 29), PixelRect::new(1, 3, 37, 29)] {
        let p = parent.crop_view(rect).unwrap();
        let eager = reconstruct_planar_to_buf(
            &p,
            SampleLayout::RGBF32,
            &PlanarReconstructionOptions::bilinear(),
        )
        .unwrap();
        for rows in [1, 3, 7] {
            let raster: RasterView<'_> = p.clone().into();
            let lazy = raster
                .strips(rows)
                .unwrap()
                .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
                .unwrap()
                .collect_buf(None)
                .unwrap();
            for y in 0..29 {
                assert_eq!(
                    eager.row(y),
                    lazy.row(y),
                    "origin {:?}, chunk {rows}, row {y}",
                    p.crop_origin()
                );
            }
        }
    }
}
#[test]
fn rgb_identity_keeps_original_pointers_and_allocates_nothing() {
    let bytes = [91u8; 37 * 9 * 3];
    let view = PixelView::from_bytes(&bytes, 37, 9, &formats::RGB8_SRGB).unwrap();
    let measured = allocation_counter::measure(|| {
        let cursor = view.clone().into_strip_source(3).unwrap();
        let mut lazy = cursor
            .lazy_convert(&formats::RGB8_SRGB, &ConvertPolicy::lossless(), None)
            .unwrap();
        let mut y = 0;
        while let Some(entry) = lazy.next_strip().unwrap() {
            let p = entry.strip.into_pixel_view().unwrap();
            for row in 0..p.height() {
                assert!(core::ptr::eq(p.row(row).as_ptr(), view.row(y).as_ptr()));
                y += 1;
            }
        }
        assert_eq!(y, 9);
    });
    assert_eq!(measured.count_total, 0, "{measured:?}");
}
#[cfg(feature = "gainmap")]
#[test]
fn planar_gain_map_two_pass_tone_map_fuses_into_banded_sink() {
    use zenpixels_convert::gainmap::{GainMapApplyConfig, apply_gain_map_with};
    let (w, h) = (37, 1025);
    let base = fixture(w, h);
    let mut map = PlanarBuf::new(
        w.div_ceil(4),
        h.div_ceil(4),
        &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
    )
    .unwrap()
    .with_color(ColorSpace::Untagged {
        total_channels: 1,
        alpha: AlphaMode::None,
    });
    for y in 0..map.height() {
        map.as_view_mut().planes_mut()[0]
            .row_mut(y)
            .fill((y % 127 + 128) as u8);
    }
    let image = ImageBuf::with_gain_map(
        base,
        map,
        GainMapMetadata::sdr_to_hdr_stops(3.0).unwrap(),
        None,
    )
    .unwrap();
    let view = image.as_view();
    let cfg = GainMapApplyConfig::alternate_rendition();
    let hdr = apply_gain_map_with(&view, &cfg, None).unwrap();
    let policy =
        ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
    #[cfg(not(feature = "bt2446a"))]
    let policy = policy.with_tone_mapper(std::sync::Arc::new(PeakMapper));
    let expected = ImagePlan::convert(&hdr, &formats::RGBA8_SRGB, &policy).unwrap();
    let mut dst =
        BandedBuf::new(w, h, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(7)).unwrap();
    let measured = allocation_counter::measure(|| {
        view.lazy_hdr(&cfg)
            .unwrap()
            .lazy_convert_with_peak(&formats::RGBA8_SRGB, &policy, PeakSource::Measured)
            .unwrap()
            .pipe_into(&mut dst, None)
            .unwrap();
    });
    for y in 0..h {
        assert_eq!(expected.row(y), dst.row(y), "row {y}");
    }
    assert!(
        measured.bytes_max < u64::from(w) * u64::from(h) * 12,
        "full-frame HDR allocation: {measured:?}"
    );
}

struct Cancel {
    steps: core::sync::atomic::AtomicU64,
    after: u64,
    reason: StopReason,
}
impl Stop for Cancel {
    fn check(&self) -> Result<(), StopReason> {
        if self.steps.load(core::sync::atomic::Ordering::Relaxed) >= self.after {
            Err(self.reason)
        } else {
            Ok(())
        }
    }
}
impl Report for Cancel {
    fn advance(&self, n: u64) {
        self.steps
            .fetch_add(n, core::sync::atomic::Ordering::Relaxed);
    }
}
impl Pulse for Cancel {
    fn record_issue(&self, _: PlanError) {
        panic!("no parent completion or issue reporting");
    }
    fn split(&self, _: Execution, _: &[PhaseSpec<'_>]) -> Result<Vec<Child<'_>>, PlanError> {
        panic!("no parent split");
    }
}
#[test]
fn cancellation_preserves_reason_and_never_completes_parent() {
    let src = PixelBuf::new(37, 29, PixelFormat::RGB8_SRGB).unwrap();
    for (after, reason) in [(0, StopReason::TimedOut), (3, StopReason::Cancelled)] {
        let pulse = Cancel {
            steps: core::sync::atomic::AtomicU64::new(0),
            after,
            reason,
        };
        let cursor = src.strips(7).unwrap();
        let lazy = cursor
            .lazy_convert(&formats::RGBA8_SRGB, &ConvertPolicy::lossless(), None)
            .unwrap();
        let mut dst = PixelBuf::new(37, 29, PixelFormat::RGBA8_SRGB).unwrap();
        let result = if after == 0 {
            let stop = StopOnly::borrowed(&pulse);
            lazy.pipe_into(&mut dst, Some(&stop))
        } else {
            lazy.pipe_into(&mut dst, Some(&pulse))
        };
        assert_eq!(result.unwrap_err().error().as_stop_reason(), Some(reason));
        assert_eq!(
            pulse.steps.load(core::sync::atomic::Ordering::Relaxed),
            after
        );
    }
}

#[test]
fn ordered_dither_uses_global_rows_and_matches_eager_metadata() {
    let samples: Vec<u16> = (0..37 * 29 * 3).map(|v| (v * 197) as u16).collect();
    let src = PixelBuf::from_typed(samples, 37, 29, PixelFormat::RGB16_SRGB)
        .unwrap()
        .with_orientation(Orientation::Rotate90)
        .with_origin(ColorOrigin::assumed());
    let policy = ConvertPolicy::permissive().with_depth(DepthPolicy::OrderedDither);
    let eager = ImagePlan::convert(&src, &formats::RGB8_SRGB, &policy).unwrap();
    for rows in [1, 3, 7] {
        let lazy = src
            .strips(rows)
            .unwrap()
            .lazy_convert(&formats::RGB8_SRGB, &policy, None)
            .unwrap()
            .collect_buf(None)
            .unwrap();
        for y in 0..29 {
            assert_eq!(lazy.row(y), eager.row(y));
        }
        assert_eq!(lazy.orientation(), eager.orientation());
        assert_eq!(lazy.hdr(), eager.hdr());
        assert_eq!(lazy.origin(), eager.origin());
        assert_eq!(lazy.attached_claims(), eager.attached_claims());
    }
}
#[test]
fn multirow_one_pass_strips_grow_reusable_scratch_and_remain_exact() {
    let (w, h) = (1025u32, 131u32);
    let pixels: Vec<f32> = (0..w * h * 4).map(|v| (v % 1001) as f32 / 1000.0).collect();
    let source = PixelBuf::from_typed(pixels, w, h, PixelFormat::RGBAF32_LINEAR).unwrap();
    let policy = ConvertPolicy::permissive();
    let eager = ImagePlan::convert(&source, &formats::RGBA8_SRGB, &policy).unwrap();
    for rows in [8, 16, 64] {
        assert!(w as usize * rows as usize * 16 > 65536);
        let cursor = source.strips(rows).unwrap();
        let mut lazy = cursor
            .lazy_convert(&formats::RGBA8_SRGB, &policy, None)
            .unwrap();
        let mut count = 0;
        while let Some(entry) = lazy.next_strip().unwrap() {
            let view = entry.strip.into_pixel_view().unwrap();
            for y in 0..view.height() {
                assert_eq!(view.row(y), eager.row(count));
                count += 1;
            }
        }
        assert_eq!(count, h);
    }
    let planar = fixture(257, 1025);
    let view = planar.as_view();
    let eager = reconstruct_planar_to_buf(
        &view,
        SampleLayout::RGBF32,
        &PlanarReconstructionOptions::bilinear(),
    )
    .unwrap();
    for rows in [8, 16, 64, 1025] {
        let result = planar
            .strips(rows)
            .unwrap()
            .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
            .unwrap()
            .collect_buf(None)
            .unwrap();
        for y in 0..1025 {
            assert_eq!(eager.row(y), result.row(y));
        }
    }
}

#[cfg(not(feature = "bt2446a"))]
#[derive(Debug)]
struct PeakMapper;
#[cfg(not(feature = "bt2446a"))]
impl zenpixels_convert::tonemap::StripMapper for PeakMapper {
    fn map_strip(&self, src: &[f32], dst: &mut [f32]) {
        for (src, dst) in src.iter().zip(dst) {
            *dst = src.clamp(0.0, 1.0);
        }
    }
}
#[cfg(not(feature = "bt2446a"))]
impl zenpixels_convert::tonemap::ToneMapper for PeakMapper {
    fn requirements(&self) -> zenpixels_convert::tonemap::Requirements {
        zenpixels_convert::tonemap::Requirements::SOURCE_PEAK_ONLY
    }
    fn prepare(
        &self,
        _: &zenpixels_convert::tonemap::ToneMapContext,
        _: Option<&dyn Pulse>,
    ) -> Result<zenpixels_convert::tonemap::PreparedMapper, At<ConvertError>> {
        Ok(zenpixels_convert::tonemap::PreparedMapper::Streaming(
            Box::new(PeakMapper),
        ))
    }
    fn name(&self) -> &'static str {
        "lazy-parity-peak-normalized-clamp"
    }
}

#[test]
fn cold_cropped_planar_view_streams_without_erasure_ceremony() {
    let planar = fixture(9, 11);
    let parent = planar.as_view();
    let cropped = parent.crop(PixelRect::new(1, 3, 4, 4)).unwrap();
    let expected = reconstruct_planar_to_buf(
        &cropped,
        SampleLayout::RGBF32,
        &PlanarReconstructionOptions::bilinear(),
    )
    .unwrap();
    let actual = cropped
        .strips(4)
        .unwrap()
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .collect_buf(None)
        .unwrap();
    for y in 0..4 {
        assert_eq!(actual.row(y), expected.row(y));
    }
    // Both consuming and borrowed replay factories accept the native view itself.
    let actual = cropped
        .clone()
        .into_strip_source(4)
        .unwrap()
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .collect_buf(None)
        .unwrap();
    let replay = cropped
        .open_strips(4)
        .unwrap()
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .collect_buf(None)
        .unwrap();
    for y in 0..4 {
        assert_eq!(actual.row(y), replay.row(y));
    }
}

#[test]
fn audit_identity_strip_and_window_metadata_match_eager_without_pixel_copies() {
    let data = [73u8; 11 * 7]; // RGB width 3, pitch 11, visible bytes per row 9
    for hdr in [
        HdrMetadata::default(),
        HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None),
    ] {
        for claims in [
            SampleClaims::NONE,
            SampleClaims::NONE
                .with_all_opaque(true)
                .with_all_grayscale(true),
        ] {
            let src = PixelView::new(&data, 3, 7, 11, &formats::RGB8_SRGB)
                .unwrap()
                .with_hdr(hdr)
                .with_assumed_claims(claims)
                .with_orientation(Orientation::FlipH);
            assert!(src.origin().is_none());
            let policy = ConvertPolicy::lossless();
            let eager = ImagePlan::convert(&src, &formats::RGB8_SRGB, &policy).unwrap();
            let mut lazy = src
                .strips(3)
                .unwrap()
                .lazy_convert(&formats::RGB8_SRGB, &policy, None)
                .unwrap();
            assert_eq!(lazy.info().hdr.as_ref(), eager.hdr_ref());
            assert_eq!(lazy.info().origin.as_deref(), Some(eager.origin()));
            let mut count = 0;
            while let Some(entry) = lazy.next_strip().unwrap() {
                let view = entry.strip.into_pixel_view().unwrap();
                assert_eq!(view.stride_bytes(), 11);
                assert_eq!(view.hdr_ref(), eager.hdr_ref());
                assert_eq!(view.origin(), Some(eager.origin()));
                assert_eq!(view.attached_claims(), eager.attached_claims());
                assert_eq!(view.orientation(), eager.orientation());
                for y in 0..view.height() {
                    assert!(core::ptr::eq(
                        view.row(y).as_ptr(),
                        src.row(count + y).as_ptr()
                    ));
                    assert_eq!(view.row(y), eager.row(count + y));
                }
                count += view.height();
            }
            assert_eq!(count, 7);
            let mut windowed = src
                .strips(3)
                .unwrap()
                .lazy_convert(&formats::RGB8_SRGB, &policy, None)
                .unwrap()
                .windowed(WindowedConfig::new(2, 1).unwrap())
                .unwrap();
            let mut rows = 0;
            while let Some(window) = windowed.next_window().unwrap() {
                let view = window.window.into_pixel_view().unwrap();
                assert_eq!(view.origin(), Some(eager.origin()));
                assert_eq!(view.hdr_ref(), eager.hdr_ref());
                assert_eq!(view.attached_claims(), eager.attached_claims());
                assert_eq!(view.orientation(), eager.orientation());
                for y in 0..view.height() {
                    assert_eq!(view.row(y), eager.row(window.window_start_y + y));
                }
                rows += window.core.height;
            }
            assert_eq!(rows, 7);
        }
    }
}

#[test]
fn audit_optional_hdr_declaration_matches_nonidentity_strip_metadata() {
    for hdr in [
        HdrMetadata::default(),
        HdrMetadata::new(Some(ContentLightLevel::new(900, 350)), None),
    ] {
        let src = PixelBuf::from_typed(
            vec![[0.25f32, 0.5, 0.75]; 8],
            4,
            2,
            PixelFormat::RGBF32_LINEAR,
        )
        .unwrap()
        .with_hdr(hdr);
        let mut lazy = src
            .strips(1)
            .unwrap()
            .lazy_convert(&formats::RGBAF32_LINEAR, &ConvertPolicy::permissive(), None)
            .unwrap();
        let declared = lazy.info().hdr.as_ref().copied();
        let entry = lazy.next_strip().unwrap().unwrap();
        let strip = entry.strip.into_pixel_view().unwrap();
        assert_eq!(declared.as_ref(), strip.hdr_ref());
        assert_eq!(declared, if hdr.is_empty() { None } else { Some(hdr) });
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn audit_direct_gain_map_rejects_contradictory_orientation_under_every_policy() {
    use gainmap::{GainMapApplyConfig, GainMapOrientation};
    let base = PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB).unwrap();
    let map_fmt = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::Untagged {
            total_channels: 1,
            alpha: AlphaMode::None,
        },
    )
    .unwrap();
    let map = PixelBuf::from_typed(vec![0u8, 70, 160, 255], 2, 2, map_fmt).unwrap();
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    for orientation in [
        GainMapOrientation::RequireIdentity,
        GainMapOrientation::Bake,
        GainMapOrientation::Passthrough,
    ] {
        let cfg = GainMapApplyConfig::alternate_rendition().with_orientation(orientation);
        for (base_o, map_o) in [
            (Orientation::Identity, Orientation::Rotate90),
            (Orientation::Rotate90, Orientation::Identity),
        ] {
            let base_view = base.as_view().with_orientation(base_o);
            let map_view: RasterView<'_> = map.as_view().with_orientation(map_o).into();
            let result = base_view
                .strips(1)
                .unwrap()
                .lazy_gain_map(&map_view, meta, None, &cfg);
            match result {
                Err(e) => assert!(matches!(
                    *e.error(),
                    ConvertError::Buffer(BufferError::IncompatibleLayout)
                )),
                Ok(_) => panic!("contradictory orientations admitted"),
            }
            let result =
                LazyGainMap::new(base_view.strips(1).unwrap(), &map_view, meta, None, &cfg);
            assert!(
                matches!(result, Err(e) if matches!(*e.error(), ConvertError::Buffer(BufferError::IncompatibleLayout)))
            );
        }
        let both = base.as_view().with_orientation(Orientation::Rotate90);
        let map_view: RasterView<'_> = map.as_view().with_orientation(Orientation::Rotate90).into();
        let result = both
            .strips(1)
            .unwrap()
            .lazy_gain_map(&map_view, meta, None, &cfg);
        if orientation == GainMapOrientation::Passthrough {
            let mut accepted = result.unwrap();
            assert_eq!(accepted.info().orientation, Orientation::Rotate90);
            assert_eq!(
                accepted
                    .next_strip()
                    .unwrap()
                    .unwrap()
                    .strip
                    .as_view()
                    .orientation(),
                Orientation::Rotate90
            );
        } else {
            assert!(matches!(result, Err(e) if *e.error() == ConvertError::UnsupportedRoute));
        }
    }
}

#[cfg(all(feature = "hdr-transfers", feature = "bt2446a"))]
#[test]
fn audit_lazy_convert_retains_resolved_plan_and_replay_for_measured_hdr_chain() {
    let src = PixelBuf::from_typed(
        vec![[0.25f32, 1.5, 4.0]; 24],
        4,
        6,
        PixelFormat::RGBF32_LINEAR,
    )
    .unwrap();
    let hdr_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::LINEAR_SRGB.with_primaries(Primaries::Bt2020),
    )
    .unwrap();
    let permissive = ConvertPolicy::permissive();
    let eager_hdr = ImagePlan::convert(&src, &hdr_fmt, &permissive).unwrap();
    let mut first = src
        .strips(2)
        .unwrap()
        .lazy_convert(
            &hdr_fmt,
            &permissive,
            Some(Nits::new_positive(1000.0).unwrap()),
        )
        .unwrap();
    assert_eq!(first.next_strip().unwrap().unwrap().start_y, 0);
    // Factories reopen the beginning even after the lending cursor advanced.
    for rows in [1, 3, 2] {
        let mut pass = first.open_strips(rows).unwrap();
        let mut y = 0;
        while let Some(entry) = pass.next_strip().unwrap() {
            let p = entry.strip.into_pixel_view().unwrap();
            for row in 0..p.height() {
                assert_eq!(p.row(row), eager_hdr.row(y));
                y += 1;
            }
        }
        assert_eq!(y, 6);
    }
    let sdr = ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
    let eager = ImagePlan::convert(&eager_hdr, &formats::RGB8_SRGB, &sdr).unwrap();
    let measured = first
        .lazy_convert_with_peak(&formats::RGB8_SRGB, &sdr, PeakSource::Measured)
        .unwrap();
    for _ in 0..2 {
        let mut pass = measured.open_strips(2).unwrap();
        let mut y = 0;
        while let Some(entry) = pass.next_strip().unwrap() {
            let p = entry.strip.into_pixel_view().unwrap();
            for row in 0..p.height() {
                assert_eq!(p.row(row), eager.row(y));
                y += 1;
            }
        }
        assert_eq!(y, 6);
    }
    let actual = measured
        .into_strip_source(3)
        .unwrap()
        .collect_buf(None)
        .unwrap();
    for y in 0..6 {
        assert_eq!(actual.row(y), eager.row(y));
    }
    assert_eq!(actual.attached_claims(), eager.attached_claims());
    assert_eq!(actual.hdr(), eager.hdr());
    assert_eq!(actual.origin(), eager.origin());
}

struct Counted<S> {
    source: S,
    rows_read: std::rc::Rc<std::cell::Cell<u32>>,
}
impl<S: StripSource> StripSource for Counted<S> {
    type Error = S::Error;
    fn info(&self) -> RasterInfo<'_> {
        self.source.info()
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let entry = self.source.next_strip()?;
        if let Some(e) = &entry {
            self.rows_read.set(e.start_y + e.strip.height());
        }
        Ok(entry)
    }
}

#[test]
fn reconstruction_uses_multirow_cores_and_only_required_vertical_halo() {
    for (roles, sx, sy) in [
        (vec![PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr], 2, 2),
        (vec![PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr], 2, 1),
        (vec![PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr], 1, 1),
        (vec![PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr], 4, 4),
        (vec![PlaneRole::R, PlaneRole::G, PlaneRole::B], 1, 1),
        (vec![PlaneRole::Y], 1, 1),
    ] {
        let specs: Vec<_> = roles
            .iter()
            .map(|&role| {
                let f = PlaneFormat::new(role, SampleType::U8);
                if matches!(role, PlaneRole::Cb | PlaneRole::Cr) {
                    f.with_subsampling(sx, sy)
                } else {
                    f
                }
            })
            .collect();
        let mut parent = PlanarBuf::new(41, 65, &specs)
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_chroma_siting(ChromaSiting::Center)
            .with_matrix_coefficients(MatrixCoefficients::BT709);
        for (i, plane) in parent.as_view_mut().planes_mut().iter_mut().enumerate() {
            for y in 0..plane.height() {
                for (x, b) in plane.row_mut(y).iter_mut().enumerate() {
                    *b = ((x * 37 + y as usize * 71 + i * 53) % 256) as u8;
                }
            }
        }
        let view = parent.crop_view(PixelRect::new(1, 3, 37, 57)).unwrap();
        let layout = if roles.len() == 1 {
            SampleLayout::GRAYF32
        } else {
            SampleLayout::RGBF32
        };
        for options in [
            PlanarReconstructionOptions::nearest(),
            PlanarReconstructionOptions::bilinear(),
        ] {
            let eager = reconstruct_planar_to_buf(&view, layout, &options).unwrap();
            let read = std::rc::Rc::new(std::cell::Cell::new(0));
            let source = Counted {
                source: view.strips(1).unwrap(),
                rows_read: read.clone(),
            };
            let mut lazy = source.lazy_reconstruct(options).unwrap();
            let mut y = 0;
            while let Some(entry) = lazy.next_strip().unwrap() {
                let pixels = entry.strip.into_pixel_view().unwrap();
                assert_eq!(entry.start_y, y);
                assert_eq!(pixels.height(), 16.min(57 - y));
                if y == 0 {
                    let halo = if options.upsample == ChromaUpsample::Bilinear && sy > 1 {
                        u32::from(sy)
                    } else {
                        0
                    };
                    assert_eq!(read.get(), 16 + halo);
                }
                for row in 0..pixels.height() {
                    assert_eq!(
                        pixels.row(row),
                        eager.row(y + row),
                        "{roles:?} {sx}x{sy} {options:?} row {}",
                        y + row
                    );
                }
                y += pixels.height();
            }
            assert_eq!(y, 57);
        }
    }
}

struct PeakProbe<'a> {
    view: PixelView<'a>,
    requested: std::rc::Rc<std::cell::Cell<u32>>,
    read: std::rc::Rc<std::cell::Cell<u32>>,
}
impl OpenStripSource for PeakProbe<'_> {
    type ReplayError = At<BufferError>;
    type Cursor<'a>
        = Counted<ResidentStrips<'a>>
    where
        Self: 'a;
    fn open_strips(&self, rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
        self.requested.set(rows);
        Ok(Counted {
            source: self.view.strips(rows)?,
            rows_read: self.read.clone(),
        })
    }
}
impl<'a> IntoStripSource for PeakProbe<'a> {
    type Source = ResidentStrips<'a>;
    fn into_strip_source(self, rows: u32) -> Result<Self::Source, At<BufferError>> {
        self.view.into_strip_source(rows)
    }
}

#[test]
fn peak_planning_reads_bounded_multirow_pass_only_for_required_measurement() {
    let hdr = PixelBuf::from_typed(
        vec![[0.25f32, 1.5, 4.0]; 4 * 67],
        4,
        67,
        PixelFormat::RGBF32_LINEAR,
    )
    .unwrap()
    .with_hdr(HdrMetadata::new(
        Some(ContentLightLevel::new(1000, 400)),
        None,
    ));
    let sdr = PixelBuf::new(4, 67, PixelFormat::RGB8_SRGB).unwrap();
    let policy =
        ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
    #[cfg(not(feature = "bt2446a"))]
    let policy = policy.with_tone_mapper(std::sync::Arc::new(PeakMapper));
    for (view, peak, must_measure) in [
        (hdr.as_view(), PeakSource::Measured, true),
        (
            hdr.as_view(),
            PeakSource::Fixed(Nits::new_positive(1000.0).unwrap()),
            false,
        ),
        (hdr.as_view(), PeakSource::Declared, false),
        (sdr.as_view(), PeakSource::Measured, false),
    ] {
        let requested = std::rc::Rc::new(std::cell::Cell::new(0));
        let read = std::rc::Rc::new(std::cell::Cell::new(0));
        let probe = PeakProbe {
            view: view.clone(),
            requested: requested.clone(),
            read: read.clone(),
        };
        let lazy = probe
            .lazy_convert_with_peak(&formats::RGB8_SRGB, &policy, peak)
            .unwrap();
        assert_eq!(requested.get(), 32);
        assert_eq!(read.get(), if must_measure { 67 } else { 0 });
        let eager =
            ImagePlan::convert_with_peak(&view, &formats::RGB8_SRGB, &policy, peak).unwrap();
        let output = lazy.collect_buf(None).unwrap();
        for y in 0..67 {
            assert_eq!(output.row(y), eager.row(y));
        }
    }
}
