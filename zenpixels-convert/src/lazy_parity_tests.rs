//! Exact eager/lazy witnesses, allocation bounds, and cooperative cancellation.
use super::*;
use crate::*;
use how_far::{Child, Execution, PhaseSpec, PlanError, Report};

fn fixture(w: u32, h: u32) -> PlanarBuf {
    let mut p = PlanarBuf::new_zeroed(
        w,
        h,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
        ],
        RowAlign::Tight,
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_chroma_siting(ChromaSiting::Center)
    .with_matrix_coefficients(MatrixCoefficients::BT709);
    let mut view = p.try_as_view_mut().unwrap();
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
            let raster: ImageSignalView<'_> = p.clone().into();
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
            let p = entry.strip.as_packed().unwrap();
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
    use crate::gainmap::{GainMapApplyConfig, apply_gain_map_with};
    let (w, h) = (37, 1025);
    let base = fixture(w, h);
    let mut map = PlanarBuf::new_zeroed(
        w.div_ceil(4),
        h.div_ceil(4),
        &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
        RowAlign::Tight,
    )
    .unwrap()
    .with_color(ColorSpace::untagged(1, AlphaMode::None));
    for y in 0..map.height() {
        map.try_as_view_mut().unwrap().planes_mut()[0]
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
    let expected = PixelPlan::convert(&hdr, &formats::RGBA8_SRGB, &policy).unwrap();
    let mut dst =
        PixelBuf::new_banded(w, h, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(7)).unwrap();
    let measured = allocation_counter::measure(|| {
        view.lazy_hdr(&cfg, PlanarReconstructionOptions::nearest())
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
    let eager = PixelPlan::convert(&src, &formats::RGB8_SRGB, &policy).unwrap();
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
    let eager = PixelPlan::convert(&source, &formats::RGBA8_SRGB, &policy).unwrap();
    for rows in [8, 16, 64] {
        assert!(w as usize * rows as usize * 16 > 65536);
        let cursor = source.strips(rows).unwrap();
        let mut lazy = cursor
            .lazy_convert(&formats::RGBA8_SRGB, &policy, None)
            .unwrap();
        let mut count = 0;
        while let Some(entry) = lazy.next_strip().unwrap() {
            let view = entry.strip.as_packed().unwrap();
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
impl crate::tonemap::StripMapper for PeakMapper {
    fn map_strip(&self, src: &[f32], dst: &mut [f32]) {
        for (src, dst) in src.iter().zip(dst) {
            *dst = src.clamp(0.0, 1.0);
        }
    }
}
#[cfg(not(feature = "bt2446a"))]
impl crate::tonemap::ToneMapper for PeakMapper {
    fn requirements(&self) -> crate::tonemap::Requirements {
        crate::tonemap::Requirements::SOURCE_PEAK_ONLY
    }
    fn prepare(
        &self,
        _: &crate::tonemap::ToneMapContext,
        _: Option<&dyn Pulse>,
    ) -> Result<crate::tonemap::PreparedMapper, At<ConvertError>> {
        Ok(crate::tonemap::PreparedMapper::Streaming(Box::new(
            PeakMapper,
        )))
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
    // Both consuming and lock-free `&T: IntoStripSource` replay accept the native view itself.
    let actual = cropped
        .clone()
        .into_strip_source(4)
        .unwrap()
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .collect_buf(None)
        .unwrap();
    let replay = (&cropped)
        .into_strip_source(4)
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
                .with_hdr(hdr.clone())
                .with_assumed_claims(claims)
                .with_orientation(Orientation::FlipH);
            assert!(src.origin().is_none());
            let policy = ConvertPolicy::lossless();
            let eager = PixelPlan::convert(&src, &formats::RGB8_SRGB, &policy).unwrap();
            let mut lazy = src
                .strips(3)
                .unwrap()
                .lazy_convert(&formats::RGB8_SRGB, &policy, None)
                .unwrap();
            assert_eq!(lazy.info().hdr, eager.hdr());
            assert_eq!(lazy.info().origin.as_deref(), Some(eager.origin()));
            let mut count = 0;
            while let Some(entry) = lazy.next_strip().unwrap() {
                let view = entry.strip.as_packed().unwrap();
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
                let view = window.window.as_packed().unwrap();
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
        .with_hdr(hdr.clone());
        let mut lazy = src
            .strips(1)
            .unwrap()
            .lazy_convert(&formats::RGBAF32_LINEAR, &ConvertPolicy::permissive(), None)
            .unwrap();
        let declared = lazy.info().hdr;
        let entry = lazy.next_strip().unwrap().unwrap();
        let strip = entry.strip.as_packed().unwrap();
        assert_eq!(declared, strip.hdr());
        assert_eq!(declared, hdr);
    }
}

#[cfg(feature = "gainmap")]
#[test]
fn audit_direct_gain_map_rejects_contradictory_orientation_under_every_policy() {
    use gainmap::{GainMapApplyConfig, GainMapOrientation};
    let base = PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB).unwrap();
    let map_fmt = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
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
            let map_view: ImageSignalView<'_> = map.as_view().with_orientation(map_o).into();
            let result = base_view.strips(1).unwrap().lazy_gain_map(
                map_view.clone(),
                meta.clone(),
                None,
                &cfg,
                PlanarReconstructionOptions::nearest(),
            );
            match result {
                Err(e) => assert!(matches!(
                    *e.error(),
                    ConvertError::Buffer(BufferError::IncompatibleLayout)
                )),
                Ok(_) => panic!("contradictory orientations admitted"),
            }
            let result = LazyGainMap::new(
                base_view.strips(1).unwrap(),
                map_view,
                meta.clone(),
                None,
                &cfg,
                PlanarReconstructionOptions::nearest(),
            );
            assert!(
                matches!(result, Err(e) if matches!(*e.error(), ConvertError::Buffer(BufferError::IncompatibleLayout)))
            );
        }
        let both = base.as_view().with_orientation(Orientation::Rotate90);
        let map_view: ImageSignalView<'_> =
            map.as_view().with_orientation(Orientation::Rotate90).into();
        let result = both.strips(1).unwrap().lazy_gain_map(
            map_view,
            meta.clone(),
            None,
            &cfg,
            PlanarReconstructionOptions::nearest(),
        );
        if orientation == GainMapOrientation::Passthrough {
            let mut accepted = result.unwrap();
            assert_eq!(accepted.info().orientation, Orientation::Rotate90);
            assert_eq!(
                accepted
                    .next_strip()
                    .unwrap()
                    .unwrap()
                    .strip
                    .as_packed()
                    .unwrap()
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
    let eager_hdr = PixelPlan::convert(&src, &hdr_fmt, &permissive).unwrap();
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
    // Zero-GAT `RewindStripSource::rewind()` resets cursor to row 0 reusing warm scratch.
    for _ in 0..3 {
        first.rewind().unwrap();
        let mut y = 0;
        while let Some(entry) = first.next_strip().unwrap() {
            let p = entry.strip.as_packed().unwrap();
            for row in 0..p.height() {
                assert_eq!(p.row(row), eager_hdr.row(y));
                y += 1;
            }
        }
        assert_eq!(y, 6);
    }
    first.rewind().unwrap();
    let sdr = ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
    let eager = PixelPlan::convert(&eager_hdr, &formats::RGB8_SRGB, &sdr).unwrap();
    let mut measured = first
        .lazy_convert_with_peak(&formats::RGB8_SRGB, &sdr, PeakSource::Measured)
        .unwrap();
    for _ in 0..2 {
        measured.rewind().unwrap();
        let mut y = 0;
        while let Some(entry) = measured.next_strip().unwrap() {
            let p = entry.strip.as_packed().unwrap();
            for row in 0..p.height() {
                assert_eq!(p.row(row), eager.row(y));
                y += 1;
            }
        }
        assert_eq!(y, 6);
    }
    measured.rewind().unwrap();
    let actual = measured.collect_buf(None).unwrap();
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
    fn info(&self) -> FrameInfo<'_> {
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
impl<S: RewindStripSource> RewindStripSource for Counted<S> {
    fn rewind(&mut self) -> Result<(), Self::Error> {
        self.source.rewind()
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
        let mut parent = PlanarBuf::new_zeroed(41, 65, &specs, RowAlign::Tight)
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_chroma_siting(ChromaSiting::Center)
            .with_matrix_coefficients(MatrixCoefficients::BT709);
        for (i, plane) in parent
            .try_as_view_mut()
            .unwrap()
            .planes_mut()
            .iter_mut()
            .enumerate()
        {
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
                let pixels = entry.strip.as_packed().unwrap();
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
        let read = std::rc::Rc::new(std::cell::Cell::new(0));
        let probe = Counted {
            source: view.strips(32).unwrap(),
            rows_read: read.clone(),
        };
        let lazy = probe
            .lazy_convert_with_peak(&formats::RGB8_SRGB, &policy, peak)
            .unwrap();
        assert_eq!(read.get(), if must_measure { 67 } else { 0 });
        let eager =
            PixelPlan::convert_with_peak(&view, &formats::RGB8_SRGB, &policy, peak).unwrap();
        let output = lazy.collect_buf(None).unwrap();
        for y in 0..67 {
            assert_eq!(output.row(y), eager.row(y));
        }
    }
}

// ---------------------------------------------------------------------------
// Moved from greenfield_06_convert_contracts.rs (internal lazy surface proofs)
// ---------------------------------------------------------------------------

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

#[cfg(all(feature = "hdr-transfers", feature = "bt2446a"))]
#[test]
fn zero_gat_rewind_strip_source_multipass_hdr_to_sdr_parity() {
    let mut hdr = PixelBuf::new(16, 15, PixelFormat::RGBF32_LINEAR).unwrap();
    {
        let mut hvm = hdr.as_view_mut();
        for y in 0..15 {
            let row = hvm.row_as_mut::<f32>(y).unwrap();
            for x in 0..16 {
                let scale = 0.25 + (x as f32 + y as f32) * 0.2;
                row[x * 3] = scale;
                row[x * 3 + 1] = scale * 0.7;
                row[x * 3 + 2] = scale * 0.4;
            }
        }
    }
    let sdr_policy =
        ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
    let eager = PixelPlan::convert(&hdr, &formats::RGB8_SRGB, &sdr_policy).unwrap();

    let mut lazy = hdr
        .strips(4)
        .unwrap()
        .lazy_convert_with_peak(&formats::RGB8_SRGB, &sdr_policy, PeakSource::Measured)
        .unwrap();

    // Two full streaming passes via zero-GAT RewindStripSource::rewind().
    for pass in 0..2 {
        if pass > 0 {
            lazy.rewind().unwrap();
        }
        let mut y = 0u32;
        while let Some(entry) = lazy.next_strip().unwrap() {
            let band = entry.strip.as_packed().unwrap();
            assert_eq!(entry.start_y, y);
            for r in 0..band.height() {
                assert_eq!(
                    band.row(r),
                    eager.row(y + r),
                    "rewind pass {pass} row {}",
                    y + r
                );
            }
            y += band.height();
        }
        assert_eq!(y, 15);
    }
}

#[test]
fn lazy_capture_420_siting_aware_zero_bit_parity_and_reconstruct_roundtrip() {
    let policy = ConvertPolicy::permissive();
    let plane_formats = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];

    for (w, h) in [(16u32, 12u32), (15u32, 11u32)] {
        let src = make_rgb8_pattern(w, h);
        for siting in [ChromaSiting::Center, ChromaSiting::Left] {
            let spec = PlanarCaptureSpec::full_frame(
                w,
                h,
                plane_formats,
                siting,
                Cicp::new(1, 13, 1, true),
            );
            let full_plan = PlanarCapturePlan::build(src.format(), spec.clone(), &policy).unwrap();
            let mut scratch = CaptureScratch::owned();
            let expected = full_plan
                .capture_to_buf(src.as_view(), &mut scratch)
                .unwrap();

            for strip_rows in [3u32, 5u32] {
                let captured = src
                    .strips(strip_rows)
                    .unwrap()
                    .lazy_capture(
                        spec.clone(),
                        &policy,
                        PlanarCaptureOptions::siting_aware(),
                        None,
                    )
                    .unwrap()
                    .collect_planar()
                    .unwrap();

                assert_eq!(captured.size(), expected.size());
                assert_eq!(captured.planes().len(), expected.planes().len());
                for (pi, (got_p, exp_p)) in captured
                    .planes()
                    .iter()
                    .zip(expected.planes().iter())
                    .enumerate()
                {
                    assert_eq!(got_p.size(), exp_p.size());
                    for y in 0..exp_p.height() {
                        assert_eq!(
                            got_p.row(y),
                            exp_p.row(y),
                            "LazyCapture mismatch {w}x{h} {siting:?} strip={strip_rows} plane={pi} row={y}"
                        );
                    }
                }
            }

            // Streaming LazyCapture -> LazyReconstruct roundtrip matches eager reconstruct of expected!
            let rec_opts = PlanarReconstructionOptions::bilinear();
            let eager_roundtrip =
                reconstruct_planar_to_buf(&expected.as_view(), SampleLayout::RGBF32, &rec_opts)
                    .unwrap();
            let lazy_roundtrip = src
                .strips(3)
                .unwrap()
                .lazy_capture(spec, &policy, PlanarCaptureOptions::siting_aware(), None)
                .unwrap()
                .lazy_reconstruct(rec_opts)
                .unwrap()
                .collect_buf(None)
                .unwrap();
            for y in 0..h {
                assert_eq!(
                    lazy_roundtrip.row(y),
                    eager_roundtrip.row(y),
                    "LazyCapture->LazyReconstruct roundtrip mismatch {w}x{h} {siting:?} row={y}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Bugfix 3 & 4 proofs: LazyCapture 0-alloc interior reuse & StripSource::map_err
// ---------------------------------------------------------------------------

#[test]
fn lazy_capture_reuses_window_buffer_zero_alloc_on_interior_strips() {
    let w = 32u32;
    let h = 80u32;
    let src = make_rgb8_pattern(w, h);
    let policy = ConvertPolicy::permissive();
    let plane_formats = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];
    let spec = PlanarCaptureSpec::full_frame(
        w,
        h,
        plane_formats,
        ChromaSiting::Center,
        Cicp::new(1, 13, 1, true),
    );
    // 80 rows with LazyCapture's 16-row core windows (4:2:0 halo=2):
    // strip 0: y=0..16 (top edge, window 0..18, height 18)
    // strip 1: y=16..32 (first interior window 14..34, height 20) -> warms out_planar
    // strip 2: y=32..48 (interior window 30..50, height 20) -> reuses in-place (0 allocs!)
    // strip 3: y=48..64 (interior window 46..66, height 20) -> reuses in-place (0 allocs!)
    // strip 4: y=64..80 (bottom edge, window 62..80, height 18)
    let mut cap = src
        .strips(16)
        .unwrap()
        .lazy_capture(spec, &policy, PlanarCaptureOptions::siting_aware(), None)
        .unwrap();

    // Strip 0 (top edge) & strip 1 (first full interior window, warms out_planar)
    assert_eq!(cap.next_strip().unwrap().unwrap().strip.height(), 16);
    assert_eq!(cap.next_strip().unwrap().unwrap().strip.height(), 16);

    // Interior strips 2 and 3 MUST perform 0 heap allocations!
    for strip_idx in 2..=3 {
        let info = allocation_counter::measure(|| {
            let entry = cap.next_strip().unwrap().expect("interior strip");
            assert_eq!(entry.strip.height(), 16);
        });
        assert_eq!(
            info.count_total, 0,
            "interior LazyCapture::next_strip #{strip_idx} allocated {} times ({} bytes)",
            info.count_total, info.bytes_total
        );
    }
}

#[test]
fn external_custom_error_strip_source_via_map_err_into_lazy_pipeline() {
    #[derive(Debug)]
    #[allow(dead_code)]
    struct CustomErr(&'static str);

    struct CustomPlanarSource<'a> {
        inner: ResidentStrips<'a>,
        fail_after: Option<usize>,
        emitted: usize,
    }

    impl StripSource for CustomPlanarSource<'_> {
        type Error = CustomErr;
        fn info(&self) -> FrameInfo<'_> {
            self.inner.info()
        }
        fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
            if self.fail_after == Some(self.emitted) {
                return Err(CustomErr("boom"));
            }
            self.emitted += 1;
            self.inner.next_strip().map_err(|_| CustomErr("inner"))
        }
    }

    let planar = fixture(24, 18);
    let expected = reconstruct_planar_to_buf(
        &planar.as_view(),
        SampleLayout::RGB8,
        &PlanarReconstructionOptions::bilinear(),
    )
    .unwrap();

    // Happy path: custom-error StripSource adapted with StripSource::map_err flows through
    // LazyReconstruct -> LazyConvert with 0-bit parity.
    let custom = CustomPlanarSource {
        inner: planar.strips(6).unwrap(),
        fail_after: None,
        emitted: 0,
    };
    let out = custom
        .map_err(|_| err_at(ConvertError::UnsupportedRoute))
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .lazy_convert(&formats::RGB8_SRGB, &ConvertPolicy::permissive(), None)
        .unwrap()
        .collect_buf(None)
        .unwrap();
    assert!(out.as_view().pixels_eq(&expected.as_view()));

    // Error path: custom error propagates cleanly through map_err -> LazyReconstruct -> LazyConvert.
    let failing = CustomPlanarSource {
        inner: planar.strips(6).unwrap(),
        fail_after: Some(1),
        emitted: 0,
    };
    let err = failing
        .map_err(|_| err_at(ConvertError::UnsupportedRoute))
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .lazy_convert(&formats::RGB8_SRGB, &ConvertPolicy::permissive(), None)
        .unwrap()
        .collect_buf(None)
        .unwrap_err();
    assert_eq!(*err.error(), ConvertError::UnsupportedRoute);
}

#[test]
fn lazy_reconstruct_pipe_into_direct_matches_collect_buf_and_preserves_metadata() {
    let planar = fixture(23, 19).with_orientation(Orientation::Rotate90);
    let expected = planar
        .as_view()
        .strips(5)
        .unwrap()
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .collect_buf(None)
        .unwrap();

    let mut dst = PixelBuf::new_banded(
        23,
        19,
        expected.format().clone(),
        BandSizing::RowsPerBand(4),
    )
    .unwrap();
    planar
        .as_view()
        .strips(5)
        .unwrap()
        .lazy_reconstruct(PlanarReconstructionOptions::bilinear())
        .unwrap()
        .pipe_into(&mut dst, None)
        .unwrap();

    assert!(dst.as_view().pixels_eq(&expected.as_view()));
    assert_eq!(dst.orientation(), Orientation::Rotate90);
}
