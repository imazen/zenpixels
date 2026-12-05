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

#[cfg(all(feature = "gainmap", not(feature = "bt2446a")))]
#[derive(Debug)]
struct PeakMapper;
#[cfg(all(feature = "gainmap", not(feature = "bt2446a")))]
impl zenpixels_convert::tonemap::StripMapper for PeakMapper {
    fn map_strip(&self, src: &[f32], dst: &mut [f32]) {
        for (src, dst) in src.iter().zip(dst) {
            *dst = src.clamp(0.0, 1.0);
        }
    }
}
#[cfg(all(feature = "gainmap", not(feature = "bt2446a")))]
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
