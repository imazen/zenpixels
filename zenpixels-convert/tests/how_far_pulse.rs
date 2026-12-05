//! End-to-end tests for optional `Option<&dyn how_far::Pulse>` cancellation and
//! row/stage progress across `zenpixels-convert`.

extern crate alloc;

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use how_far::{Child, ChildPulse, Execution, Outcome, PhaseSpec, PlanError, Pulse, Report};
use zenpixels_convert::{
    AlphaCompaction, AsStopReason, BandSizing, BandedBuf, CaptureScratch, ChromaSiting, Cicp,
    ColorOrigin, CompactionReport, ConvertError, ConvertPolicy, DiffuseWhite, ImagePlan,
    LightLevelMethod, Orientation, OutputPlan, OutputSignaling, PeakSource, PixelBuf, PixelFormat,
    PlanarBuf, PlanarCaptureOptions, PlanarCapturePlan, PlanarCaptureSpec,
    PlanarReconstructionOptions, PlaneFormat, PlaneRole, RowPlan, SampleLayout, SampleType, Stop,
    StopOnly, StopReason, apply_orientation, apply_orientation_banded_into_with_pulse,
    apply_orientation_banded_with_pulse, apply_orientation_into_with_pulse,
    apply_orientation_owned_with_pulse, apply_orientation_with_pulse, compact_in_place_with_pulse,
    compact_to_buf_with_pulse, measure_content_light_level_with_pulse,
    measure_histogram_with_pulse, measure_max_smoothed_with_pulse, measure_peak_with_pulse,
    reconstruct_planar_f32_with_pulse, reconstruct_planar_into_with_pulse,
    reconstruct_planar_to_buf_with_pulse,
};

struct AlwaysCancel(StopReason);
impl Stop for AlwaysCancel {
    fn check(&self) -> Result<(), StopReason> {
        Err(self.0)
    }
}

struct CancelAfter {
    checks: AtomicUsize,
    limit: usize,
}
impl CancelAfter {
    fn new(limit: usize) -> Self {
        Self {
            checks: AtomicUsize::new(0),
            limit,
        }
    }
}
impl Stop for CancelAfter {
    fn check(&self) -> Result<(), StopReason> {
        let n = self.checks.fetch_add(1, Ordering::Relaxed);
        if n >= self.limit {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Minimal diagnostic `Pulse` that records completed units, stage splits,
/// finished stage outcomes, and any `how-far` protocol issues (zero issues required!).
#[derive(Default)]
struct RecordingPulse {
    units: AtomicU64,
    checks: AtomicUsize,
    splits: AtomicUsize,
    finished_ok: AtomicUsize,
    finished_cancelled: AtomicUsize,
    abandoned: AtomicUsize,
    issues: AtomicUsize,
    cancel_after_units: AtomicU64,
    cancel_enabled: AtomicBool,
}

impl RecordingPulse {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn cancel_after_units(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            cancel_after_units: AtomicU64::new(limit),
            cancel_enabled: AtomicBool::new(true),
            ..Self::default()
        })
    }
}

struct RecordingChild {
    root: Arc<RecordingPulse>,
    done: AtomicBool,
}

impl Stop for RecordingPulse {
    fn check(&self) -> Result<(), StopReason> {
        self.checks.fetch_add(1, Ordering::Relaxed);
        if self.cancel_enabled.load(Ordering::Relaxed)
            && self.units.load(Ordering::Relaxed) >= self.cancel_after_units.load(Ordering::Relaxed)
        {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

impl Report for RecordingPulse {
    fn advance(&self, completed: u64) {
        self.units.fetch_add(completed, Ordering::Relaxed);
    }
}

impl Pulse for RecordingPulse {
    fn record_issue(&self, _error: PlanError) {
        self.issues.fetch_add(1, Ordering::Relaxed);
    }

    fn split(
        &self,
        _execution: Execution,
        parts: &[PhaseSpec<'_>],
    ) -> Result<Vec<Child<'_>>, PlanError> {
        PhaseSpec::validate_split(parts)?;
        self.splits.fetch_add(1, Ordering::Relaxed);
        Ok(parts
            .iter()
            .map(|_| {
                Child::new(RecordingChild {
                    root: Arc::new(Self::default()),
                    done: AtomicBool::new(false),
                })
            })
            .collect())
    }
}

struct SharedRecordingPulse(Arc<RecordingPulse>);

impl Stop for SharedRecordingPulse {
    fn check(&self) -> Result<(), StopReason> {
        self.0.check()
    }
}
impl Report for SharedRecordingPulse {
    fn advance(&self, completed: u64) {
        self.0.advance(completed);
    }
}
impl Pulse for SharedRecordingPulse {
    fn record_issue(&self, error: PlanError) {
        self.0.record_issue(error);
    }

    fn split(
        &self,
        _execution: Execution,
        parts: &[PhaseSpec<'_>],
    ) -> Result<Vec<Child<'_>>, PlanError> {
        PhaseSpec::validate_split(parts)?;
        self.0.splits.fetch_add(1, Ordering::Relaxed);
        Ok(parts
            .iter()
            .map(|_| {
                Child::new(RecordingChild {
                    root: Arc::clone(&self.0),
                    done: AtomicBool::new(false),
                })
            })
            .collect())
    }
}

impl Stop for RecordingChild {
    fn check(&self) -> Result<(), StopReason> {
        self.root.check()
    }
}
impl Report for RecordingChild {
    fn advance(&self, completed: u64) {
        self.root.advance(completed);
    }
}
impl Pulse for RecordingChild {
    fn record_issue(&self, error: PlanError) {
        self.root.record_issue(error);
    }
    fn split(
        &self,
        _execution: Execution,
        parts: &[PhaseSpec<'_>],
    ) -> Result<Vec<Child<'_>>, PlanError> {
        PhaseSpec::validate_split(parts)?;
        self.root.splits.fetch_add(1, Ordering::Relaxed);
        Ok(parts
            .iter()
            .map(|_| {
                Child::new(RecordingChild {
                    root: Arc::clone(&self.root),
                    done: AtomicBool::new(false),
                })
            })
            .collect())
    }
}
impl ChildPulse for RecordingChild {
    fn finish(self: Box<Self>, outcome: Outcome) -> Result<(), PlanError> {
        self.done.store(true, Ordering::Relaxed);
        match outcome {
            Outcome::Succeeded | Outcome::Skipped => {
                self.root.finished_ok.fetch_add(1, Ordering::Relaxed);
            }
            Outcome::Cancelled => {
                self.root.finished_cancelled.fetch_add(1, Ordering::Relaxed);
            }
            Outcome::Abandoned => {
                self.root.abandoned.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        Ok(())
    }
}
impl Drop for RecordingChild {
    fn drop(&mut self) {
        if !self.done.load(Ordering::Relaxed) {
            self.root.abandoned.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[test]
fn image_plan_and_output_plan_pulse_progress_and_cancel() {
    let src = PixelBuf::from_typed(
        vec![[100u8, 150, 200]; 16 * 12],
        16,
        12,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    let policy = ConvertPolicy::permissive();

    // 1. Progress counting across ImagePlan::execute_with_pulse
    let rec = RecordingPulse::new();
    let pulse = SharedRecordingPulse(Arc::clone(&rec));
    let plan = ImagePlan::build_with_pulse(
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBAF32_LINEAR,
        &policy,
        PeakSource::Measured,
        Some(&pulse),
    )
    .unwrap();
    let out = plan.execute_with_pulse(&src, Some(&pulse)).unwrap();
    assert_eq!((out.width(), out.height()), (16, 12));
    assert_eq!(rec.units.load(Ordering::Relaxed), 12);
    assert_eq!(rec.issues.load(Ordering::Relaxed), 0);
    assert_eq!(rec.abandoned.load(Ordering::Relaxed), 0);

    // 2. Mid-run cancellation via ImagePlan::convert_into_with_pulse
    let mut dst = PixelBuf::new(16, 12, PixelFormat::RGBAF32_LINEAR).unwrap();
    let cancel = CancelAfter::new(4);
    let stop_pulse = StopOnly::borrowed(&cancel);
    let err = ImagePlan::convert_into_with_pulse(
        &src,
        &mut dst,
        &policy,
        PeakSource::Measured,
        Some(&stop_pulse),
    )
    .unwrap_err();
    assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::Cancelled));
    assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));

    // 3. Pre-cancelled ImagePlan::execute_with_pulse allocates < 4 KiB (no output PixelBuf)
    let big = PixelBuf::new(512, 512, PixelFormat::RGB8_SRGB).unwrap();
    let pre = AlwaysCancel(StopReason::TimedOut);
    let pre_pulse = StopOnly::borrowed(&pre);
    let allocs = allocation_counter::measure(|| {
        let err = plan.execute_with_pulse(&big, Some(&pre_pulse)).unwrap_err();
        assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::TimedOut));
    });
    assert!(
        allocs.bytes_max < 4096,
        "pre-cancelled ImagePlan::execute_with_pulse allocated {} bytes",
        allocs.bytes_max
    );

    // 4. OutputPlan *_with_pulse (build, execute_view, execute_buf, adapt_for_encode)
    let out_plan = OutputPlan::build_with_pulse(
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
        &policy,
        PeakSource::Measured,
        OutputSignaling::Auto,
        Some(&pulse),
    )
    .unwrap();
    let _rp = out_plan.build_row_plan_with_pulse(None, None).unwrap();
    let err = out_plan
        .execute_view_with_pulse(src.as_view(), &ColorOrigin::assumed(), Some(&pre_pulse))
        .unwrap_err();
    assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::TimedOut));
    let err = out_plan
        .execute_buf_with_pulse(src.clone(), Some(&pre_pulse))
        .unwrap_err();
    assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::TimedOut));
    let err = OutputPlan::adapt_for_encode_with_pulse(
        src.as_view(),
        &ColorOrigin::assumed(),
        &[PixelFormat::RGBA8_SRGB],
        &policy,
        PeakSource::Measured,
        OutputSignaling::Auto,
        Some(&pre_pulse),
    )
    .unwrap_err();
    assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::TimedOut));

    // 5. RowPlan::build_with_pulse works with None
    let _row = RowPlan::build_with_pulse(
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
        &policy,
        None,
        None,
    )
    .unwrap();
}

#[cfg(all(feature = "hdr-transfers", feature = "bt2446a"))]
#[test]
fn image_plan_measured_hdr_reports_two_stages_and_cancels_cleanly() {
    let hdr = PixelBuf::from_typed(
        vec![[50_000u16, 40_000, 30_000]; 16 * 10],
        16,
        10,
        PixelFormat::RGB16_BT2100_PQ,
    )
    .unwrap();
    let policy = ConvertPolicy::display_sdr(
        DiffuseWhite::BT2408,
        zenpixels_convert::Nits::new_positive(100.0).unwrap(),
    );

    let rec = RecordingPulse::new();
    let pulse = SharedRecordingPulse(Arc::clone(&rec));
    let _out = ImagePlan::convert_with_pulse(
        &hdr,
        PixelFormat::RGB8_SRGB,
        &policy,
        PeakSource::Measured,
        Some(&pulse),
    )
    .unwrap();
    assert_eq!(rec.splits.load(Ordering::Relaxed), 1);
    assert_eq!(rec.units.load(Ordering::Relaxed), 20); // 10 measure rows + 10 convert rows
    assert_eq!(rec.finished_ok.load(Ordering::Relaxed), 2);
    assert_eq!(rec.issues.load(Ordering::Relaxed), 0);
    assert_eq!(rec.abandoned.load(Ordering::Relaxed), 0);

    // Cancel during stage 1 (measure-peak): stage 2 must be resolved NotRun (not Abandoned)!
    let rec_cancel = RecordingPulse::cancel_after_units(3);
    let pulse_cancel = SharedRecordingPulse(Arc::clone(&rec_cancel));
    let err = ImagePlan::convert_with_pulse(
        &hdr,
        PixelFormat::RGB8_SRGB,
        &policy,
        PeakSource::Measured,
        Some(&pulse_cancel),
    )
    .unwrap_err();
    assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::Cancelled));
    assert_eq!(rec_cancel.finished_cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(rec_cancel.abandoned.load(Ordering::Relaxed), 0);
    assert_eq!(rec_cancel.issues.load(Ordering::Relaxed), 0);
}

#[test]
fn orient_with_pulse_matches_bit_exact_and_cancels_mid_transpose() {
    // Dimensions > 64 rows so transpose strip chunking (64 rows/strip) runs multiple strips!
    let (w, h) = (73u32, 137u32);
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 3 + y * 5) & 0xFF) as u8);
            data.push(((x * 7 + y * 11) & 0xFF) as u8);
            data.push(((x * 13 + y * 17) & 0xFF) as u8);
            data.push(255);
        }
    }
    let src = PixelBuf::from_typed(data, w, h, PixelFormat::RGBA8_SRGB).unwrap();

    for orient in [
        Orientation::Identity,
        Orientation::FlipH,
        Orientation::FlipV,
        Orientation::Rotate180,
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Rotate270,
        Orientation::Transverse,
    ] {
        let reference = apply_orientation(&src.as_view(), orient).unwrap();
        let rec = RecordingPulse::new();
        let pulse = SharedRecordingPulse(Arc::clone(&rec));
        let with_p = apply_orientation_with_pulse(&src.as_view(), orient, Some(&pulse)).unwrap();
        assert_eq!(
            reference.as_view().as_contiguous_bytes().unwrap(),
            with_p.as_view().as_contiguous_bytes().unwrap(),
            "bit-exact mismatch on {orient:?}"
        );
        assert_eq!(
            rec.units.load(Ordering::Relaxed),
            u64::from(h),
            "row count mismatch on {orient:?}"
        );

        // Mid-transpose cancellation (after first 64-row strip for swaps_axes, or row 10 for others).
        let cancel_rec = RecordingPulse::cancel_after_units(10);
        let cancel_pulse = SharedRecordingPulse(Arc::clone(&cancel_rec));
        let err =
            apply_orientation_with_pulse(&src.as_view(), orient, Some(&cancel_pulse)).unwrap_err();
        assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::Cancelled));
        assert!(
            cancel_rec.units.load(Ordering::Relaxed) < u64::from(h),
            "did not stop early on {orient:?}"
        );
    }

    // Owned, into, and banded variants
    let pre = AlwaysCancel(StopReason::Cancelled);
    let pre_pulse = StopOnly::borrowed(&pre);
    assert_eq!(
        *apply_orientation_owned_with_pulse(src.clone(), Orientation::Rotate90, Some(&pre_pulse))
            .unwrap_err()
            .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );
    let mut dst = PixelBuf::new(h, w, PixelFormat::RGBA8_SRGB).unwrap();
    assert_eq!(
        *apply_orientation_into_with_pulse(
            &src.as_view(),
            Orientation::Rotate90,
            &mut dst.as_view_mut(),
            Some(&pre_pulse),
        )
        .unwrap_err()
        .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );

    let banded = BandedBuf::from_buf(src, BandSizing::RowsPerBand(32)).unwrap();
    let rec = RecordingPulse::new();
    let pulse = SharedRecordingPulse(Arc::clone(&rec));
    let mut banded_dst =
        BandedBuf::new(h, w, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(32)).unwrap();
    apply_orientation_banded_into_with_pulse(
        &banded,
        Orientation::Rotate90,
        &mut banded_dst,
        Some(&pulse),
    )
    .unwrap();
    assert_eq!(rec.units.load(Ordering::Relaxed), u64::from(h));
    assert_eq!(
        *apply_orientation_banded_with_pulse(
            &banded,
            Orientation::Rotate90,
            BandSizing::RowsPerBand(32),
            Some(&pre_pulse),
        )
        .unwrap_err()
        .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );
}

#[test]
fn planar_capture_reconstruct_measure_and_compact_pulse_contracts() {
    let (w, h) = (16u32, 12u32);
    let rgb = PixelBuf::from_typed(
        vec![[128u8, 128, 128, 255]; (w * h) as usize],
        w,
        h,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();

    // 1. PlanarCapturePlan *_with_pulse + reconstruct_planar_*_with_pulse
    let ycbcr_spec = PlanarCaptureSpec::full_frame(
        w,
        h,
        [
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        ],
        ChromaSiting::Center,
        Cicp::new(1, 13, 1, true),
    );
    let cap_plan = PlanarCapturePlan::build_with_pulse(
        rgb.format(),
        ycbcr_spec,
        &ConvertPolicy::permissive(),
        PlanarCaptureOptions::default(),
        None,
        None,
    )
    .unwrap();
    let mut scratch = CaptureScratch::with_capacity_f64s(cap_plan.required_scratch_f64s()).unwrap();
    let rec = RecordingPulse::new();
    let pulse = SharedRecordingPulse(Arc::clone(&rec));
    let planar: PlanarBuf = cap_plan
        .capture_to_buf_with_pulse(rgb.as_view(), &mut scratch, Some(&pulse))
        .unwrap();
    assert_eq!(rec.units.load(Ordering::Relaxed), u64::from(h));

    let cancel = CancelAfter::new(3);
    let stop_pulse = StopOnly::borrowed(&cancel);
    assert_eq!(
        *cap_plan
            .capture_to_buf_with_pulse(rgb.as_view(), &mut scratch, Some(&stop_pulse))
            .unwrap_err()
            .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );

    let rec2 = RecordingPulse::new();
    let pulse2 = SharedRecordingPulse(Arc::clone(&rec2));
    let _rebuilt = reconstruct_planar_to_buf_with_pulse(
        &planar.as_view(),
        SampleLayout::RGB8,
        &PlanarReconstructionOptions::bilinear(),
        Some(&pulse2),
    )
    .unwrap();
    assert_eq!(rec2.units.load(Ordering::Relaxed), u64::from(h));
    let _rebuilt_f32 = reconstruct_planar_f32_with_pulse(
        &planar.as_view(),
        &PlanarReconstructionOptions::nearest(),
        None,
    )
    .unwrap();
    let mut into_dst = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    let pre = AlwaysCancel(StopReason::Cancelled);
    let pre_pulse = StopOnly::borrowed(&pre);
    assert_eq!(
        *reconstruct_planar_into_with_pulse(
            &planar.as_view(),
            &mut into_dst.as_view_mut(),
            &PlanarReconstructionOptions::nearest(),
            Some(&pre_pulse),
        )
        .unwrap_err()
        .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );

    // 2. measure_*_with_pulse
    let rec_m = RecordingPulse::new();
    let pulse_m = SharedRecordingPulse(Arc::clone(&rec_m));
    let _peak = measure_peak_with_pulse(&rgb, DiffuseWhite::BT2408, None, Some(&pulse_m)).unwrap();
    assert_eq!(rec_m.units.load(Ordering::Relaxed), u64::from(h));
    let _hist = measure_histogram_with_pulse(
        &rgb,
        DiffuseWhite::BT2408,
        None,
        LightLevelMethod::MaxRgb,
        None,
    )
    .unwrap();
    let _cll = measure_content_light_level_with_pulse(
        &rgb,
        DiffuseWhite::BT2408,
        None,
        LightLevelMethod::MaxRgb,
        None,
    )
    .unwrap();
    let _sm = measure_max_smoothed_with_pulse(
        &rgb,
        DiffuseWhite::BT2408,
        None,
        LightLevelMethod::MaxRgb,
        None,
    )
    .unwrap();
    assert_eq!(
        *measure_peak_with_pulse(&rgb, DiffuseWhite::BT2408, None, Some(&pre_pulse))
            .unwrap_err()
            .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );

    // 3. compact *_with_pulse (2-stage compact_to_buf + non-mutating cancel on compact_in_place)
    let _rep = CompactionReport::measure_with_pulse(&rgb.as_view(), None).unwrap();
    let rec_c = RecordingPulse::new();
    let pulse_c = SharedRecordingPulse(Arc::clone(&rec_c));
    let compacted = compact_to_buf_with_pulse(&rgb.as_view(), Some(&pulse_c))
        .unwrap()
        .expect("gray opaque RGBA8 should compact to GRAY8");
    assert_eq!(compacted.format().layout(), SampleLayout::GRAY8);
    assert_eq!(rec_c.splits.load(Ordering::Relaxed), 1);
    assert_eq!(rec_c.finished_ok.load(Ordering::Relaxed), 2);
    assert_eq!(rec_c.issues.load(Ordering::Relaxed), 0);
    assert_eq!(rec_c.abandoned.load(Ordering::Relaxed), 0);

    let mut untouched = rgb.clone();
    let cancel_c = CancelAfter::new(2);
    let cancel_c_pulse = StopOnly::borrowed(&cancel_c);
    let err = compact_in_place_with_pulse(
        &mut untouched,
        AlphaCompaction::DropUnusedLanes,
        Some(&cancel_c_pulse),
    )
    .unwrap_err();
    assert_eq!(*err.error(), ConvertError::Cancelled(StopReason::Cancelled));
    assert_eq!(
        untouched.format(),
        rgb.format(),
        "cancelled compact_in_place_with_pulse must leave buffer unmodified"
    );
}

#[cfg(feature = "gainmap")]
#[test]
fn gainmap_multistage_bake_content_fit_and_dual_layer_orient_pulse() {
    use zenpixels_convert::gainmap::{
        GainMapApplyConfig, GainMapExtractConfig, GainMapOrientation, apply_gain_map_oriented,
        bake_image_orientation_with_pulse, extract_gain_map_only, extract_gain_map_with_pulse,
    };
    use zenpixels_convert::{GainMapMetadata, ImageBuf};

    let (w, h) = (16u32, 12u32);
    let sdr = PixelBuf::from_typed(
        vec![[128u8, 128, 128]; (w * h) as usize],
        w,
        h,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    let hdr = PixelBuf::from_typed(
        vec![[0.6f32, 0.6, 0.6]; (w * h) as usize],
        w,
        h,
        PixelFormat::RGBF32_LINEAR.with_diffuse_white(DiffuseWhite::BT2408),
    )
    .unwrap();

    // 1. 2-pass content_fit reports 2 stages and 2*h rows with 0 issues
    let rec_fit = RecordingPulse::new();
    let pulse_fit = SharedRecordingPulse(Arc::clone(&rec_fit));
    let cfg_fit = GainMapExtractConfig::default()
        .with_scale_factor(1)
        .with_content_fit(true);
    let (gm, meta) =
        extract_gain_map_only(&sdr.as_view(), &hdr.as_view(), &cfg_fit, Some(&pulse_fit)).unwrap();
    assert_eq!(rec_fit.splits.load(Ordering::Relaxed), 1);
    assert_eq!(rec_fit.units.load(Ordering::Relaxed), u64::from(h) * 2);
    assert_eq!(rec_fit.finished_ok.load(Ordering::Relaxed), 2);
    assert_eq!(rec_fit.issues.load(Ordering::Relaxed), 0);
    assert_eq!(rec_fit.abandoned.load(Ordering::Relaxed), 0);

    // 2. apply_gain_map_oriented with Bake + Rotate90 reports 2 stages (apply + orient)
    let dual = ImageBuf::with_gain_map(sdr.clone(), gm, meta, None)
        .unwrap()
        .compose_orientation(Orientation::Rotate90);
    let rec_bake = RecordingPulse::new();
    let pulse_bake = SharedRecordingPulse(Arc::clone(&rec_bake));
    let cfg_bake =
        GainMapApplyConfig::from_headroom_stops(1.5).with_orientation(GainMapOrientation::Bake);
    let (out, orient) =
        apply_gain_map_oriented(&dual.as_view().unwrap(), &cfg_bake, Some(&pulse_bake)).unwrap();
    assert_eq!(orient, Orientation::Identity);
    assert_eq!((out.width(), out.height()), (h, w));
    assert_eq!(rec_bake.splits.load(Ordering::Relaxed), 1);
    assert_eq!(rec_bake.finished_ok.load(Ordering::Relaxed), 2);
    assert_eq!(rec_bake.issues.load(Ordering::Relaxed), 0);
    assert_eq!(rec_bake.abandoned.load(Ordering::Relaxed), 0);

    // 3. bake_image_orientation_with_pulse reports 2 stages (base + gainmap)
    let rec_dl = RecordingPulse::new();
    let pulse_dl = SharedRecordingPulse(Arc::clone(&rec_dl));
    let baked_dl =
        bake_image_orientation_with_pulse(&dual.as_view().unwrap(), Some(&pulse_dl)).unwrap();
    assert_eq!(baked_dl.orientation(), Orientation::Identity);
    assert_eq!(rec_dl.splits.load(Ordering::Relaxed), 1);
    assert_eq!(rec_dl.finished_ok.load(Ordering::Relaxed), 2);
    assert_eq!(rec_dl.issues.load(Ordering::Relaxed), 0);
    assert_eq!(rec_dl.abandoned.load(Ordering::Relaxed), 0);

    // 4. extract_gain_map_with_pulse cancels cleanly
    let pre = AlwaysCancel(StopReason::Cancelled);
    let pre_pulse = StopOnly::borrowed(&pre);
    assert_eq!(
        *extract_gain_map_with_pulse(
            &sdr.as_view(),
            &hdr.as_view(),
            GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            Some(&pre_pulse),
        )
        .unwrap_err()
        .error(),
        ConvertError::Cancelled(StopReason::Cancelled)
    );
}
