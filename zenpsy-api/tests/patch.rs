//! Conformance, rollback, zero-allocation, region-composition, and erasure tests
//! for `PreparePatchSession`, `PatchSession`, `PreparedPatchSession`, `FrameView::crop`,
//! and `MapView::f32_grid`.

use std::sync::atomic::{AtomicUsize, Ordering};
use zenpsy_api::zenpixels::{
    ChromaSiting, ColorSpace, Orientation, PixelRect, PixelView, PlanarView, PlaneFormat,
    PlaneRole, PlaneView, SampleType, formats,
};
use zenpsy_api::*;

static SPEC: ScoreSpec = ScoreSpec::new("sad", Direction::Lower).with_perfect(0.0);

#[derive(Clone, Copy, Debug)]
struct ScalarEval(f64);

impl Evaluation for ScalarEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SPEC, self.0))
    }
}

/// Exact full-frame SAD over single-channel or packed RGB8 frames, supporting
/// BOTH read-only probing (`probe_patch`) AND in-place checkpointed `try_patch`
/// (with `checkpoint_mode = true`) plus `PrepareRegion` + `PreparePatchSession`.
#[derive(Clone, Copy, Default)]
struct SadMetric {
    checkpoint_mode: bool,
    inject_nan_on_probe: bool,
}

struct SadPrepared {
    w: u32,
    h: u32,
    bpp: usize,
    pixels: Vec<u8>,
    checkpoint_mode: bool,
    inject_nan_on_probe: bool,
}

struct SadRegion<'a> {
    parent: &'a SadPrepared,
    rect: PixelRect,
}

struct SadSession<'a> {
    reference: &'a [u8],
    ref_stride: usize,
    w: usize,
    h: usize,
    bpp: usize,
    cand: Vec<u8>,
    saved_patch: Vec<u8>,
    sad: u64,
    checkpoint_mode: bool,
    inject_nan_on_probe: bool,
    in_place_updates: usize,
    rollbacks: usize,
}

fn read_bytes_frame(frame: &FrameView<'_>) -> (usize, usize, usize, Vec<u8>) {
    match frame {
        FrameView::Packed(p) => {
            let (w, h) = (p.width() as usize, p.height() as usize);
            let bpp = p.format().layout().bytes_per_pixel();
            let mut out = Vec::with_capacity(w * h * bpp);
            for y in 0..p.height() {
                out.extend_from_slice(&p.row(y)[..w * bpp]);
            }
            (w, h, bpp, out)
        }
        FrameView::Planar(p) => {
            let plane = p.planes()[0];
            let (w, h) = (plane.width() as usize, plane.height() as usize);
            let mut out = Vec::with_capacity(w * h);
            for y in 0..plane.height() {
                out.extend_from_slice(&plane.row(y)[..w]);
            }
            (w, h, 1, out)
        }
        _ => unreachable!(),
    }
}

fn patch_row<'a>(patch: &'a FrameView<'a>, y: u32) -> &'a [u8] {
    match patch {
        FrameView::Packed(p) => p.row(y),
        FrameView::Planar(p) => p.planes()[0].row(y),
        _ => unreachable!(),
    }
}

impl SadSession<'_> {
    fn compute_full_sad(&self) -> u64 {
        let row_bytes = self.w * self.bpp;
        let mut s = 0u64;
        for y in 0..self.h {
            let r_row = &self.reference[y * self.ref_stride..y * self.ref_stride + row_bytes];
            let c_row = &self.cand[y * row_bytes..(y + 1) * row_bytes];
            for (&a, &b) in r_row.iter().zip(c_row.iter()) {
                s += a.abs_diff(b) as u64;
            }
        }
        s
    }

    fn patch_delta(&self, region: PixelRect, patch: &FrameView<'_>) -> i64 {
        let (x0, y0) = (region.x as usize * self.bpp, region.y as usize);
        let rw = region.width as usize * self.bpp;
        let row_bytes = self.w * self.bpp;
        let mut delta = 0i64;
        for dy in 0..region.height as usize {
            let y = y0 + dy;
            let r_row = &self.reference[y * self.ref_stride + x0..y * self.ref_stride + x0 + rw];
            let c_row = &self.cand[y * row_bytes + x0..y * row_bytes + x0 + rw];
            let p_row = &patch_row(patch, dy as u32)[..rw];
            for i in 0..rw {
                delta += r_row[i].abs_diff(p_row[i]) as i64 - r_row[i].abs_diff(c_row[i]) as i64;
            }
        }
        delta
    }

    fn write_patch(&mut self, region: PixelRect, patch: &FrameView<'_>, save: bool) {
        let (x0, y0) = (region.x as usize * self.bpp, region.y as usize);
        let rw = region.width as usize * self.bpp;
        let row_bytes = self.w * self.bpp;
        if save {
            self.saved_patch.clear();
        }
        for dy in 0..region.height as usize {
            let y = y0 + dy;
            let c_slice = &mut self.cand[y * row_bytes + x0..y * row_bytes + x0 + rw];
            if save {
                self.saved_patch.extend_from_slice(c_slice);
            }
            let p_row = &patch_row(patch, dy as u32)[..rw];
            c_slice.copy_from_slice(p_row);
        }
        self.in_place_updates += 1;
    }

    fn restore_saved(&mut self, region: PixelRect, prev_sad: u64) {
        let (x0, y0) = (region.x as usize * self.bpp, region.y as usize);
        let rw = region.width as usize * self.bpp;
        let row_bytes = self.w * self.bpp;
        for dy in 0..region.height as usize {
            let y = y0 + dy;
            let c_slice = &mut self.cand[y * row_bytes + x0..y * row_bytes + x0 + rw];
            c_slice.copy_from_slice(&self.saved_patch[dy * rw..(dy + 1) * rw]);
        }
        self.sad = prev_sad;
        self.rollbacks += 1;
    }
}

impl Metric for SadMetric {
    type Output = ScalarEval;
    fn id(&self) -> MetricId {
        MetricId::new("sad", implementation!(1))
    }
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (_, _, _, r) = read_bytes_frame(reference);
        let (_, _, _, c) = read_bytes_frame(candidate);
        let s: u64 = r.iter().zip(&c).map(|(&a, &b)| a.abs_diff(b) as u64).sum();
        Ok(ScalarEval(s as f64))
    }
}

impl PrepareReference for SadMetric {
    type Prepared = SadPrepared;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            u64::from(w) * u64::from(h) * 3,
            Some(0),
        ))
    }
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let (w, h, bpp, pixels) = read_bytes_frame(reference);
        Ok(SadPrepared {
            w: w as u32,
            h: h as u32,
            bpp,
            pixels,
            checkpoint_mode: self.checkpoint_mode,
            inject_nan_on_probe: self.inject_nan_on_probe,
        })
    }
}

impl WarmReference for SadPrepared {
    type Output = ScalarEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ScalarEval> {
        opts.checkpoint()?;
        let (_, _, _, c) = read_bytes_frame(candidate);
        let s: u64 = self
            .pixels
            .iter()
            .zip(&c)
            .map(|(&a, &b)| a.abs_diff(b) as u64)
            .sum();
        Ok(ScalarEval(s as f64))
    }
}

impl PrepareRegion for SadPrepared {
    type Region<'a> = SadRegion<'a>;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, Some(u64::from(w) * u64::from(h))))
    }
    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        Ok(SadRegion {
            parent: self,
            rect: region,
        })
    }
}

impl PreparePatchSession for SadPrepared {
    type Session<'a> = SadSession<'a>;
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let bytes = u64::from(self.w) * u64::from(self.h) * self.bpp as u64;
        Some(ReferenceMemory::new(bytes, Some(bytes)))
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(16)
    }
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let (w, h, bpp, cand) = read_bytes_frame(baseline);
        let mut s = SadSession {
            reference: &self.pixels,
            ref_stride: self.w as usize * self.bpp,
            w,
            h,
            bpp,
            saved_patch: Vec::with_capacity(w * h * bpp),
            cand,
            sad: 0,
            checkpoint_mode: self.checkpoint_mode,
            inject_nan_on_probe: self.inject_nan_on_probe,
            in_place_updates: 0,
            rollbacks: 0,
        };
        s.sad = s.compute_full_sad();
        Ok(s)
    }
}

impl WarmReference for SadRegion<'_> {
    type Output = ScalarEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ScalarEval> {
        opts.checkpoint()?;
        let (w, h, bpp, cand) = read_bytes_frame(candidate);
        let stride = self.parent.w as usize * self.parent.bpp;
        let off = self.rect.y as usize * stride + self.rect.x as usize * bpp;
        let mut s = 0u64;
        for y in 0..h {
            let r_row = &self.parent.pixels[off + y * stride..off + y * stride + w * bpp];
            let c_row = &cand[y * w * bpp..(y + 1) * w * bpp];
            for (&a, &b) in r_row.iter().zip(c_row.iter()) {
                s += a.abs_diff(b) as u64;
            }
        }
        Ok(ScalarEval(s as f64))
    }
}

impl PreparePatchSession for SadRegion<'_> {
    type Session<'a>
        = SadSession<'a>
    where
        Self: 'a;
    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(16)
    }
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let (w, h, bpp, cand) = read_bytes_frame(baseline);
        let stride = self.parent.w as usize * self.parent.bpp;
        let off = self.rect.y as usize * stride + self.rect.x as usize * bpp;
        let mut s = SadSession {
            reference: &self.parent.pixels[off..],
            ref_stride: stride,
            w,
            h,
            bpp,
            saved_patch: Vec::with_capacity(w * h * bpp),
            cand,
            sad: 0,
            checkpoint_mode: self.parent.checkpoint_mode,
            inject_nan_on_probe: self.parent.inject_nan_on_probe,
            in_place_updates: 0,
            rollbacks: 0,
        };
        s.sad = s.compute_full_sad();
        Ok(s)
    }
}

impl PatchSession for SadSession<'_> {
    type Output = ScalarEval;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let eval = ScalarEval(self.sad as f64);
        consumer(&EvaluationRef::new(&eval))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ScalarEval> {
        opts.checkpoint()?;
        let (_, _, _, cand) = read_bytes_frame(baseline);
        self.cand.clear();
        self.cand.extend_from_slice(&cand);
        self.sad = self.compute_full_sad();
        Ok(ScalarEval(self.sad as f64))
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ScalarEval> {
        opts.checkpoint()?;
        if self.inject_nan_on_probe {
            return Ok(ScalarEval(f64::NAN));
        }
        let next = (self.sad as i64 + self.patch_delta(region, patch)) as u64;
        Ok(ScalarEval(next as f64))
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ScalarEval> {
        opts.checkpoint()?;
        let next = (self.sad as i64 + self.patch_delta(region, patch)) as u64;
        self.write_patch(region, patch, false);
        self.sad = next;
        Ok(ScalarEval(self.sad as f64))
    }

    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        if !self.checkpoint_mode {
            // Exercise default read-only probe + conditional apply path.
            let mut decision = PatchDecision::Rollback;
            self.with_probe_patch(region, patch, opts, &mut |eval| {
                decision = decide(eval)?;
                Ok(())
            })?;
            if decision == PatchDecision::Commit {
                self.with_apply_patch(region, patch, opts, &mut |_| Ok(()))?;
            }
            return Ok(decision);
        }
        opts.checkpoint()?;
        let prev_sad = self.sad;
        let next_sad = (prev_sad as i64 + self.patch_delta(region, patch)) as u64;
        self.write_patch(region, patch, true);
        self.sad = next_sad;
        let eval = if self.inject_nan_on_probe {
            ScalarEval(f64::NAN)
        } else {
            ScalarEval(self.sad as f64)
        };
        match decide(&EvaluationRef::new(&eval)) {
            Ok(PatchDecision::Commit) => Ok(PatchDecision::Commit),
            Ok(PatchDecision::Rollback) => {
                self.restore_saved(region, prev_sad);
                Ok(PatchDecision::Rollback)
            }
            Err(e) => {
                self.restore_saved(region, prev_sad);
                Err(e)
            }
        }
    }
}

fn rgb8_frame(bytes: &[u8], w: u32, h: u32) -> FrameView<'_> {
    FrameView::from(PixelView::from_bytes(bytes, w, h, &formats::RGB8_SRGB).unwrap())
}

#[test]
fn probe_is_read_only_and_try_patch_supports_both_engines_and_rollbacks() {
    let (w, h) = (8u32, 8u32);
    let reference = vec![100u8; (w * h * 3) as usize];
    let baseline = vec![110u8; (w * h * 3) as usize]; // SAD = 64 * 3 * 10 = 1920
    let better = vec![102u8; 4 * 4 * 3]; // replaces 16*3=48 bytes: delta = 48 * (2 - 10) = -384
    let worse = vec![150u8; 4 * 4 * 3]; // delta = 48 * (50 - 10) = +1920

    let ref_v = rgb8_frame(&reference, w, h);
    let base_v = rgb8_frame(&baseline, w, h);
    let rect = PixelRect::new(2, 2, 4, 4);
    let better_v = rgb8_frame(&better, 4, 4);
    let worse_v = rgb8_frame(&worse, 4, 4);

    for checkpoint_mode in [false, true] {
        let prepared = prepare_reference(
            &SadMetric {
                checkpoint_mode,
                inject_nan_on_probe: false,
            },
            &ref_v,
            EvalOpts::new(),
        )
        .unwrap();
        assert_eq!(prepared.patch_halo_pixels(), Some(16));
        assert!(prepared.patch_session_memory().is_some());

        let mut session = prepared
            .prepare_patch_session(&base_v, EvalOpts::new())
            .unwrap();
        assert_eq!(session.size(), (w, h));
        assert!(session.is_deterministic());

        let cur = |s: &PreparedPatchSession<SadSession<'_>>| {
            let mut val = -1.0;
            s.with_current(&mut |e| {
                val = e.primary_score().unwrap().value;
                Ok(())
            })
            .unwrap();
            val
        };
        assert_eq!(cur(&session), 1920.0);

        // Speculative probe does not mutate committed state.
        let probed = session
            .probe_patch(rect, &better_v, EvalOpts::new())
            .unwrap();
        assert_eq!(probed.0, 1920.0 - 384.0);
        assert_eq!(cur(&session), 1920.0);

        // Transactional reject keeps state unchanged.
        let dec = session
            .try_patch(rect, &worse_v, EvalOpts::new(), &mut |e| {
                let score = e.primary_score().unwrap().value;
                assert_eq!(score, 1920.0 + 1920.0);
                Ok(PatchDecision::Rollback)
            })
            .unwrap();
        assert_eq!(dec, PatchDecision::Rollback);
        assert_eq!(cur(&session), 1920.0);

        // Consumer error forces rollback and propagates original error kind/message.
        let err = session
            .try_patch(rect, &better_v, EvalOpts::new(), &mut |_| {
                fail(MetricError::new(ErrorKind::UnsupportedRequest).with_message("veto-abort"))
            })
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::UnsupportedRequest);
        assert_eq!(err.error().message(), Some("veto-abort"));
        assert_eq!(cur(&session), 1920.0);

        // Transactional commit advances committed state once.
        let dec = session
            .try_patch(rect, &better_v, EvalOpts::new(), &mut |e| {
                assert_eq!(e.primary_score().unwrap().value, 1536.0);
                Ok(PatchDecision::Commit)
            })
            .unwrap();
        assert_eq!(dec, PatchDecision::Commit);
        assert_eq!(cur(&session), 1536.0);

        // Reset restores full baseline.
        let reset = session.reset_candidate(&base_v, EvalOpts::new()).unwrap();
        assert_eq!(reset.0, 1920.0);
        assert_eq!(cur(&session), 1920.0);
    }

    // Invalid NaN score inside checkpointed try_patch must force rollback & fail Internal!
    let bad_prepared = prepare_reference(
        &SadMetric {
            checkpoint_mode: true,
            inject_nan_on_probe: true,
        },
        &ref_v,
        EvalOpts::new(),
    )
    .unwrap();
    let mut bad_session = bad_prepared
        .prepare_patch_session(&base_v, EvalOpts::new())
        .unwrap();
    let err = bad_session
        .try_patch(rect, &better_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Commit)
        })
        .unwrap_err();
    assert_eq!(err.error().kind(), ErrorKind::Internal);
    let mut still = -1.0;
    bad_session
        .with_current(&mut |e| {
            still = e.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
    assert_eq!(still, 1920.0);
}

#[test]
fn hot_patch_loop_allocates_zero_on_packed_planar_subsampled_and_erased() {
    // 1. Packed RGB8 zero-alloc proof (direct + erased DynPatchSession)
    let (w, h) = (16u32, 16u32);
    let reference = vec![80u8; (w * h * 3) as usize];
    let baseline = vec![90u8; (w * h * 3) as usize];
    let candidate_full = vec![85u8; (w * h * 3) as usize];
    let ref_v = rgb8_frame(&reference, w, h);
    let base_v = rgb8_frame(&baseline, w, h);
    let cand_v = rgb8_frame(&candidate_full, w, h);
    let rect = PixelRect::new(4, 4, 4, 4);
    let patch_v = cand_v.crop(rect).unwrap();

    let prepared = prepare_reference(
        &SadMetric {
            checkpoint_mode: true,
            inject_nan_on_probe: false,
        },
        &ref_v,
        EvalOpts::new(),
    )
    .unwrap();
    let mut session = prepared
        .prepare_patch_session(&base_v, EvalOpts::new())
        .unwrap();

    let info = allocation_counter::measure(|| {
        session.with_current(&mut |_| Ok(())).unwrap();
        session
            .with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        session
            .try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Rollback)
            })
            .unwrap();
        session
            .try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Commit)
            })
            .unwrap();
        session
            .with_apply_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "PreparedPatchSession hot loop must allocate zero bytes on Packed frames"
    );

    // 2. Planar 4:2:0 subsampled frame with odd-aligned/even-aligned phase check: 0 alloc!
    let y_ref = vec![100u8; (w * h) as usize];
    let u_ref = vec![128u8; ((w / 2) * (h / 2)) as usize];
    let v_ref = vec![128u8; ((w / 2) * (h / 2)) as usize];
    let y_base = vec![110u8; (w * h) as usize];
    let y_cand = vec![105u8; (w * h) as usize];

    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
    let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();

    fn mk_planar<'a>(
        size: (u32, u32),
        planes: [&'a [u8]; 3],
        fmts: [PlaneFormat; 3],
    ) -> FrameView<'a> {
        let (w, h) = size;
        FrameView::from(
            PlanarView::new(
                w,
                h,
                &[
                    PlaneView::from_samples(planes[0], w, h, fmts[0]).unwrap(),
                    PlaneView::from_samples(planes[1], w / 2, h / 2, fmts[1]).unwrap(),
                    PlaneView::from_samples(planes[2], w / 2, h / 2, fmts[2]).unwrap(),
                ],
            )
            .unwrap()
            .with_chroma_siting(ChromaSiting::Center)
            .with_color(ColorSpace::SRGB),
        )
    }

    let fmts = [y_fmt, u_fmt, v_fmt];
    let p_ref = mk_planar((w, h), [&y_ref, &u_ref, &v_ref], fmts);
    let p_base = mk_planar((w, h), [&y_base, &u_ref, &v_ref], fmts);
    let p_cand = mk_planar((w, h), [&y_cand, &u_ref, &v_ref], fmts);
    let p_patch = p_cand.crop(rect).unwrap();

    let p_prep = prepare_reference(&SadMetric::default(), &p_ref, EvalOpts::new()).unwrap();
    let mut p_sess = p_prep
        .prepare_patch_session(&p_base, EvalOpts::new())
        .unwrap();

    let info = allocation_counter::measure(|| {
        p_sess
            .with_probe_patch(rect, &p_patch, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        p_sess
            .try_patch(rect, &p_patch, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Commit)
            })
            .unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "PreparedPatchSession hot loop must allocate zero bytes on 4:2:0 Planar frames"
    );

    // Unaligned odd rect on 4:2:0 subsampled frame is refused with InvalidInput!
    let odd_rect = PixelRect::new(3, 3, 4, 4);
    let wrong_phase_patch = FrameView::from(
        PlanarView::new(
            4,
            4,
            &[
                PlaneView::from_samples(&y_cand[..16], 4, 4, y_fmt).unwrap(),
                PlaneView::from_samples(&u_ref[..4], 2, 2, u_fmt).unwrap(),
                PlaneView::from_samples(&v_ref[..4], 2, 2, v_fmt).unwrap(),
            ],
        )
        .unwrap()
        .with_chroma_siting(ChromaSiting::Center)
        .with_color(ColorSpace::SRGB),
    );
    let err = p_sess
        .probe_patch(odd_rect, &wrong_phase_patch, EvalOpts::new())
        .unwrap_err();
    assert_eq!(err.error().kind(), ErrorKind::InvalidInput);

    // 3. Erased Box<DynPatchSession> lending path also allocates zero!
    let factory: Box<dyn DynPrepareReference> = Box::new(
        Erased::new(SadMetric {
            checkpoint_mode: true,
            inject_nan_on_probe: false,
        })
        .enable_patch(),
    );
    let erased_ref = factory
        .warm_reference_erased(&ref_v, EvalOpts::new())
        .unwrap();
    let mut erased_sess = erased_ref
        .warm_patch_session_erased(&base_v, EvalOpts::new())
        .unwrap()
        .unwrap();
    let info = allocation_counter::measure(|| {
        erased_sess.with_current(&mut |_| Ok(())).unwrap();
        erased_sess
            .with_probe_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        erased_sess
            .try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Commit)
            })
            .unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "Box<DynPatchSession> lending/try_patch hot loop must allocate zero bytes"
    );
}

#[test]
fn region_composes_with_patch_session_across_parallel_workers() {
    let (w, h) = (16u32, 8u32);
    let reference = vec![50u8; (w * h * 3) as usize];
    let baseline = vec![60u8; (w * h * 3) as usize];
    let better = vec![52u8; (w * h * 3) as usize];

    let ref_v = rgb8_frame(&reference, w, h);
    let base_v = rgb8_frame(&baseline, w, h);
    let better_v = rgb8_frame(&better, w, h);

    let prepared = prepare_reference(&SadMetric::default(), &ref_v, EvalOpts::new()).unwrap();
    let completed = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for gx in [0u32, 8u32] {
            let prepared = &prepared;
            let base_v = &base_v;
            let better_v = &better_v;
            let completed = &completed;
            scope.spawn(move || {
                let win = PixelRect::new(gx, 0, 8, 8);
                let region = prepared.prepare_region(win, EvalOpts::new()).unwrap();
                let base_win = base_v.crop(win).unwrap();
                let mut sess = region
                    .prepare_patch_session(&base_win, EvalOpts::new())
                    .unwrap();
                let sub = PixelRect::new(2, 2, 4, 4);
                let patch = better_v.crop(PixelRect::new(gx + 2, 2, 4, 4)).unwrap();
                let out = sess.apply_patch(sub, &patch, EvalOpts::new()).unwrap();
                // 8*8*3 = 192 bytes @ diff 10 = 1920; 4*4*3 = 48 bytes drop to diff 2 -> -384
                assert_eq!(out.0, 1536.0);
                completed.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    assert_eq!(completed.load(Ordering::Relaxed), 2);
}

#[test]
fn erased_sync_region_patch_unions_all_orderings_and_repetitions() {
    let reference = vec![10u8; 8 * 8 * 3];
    let baseline = vec![20u8; 8 * 8 * 3];
    let ref_v = rgb8_frame(&reference, 8, 8);
    let base_v = rgb8_frame(&baseline, 8, 8);

    let factories: [Box<dyn DynPrepareReference>; 7] = [
        Box::new(
            Erased::new(SadMetric::default())
                .enable_sync()
                .enable_region()
                .enable_patch(),
        ),
        Box::new(
            Erased::new(SadMetric::default())
                .enable_sync()
                .enable_patch()
                .enable_region(),
        ),
        Box::new(
            Erased::new(SadMetric::default())
                .enable_region()
                .enable_sync()
                .enable_patch(),
        ),
        Box::new(
            Erased::new(SadMetric::default())
                .enable_region()
                .enable_patch()
                .enable_sync(),
        ),
        Box::new(
            Erased::new(SadMetric::default())
                .enable_patch()
                .enable_sync()
                .enable_region(),
        ),
        Box::new(
            Erased::new(SadMetric::default())
                .enable_patch()
                .enable_region()
                .enable_sync(),
        ),
        Box::new(
            Erased::new(SadMetric::default())
                .enable_patch()
                .enable_sync()
                .enable_patch()
                .enable_region()
                .enable_sync(),
        ),
    ];

    for f in factories {
        let sync_ref = f
            .warm_reference_erased_sync(&ref_v, EvalOpts::new())
            .expect("sync enabled")
            .unwrap();
        assert!(sync_ref.region_memory(4, 4).is_some());
        assert!(sync_ref.patch_session_memory().is_some());
        assert_eq!(sync_ref.patch_halo_pixels(), Some(16));
        let _reg = sync_ref
            .warm_region_erased(PixelRect::new(0, 0, 4, 4), EvalOpts::new())
            .expect("region enabled")
            .unwrap();
        let sess = sync_ref
            .warm_patch_session_erased(&base_v, EvalOpts::new())
            .expect("patch enabled")
            .unwrap();
        let mut score = -1.0;
        sess.with_current(&mut |e| {
            score = e.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
        assert_eq!(score, 1920.0);
    }

    // Without enable_patch(), warm_patch_session_erased returns None.
    let no_patch: Box<dyn DynPrepareReference> = Box::new(
        Erased::new(SadMetric::default())
            .enable_sync()
            .enable_region(),
    );
    let warm = no_patch
        .warm_reference_erased_sync(&ref_v, EvalOpts::new())
        .unwrap()
        .unwrap();
    assert!(
        warm.warm_patch_session_erased(&base_v, EvalOpts::new())
            .is_none()
    );
}

#[test]
fn frame_view_crop_and_map_view_f32_grid_preserve_lifetimes_and_refuse_orientation() {
    let bytes = vec![42u8; 8 * 8 * 3];
    let rotated = FrameView::from(
        PixelView::from_bytes(&bytes, 8, 8, &formats::RGB8_SRGB)
            .unwrap()
            .compose_orientation(Orientation::Rotate90),
    );
    assert_eq!(
        rotated
            .crop(PixelRect::new(0, 0, 4, 4))
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    let ok = rgb8_frame(&bytes, 8, 8);
    assert_eq!((ok.width(), ok.height()), (8, 8));
    assert!(ok.hdr().is_empty());
    assert!(ok.hdr_ref().is_none());
    assert_eq!(
        ok.crop(PixelRect::new(6, 0, 4, 4))
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        ok.crop(PixelRect::new(0, 0, 0, 4))
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );

    // MapView::f32_row lifetime 'a outlives the MapView temporary; f32_grid works directly.
    let vals = [1.0f32, 2.0, 3.0, 4.0];
    let plane =
        PlaneView::from_samples(&vals, 2, 2, PlaneFormat::new(PlaneRole::Y, SampleType::F32))
            .unwrap();
    let row0: &[f32] = {
        let map = MapView::new(&SPEC, plane, MapGrid::new(2, 2).unwrap());
        assert_eq!((map.width(), map.height()), (2, 2));
        let grid = map.f32_grid().expect("aligned f32 grid");
        assert_eq!(grid.row(1), &[3.0, 4.0]);
        map.f32_row(0).unwrap()
    };
    assert_eq!(row0, &[1.0, 2.0]);
}
