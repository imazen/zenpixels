use alloc::sync::Arc;
use core::num::NonZeroUsize;
use zenpsy_api::how_far::StopOnly;
use zenpsy_api::zenpixels::{
    AlphaMode, ColorSpace, DiffuseWhite, HdrMetadata, MasteringDisplay, MatrixCoefficients,
    Orientation, PixelFormat, PixelRect, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView,
    Primaries, RenderingIntent, SampleLayout, SampleType, SignalRange, Transfer, formats,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameSpec, FrameView,
    IqaAlphaMetric, MemoryAmount, MemoryFootprint, MemoryFormula, Metric, MetricCostProfile,
    MetricError, MetricId, MetricResult, NoReferenceMetric, OperationKind, PatchDecision,
    PatchSession, PreparePatchSession, PrepareReference, PrepareRegion, ReferenceMemory,
    ResourcePlan, ResourceQuery, ScaleLayout, Score, ScoreSpec, WarmReference, composite_iqa_alpha,
    fail, implementation, iqa_noise_matte_linear, plan_prepare, plan_score, plan_score_image,
    prepare_reference, score, score_image,
};

extern crate alloc;

static MSE_SPEC: ScoreSpec = ScoreSpec::new("lin_mse", Direction::Lower).with_perfect(0.0);
static MEAN_SPEC: ScoreSpec = ScoreSpec::new("lin_mean", Direction::Unordered);

const TEST_PROFILE: MetricCostProfile = MetricCostProfile::new(ScaleLayout::SINGLE, (1, 1))
    .with_host_formulas(
        MemoryFormula::ZERO
            .with_scale0_q8(MemoryFormula::bpp(12))
            .with_bound(0, 1024),
        MemoryFormula::ZERO
            .with_scale0_q8(MemoryFormula::bpp(12))
            .with_bound(0, 1024),
        MemoryFormula::ZERO.with_fixed(256).with_bound(0, 1024),
    );

#[derive(Clone, Copy)]
struct ScalarEval {
    spec: &'static ScoreSpec,
    value: f64,
}

impl Evaluation for ScalarEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(self.spec, self.value))
    }
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        visitor(Score::new(self.spec, self.value));
    }
}

/// Strictly RGB-only linear MSE metric supporting `RGBF32_LINEAR` and
/// `RGB8_SRGB` (rejecting any alpha-bearing input with `UnsupportedInput`),
/// with full `PrepareReference`, `PrepareRegion`, `PreparePatchSession`, and
/// `ResourcePlan` support.
#[derive(Clone, Copy, Debug)]
struct StrictRgbMetric;

fn read_rgb_f32(v: &FrameView<'_>) -> MetricResult<(u32, u32, Vec<f32>)> {
    let FrameView::Packed(p) = v else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    };
    if !p.orientation().is_identity() || !p.hdr().is_empty() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    let (w, h) = (p.width(), p.height());
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 3);
    if p.format() == &formats::RGBF32_LINEAR {
        for y in 0..h {
            for b in p.row(y).as_chunks::<4>().0 {
                let f = f32::from_ne_bytes(*b);
                if !f.is_finite() {
                    return fail(MetricError::new(ErrorKind::InvalidInput));
                }
                out.push(f);
            }
        }
    } else if p.format() == &formats::RGB8_SRGB {
        for y in 0..h {
            for &byte in p.row(y) {
                out.push(f32::from(byte) / 255.0);
            }
        }
    } else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    Ok((w, h, out))
}

fn mse_between(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sum / a.len() as f64
}

impl Metric for StrictRgbMetric {
    type Output = ScalarEval;

    fn id(&self) -> MetricId {
        MetricId::new("strict_rgb_mse", implementation!(1))
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MSE_SPEC)
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        TEST_PROFILE.plan_standard_rgb(OperationKind::Evaluate, query, &[], None, "strict_rgb_mse")
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (rw, rh, r) = read_rgb_f32(reference)?;
        let (cw, ch, c) = read_rgb_f32(candidate)?;
        if (rw, rh) != (cw, ch) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        Ok(ScalarEval {
            spec: &MSE_SPEC,
            value: mse_between(&r, &c),
        })
    }
}

impl NoReferenceMetric for StrictRgbMetric {
    type Output = ScalarEval;

    fn id(&self) -> MetricId {
        MetricId::new("strict_rgb_mean", implementation!(1))
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MEAN_SPEC)
    }

    fn plan_image_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        TEST_PROFILE.plan_standard_rgb(OperationKind::Evaluate, query, &[], None, "strict_rgb_mean")
    }

    fn evaluate_image(
        &mut self,
        image: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (_, _, samples) = read_rgb_f32(image)?;
        let mean: f64 = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / samples.len() as f64;
        Ok(ScalarEval {
            spec: &MEAN_SPEC,
            value: mean,
        })
    }
}

struct StrictRgbWarm {
    w: u32,
    h: u32,
    ref_rgb: Vec<f32>,
}

impl PrepareReference for StrictRgbMetric {
    type Prepared = StrictRgbWarm;

    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            u64::from(w) * u64::from(h) * 12,
            Some(256),
        ))
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        TEST_PROFILE.plan_standard_rgb(
            OperationKind::PrepareReference,
            query,
            &[],
            None,
            "strict_rgb_mse",
        )
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let (w, h, ref_rgb) = read_rgb_f32(reference)?;
        Ok(StrictRgbWarm { w, h, ref_rgb })
    }
}

impl WarmReference for StrictRgbWarm {
    type Output = ScalarEval;

    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MSE_SPEC)
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        TEST_PROFILE.plan_standard_rgb(
            OperationKind::WarmEvaluate,
            query,
            &[],
            Some((self.w, self.h)),
            "strict_rgb_mse",
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.evaluate_shared(candidate, opts)
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (cw, ch, c) = read_rgb_f32(candidate)?;
        if (cw, ch) != (self.w, self.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        Ok(ScalarEval {
            spec: &MSE_SPEC,
            value: mse_between(&self.ref_rgb, &c),
        })
    }
}

struct StrictRgbRegion<'a> {
    parent: &'a StrictRgbWarm,
    rect: PixelRect,
}

impl PrepareRegion for StrictRgbWarm {
    type Region<'a>
        = StrictRgbRegion<'a>
    where
        Self: 'a;

    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, Some(128)))
    }

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        TEST_PROFILE.plan_standard_rgb(
            OperationKind::PrepareRegion { region },
            query,
            &[],
            Some((self.w, self.h)),
            "strict_rgb_mse",
        )
    }

    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        Ok(StrictRgbRegion {
            parent: self,
            rect: region,
        })
    }
}

impl WarmReference for StrictRgbRegion<'_> {
    type Output = ScalarEval;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        TEST_PROFILE.plan_standard_rgb(
            OperationKind::WarmRegionEvaluate { region: self.rect },
            query,
            &[],
            Some((self.rect.width, self.rect.height)),
            "strict_rgb_mse",
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.evaluate_shared(candidate, opts)
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (cw, ch, cand) = read_rgb_f32(candidate)?;
        if (cw, ch) != (self.rect.width, self.rect.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let mut sum = 0.0f64;
        for y in 0..self.rect.height {
            let py = (self.rect.y + y) as usize;
            let row_start = (py * self.parent.w as usize + self.rect.x as usize) * 3;
            let ref_slice = &self.parent.ref_rgb[row_start..row_start + (cw as usize) * 3];
            let cand_slice =
                &cand[(y as usize * cw as usize * 3)..((y as usize + 1) * cw as usize * 3)];
            for (&r, &c) in ref_slice.iter().zip(cand_slice) {
                let d = f64::from(r) - f64::from(c);
                sum += d * d;
            }
        }
        Ok(ScalarEval {
            spec: &MSE_SPEC,
            value: sum / cand.len() as f64,
        })
    }
}

struct StrictRgbPatchSession<'a> {
    parent: &'a StrictRgbWarm,
    live: Vec<f32>,
}

impl PreparePatchSession for StrictRgbWarm {
    type Session<'a>
        = StrictRgbPatchSession<'a>
    where
        Self: 'a;

    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(0)
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let px = u64::from(self.w) * u64::from(self.h);
        let bytes = px * 12;
        let _ = query;
        Ok(ResourcePlan::modeled(OperationKind::PreparePatchSession)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::exact(bytes)))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(bytes))))
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let (bw, bh, live) = read_rgb_f32(baseline)?;
        if (bw, bh) != (self.w, self.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        Ok(StrictRgbPatchSession { parent: self, live })
    }
}

impl StrictRgbPatchSession<'_> {
    fn current_eval(&self) -> ScalarEval {
        ScalarEval {
            spec: &MSE_SPEC,
            value: mse_between(&self.parent.ref_rgb, &self.live),
        }
    }

    fn patched_copy(&self, region: PixelRect, patch: &[f32]) -> Vec<f32> {
        let mut copy = self.live.clone();
        for y in 0..region.height {
            let dst_start =
                ((region.y + y) as usize * self.parent.w as usize + region.x as usize) * 3;
            let src_start = (y as usize * region.width as usize) * 3;
            let len = region.width as usize * 3;
            copy[dst_start..dst_start + len].copy_from_slice(&patch[src_start..src_start + len]);
        }
        copy
    }
}

impl PatchSession for StrictRgbPatchSession<'_> {
    type Output = ScalarEval;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        _query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::modeled(OperationKind::PatchProbe { region })
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::exact(512))))
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let eval = self.current_eval();
        consumer(&EvaluationRef::new(&eval))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (bw, bh, live) = read_rgb_f32(baseline)?;
        if (bw, bh) != (self.parent.w, self.parent.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        self.live = live;
        Ok(self.current_eval())
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (pw, ph, p) = read_rgb_f32(patch)?;
        if (pw, ph) != (region.width, region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let next = self.patched_copy(region, &p);
        Ok(ScalarEval {
            spec: &MSE_SPEC,
            value: mse_between(&self.parent.ref_rgb, &next),
        })
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (pw, ph, p) = read_rgb_f32(patch)?;
        if (pw, ph) != (region.width, region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        self.live = self.patched_copy(region, &p);
        Ok(self.current_eval())
    }
}

/// Zero-allocating RGB-only metric for verifying zero-allocation opaque
/// passthrough through `IqaAlphaMetric`.
#[derive(Clone, Copy)]
struct ZeroAllocRgbMetric;

impl Metric for ZeroAllocRgbMetric {
    type Output = ScalarEval;

    fn id(&self) -> MetricId {
        MetricId::new("zero_alloc_rgb", implementation!(1))
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        match (reference, candidate) {
            (FrameView::Packed(r), FrameView::Packed(c))
                if r.format() == &formats::RGB8_SRGB && c.format() == &formats::RGB8_SRGB => {}
            (FrameView::Packed(r), FrameView::Packed(c))
                if r.format() == &formats::RGBF32_LINEAR
                    && c.format() == &formats::RGBF32_LINEAR => {}
            (FrameView::Planar(_), FrameView::Planar(_)) => {}
            _ => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
        }
        Ok(ScalarEval {
            spec: &MSE_SPEC,
            value: 0.0,
        })
    }
}

impl PrepareReference for ZeroAllocRgbMetric {
    type Prepared = ZeroAllocRgbMetric;

    fn warm_reference(
        &self,
        _reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        Ok(ZeroAllocRgbMetric)
    }
}

impl WarmReference for ZeroAllocRgbMetric {
    type Output = ScalarEval;

    fn evaluate(
        &mut self,
        _candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        Ok(ScalarEval {
            spec: &MSE_SPEC,
            value: 0.0,
        })
    }
}

impl PrepareRegion for ZeroAllocRgbMetric {
    type Region<'a> = ZeroAllocRgbMetric;

    fn warm_region<'a>(
        &'a self,
        _region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        Ok(ZeroAllocRgbMetric)
    }
}

fn kind<T>(r: MetricResult<T>) -> ErrorKind {
    match r {
        Err(e) => e.error().kind(),
        Ok(_) => panic!("expected error, got Ok"),
    }
}

fn make_rgba8_format(layout: SampleLayout, alpha: AlphaMode) -> PixelFormat {
    PixelFormat::new(layout, ColorSpace::SRGB.with_alpha(alpha)).unwrap()
}

fn make_rgba_f32_format(alpha: AlphaMode) -> PixelFormat {
    PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::LINEAR_SRGB.with_alpha(alpha),
    )
    .unwrap()
}

fn minimal_rgb_icc() -> Arc<[u8]> {
    let mut bytes = vec![0u8; 132];
    bytes[0..4].copy_from_slice(&132u32.to_be_bytes());
    bytes[12..16].copy_from_slice(b"mntr");
    bytes[16..20].copy_from_slice(b"RGB ");
    bytes[36..40].copy_from_slice(b"acsp");
    Arc::from(bytes)
}

fn buf_to_f32_vec(buf: &zenpsy_api::zenpixels::PixelBuf) -> Vec<f32> {
    let view = buf.as_view();
    assert_eq!(view.format(), &formats::RGBF32_LINEAR);
    let mut out = Vec::with_capacity((view.width() * view.height() * 3) as usize);
    for y in 0..view.height() {
        for b in view.row(y).as_chunks::<4>().0 {
            out.push(f32::from_ne_bytes(*b));
        }
    }
    out
}

#[test]
fn noise_matte_coordinates_match_zensim_bit_exact() {
    let expected = |x: u32, y: u32| -> f32 {
        let yh = y.wrapping_mul(2654435761);
        let idx = (x ^ yh) & 0xFFF;
        let mut h = idx.wrapping_mul(2654435761);
        h ^= h >> 16;
        h = h.wrapping_mul(0x45d9f3b);
        h ^= h >> 16;
        0.2 + (h & 0xFFFF) as f32 * (0.6 / 65535.0)
    };
    for &(x, y) in &[(0, 0), (1, 0), (0, 1), (37, 91), (4095, 2048)] {
        let got = iqa_noise_matte_linear(x, y);
        let want = expected(x, y);
        assert_eq!(got.to_bits(), want.to_bits(), "bit mismatch at ({x}, {y})");
        assert!((0.2..=0.8).contains(&got));
    }
    // Verify entire 4096-entry domain stays in [0.2, 0.8] and varies spatially.
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for x in 0..4096 {
        let v = iqa_noise_matte_linear(x, 0);
        assert!((0.2..=0.8).contains(&v));
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    assert!(min_v < 0.21 && max_v > 0.79);
}

#[test]
fn black_shadow_alpha_corruption_is_clearly_detected_across_all_supported_layouts() {
    let mut metric = IqaAlphaMetric::new(StrictRgbMetric);
    let opts = EvalOpts::new();

    // 1. RGBA8_SRGB: rgb = [0, 0, 0], a = 128 vs a = 0
    let a128 = [0u8, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128];
    let a0 = [0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let r = FrameView::from(PixelView::from_bytes(&a128, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let c = FrameView::from(PixelView::from_bytes(&a0, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let mse_rgba8 = score(&mut metric, &r, &c, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert!(
        mse_rgba8 > 0.01,
        "black-shadow alpha corruption must produce clear non-zero diff (got {mse_rgba8})"
    );

    // 2. BGRA8_SRGB produces bit-identical MSE on black pixels
    let r_bgra = FrameView::from(PixelView::from_bytes(&a128, 2, 2, &formats::BGRA8_SRGB).unwrap());
    let c_bgra = FrameView::from(PixelView::from_bytes(&a0, 2, 2, &formats::BGRA8_SRGB).unwrap());
    let mse_bgra8 = score(&mut metric, &r_bgra, &c_bgra, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(mse_rgba8.to_bits(), mse_bgra8.to_bits());

    // 3. RGBA16_SRGB
    let a16_half: [u16; 16] = [
        0, 0, 0, 32768, 0, 0, 0, 32768, 0, 0, 0, 32768, 0, 0, 0, 32768,
    ];
    let a16_zero: [u16; 16] = [0; 16];
    let r16 = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&a16_half), 2, 2, &formats::RGBA16_SRGB)
            .unwrap(),
    );
    let c16 = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&a16_zero), 2, 2, &formats::RGBA16_SRGB)
            .unwrap(),
    );
    let mse_rgba16 = score(&mut metric, &r16, &c16, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert!(mse_rgba16 > 0.01, "RGBA16 black-shadow diff = {mse_rgba16}");

    // 4. RGBAF32_LINEAR
    let f_half: [f32; 16] = [
        0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5,
    ];
    let f_zero: [f32; 16] = [0.0; 16];
    let rf = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&f_half),
            2,
            2,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let cf = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&f_zero),
            2,
            2,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let mse_f32 = score(&mut metric, &rf, &cf, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert!(mse_f32 > 0.01, "RGBAF32 black-shadow diff = {mse_f32}");

    // 5. 4-plane linear F32 R, G, B, A matches packed RGBAF32_LINEAR bit-for-bit
    let zeros = [0.0f32; 4];
    let halfs = [0.5f32; 4];
    fn make_planar<'a>(zeros: &'a [f32; 4], alpha_plane: &'a [f32; 4]) -> FrameView<'a> {
        let planes = [
            PlaneView::from_samples(zeros, 2, 2, PlaneFormat::new(PlaneRole::R, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(zeros, 2, 2, PlaneFormat::new(PlaneRole::G, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(zeros, 2, 2, PlaneFormat::new(PlaneRole::B, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(
                alpha_plane,
                2,
                2,
                PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
            )
            .unwrap(),
        ];
        FrameView::from(
            PlanarView::new(2, 2, &planes)
                .unwrap()
                .with_color(ColorSpace::LINEAR_SRGB)
                .with_alpha_override(AlphaMode::Straight),
        )
    }
    let rp = make_planar(&zeros, &halfs);
    let cp = make_planar(&zeros, &zeros);
    let mse_planar = score(&mut metric, &rp, &cp, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(mse_f32.to_bits(), mse_planar.to_bits());
}

#[test]
fn zero_alpha_dirty_rgb_is_bit_exact_invariant() {
    let mut metric = IqaAlphaMetric::new(StrictRgbMetric);
    let opts = EvalOpts::new();

    // RGBA8_SRGB Straight & Premultiplied
    let dirty_a = [255u8, 0, 128, 0, 10, 200, 99, 0];
    let dirty_b = [0u8, 255, 42, 0, 250, 1, 2, 0];
    for mode in [AlphaMode::Straight, AlphaMode::Premultiplied] {
        let fmt = make_rgba8_format(SampleLayout::RGBA8, mode);
        let fa = FrameView::from(PixelView::from_bytes(&dirty_a, 2, 1, &fmt).unwrap());
        let fb = FrameView::from(PixelView::from_bytes(&dirty_b, 2, 1, &fmt).unwrap());
        let ba = buf_to_f32_vec(&composite_iqa_alpha(&fa, (0, 0), opts).unwrap().unwrap());
        let bb = buf_to_f32_vec(&composite_iqa_alpha(&fb, (0, 0), opts).unwrap().unwrap());
        assert_eq!(
            ba.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            score(&mut metric, &fa, &fb, opts)
                .unwrap()
                .primary_score()
                .unwrap()
                .value,
            0.0
        );
    }

    // RGBA16_SRGB
    let dirty16_a: [u16; 8] = [65535, 0, 32000, 0, 1234, 5678, 9999, 0];
    let dirty16_b: [u16; 8] = [0, 65535, 1111, 0, 60000, 1, 2, 0];
    let fa16 = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&dirty16_a),
            2,
            1,
            &formats::RGBA16_SRGB,
        )
        .unwrap(),
    );
    let fb16 = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&dirty16_b),
            2,
            1,
            &formats::RGBA16_SRGB,
        )
        .unwrap(),
    );
    assert_eq!(
        score(&mut metric, &fa16, &fb16, opts)
            .unwrap()
            .primary_score()
            .unwrap()
            .value,
        0.0
    );

    // RGBAF32_LINEAR Straight & Premultiplied
    let dirtyf_a: [f32; 8] = [100.0, -50.0, 0.75, 0.0, 1.0, 0.5, 0.25, 0.0];
    let dirtyf_b: [f32; 8] = [-10.0, 42.0, 999.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for mode in [AlphaMode::Straight, AlphaMode::Premultiplied] {
        let fmt = make_rgba_f32_format(mode);
        let fa = FrameView::from(
            PixelView::from_bytes(bytemuck::cast_slice(&dirtyf_a), 2, 1, &fmt).unwrap(),
        );
        let fb = FrameView::from(
            PixelView::from_bytes(bytemuck::cast_slice(&dirtyf_b), 2, 1, &fmt).unwrap(),
        );
        assert_eq!(
            score(&mut metric, &fa, &fb, opts)
                .unwrap()
                .primary_score()
                .unwrap()
                .value,
            0.0
        );
    }
}

#[test]
fn straight_vs_premultiplied_and_bgra_and_opaque_parity() {
    let opts = EvalOpts::new();

    // Linear RGBAF32 straight vs premultiplied exact parity
    let straight: [f32; 16] = [
        0.8, 0.4, 0.2, 0.5, 1.0, 0.0, 0.5, 1.0, 0.3, 0.7, 0.9, 0.25, 0.9, 0.1, 0.2, 0.0,
    ];
    let premul: [f32; 16] = [
        0.4, 0.2, 0.1, 0.5, 1.0, 0.0, 0.5, 1.0, 0.075, 0.175, 0.225, 0.25, 0.0, 0.0, 0.0, 0.0,
    ];
    let fmt_s = make_rgba_f32_format(AlphaMode::Straight);
    let fmt_p = make_rgba_f32_format(AlphaMode::Premultiplied);
    let fs = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&straight), 2, 2, &fmt_s).unwrap(),
    );
    let fp = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&premul), 2, 2, &fmt_p).unwrap(),
    );
    let out_s = buf_to_f32_vec(&composite_iqa_alpha(&fs, (0, 0), opts).unwrap().unwrap());
    let out_p = buf_to_f32_vec(&composite_iqa_alpha(&fp, (0, 0), opts).unwrap().unwrap());
    for (i, (&a, &b)) in out_s.iter().zip(&out_p).enumerate() {
        assert!((a - b).abs() < 1e-6, "sample {i}: straight={a} premul={b}");
    }

    // RGBA8_SRGB vs BGRA8_SRGB bit-exact parity
    let rgba = [
        10u8, 80, 200, 128, 255, 128, 64, 255, 0, 50, 100, 0, 30, 60, 90, 64,
    ];
    let bgra = [
        200u8, 80, 10, 128, 64, 128, 255, 255, 100, 50, 0, 0, 90, 60, 30, 64,
    ];
    let fr = FrameView::from(PixelView::from_bytes(&rgba, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let fb = FrameView::from(PixelView::from_bytes(&bgra, 2, 2, &formats::BGRA8_SRGB).unwrap());
    let out_r = buf_to_f32_vec(&composite_iqa_alpha(&fr, (5, 7), opts).unwrap().unwrap());
    let out_b = buf_to_f32_vec(&composite_iqa_alpha(&fb, (5, 7), opts).unwrap().unwrap());
    assert_eq!(
        out_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // RGBA8_SRGB Premultiplied (exact half alpha on even channels) matches Straight
    let srgb_s = [200u8, 100, 50, 128];
    // encoded premul: 200 * (128/255) ~ 100.39, use exact ratio: r=128, a=128 -> r/a = 1.0 -> linear 1.0
    let srgb_p = [128u8, 64, 32, 128];
    let srgb_s_exact = [255u8, 128, 64, 128];
    let fmt_p8 = make_rgba8_format(SampleLayout::RGBA8, AlphaMode::Premultiplied);
    let fs8 =
        FrameView::from(PixelView::from_bytes(&srgb_s_exact, 1, 1, &formats::RGBA8_SRGB).unwrap());
    let fp8 = FrameView::from(PixelView::from_bytes(&srgb_p, 1, 1, &fmt_p8).unwrap());
    let _ = srgb_s;
    let os8 = buf_to_f32_vec(&composite_iqa_alpha(&fs8, (3, 4), opts).unwrap().unwrap());
    let op8 = buf_to_f32_vec(&composite_iqa_alpha(&fp8, (3, 4), opts).unwrap().unwrap());
    for i in 0..3 {
        assert!(
            (os8[i] - op8[i]).abs() < 0.005,
            "ch {i}: s={} p={}",
            os8[i],
            op8[i]
        );
    }

    // AlphaMode::Opaque drops alpha without blending noise even if alpha byte is 0
    let opaque_px: [f32; 4] = [0.25, 0.5, 0.75, 0.0];
    let fmt_opaque = make_rgba_f32_format(AlphaMode::Opaque);
    let fo = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&opaque_px), 1, 1, &fmt_opaque).unwrap(),
    );
    let out_o = buf_to_f32_vec(&composite_iqa_alpha(&fo, (10, 20), opts).unwrap().unwrap());
    assert_eq!(out_o, [0.25, 0.5, 0.75]);
}

#[test]
fn subregion_and_patch_session_match_full_frame_bit_exact() {
    let w = 8u32;
    let h = 6u32;
    let mut ref_px = Vec::with_capacity((w * h * 4) as usize);
    let mut cand_px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 29 + y * 17) & 0xFF) as u8;
            let g = ((x * 11 + y * 43) & 0xFF) as u8;
            let b = ((x * 53 + y * 7) & 0xFF) as u8;
            let a = (((x + y) * 31) % 256) as u8;
            ref_px.extend_from_slice(&[r, g, b, a]);
            cand_px.extend_from_slice(&[r.wrapping_add(13), g, b.wrapping_sub(9), a ^ 0x40]);
        }
    }

    let opts = EvalOpts::new();
    let ref_full =
        FrameView::from(PixelView::from_bytes(&ref_px, w, h, &formats::RGBA8_SRGB).unwrap());
    let cand_full =
        FrameView::from(PixelView::from_bytes(&cand_px, w, h, &formats::RGBA8_SRGB).unwrap());

    // 1. Direct composite_iqa_alpha crop parity at non-zero origin
    let rect = PixelRect::new(3, 2, 4, 3);
    let full_comp = composite_iqa_alpha(&cand_full, (0, 0), opts)
        .unwrap()
        .unwrap();
    let full_cropped = full_comp.as_view().crop(rect).unwrap();
    let tile_src = cand_full.crop(rect).unwrap();
    let tile_comp = composite_iqa_alpha(&tile_src, (rect.x, rect.y), opts)
        .unwrap()
        .unwrap();
    for y in 0..rect.height {
        assert_eq!(full_cropped.row(y), tile_comp.row(y), "row {y} mismatch");
    }

    // 2. PrepareRegion + PrepareReference bit-exact parity with direct RGBF32_LINEAR crop
    let alpha_metric = IqaAlphaMetric::new(StrictRgbMetric);
    let prep_alpha = prepare_reference(&alpha_metric, &ref_full, opts).unwrap();
    let mut reg_alpha = prep_alpha.prepare_region(rect, opts).unwrap();
    let region_score = reg_alpha
        .score(&tile_src, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    let region_score_shared = reg_alpha
        .score_shared(&tile_src, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(region_score.to_bits(), region_score_shared.to_bits());

    // Compare against scoring the cropped full-frame RGBF32_LINEAR composites directly
    let ref_comp = composite_iqa_alpha(&ref_full, (0, 0), opts)
        .unwrap()
        .unwrap();
    let direct_score = score(
        &mut StrictRgbMetric,
        &FrameView::from(ref_comp.as_view().crop(rect).unwrap()),
        &FrameView::from(full_cropped),
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert_eq!(region_score.to_bits(), direct_score.to_bits());

    // 3. PreparePatchSession: probe_patch, try_patch (rollback + commit), apply_patch, reset_candidate
    let mut session = prep_alpha.prepare_patch_session(&ref_full, opts).unwrap();
    let mut current_val = -1.0;
    session
        .with_current(&mut |view| {
            current_val = view.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
    assert_eq!(current_val, 0.0);

    // Build expected full-frame image with `rect` replaced by `tile_src`
    let mut patched_full_px = ref_px.clone();
    for y in 0..rect.height {
        for x in 0..rect.width {
            let idx = (((rect.y + y) * w + (rect.x + x)) * 4) as usize;
            patched_full_px[idx..idx + 4].copy_from_slice(&cand_px[idx..idx + 4]);
        }
    }
    let patched_full_view = FrameView::from(
        PixelView::from_bytes(&patched_full_px, w, h, &formats::RGBA8_SRGB).unwrap(),
    );
    let expected_patched_score = score(
        &mut IqaAlphaMetric::new(StrictRgbMetric),
        &ref_full,
        &patched_full_view,
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(expected_patched_score > 0.0);

    // Probe must match full-frame patched score bit-for-bit without mutating committed state
    let probed = session
        .probe_patch(rect, &tile_src, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(probed.to_bits(), expected_patched_score.to_bits());

    // try_patch with Rollback leaves current == 0.0
    let mut seen_try = -1.0;
    let dec = session
        .try_patch(rect, &tile_src, opts, &mut |eval| {
            seen_try = eval.primary_score().unwrap().value;
            Ok(PatchDecision::Rollback)
        })
        .unwrap();
    assert_eq!(dec, PatchDecision::Rollback);
    assert_eq!(seen_try.to_bits(), expected_patched_score.to_bits());
    session
        .with_current(&mut |view| {
            assert_eq!(view.primary_score().unwrap().value, 0.0);
            Ok(())
        })
        .unwrap();

    // try_patch with Commit updates committed state to exact full-frame patched score
    let dec = session
        .try_patch(rect, &tile_src, opts, &mut |eval| {
            assert_eq!(
                eval.primary_score().unwrap().value.to_bits(),
                expected_patched_score.to_bits()
            );
            Ok(PatchDecision::Commit)
        })
        .unwrap();
    assert_eq!(dec, PatchDecision::Commit);
    session
        .with_current(&mut |view| {
            assert_eq!(
                view.primary_score().unwrap().value.to_bits(),
                expected_patched_score.to_bits()
            );
            Ok(())
        })
        .unwrap();

    // reset_candidate back to ref_full restores 0.0
    let reset_val = session
        .reset_candidate(&ref_full, opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(reset_val, 0.0);
}

#[test]
fn opaque_frames_pass_through_with_zero_allocations() {
    let rgb8 = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let f_rgb8 = FrameView::from(PixelView::from_bytes(&rgb8, 2, 2, &formats::RGB8_SRGB).unwrap());

    let rgbf = [
        0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.0, 0.5,
    ];
    let f_rgbf = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&rgbf), 2, 2, &formats::RGBF32_LINEAR).unwrap(),
    );

    let r_pl = [0.1f32; 4];
    let g_pl = [0.2f32; 4];
    let b_pl = [0.3f32; 4];
    let planes = [
        PlaneView::from_samples(&r_pl, 2, 2, PlaneFormat::new(PlaneRole::R, SampleType::F32))
            .unwrap(),
        PlaneView::from_samples(&g_pl, 2, 2, PlaneFormat::new(PlaneRole::G, SampleType::F32))
            .unwrap(),
        PlaneView::from_samples(&b_pl, 2, 2, PlaneFormat::new(PlaneRole::B, SampleType::F32))
            .unwrap(),
    ];
    let f_planar = FrameView::from(
        PlanarView::new(2, 2, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );

    let opts = EvalOpts::new();
    let mut metric = IqaAlphaMetric::new(ZeroAllocRgbMetric);

    for frame in [&f_rgb8, &f_rgbf, &f_planar] {
        let info = allocation_counter::measure(|| {
            assert!(composite_iqa_alpha(frame, (0, 0), opts).unwrap().is_none());
            let _ = score(&mut metric, frame, frame, opts).unwrap();
            let mut prep = prepare_reference(&metric, frame, opts).unwrap();
            let _ = prep.score(frame, opts).unwrap();
            let mut reg = prep
                .prepare_region(PixelRect::new(0, 0, 2, 2), opts)
                .unwrap();
            let _ = reg.score(frame, opts).unwrap();
        });
        assert_eq!(
            info.count_total, 0,
            "opaque frame must not allocate (got {} allocs)",
            info.count_total
        );
    }
}

#[test]
fn resource_plan_accounts_for_exact_compositing_buffer_bytes() {
    let w = 16u32;
    let h = 12u32;
    let expected_buf_bytes = u64::from(w) * u64::from(h) * 12;

    let alpha_metric = IqaAlphaMetric::new(StrictRgbMetric);
    let rgb_spec = FrameSpec::packed(w, h, formats::RGBF32_LINEAR.clone());
    let rgba_spec = FrameSpec::packed(w, h, formats::RGBA8_SRGB.clone());

    let rgb_q = ResourceQuery::new(rgb_spec.clone());
    let rgba_q = ResourceQuery::new(rgba_spec.clone());

    // 1. One-shot plan_score: both ref and cand composite => +2 * w * h * 12
    let p_rgb = plan_score(&StrictRgbMetric, &rgb_q).unwrap();
    let p_alpha_opaque = plan_score(&alpha_metric, &rgb_q).unwrap();
    assert_eq!(p_rgb, p_alpha_opaque);

    let p_alpha = plan_score(&alpha_metric, &rgba_q).unwrap();
    assert_eq!(
        p_alpha.eval_scratch().host().estimate_bytes().unwrap(),
        p_rgb.eval_scratch().host().estimate_bytes().unwrap() + 2 * expected_buf_bytes
    );
    assert_eq!(
        p_alpha.eval_scratch().host().upper_bound_bytes().unwrap(),
        p_rgb.eval_scratch().host().upper_bound_bytes().unwrap() + 2 * expected_buf_bytes
    );

    // Mixed: opaque ref + alpha cand => +1 * w * h * 12
    let mixed_q = ResourceQuery::new(rgb_spec.clone()).with_candidate(rgba_spec.clone());
    let p_mixed = plan_score(&alpha_metric, &mixed_q).unwrap();
    assert_eq!(
        p_mixed.eval_scratch().host().estimate_bytes().unwrap(),
        p_rgb.eval_scratch().host().estimate_bytes().unwrap() + expected_buf_bytes
    );

    // 2. plan_prepare: +1 * w * h * 12 on prepare_peak, +0 on retained
    let prep_rgb = plan_prepare(&StrictRgbMetric, &rgb_q).unwrap();
    let prep_alpha = plan_prepare(&alpha_metric, &rgba_q).unwrap();
    assert_eq!(prep_alpha.retained(), prep_rgb.retained());
    assert_eq!(
        prep_alpha.prepare_peak().host().estimate_bytes().unwrap(),
        prep_rgb.prepare_peak().host().estimate_bytes().unwrap() + expected_buf_bytes
    );
    assert_eq!(
        prep_alpha
            .prepare_peak()
            .host()
            .upper_bound_bytes()
            .unwrap(),
        prep_rgb.prepare_peak().host().upper_bound_bytes().unwrap() + expected_buf_bytes
    );

    // 3. PreparedReference::plan_score: +1 * w * h * 12 on eval_scratch
    let rgba_data = vec![128u8; (w * h * 4) as usize];
    let rgba_frame =
        FrameView::from(PixelView::from_bytes(&rgba_data, w, h, &formats::RGBA8_SRGB).unwrap());
    let prepared = prepare_reference(&alpha_metric, &rgba_frame, EvalOpts::new()).unwrap();
    let warm_plan = prepared.plan_score(&rgba_q).unwrap();
    let base_warm_plan = prepare_reference(
        &StrictRgbMetric,
        &FrameView::from(
            PixelView::from_bytes(
                bytemuck::cast_slice(&vec![0.0f32; (w * h * 3) as usize]),
                w,
                h,
                &formats::RGBF32_LINEAR,
            )
            .unwrap(),
        ),
        EvalOpts::new(),
    )
    .unwrap()
    .plan_score(&rgb_q)
    .unwrap();
    assert_eq!(
        warm_plan.eval_scratch().host().estimate_bytes().unwrap(),
        base_warm_plan
            .eval_scratch()
            .host()
            .estimate_bytes()
            .unwrap()
            + expected_buf_bytes
    );

    // 4. PreparedPatchSession::plan_patch: +region.w * region.h * 12
    let patch_rect = PixelRect::new(2, 2, 4, 3);
    let patch_bytes = u64::from(patch_rect.width) * u64::from(patch_rect.height) * 12;
    let session = prepared
        .prepare_patch_session(&rgba_frame, EvalOpts::new())
        .unwrap();
    let patch_q = ResourceQuery::new(FrameSpec::packed(
        patch_rect.width,
        patch_rect.height,
        formats::RGBA8_SRGB.clone(),
    ));
    let patch_plan = session.plan_patch(patch_rect, &patch_q).unwrap();
    assert_eq!(
        patch_plan
            .eval_scratch()
            .host()
            .upper_bound_bytes()
            .unwrap(),
        512 + patch_bytes
    );

    // 5. No-reference plan_score_image: +1 * w * h * 12
    let nr_rgb = plan_score_image(&StrictRgbMetric, &rgb_q).unwrap();
    let nr_alpha = plan_score_image(&alpha_metric, &rgba_q).unwrap();
    assert_eq!(
        nr_alpha.eval_scratch().host().upper_bound_bytes().unwrap(),
        nr_rgb.eval_scratch().host().upper_bound_bytes().unwrap() + expected_buf_bytes
    );
    let nr_val = score_image(
        &mut IqaAlphaMetric::new(StrictRgbMetric),
        &rgba_frame,
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(nr_val > 0.0);
}

#[test]
fn unsupported_color_spaces_hdr_narrow_orientation_are_refused() {
    let opts = EvalOpts::new();
    let mut metric = IqaAlphaMetric::new(StrictRgbMetric);
    let bytes4 = [100u8, 120, 140, 200];
    let floats4 = [0.2f32, 0.3, 0.4, 0.5];

    // 1. Non-BT.709 primaries (Display P3)
    let p3 =
        FrameView::from(PixelView::from_bytes(&bytes4, 1, 1, &formats::RGBA8_DISPLAY_P3).unwrap());
    assert_eq!(
        kind(composite_iqa_alpha(&p3, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        kind(score(&mut metric, &p3, &p3, opts)),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        kind(plan_score(
            &metric,
            &ResourceQuery::new(FrameSpec::from_frame(&p3))
        )),
        ErrorKind::UnsupportedInput
    );

    // 2. ICC-tagged profile with alpha
    let icc_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::from_icc(
            minimal_rgb_icc(),
            AlphaMode::Straight,
            RenderingIntent::Perceptual,
        )
        .unwrap(),
    )
    .unwrap();
    let icc = FrameView::from(PixelView::from_bytes(&bytes4, 1, 1, &icc_fmt).unwrap());
    assert_eq!(
        kind(composite_iqa_alpha(&icc, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 3. HDR PQ transfer with alpha
    let pq_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let pq = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&floats4), 1, 1, &pq_fmt).unwrap(),
    );
    assert_eq!(
        kind(composite_iqa_alpha(&pq, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 4. HDR metadata attached to linear BT.709 RGBA
    let hdr_meta = HdrMetadata::new(
        None,
        Some(MasteringDisplay::new(
            [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            [0.3127, 0.3290],
            1000.0,
            0.0001,
        )),
    );
    let hdr_view = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&floats4),
            1,
            1,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap()
        .with_hdr(hdr_meta),
    );
    assert_eq!(
        kind(composite_iqa_alpha(&hdr_view, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 5. Non-None diffuse_white on BT.709 linear RGBA
    let dw_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        )
        .with_diffuse_white(DiffuseWhite::new(203.0).unwrap()),
    )
    .unwrap();
    let dw = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&floats4), 1, 1, &dw_fmt).unwrap(),
    );
    assert_eq!(
        kind(composite_iqa_alpha(&dw, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 6. Narrow range RGBA
    let narrow_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Narrow,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let narrow = FrameView::from(PixelView::from_bytes(&bytes4, 1, 1, &narrow_fmt).unwrap());
    assert_eq!(
        kind(composite_iqa_alpha(&narrow, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 7. Pending non-identity orientation
    let rot = FrameView::from(
        PixelView::from_bytes(&bytes4, 1, 1, &formats::RGBA8_SRGB)
            .unwrap()
            .with_orientation(Orientation::Rotate90),
    );
    assert_eq!(
        kind(composite_iqa_alpha(&rot, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 8. Undefined padding alpha (RGBx)
    let rgbx = FrameView::from(PixelView::from_bytes(&bytes4, 1, 1, &formats::RGBX8_SRGB).unwrap());
    assert_eq!(
        kind(composite_iqa_alpha(&rgbx, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 9. Planar RGBA with matrix coefficients or missing alpha mode
    let p_one = [0.5f32; 1];
    let planes = [
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
        )
        .unwrap(),
    ];
    let untagged_alpha = FrameView::from(
        PlanarView::new(1, 1, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    assert_eq!(
        kind(composite_iqa_alpha(&untagged_alpha, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );
    let with_matrix = FrameView::from(
        PlanarView::new(1, 1, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB_ALPHA)
            .with_matrix_coefficients(MatrixCoefficients::BT709),
    );
    assert_eq!(
        kind(composite_iqa_alpha(&with_matrix, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );
}

#[test]
fn non_finite_and_out_of_range_f32_alpha_are_refused() {
    let opts = EvalOpts::new();
    let bad_pixels: [[f32; 4]; 7] = [
        [f32::NAN, 0.5, 0.5, 0.5],
        [0.5, f32::INFINITY, 0.5, 0.5],
        [0.5, 0.5, f32::NEG_INFINITY, 0.5],
        [0.5, 0.5, 0.5, f32::NAN],
        [0.5, 0.5, 0.5, f32::INFINITY],
        [0.5, 0.5, 0.5, -0.01],
        [0.5, 0.5, 0.5, 1.01],
    ];
    for px in bad_pixels {
        let packed = FrameView::from(
            PixelView::from_bytes(bytemuck::cast_slice(&px), 1, 1, &formats::RGBAF32_LINEAR)
                .unwrap(),
        );
        assert_eq!(
            kind(composite_iqa_alpha(&packed, (0, 0), opts)),
            ErrorKind::InvalidInput,
            "packed pixel {px:?} must fail with InvalidInput"
        );

        let r = [px[0]];
        let g = [px[1]];
        let b = [px[2]];
        let a = [px[3]];
        let planes = [
            PlaneView::from_samples(&r, 1, 1, PlaneFormat::new(PlaneRole::R, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(&g, 1, 1, PlaneFormat::new(PlaneRole::G, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(&b, 1, 1, PlaneFormat::new(PlaneRole::B, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(
                &a,
                1,
                1,
                PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
            )
            .unwrap(),
        ];
        let planar = FrameView::from(
            PlanarView::new(1, 1, &planes)
                .unwrap()
                .with_color(ColorSpace::LINEAR_SRGB_ALPHA),
        );
        assert_eq!(
            kind(composite_iqa_alpha(&planar, (0, 0), opts)),
            ErrorKind::InvalidInput,
            "planar pixel {px:?} must fail with InvalidInput"
        );
    }
}

#[test]
fn strided_padding_max_pixels_and_cancellation_are_enforced() {
    // Strided RGBA8 buffer with 3 garbage padding bytes per row
    let row0 = [10u8, 20, 30, 128, 40, 50, 60, 255, 0xDE, 0xAD, 0xBE];
    let row1 = [70u8, 80, 90, 0, 100, 110, 120, 64, 0xCA, 0xFE, 0xBA];
    let mut strided = Vec::new();
    strided.extend_from_slice(&row0);
    strided.extend_from_slice(&row1);
    let mut tight = Vec::new();
    tight.extend_from_slice(&row0[..8]);
    tight.extend_from_slice(&row1[..8]);

    let fs = FrameView::from(PixelView::new(&strided, 2, 2, 11, &formats::RGBA8_SRGB).unwrap());
    let ft = FrameView::from(PixelView::from_bytes(&tight, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let os = buf_to_f32_vec(
        &composite_iqa_alpha(&fs, (0, 0), EvalOpts::new())
            .unwrap()
            .unwrap(),
    );
    let ot = buf_to_f32_vec(
        &composite_iqa_alpha(&ft, (0, 0), EvalOpts::new())
            .unwrap()
            .unwrap(),
    );
    assert_eq!(
        os.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ot.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // max_pixels cap
    assert_eq!(
        kind(composite_iqa_alpha(
            &ft,
            (0, 0),
            EvalOpts::new().with_max_pixels(3)
        )),
        ErrorKind::Resource
    );

    // Cancellation via StopOnly
    struct AlwaysCancelled;
    impl zenpsy_api::how_far::Stop for AlwaysCancelled {
        fn check(&self) -> Result<(), zenpsy_api::StopReason> {
            Err(zenpsy_api::StopReason::Cancelled)
        }
    }
    let pulse = StopOnly::new(AlwaysCancelled);
    let err = composite_iqa_alpha(&ft, (0, 0), EvalOpts::new().with_pulse(&pulse)).unwrap_err();
    assert!(zenpsy_api::is_stopped(&err));

    // Adapter accessors
    let mut wrapped = IqaAlphaMetric::new(StrictRgbMetric);
    let _ = wrapped.inner();
    let _ = wrapped.inner_mut();
    let _inner = wrapped.into_inner();
    let _ = NonZeroUsize::new(1);
}
