use zenpsy_api::zenpixels::{
    PixelRect, PixelView, PlaneFormat, PlaneRole, PlaneView, SampleType, formats,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MapGrid,
    MapNormalization, MapView, Metric, MetricError, MetricId, MetricResult, PrepareReference,
    Score, ScoreScale, ScoreSpec, SpatialPooling, WarmReference, fail, implementation,
    prepare_reference, score,
};

#[test]
fn score_spec_defaults_are_backwards_compatible_and_const_builders_work() {
    const LEGACY: ScoreSpec = ScoreSpec::new("legacy", Direction::Lower).with_perfect(0.0);
    assert_eq!(LEGACY.scale(), ScoreScale::Unspecified);
    assert_eq!(LEGACY.map_normalization(), MapNormalization::Unspecified);
    assert_eq!(LEGACY.spatial_pooling(), SpatialPooling::Unspecified);

    const LINEAR: ScoreSpec = ScoreSpec::new("metric.energy", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy)
        .with_spatial_pooling(SpatialPooling::Mean);
    const HEADLINE: ScoreSpec = ScoreSpec::new("metric", Direction::Higher)
        .with_perfect(100.0)
        .with_scale(ScoreScale::Psychophysical)
        .with_spatial_pooling(SpatialPooling::Lp(4));
    const MAP: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower)
        .with_perfect(0.0)
        .with_map_normalization(MapNormalization::AdditiveShare)
        .with_spatial_pooling(SpatialPooling::Max);

    assert_eq!(LINEAR.scale(), ScoreScale::LinearEnergy);
    assert_eq!(LINEAR.spatial_pooling(), SpatialPooling::Mean);
    assert_eq!(HEADLINE.scale(), ScoreScale::Psychophysical);
    assert_eq!(HEADLINE.spatial_pooling(), SpatialPooling::Lp(4));
    assert_eq!(MAP.map_normalization(), MapNormalization::AdditiveShare);
    assert_eq!(MAP.spatial_pooling(), SpatialPooling::Max);
}

struct DualScoreOut {
    headline: f64,
    energy: f64,
    map: Vec<f32>,
    w: u32,
    h: u32,
}

static DUAL_SPECS: [ScoreSpec; 2] = [
    ScoreSpec::new("demo.jod", Direction::Higher)
        .with_perfect(10.0)
        .with_scale(ScoreScale::Psychophysical),
    ScoreSpec::new("demo.energy", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy),
];
static SHARE_MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower)
    .with_perfect(0.0)
    .with_map_normalization(MapNormalization::AdditiveShare);
static DENSITY_MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower)
    .with_perfect(0.0)
    .with_map_normalization(MapNormalization::Density);

impl Evaluation for DualScoreOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&DUAL_SPECS[0], self.headline),
            Score::new(&DUAL_SPECS[1], self.energy),
        ]
        .into_iter()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        (!self.map.is_empty())
            .then(|| MapView::from_f32(&SHARE_MAP_SPEC, &self.map, self.w, self.h).unwrap())
            .into_iter()
    }
}

struct ShareMetric;
impl Metric for ShareMetric {
    type Output = DualScoreOut;
    fn id(&self) -> MetricId {
        MetricId::new("share_demo", implementation!(1))
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &DUAL_SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SHARE_MAP_SPEC)
    }
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<DualScoreOut> {
        let (FrameView::Packed(r), FrameView::Packed(c)) = (reference, candidate) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        if r.format() != &formats::RGB8_SRGB || c.format() != &formats::RGB8_SRGB {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        let (w, h) = (r.width(), r.height());
        let npix = (w as usize) * (h as usize);
        let mut shares = if opts.diagnostics() {
            Vec::with_capacity(npix)
        } else {
            Vec::new()
        };
        let mut energy = 0.0f64;
        for y in 0..h {
            let rr = r.row(y);
            let cr = c.row(y);
            for x in 0..(w as usize) {
                let d = (rr[x * 3].abs_diff(cr[x * 3]) as f64
                    + rr[x * 3 + 1].abs_diff(cr[x * 3 + 1]) as f64
                    + rr[x * 3 + 2].abs_diff(cr[x * 3 + 2]) as f64)
                    / (3.0 * 255.0);
                let share = d / (npix as f64);
                energy += share;
                if opts.diagnostics() {
                    shares.push(share as f32);
                }
            }
        }
        let headline = (10.0 - 5.0 * energy.sqrt()).max(0.0);
        Ok(DualScoreOut {
            headline,
            energy,
            map: shares,
            w,
            h,
        })
    }
}

#[test]
fn linear_energy_score_and_additive_share_normalization_match_density() {
    let (w, h) = (16u32, 16u32);
    let npix = (w * h) as usize;
    let orig = vec![64u8; npix * 3];
    let mut comp = orig.clone();
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 3;
            comp[idx] = 64 + ((x + y * 2) % 40) as u8;
        }
    }
    let rv = FrameView::from(PixelView::from_bytes(&orig, w, h, &formats::RGB8_SRGB).unwrap());
    let cv = FrameView::from(PixelView::from_bytes(&comp, w, h, &formats::RGB8_SRGB).unwrap());
    let out = score(
        &mut ShareMetric,
        &rv,
        &cv,
        EvalOpts::new().with_native_map(),
    )
    .unwrap();

    let energy = out.linear_energy_score().expect("linear energy score");
    assert_eq!(energy.spec.key(), "demo.energy");
    let eref = EvaluationRef::new(&out);
    assert_eq!(
        eref.linear_energy_score().unwrap().spec.key(),
        "demo.energy"
    );

    let share_map = out.primary_map().unwrap();
    let full = PixelRect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let mean_dens = share_map.mean_rect_density(full).unwrap();
    assert!(
        (mean_dens - energy.loss().unwrap()).abs() < 1e-5,
        "AdditiveShare full-frame mean density {mean_dens} != energy {}",
        energy.loss().unwrap()
    );

    // Equivalent intensive density map produces identical per-tile densities.
    let dense_vals: Vec<f32> = out.map.iter().map(|&s| s * (npix as f32)).collect();
    let dense_map = MapView::from_f32(&DENSITY_MAP_SPEC, &dense_vals, w, h).unwrap();
    for ty in (0..h).step_by(8) {
        for tx in (0..w).step_by(8) {
            let tile = PixelRect {
                x: tx,
                y: ty,
                width: 8,
                height: 8,
            };
            let a = share_map.mean_rect_density(tile).unwrap();
            let b = dense_map.mean_rect_density(tile).unwrap();
            assert!(
                (a - b).abs() < 1e-5,
                "tile ({tx},{ty}): share={a} vs dense={b}"
            );
            let ma = share_map.max_rect_density(tile).unwrap();
            let mb = dense_map.max_rect_density(tile).unwrap();
            assert!(
                (ma - mb).abs() < 1e-5,
                "max ({tx},{ty}): share={ma} vs dense={mb}"
            );
        }
    }
}

#[test]
fn subsampled_and_offset_map_grid_visit_conserves_energy() {
    // 10x10 image covered by a 2x2-strided map with negative origin (-1, -1): 6x6 cells.
    let (iw, ih) = (10u32, 10u32);
    let (mw, mh) = (6u32, 6u32);
    let grid = MapGrid::new(iw, ih)
        .unwrap()
        .with_cells(-1, -1, 2, 2)
        .unwrap();
    // Build an AdditiveShare map whose total share sums to 2.5 across clipped active cells.
    let mut shares = vec![0.0f32; (mw * mh) as usize];
    let mut total_share = 0.0f64;
    for cy in 0..mh {
        for cx in 0..mw {
            let area = grid.clipped_cell_area(cx, cy);
            if area > 0 {
                let s = (0.02 + 0.01 * ((cx + cy) as f64)) * (area as f64 / 4.0);
                shares[(cy * mw + cx) as usize] = s as f32;
                total_share += shares[(cy * mw + cx) as usize] as f64;
            }
        }
    }
    let plane = PlaneView::from_samples(
        &shares,
        mw,
        mh,
        PlaneFormat::new(PlaneRole::Y, SampleType::F32),
    )
    .unwrap();
    let map = MapView::new(&SHARE_MAP_SPEC, plane, grid);

    let full = PixelRect {
        x: 0,
        y: 0,
        width: iw,
        height: ih,
    };
    let full_mean = map.mean_rect_density(full).unwrap();
    assert!(
        (full_mean - total_share).abs() < 1e-5,
        "subsampled offset AdditiveShare full_mean {full_mean} != total_share {total_share}"
    );

    // Tile partition into 3x4 + remainders must conserve total weighted density exactly.
    let mut tile_sum = 0.0f64;
    let mut tile_area = 0u64;
    for &(y, th) in &[(0, 4), (4, 4), (8, 2)] {
        for &(x, tw) in &[(0, 3), (3, 3), (6, 4)] {
            let rect = PixelRect {
                x,
                y,
                width: tw,
                height: th,
            };
            let cov = map
                .visit_rect_densities(rect, |a, d| {
                    tile_sum += d * (a as f64);
                })
                .unwrap();
            tile_area += cov;
        }
    }
    assert_eq!(tile_area, u64::from(iw * ih));
    assert!(
        (tile_sum / (tile_area as f64) - total_share).abs() < 1e-5,
        "partition conservation drift: {} vs {total_share}",
        tile_sum / (tile_area as f64)
    );

    // Out-of-bounds and empty rects are rejected with InvalidInput.
    let oob = PixelRect {
        x: 8,
        y: 0,
        width: 4,
        height: 4,
    };
    assert_eq!(
        map.mean_rect_density(oob).unwrap_err().error().kind(),
        ErrorKind::InvalidInput
    );
    let empty = PixelRect {
        x: 0,
        y: 0,
        width: 0,
        height: 4,
    };
    assert_eq!(
        map.mean_rect_density(empty).unwrap_err().error().kind(),
        ErrorKind::InvalidInput
    );
}

struct PreparedShareRef {
    w: u32,
    h: u32,
    orig: Vec<u8>,
}

impl WarmReference for PreparedShareRef {
    type Output = DualScoreOut;
    fn score_specs(&self) -> &[ScoreSpec] {
        &DUAL_SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SHARE_MAP_SPEC)
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let rv = FrameView::from(
            PixelView::from_bytes(&self.orig, self.w, self.h, &formats::RGB8_SRGB).unwrap(),
        );
        ShareMetric.evaluate(&rv, candidate, opts)
    }
}

impl PrepareReference for ShareMetric {
    type Prepared = PreparedShareRef;
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let FrameView::Packed(r) = reference else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        let mut orig = Vec::with_capacity((r.width() * r.height() * 3) as usize);
        for y in 0..r.height() {
            orig.extend_from_slice(r.row(y));
        }
        Ok(PreparedShareRef {
            w: r.width(),
            h: r.height(),
            orig,
        })
    }
}

#[test]
fn prepared_reference_forwards_score_and_map_specs_and_erased_preserves_them() {
    let orig = vec![42u8; 8 * 8 * 3];
    let rv = FrameView::from(PixelView::from_bytes(&orig, 8, 8, &formats::RGB8_SRGB).unwrap());

    let prepared = prepare_reference(&ShareMetric, &rv, EvalOpts::new()).unwrap();
    assert_eq!(prepared.score_specs().len(), 2);
    assert_eq!(prepared.score_specs()[0].key(), "demo.jod");
    assert_eq!(prepared.score_specs()[1].scale(), ScoreScale::LinearEnergy);
    assert_eq!(prepared.map_specs().len(), 1);
    assert_eq!(
        prepared.map_specs()[0].map_normalization(),
        MapNormalization::AdditiveShare
    );

    let erased = zenpsy_api::Erased::new(ShareMetric);
    let erased_prep = prepare_reference(&erased, &rv, EvalOpts::new()).unwrap();
    assert_eq!(erased_prep.score_specs().len(), 2);
    assert_eq!(erased_prep.map_specs().len(), 1);
    assert_eq!(erased_prep.map_specs()[0].key(), "diffmap");
}
