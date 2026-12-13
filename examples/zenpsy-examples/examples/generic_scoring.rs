//! Score two or more `zenpixels` frames with ANY metric implementing
//! `zenpsy_api::PrepareReference` (+ `Metric`), demonstrating:
//! - one-shot `score()` and reusable `prepare_reference()`
//! - `EvalOpts`: `max_threads`, cooperative cancellation via `how_far::StopOnly`,
//!   and opt-in per-pixel diagnostic maps (`with_native_map`)
//! - reading primary scores, `Score::loss()`, and `MapView` heatmaps.
#![forbid(unsafe_code)]

use std::error::Error;
use std::num::NonZeroUsize;

use almost_enough::Stopper;
use butteraugli::ButteraugliMetric;
use zenpsy_api::how_far::StopOnly;
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{
    ErrorKind, EvalOpts, Evaluation, FrameView, Metric, PrepareReference, is_stopped,
    prepare_reference, score,
};

/// Generic scoring routine that works with any `zenpsy-api` metric.
fn score_many<M: Metric + PrepareReference>(
    metric: &mut M,
    orig_rgb: &[u8],
    candidates: &[&[u8]],
    width: u32,
    height: u32,
    want_map: bool,
    stop: &Stopper,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let reference = FrameView::from(PixelView::from_bytes(
        orig_rgb,
        width,
        height,
        &formats::RGB8_SRGB,
    )?);

    // Attach cooperative cancellation (`how_far::Pulse`) and a thread cap.
    let pulse = StopOnly::new(stop.clone());
    let base_opts = EvalOpts::new()
        .with_pulse(&pulse)
        .with_max_threads(NonZeroUsize::new(2).unwrap());

    // Precompute reference analysis once when scoring multiple candidates.
    let mut prepared = prepare_reference(metric, &reference, base_opts)?;

    // Opt into the metric's native error heatmap only when requested (score-only is default).
    let eval_opts = if want_map {
        base_opts.with_native_map()
    } else {
        base_opts
    };

    let mut primary_scores = Vec::with_capacity(candidates.len());
    for (i, bytes) in candidates.iter().enumerate() {
        let candidate = FrameView::from(PixelView::from_bytes(
            bytes,
            width,
            height,
            &formats::RGB8_SRGB,
        )?);

        match prepared.score(&candidate, eval_opts) {
            Ok(eval) => {
                // `Evaluation` must be in scope to call `primary_score()` / `primary_map()`.
                let primary = eval
                    .primary_score()
                    .expect("checked scoring guarantees >= 1 score");
                println!(
                    "candidate {i}: {} = {:.4} (loss={:?})",
                    primary.spec.key(),
                    primary.value,
                    primary.loss()
                );
                if let Some(map) = eval.primary_map() {
                    let mut peak = 0.0f32;
                    for y in 0..map.height() {
                        if let Some(row) = map.f32_row(y) {
                            for &v in row {
                                peak = peak.max(v);
                            }
                        }
                    }
                    println!(
                        "  map '{}' ({}x{}): peak={:.4}, center_loss={:?}",
                        map.spec.key(),
                        map.width(),
                        map.height(),
                        peak,
                        map.loss_at(map.width() / 2, map.height() / 2),
                    );
                }
                primary_scores.push(primary.value);
            }
            Err(err) if is_stopped(&err) => {
                return Err(format!("scoring cancelled: {err}").into());
            }
            Err(err) if err.error().kind() == ErrorKind::DimensionMismatch => {
                eprintln!("candidate {i} skipped: wrong dimensions");
            }
            Err(err) => return Err(err.into()),
        }
    }
    Ok(primary_scores)
}

fn main() -> Result<(), Box<dyn Error>> {
    let (w, h) = (16u32, 16u32);
    let orig: Vec<u8> = (0..(w * h * 3) as usize)
        .map(|i| ((i * 17) % 256) as u8)
        .collect();
    let mut dist = orig.clone();
    for p in 32..96 {
        dist[p * 3] = dist[p * 3].saturating_add(24);
    }

    // One-shot comparison works with any `Metric` (even without `PrepareReference`):
    let ref_frame = FrameView::from(PixelView::from_bytes(&orig, w, h, &formats::RGB8_SRGB)?);
    let dist_frame = FrameView::from(PixelView::from_bytes(&dist, w, h, &formats::RGB8_SRGB)?);
    let mut metric = ButteraugliMetric::new();
    let one_shot = score(&mut metric, &ref_frame, &dist_frame, EvalOpts::new())?;
    let one_shot_val = one_shot.primary_score().unwrap().value;

    // Reusable reference + EvalOpts (max_threads, cancellation, opt-in map):
    let stop = Stopper::new();
    let scores = score_many(&mut metric, &orig, &[&orig, &dist], w, h, true, &stop)?;
    assert!(scores[0] < 1e-6, "identical images should score ~0");
    assert!(
        (scores[1] - one_shot_val).abs() < 1e-12,
        "prepared reference score must match one-shot"
    );

    // Pre-cancelled token bails before doing per-pixel work:
    let cancelled = Stopper::cancelled();
    let cancel_err = score_many(&mut metric, &orig, &[&dist], w, h, false, &cancelled);
    assert!(cancel_err.is_err(), "pre-cancelled stop must fail");

    Ok(())
}
