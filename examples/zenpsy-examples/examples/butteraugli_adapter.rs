//! Swap `butteraugli::ButteraugliMetric` into the generic `zenpsy-api` trait
//! flow and configure `ButteraugliParams` (intensity target, numerics,
//! single-resolution) alongside `EvalOpts::with_map("butteraugli.diffmap")`.
#![forbid(unsafe_code)]

use std::error::Error;

use butteraugli::{ButteraugliMetric, ButteraugliParams, Numerics};
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{EvalOpts, Evaluation, FrameView, prepare_reference};

fn main() -> Result<(), Box<dyn Error>> {
    let (w, h) = (32u32, 32u32);
    let orig: Vec<u8> = (0..(w * h * 3) as usize)
        .map(|i| ((i * 29 + 13) % 256) as u8)
        .collect();
    let mut dist = orig.clone();
    for p in 128..256 {
        dist[p * 3 + 1] = dist[p * 3 + 1].saturating_sub(20);
    }

    // Configure Butteraugli-specific parameters once on the adapter.
    // Note: through `zenpsy-api`, per-pixel diffmap generation is controlled
    // per call by `EvalOpts` (not `ButteraugliParams::with_compute_diffmap`).
    let params = ButteraugliParams::new()
        .with_intensity_target(250.0) // HDR display peak in nits (default: 80.0)
        .with_numerics(Numerics::LibjxlExact) // default: Numerics::Fast
        .with_single_resolution(false); // multi-scale (true skips half-scale)

    let metric = ButteraugliMetric::with_params(params);

    let ref_frame = FrameView::from(PixelView::from_bytes(&orig, w, h, &formats::RGB8_SRGB)?);
    let dist_frame = FrameView::from(PixelView::from_bytes(&dist, w, h, &formats::RGB8_SRGB)?);

    // Prepare the reference once and score with score-only defaults first:
    let mut prepared = prepare_reference(&metric, &ref_frame, EvalOpts::new())?;
    let fast = prepared.score(&dist_frame, EvalOpts::new())?;
    let max_score = fast.primary_score().unwrap();
    let pnorm3 = fast.score("butteraugli_pnorm3").unwrap();
    assert_eq!(max_score.spec.key(), "butteraugli_max");
    assert!(
        fast.primary_map().is_none(),
        "score-only call must omit diffmap"
    );

    // Opt into Butteraugli's diffmap explicitly by its stable map key:
    let with_map = prepared.score(
        &dist_frame,
        EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY), // "butteraugli.diffmap"
    )?;
    let map = with_map
        .map(ButteraugliMetric::MAP_KEY)
        .expect("requested map must be present");

    assert_eq!((map.width(), map.height()), (w, h));
    assert!(
        (with_map.primary_score().unwrap().value - max_score.value).abs() < 1e-12,
        "requesting a diffmap must not change the scalar score"
    );

    println!(
        "butteraugli_max={:.4} butteraugli_pnorm3={:.4} map={}x{}",
        max_score.value,
        pnorm3.value,
        map.width(),
        map.height(),
    );
    Ok(())
}
