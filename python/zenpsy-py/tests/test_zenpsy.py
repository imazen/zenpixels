import math
import runpy
from pathlib import Path

import numpy as np
import pytest
from types import SimpleNamespace
import torch
import torch.nn as nn
from PIL import Image

import zenpixels
import zenpsy
from zenpixels import Frame, PixelFormat
from zenpsy import (
    MeanAbsDiff,
    Mse,
    PrecomputedCues,
    Psnr,
    PyCueModel,
    PyMetric,
    analyze_cues,
    plan_prepare,
    plan_score,
    prepare_reference,
    score,
)


def make_test_pair(h=32, w=32):
    rng = np.random.default_rng(42)
    ref = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    cand = ref.copy()
    # Perturb top-left quadrant slightly, bottom-right quadrant strongly
    cand[: h // 2, : w // 2, :] = np.clip(cand[: h // 2, : w // 2, :].astype(np.int16) + 5, 0, 255).astype(np.uint8)
    cand[h // 2 :, w // 2 :, :] = np.clip(cand[h // 2 :, w // 2 :, :].astype(np.int16) + 40, 0, 255).astype(np.uint8)
    return ref, cand


def test_input_coercion_and_orientation_refusal():
    ref_np, cand_np = make_test_pair(16, 16)
    ref_frame = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_frame = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    # 1. zenpixels.Frame via __zenpixels_meta__()
    e_frame = score(MeanAbsDiff(), ref_frame, cand_frame)
    # 2. Pillow Image
    e_pil = score(MeanAbsDiff(), Image.fromarray(ref_np, "RGB"), Image.fromarray(cand_np, "RGB"))
    # 3. (np.ndarray, format) tuple
    e_np = score(MeanAbsDiff(), (ref_np, "RGB8_SRGB"), (cand_np, PixelFormat.RGB8_SRGB))
    # 4. (torch.Tensor, format) tuple (both packed u8 and planar linear f32)
    e_torch = score(MeanAbsDiff(), (torch.from_numpy(ref_np), "RGB8_SRGB"), (torch.from_numpy(cand_np), "RGB8_SRGB"))

    assert math.isclose(e_frame.primary_score().value, e_pil.primary_score().value, rel_tol=1e-12)
    assert math.isclose(e_frame.primary_score().value, e_np.primary_score().value, rel_tol=1e-12)
    assert math.isclose(e_frame.primary_score().value, e_torch.primary_score().value, rel_tol=1e-12)

    # Planar (3, H, W) torch tensor input
    t_ref = torch.rand((3, 16, 16), dtype=torch.float32)
    t_cand = torch.clamp(t_ref + 0.1, 0.0, 1.0)
    e_planar = score(MeanAbsDiff(), (t_ref, "RGBF32_LINEAR"), (t_cand, "RGBF32_LINEAR"))
    assert e_planar.primary_score().value > 0.0

    # Refuses bare untagged array / tensor
    with pytest.raises(TypeError):
        score(MeanAbsDiff(), ref_np, cand_np)
    with pytest.raises(TypeError):
        score(MeanAbsDiff(), torch.from_numpy(ref_np), torch.from_numpy(cand_np))

    # Refuses non-identity EXIF orientation (both zenpixels.Frame and PIL.Image)
    rotated_frame = ref_frame.with_orientation(6)
    with pytest.raises(ValueError):
        score(MeanAbsDiff(), rotated_frame, cand_frame)

    pil_rot = Image.fromarray(ref_np, "RGB")
    exif = pil_rot.getexif()
    exif[274] = 6
    pil_rot.info["exif"] = exif.tobytes()
    with pytest.raises(ValueError):
        score(MeanAbsDiff(), pil_rot, Image.fromarray(cand_np, "RGB"))

    # Succeeds once orientation is baked to identity
    baked_ref = rotated_frame.apply_orientation()
    baked_cand = cand_frame.with_orientation(6).apply_orientation()
    assert score(MeanAbsDiff(), baked_ref, baked_cand).primary_score().value > 0.0


def test_builtin_mad_mse_additive_share_and_psnr():
    ref_np, cand_np = make_test_pair(32, 32)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    # MeanAbsDiff: LinearEnergy + Density + Mean
    mad_eval = score(MeanAbsDiff(), ref_f, cand_f, native_map=True)
    mad_s = mad_eval.primary_score()
    assert mad_s.key == "mad"
    assert mad_s.direction == "lower"
    assert mad_s.scale == "linear_energy"
    assert mad_s.loss == mad_s.value
    assert mad_eval.linear_energy_score().key == "mad"
    mad_map = mad_eval.primary_map()
    assert mad_map.key == "mad.map"
    assert mad_map.normalization == "density"
    assert mad_map.spatial_pooling == "mean"
    assert (mad_map.width, mad_map.height) == (32, 32)
    assert math.isclose(mad_map.mean_rect_density(0, 0, 32, 32), mad_s.value, rel_tol=1e-5)
    assert mad_map.max_rect_density(16, 16, 16, 16) > mad_map.max_rect_density(0, 0, 16, 16)
    t_map = mad_map.to_torch()
    assert isinstance(t_map, torch.Tensor)
    assert tuple(t_map.shape) == (32, 32)

    # Mse: LinearEnergy + AdditiveShare density conservation!
    mse_eval = score(Mse(), ref_f, cand_f, map_key="mse.share")
    mse_s = mse_eval.primary_score()
    assert mse_s.key == "mse"
    assert mse_s.scale == "linear_energy"
    mse_map = mse_eval.map("mse.share")
    assert mse_map.normalization == "additive_share"
    assert mse_map.spatial_pooling == "mean"
    raw_sum = float(mse_map.to_numpy().sum())
    assert math.isclose(raw_sum, mse_s.value, rel_tol=1e-5)
    # mean_rect_density multiplies AdditiveShare by W*H -> recovers exact frame MSE!
    assert math.isclose(mse_map.mean_rect_density(0, 0, 32, 32), mse_s.value, rel_tol=1e-5)
    # Partition conservation across 4 quadrants:
    q_mean = 0.25 * (
        mse_map.mean_rect_density(0, 0, 16, 16)
        + mse_map.mean_rect_density(16, 0, 16, 16)
        + mse_map.mean_rect_density(0, 16, 16, 16)
        + mse_map.mean_rect_density(16, 16, 16, 16)
    )
    assert math.isclose(q_mean, mse_s.value, rel_tol=1e-5)

    # Psnr: Psychophysical + Higher + infinite perfect
    psnr_ident = score(Psnr(), ref_f, ref_f)
    ps = psnr_ident.primary_score()
    assert ps.key == "psnr"
    assert ps.direction == "higher"
    assert ps.scale == "psychophysical"
    assert math.isinf(ps.value) and ps.value > 0
    assert ps.loss is None
    assert psnr_ident.linear_energy_score() is None

    psnr_dist = score(Psnr(), ref_f, cand_f)
    expected_psnr = -10.0 * math.log10(mse_s.value)
    assert math.isclose(psnr_dist.primary_score().value, expected_psnr, rel_tol=1e-9)


def test_prepared_reference_patch_session_and_resource_plans():
    ref_np, cand_np = make_test_pair(32, 32)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    prep = prepare_reference(Mse(), ref_f, max_threads=2)
    assert prep.size == (32, 32)
    assert [s.key for s in prep.score_specs()] == ["mse"]
    assert [s.key for s in prep.map_specs()] == ["mse.share"]
    assert prep.map_specs()[0].spatial_pooling == "mean"
    assert prep.map_specs()[0].map_normalization == "additive_share"

    warm_eval = prep.score(cand_f, native_map=True)
    cold_eval = score(Mse(), ref_f, cand_f, native_map=True)
    assert math.isclose(warm_eval.primary_score().value, cold_eval.primary_score().value, rel_tol=1e-12)

    # PatchSession: probe_patch is read-only; apply_patch commits state!
    session = prep.prepare_patch_session(cand_f)
    assert session.size == (32, 32)
    initial_mse = session.current().primary_score().value
    assert math.isclose(initial_mse, warm_eval.primary_score().value, rel_tol=1e-12)

    # Patch bottom-right 16x16 with exact reference pixels -> should drop MSE dramatically
    perfect_patch = Frame.from_numpy(ref_np[16:32, 16:32, :], format=PixelFormat.RGB8_SRGB)
    probed = session.probe_patch(16, 16, perfect_patch)
    assert probed.primary_score().value < initial_mse
    # Committed state MUST remain unchanged after probe_patch!
    assert math.isclose(session.current().primary_score().value, initial_mse, rel_tol=1e-12)

    # Now apply_patch -> commits state and matches full-frame recompute
    applied = session.apply_patch(16, 16, perfect_patch)
    assert math.isclose(applied.primary_score().value, probed.primary_score().value, rel_tol=1e-12)
    assert math.isclose(session.current().primary_score().value, applied.primary_score().value, rel_tol=1e-12)

    expected_after = cand_np.copy()
    expected_after[16:32, 16:32, :] = ref_np[16:32, 16:32, :]
    ref_check = score(Mse(), ref_f, Frame.from_numpy(expected_after, format=PixelFormat.RGB8_SRGB))
    assert math.isclose(applied.primary_score().value, ref_check.primary_score().value, rel_tol=1e-12)

    # Resource planning
    p_prep = plan_prepare(Mse(), 1920, 1080, format="RGB8_SRGB")
    assert p_prep.operation == "prepare_reference"
    assert p_prep.retained_host_bytes is not None and p_prep.retained_host_bytes > 0
    assert p_prep.max_scaling_threads >= 1

    p_score = plan_score(Mse(), 1920, 1080, format="RGB8_SRGB", native_map=True)
    assert p_score.operation == "evaluate"
    assert p_score.output_host_bytes == 1920 * 1080 * 4
    assert p_score.wall_ms is not None
    assert p_score.total_host_bytes_for_concurrency(4) >= p_score.total_host_bytes_for_concurrency(1)


def test_precomputed_cues_vit_grid_semantic_regions_and_cue_weighting():
    # 56x56 frame so 14x14 ViT tokens tile cleanly (4x4 grid of 14x14 cells)
    ref_np, cand_np = make_test_pair(56, 56)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    # Stretched 14x14 saliency grid (cell 4x4) with high salience in bottom-right
    sal = np.full((14, 14), 0.1, dtype=np.float32)
    sal[7:, 7:] = 1.0

    # ViT 4x4 token grid with cell_w=14, cell_h=14 (edge_energy)
    vit_tokens = torch.ones((4, 4), dtype=torch.float32) * 0.25
    vit_tokens[2:, 2:] = 2.0

    pre = (
        PrecomputedCues(56, 56)
        .with_cue("saliency", "unit_interval", sal)
        .with_cue("edge_energy", "unbounded_energy", vit_tokens, origin_x=0, origin_y=0, cell_w=14, cell_h=14)
        .with_region("face", (0.5, 0.5, 0.9, 0.9), 0.95, coord_space="unit", core_bbox=(0.6, 0.6, 0.8, 0.8))
        .with_region("text", (10.0, 10.0, 40.0, 25.0), 0.85, coord_space="percent")
        .with_region("subject", (0.0, 0.0, 28.0, 28.0), 0.90, coord_space="pixels")
    )

    cue_plan = pre.plan_cues(56, 56)
    assert cue_plan.operation == "analyze_cues"
    assert cue_plan.retained_host_bytes is not None and cue_plan.retained_host_bytes > 0

    cue_eval = analyze_cues(pre, ref_f)
    sal_view = cue_eval.cue("saliency")
    assert sal_view is not None
    assert (sal_view.width, sal_view.height) == (14, 14)
    assert math.isclose(sal_view.mean_rect(0, 0, 28, 28), 0.1, rel_tol=1e-5)
    assert math.isclose(sal_view.max_rect(28, 28, 28, 28), 1.0, rel_tol=1e-5)
    assert tuple(sal_view.to_torch().shape) == (14, 14)

    vit_view = cue_eval.cue("edge_energy")
    assert vit_view is not None
    assert (vit_view.width, vit_view.height) == (4, 4)
    assert math.isclose(vit_view.mean_rect(28, 28, 28, 28), 2.0, rel_tol=1e-5)

    regions = cue_eval.regions()
    assert len(regions) == 3
    assert regions[0].kind == "face"
    assert regions[0].core_bbox is not None
    assert regions[0].to_pixel_rect(56, 56) == (28, 28, 23, 23)
    assert regions[1].kind == "text"
    assert regions[2].kind == "subject"

    # Combine Rust MSE AdditiveShare map with PrecomputedCues via cue_weighted_mean_rect_density
    mse_map = score(Mse(), ref_f, cand_f, native_map=True).primary_map()
    unweighted = mse_map.mean_rect_density(0, 0, 56, 56)
    w0 = mse_map.cue_weighted_mean_rect_density(sal_view, 0, 0, 56, 56, 0.0)
    assert math.isclose(w0, unweighted, rel_tol=1e-5)

    # Bottom-right has both high distortion AND salience=1.0 -> full weighting preserves bottom-right,
    # while top-left has salience=0.1 -> weighted density drops vs unweighted on top-left!
    tl_unweighted = mse_map.mean_rect_density(0, 0, 28, 28)
    tl_weighted = mse_map.cue_weighted_mean_rect_density(sal_view, 0, 0, 28, 28, 1.0)
    assert math.isclose(tl_weighted, 0.1 * tl_unweighted, rel_tol=1e-5)


def test_bidirectional_pytorch_nn_module_metric_and_cue_model():
    torch.manual_seed(7)

    class TinyPerceptualNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)

        def forward(self, ref_np, cand_np, want_map):
            with torch.no_grad():
                r = torch.from_numpy(ref_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                c = torch.from_numpy(cand_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                fr = self.conv(r)
                fc = self.conv(c)
                err_map = (fr - fc).pow(2).mean(dim=1).squeeze(0)  # (H, W) float32 tensor
                scalar = float(err_map.mean().item())
                if want_map:
                    return scalar, err_map
                return scalar

    class TinySalienceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Sequential(
                nn.Conv2d(3, 4, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(4, 1, kernel_size=1),
                nn.Sigmoid(),
            )

        def forward(self, frame_np):
            with torch.no_grad():
                x = torch.from_numpy(frame_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                sal = self.head(x).squeeze(0).squeeze(0)  # (H, W) in [0, 1]
                return sal

    ref_np, cand_np = make_test_pair(32, 32)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    # 1. Live PyTorch nn.Module evaluated through Rust's checked zenpsy_api::score!
    py_metric = PyMetric(
        "tiny_conv_l2",
        TinyPerceptualNet(),
        direction="lower",
        perfect=0.0,
        scale="linear_energy",
        map_normalization="density",
        spatial_pooling="mean",
    )
    ev_ident = score(py_metric, ref_f, ref_f, native_map=False)
    assert math.isclose(ev_ident.primary_score().value, 0.0, abs_tol=1e-7)
    assert ev_ident.primary_map() is None

    ev_dist = score(py_metric, ref_f, cand_f, native_map=True)
    assert ev_dist.primary_score().key == "tiny_conv_l2"
    assert ev_dist.primary_score().value > 0.0
    assert ev_dist.linear_energy_score().key == "tiny_conv_l2"
    pmap = ev_dist.primary_map()
    assert pmap is not None
    assert pmap.key == "diffmap"
    assert math.isclose(pmap.mean_rect_density(0, 0, 32, 32), ev_dist.primary_score().value, rel_tol=1e-5)

    # Rust checked admission still guards the Python callback (non-identity orientation refused!)
    with pytest.raises(ValueError):
        score(py_metric, ref_f.with_orientation(6), cand_f)

    # 2. Live PyTorch nn.Module evaluated through Rust's checked zenpsy_api::cues::analyze_cues!
    py_cue = PyCueModel("tiny_salience", TinySalienceNet(), kind="saliency", scale="unit_interval")
    cue_eval = analyze_cues(py_cue, ref_f)
    cue_view = cue_eval.cue("saliency")
    assert cue_view is not None
    assert (cue_view.width, cue_view.height) == (32, 32)
    sal_mean = cue_view.mean_rect(0, 0, 32, 32)
    assert 0.0 <= sal_mean <= 1.0
    assert isinstance(cue_view.to_torch(), torch.Tensor)

    # Compose the PyTorch salience cue directly with Rust Mse MapView!
    mse_map = score(Mse(), ref_f, cand_f, native_map=True).primary_map()
    weighted = mse_map.cue_weighted_mean_rect_density(cue_view, 0, 0, 32, 32, 0.75)
    assert math.isfinite(weighted) and weighted > 0.0


def test_prepared_region_and_psnr_map_refusal():
    ref_np, cand_np = make_test_pair(32, 32)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    prep = prepare_reference(MeanAbsDiff(), ref_f)
    tile_cand = Frame.from_numpy(cand_np[16:32, 16:32, :], format=PixelFormat.RGB8_SRGB)
    tile_ref = Frame.from_numpy(ref_np[16:32, 16:32, :], format=PixelFormat.RGB8_SRGB)
    reg_eval = prep.score_region(16, 16, 16, 16, tile_cand, native_map=True)
    cold_tile = score(MeanAbsDiff(), tile_ref, tile_cand, native_map=True)
    assert math.isclose(reg_eval.primary_score().value, cold_tile.primary_score().value, rel_tol=1e-12)

    # Psnr has no diagnostic map -> requesting one fails cleanly
    with pytest.raises(ValueError):
        score(Psnr(), ref_f, cand_f, native_map=True)



def test_py_metric_prepare_reference_and_skip_scores():
    ref_np, cand1_np = make_test_pair(32, 32)
    cand2_np = np.clip(ref_np.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand1_f = Frame.from_numpy(cand1_np, format=PixelFormat.RGB8_SRGB)
    cand2_f = Frame.from_numpy(cand2_np, format=PixelFormat.RGB8_SRGB)

    prep_calls = []
    seen_flags = []

    def prepare_fn(r):
        prep_calls.append(r.shape)
        return r.astype(np.float32) / 255.0

    def evaluate_fn(ref_state, cand, *, want_score=True, map_keys=None):
        seen_flags.append((want_score, list(map_keys) if map_keys is not None else None))
        c = cand.astype(np.float32) / 255.0
        err = np.mean(np.abs(ref_state - c), axis=2)  # (H, W)
        scalar = float(err.mean()) if want_score else None
        if map_keys is not None:
            return scalar, err
        return scalar

    m = PyMetric(
        "prep_mad",
        evaluate_fn,
        prepare_fn=prepare_fn,
        direction="lower",
        perfect=0.0,
        scale="linear_energy",
        map_key="diffmap",
        map_normalization="density",
        spatial_pooling="mean",
    )

    prep = prepare_reference(m, ref_f)
    assert prep.size == (32, 32)
    assert len(prep_calls) == 1

    # Score two different distorted frames reusing the same prepared reference!
    e1 = prep.score(cand1_f)
    e2 = prep.score(cand2_f, native_map=True)
    assert len(prep_calls) == 1  # prepare_fn called ONLY once!
    assert e1.primary_score().value > 0.0
    assert e1.primary_map() is None
    assert e2.primary_score().value > 0.0
    assert e2.primary_map() is not None
    assert e2.primary_map().key == "diffmap"

    # Map-only evaluation (skip_scores=True -> want_score=False -> Assessment::from_maps)
    e_map_only = prep.score(cand1_f, map_key="diffmap", skip_scores=True)
    assert len(prep_calls) == 1
    assert e_map_only.primary_score() is None
    assert e_map_only.scores() == []
    m_only = e_map_only.primary_map()
    assert m_only is not None
    assert m_only.key == "diffmap"
    assert math.isclose(m_only.mean_rect_density(0, 0, 32, 32), e1.primary_score().value, rel_tol=1e-5)

    assert seen_flags == [
        (True, None),
        (True, ["diffmap"]),
        (False, ["diffmap"]),
    ]

    # Cold one-shot score also works with prepare_fn and matches prepared score
    cold1 = score(m, ref_f, cand1_f)
    assert len(prep_calls) == 2
    assert math.isclose(cold1.primary_score().value, e1.primary_score().value, rel_tol=1e-12)

    # Plain 2-arg callable without prepare_fn still works for both cold and prepared scoring
    plain_m = PyMetric("plain_2arg", lambda r, c: float(np.mean(np.abs(r.astype(np.float32) - c.astype(np.float32)))))
    plain_prep = prepare_reference(plain_m, ref_f)
    p_warm = plain_prep.score(cand1_f)
    p_cold = score(plain_m, ref_f, cand1_f)
    assert math.isclose(p_warm.primary_score().value, p_cold.primary_score().value, rel_tol=1e-12)


def test_py_metric_named_set_and_downsampled_block_grid():
    ref_np, cand_np = make_test_pair(48, 64)  # H=48, W=64 -> H/8=6, W/8=8
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    def eval_multi(ref, cand, *, want_score=True, map_keys=None):
        diff = np.abs(ref.astype(np.float32) - cand.astype(np.float32)).mean(axis=2)  # (48, 64)
        # Native 8x8 block grid: (H/8, W/8) = (6, 8)
        block_map = diff.reshape(6, 8, 8, 8).mean(axis=(1, 3)).astype(np.float32)
        detail_map = (block_map * 0.6).astype(np.float32)
        artifact_map = (block_map * 0.4).astype(np.float32)
        scalar = float(block_map.mean()) if want_score else None
        if map_keys is None:
            return scalar
        out = {}
        for k in map_keys:
            if k == "diffmap":
                out[k] = block_map
            elif k == "detail_loss":
                out[k] = detail_map
            elif k == "artifact":
                out[k] = artifact_map
        return scalar, out

    m = PyMetric(
        "block_multi",
        eval_multi,
        direction="lower",
        perfect=0.0,
        scale="perceptual_distance",
        map_key="diffmap",
        map_normalization="density",
        spatial_pooling="lp(2)",
    )

    ev = score(m, ref_f, cand_f, map_keys=["diffmap", "detail_loss", "artifact"], skip_scores=True)
    assert ev.primary_score() is None
    assert len(ev.maps()) == 3

    dm = ev.map("diffmap")
    dl = ev.map("detail_loss")
    art = ev.map("artifact")
    assert dm is not None and dl is not None and art is not None

    # Native (H/8, W/8) = (6, 8) grid preserved with (8, 8) cell step over (64, 48) input!
    assert (dm.width, dm.height) == (8, 6)
    assert dm.cell_size == (8, 8)
    assert dm.input_size == (64, 48)
    assert dm.normalization == "density"
    assert dm.spatial_pooling == "lp(2)"
    assert dm.to_numpy().shape == (6, 8)
    assert math.isclose(dl.mean_rect_density(0, 0, 64, 48), 0.6 * dm.mean_rect_density(0, 0, 64, 48), rel_tol=1e-5)
    assert math.isclose(art.mean_rect_density(0, 0, 64, 48), 0.4 * dm.mean_rect_density(0, 0, 64, 48), rel_tol=1e-5)

    # Requesting an unknown map key must fail cleanly via zenpsy-api validation
    with pytest.raises(ValueError):
        score(m, ref_f, cand_f, map_keys=["diffmap", "nonexistent"])


def test_py_metric_input_format_conversion_and_metadata():
    # 1. input_format="linear_bt709" converts sRGB u8 via zenpsy_api::convert::to_linear_bt709
    mid_srgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    bright_srgb = np.full((16, 16, 3), 255, dtype=np.uint8)
    seen_dtypes = []
    seen_means = []

    def linear_eval(r, c):
        seen_dtypes.append((r.dtype, c.dtype))
        seen_means.append((float(r.mean()), float(c.mean())))
        return float(np.mean(np.abs(r - c)))

    m_lin = PyMetric("lin_metric", linear_eval, input_format="linear_bt709")
    ev_lin = score(
        m_lin,
        Frame.from_numpy(mid_srgb, format=PixelFormat.RGB8_SRGB),
        Frame.from_numpy(bright_srgb, format=PixelFormat.RGB8_SRGB),
    )
    assert seen_dtypes == [(np.dtype("float32"), np.dtype("float32"))]
    # sRGB 128/255 ≈ 0.50196 -> linear BT.709 ≈ 0.21586; 255/255 -> 1.0
    assert math.isclose(seen_means[0][0], 0.21586, abs_tol=2e-3)
    assert math.isclose(seen_means[0][1], 1.0, abs_tol=1e-5)
    assert math.isclose(ev_lin.primary_score().value, 1.0 - seen_means[0][0], abs_tol=1e-4)

    # 2. input_format="srgb8" converts linear f32 via zenpsy_api::convert::to_srgb8
    lin_mid = np.full((16, 16, 3), 0.21586, dtype=np.float32)
    lin_one = np.full((16, 16, 3), 1.0, dtype=np.float32)
    srgb_seen = []

    def srgb_eval(r, c):
        srgb_seen.append((r.dtype, int(r[0, 0, 0]), int(c[0, 0, 0])))
        return float(np.mean(np.abs(r.astype(np.float32) - c.astype(np.float32))))

    m_srgb = PyMetric("srgb_metric", srgb_eval, input_format="srgb8")
    ev_srgb = score(
        m_srgb,
        Frame.from_numpy(lin_mid, format=PixelFormat.RGBF32_LINEAR),
        Frame.from_numpy(lin_one, format=PixelFormat.RGBF32_LINEAR),
    )
    assert srgb_seen[0][0] == np.dtype("uint8")
    assert abs(srgb_seen[0][1] - 128) <= 1
    assert srgb_seen[0][2] == 255
    assert ev_srgb.primary_score().value > 120.0

    # 3. Backend::gpu, symmetric, jxl_steering, and jxl_target metadata on MetricId
    m_meta = PyMetric(
        "gpu_steered",
        lambda r, c: 0.0,
        backend="cuda",
        symmetric=True,
        jxl_steering={"scale": 12.5, "exponent": 0.5, "block_p_norm": 4.0},
        jxl_target={"scale": 2.25, "exponent": 0.9},
        input_format="linear_bt709",
    )
    assert m_meta.backend == "cuda"
    assert m_meta.metric_id_backend() == "cuda"
    assert "cuda" in m_meta.metric_id_str()
    assert m_meta.symmetric is True
    assert m_meta.is_symmetric is True
    assert m_meta.input_format == "linear_bt709"
    assert m_meta.jxl_steering == {"scale": 12.5, "exponent": 0.5, "block_p_norm": 4.0}
    assert m_meta.jxl_target == {"scale": 2.25, "exponent": 0.9}
    cfg = dict(m_meta.metric_id_config())
    assert cfg["py.name"] == "gpu_steered"
    assert cfg["jxl.steering.scale"] == "12.5"
    assert cfg["jxl.steering.exponent"] == "0.5"
    assert cfg["jxl.steering.block_p_norm"] == "4"
    assert cfg["jxl.target.scale"] == "2.25"
    assert cfg["jxl.target.exponent"] == "0.9"

    # Also verify mps and wgpu backend parsing
    assert PyMetric("mps_m", lambda r, c: 0.0, backend="mps").metric_id_backend() == "mps"
    assert PyMetric("wgpu_m", lambda r, c: 0.0, backend="wgpu").metric_id_backend() == "wgpu"


def test_pytorch_prepared_module_tensor_map_and_noncontiguous():
    torch.manual_seed(11)

    class PreparedConvMetric(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)
            self.prep_count = 0

        def prepare(self, ref_np):
            self.prep_count += 1
            with torch.no_grad():
                x = torch.from_numpy(ref_np).permute(2, 0, 1).unsqueeze(0).float()
                return self.conv(x)

        def forward(self, ref_feat, cand_np, *, want_score=True, map_keys=None):
            with torch.no_grad():
                y = torch.from_numpy(cand_np).permute(2, 0, 1).unsqueeze(0).float()
                cand_feat = self.conv(y)
                # Downsample 4x4 via avg_pool2d and make non-contiguous via transpose+transpose
                diff = (ref_feat - cand_feat).pow(2).mean(dim=1, keepdim=True)
                pooled = torch.nn.functional.avg_pool2d(diff, kernel_size=4, stride=4).squeeze(0).squeeze(0)
                non_contig = pooled.t().contiguous().t()  # non-contiguous stride view!
                assert not non_contig.is_contiguous()
                scalar = pooled.mean() if want_score else None
                if map_keys is not None:
                    return scalar, non_contig
                return scalar

    mod = PreparedConvMetric()
    m = PyMetric(
        "torch_prepared_conv",
        mod,
        prepare_fn=mod.prepare,
        direction="lower",
        perfect=0.0,
        scale="linear_energy",
        map_key="diffmap",
        map_normalization="density",
        spatial_pooling="mean",
        input_format="linear_bt709",
    )

    ref_np, cand_np = make_test_pair(32, 32)
    ref_f = Frame.from_numpy(ref_np, format=PixelFormat.RGB8_SRGB)
    cand_f = Frame.from_numpy(cand_np, format=PixelFormat.RGB8_SRGB)

    prep = prepare_reference(m, ref_f)
    assert mod.prep_count == 1
    ev_score = prep.score(cand_f, native_map=True)
    ev_map_only = prep.score(cand_f, map_key="diffmap", skip_scores=True)
    assert mod.prep_count == 1

    assert ev_score.primary_score().value > 0.0
    m1 = ev_score.primary_map()
    m2 = ev_map_only.primary_map()
    assert (m1.width, m1.height) == (8, 8)
    assert m1.cell_size == (4, 4)
    assert m1.input_size == (32, 32)
    assert ev_map_only.primary_score() is None
    assert np.allclose(m1.to_numpy(), m2.to_numpy(), atol=1e-6)


@pytest.mark.parametrize(
    "example", sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py")),
    ids=lambda path: path.stem,
)
def test_example(example):
    runpy.run_path(str(example), run_name="__main__")


@pytest.mark.parametrize("metric", [MeanAbsDiff(), Mse(), Psnr()])
def test_public_score_metadata_and_warm_parity(metric):
    a, b = make_test_pair()
    fmt = "RGB8_SRGB"
    prepared = prepare_reference(metric, (a, fmt))
    assert repr(metric).endswith("()")
    [spec] = metric.score_specs()
    assert prepared.score_specs()[0].key == spec.key
    assert [m.key for m in prepared.map_specs()] == [m.key for m in metric.map_specs()]
    evaluation = prepared.score((b, fmt), native_map=bool(metric.map_specs()))
    value = evaluation.score(spec.key)
    assert value.key == spec.key
    for attr in ("direction", "unit", "perfect", "scale", "map_normalization", "spatial_pooling"):
        assert getattr(spec, attr) == getattr(value, attr)
    assert spec.key in repr(spec) and spec.key in repr(value)
    assert "Evaluation" in repr(evaluation)
    assert len(evaluation.scores()) == 1 and evaluation.score("missing") is None
    if view := evaluation.primary_map():
        assert view.key in repr(view)
        assert view.max_rect_density(0, 0, 32, 32) >= value.value
        with pytest.raises(ValueError):
            view.mean_rect_density(100, 0, 1, 1)


@pytest.mark.parametrize("direction,scale,norm,pool,backend", [
    ("higher", "psychophysical", "diagnostic_field", "max", "metal"),
    ("unordered", "unspecified", "unspecified", "unspecified", "vulkan"),
    ("lower", "linear_energy", "additive_share", "lp(4)", "rocm"),
    ("lower", "perceptual_distance", "density", "mean", "opencl"),
    ("lower", "linear_energy", "density", "mean", "xpu"),
    ("lower", "linear_energy", "density", "mean", "directml"),
    ("lower", "linear_energy", "density", "mean", "gpu"),
])
def test_python_metric_metadata(direction, scale, norm, pool, backend):
    def evaluate(r, c, want_map=False, want_score=True, map_keys=None):
        delta = np.abs(r.astype(np.float32) - c).mean(axis=2)
        return delta.mean() if want_score else None, delta if want_map else None

    m = PyMetric(
        "metric", evaluate, direction=direction, scale=scale, map_normalization=norm,
        spatial_pooling=pool, backend=backend, perfect=None, input_format="passthrough",
    )
    assert m.evaluate_fn is evaluate and m.prepare_fn is None
    assert m.input_format == "passthrough"
    assert m.name == "metric" and "metric" in repr(m)
    assert m.direction == direction and m.scale == scale and m.perfect is None
    assert m.map_key == "diffmap" and m.map_normalization == norm and m.spatial_pooling == pool
    assert m.backend == backend and not m.symmetric
    assert m.jxl_steering is None and m.jxl_target is None
    assert score(m, (np.zeros((4, 4, 3), "u1"), "RGB8_SRGB"),
                    (np.ones((4, 4, 3), "u1"), "RGB8_SRGB")).primary_score().value == 1.0
    assert m.score_specs()[0].direction == direction
    assert m.map_specs()[0].map_normalization == norm
    data, _ = make_test_pair()
    prepared = prepare_reference(m, (data, "RGB8_SRGB"))
    assert prepared.score_specs()[0].key == m.name
    assert prepared.map_specs()[0].key == m.map_key


@pytest.mark.parametrize("options,message", [
    ({"direction": "invalid"}, "direction"), ({"scale": "invalid"}, "score scale"),
    ({"map_normalization": "invalid"}, "map normalization"),
    ({"spatial_pooling": "lp(0)"}, "spatial pooling"), ({"backend": "invalid"}, "backend"),
    ({"input_format": "invalid"}, "input_format"), ({"perfect": float("nan")}, "perfect"),
    ({"map_key": ""}, "map_key"), ({"jxl_steering": {"invalid": 1}}, "unknown jxl_steering"),
    ({"jxl_steering": {}}, "missing required key"),
    ({"jxl_steering": {"scale": -1, "exponent": 1, "block_p_norm": 2}}, "requires scale"),
    ({"jxl_target": {"invalid": 1}}, "unknown jxl_target"),
    ({"jxl_target": {"scale": float("inf"), "exponent": 1}}, "must be finite"),
    ({"jxl_target": {"scale": 1, "exponent": 0}}, "requires scale"),
])
def test_invalid_metric_metadata(options, message):
    with pytest.raises(ValueError, match=message):
        PyMetric("invalid", lambda a, b: 0.0, **options)


def test_invalid_requests_and_patch_map_parity():
    a, b = (Frame.from_numpy(data, format="RGB8_SRGB") for data in make_test_pair())
    for metric in (Mse(), MeanAbsDiff()):
        prepared = prepare_reference(metric, a)
        session = prepared.prepare_patch_session(b)
        patch = a.crop(0, 0, 8, 8)
        changed = b.to_numpy()
        changed[:8, :8] = patch.to_numpy()
        expect = score(metric, a, (changed, a.format), native_map=True)
        probed = session.probe_patch(0, 0, patch, native_map=True)
        applied = session.apply_patch(0, 0, patch, native_map=True)
        for evaluation in (probed, applied):
            np.testing.assert_array_equal(evaluation.primary_map().to_numpy(), expect.primary_map().to_numpy())
        with pytest.raises(ValueError):
            session.probe_patch(30, 30, patch)
    prepared = prepare_reference(PyMetric("scalar", lambda a, b: 0), a)
    for method, args in ((prepared.score_region, (0, 0, 2, 2, b)), (prepared.prepare_patch_session, (b,))):
        with pytest.raises(TypeError, match="does not implement"):
            method(*args)
    with pytest.raises(ValueError, match="either map_key or map_keys"):
        score(Mse(), a, b, map_key="mse.share", map_keys=["mse.share"])
    with pytest.raises(ValueError, match="max_threads"):
        score(Mse(), a, b, max_threads=0)
    for func in (plan_prepare, plan_score):
        with pytest.raises(ValueError, match="concurrency"):
            func(Mse(), 8, 8, concurrency=0)
        with pytest.raises(ValueError, match="max_threads"):
            func(Mse(), 8, 8, max_threads=0, map_key="mse.share")
        with pytest.raises(TypeError, match="metric|requires"):
            func(object(), 8, 8)
        plan = func(Mse(), 8, 8, native_map=True, max_threads=2)
        assert plan.eval_scratch_host_bytes is not None
        assert plan.prepare_peak_host_bytes is not None
        assert plan.operation in repr(plan)
        assert plan.total_host_bytes_for_concurrency(0) <= plan.total_host_bytes_for_concurrency(1)
    for func, args in (
        (score, (object(), a, b)), (prepare_reference, (object(), a)), (analyze_cues, (object(), a)),
    ):
        with pytest.raises(TypeError):
            func(*args)


@pytest.mark.parametrize("kind,scale,region", [
    ("person_matte", "probability_mass", "person"), ("subject_matte", "log_density", "focus"),
    ("text_mask", "unbounded_energy", "pet"), ("depth", "unit_interval", "product"),
])
def test_cue_metadata_and_return_protocols(kind, scale, region):
    pre = PrecomputedCues(8, 6).with_cue(kind, scale, np.ones((3, 4)), key="custom")
    pre = pre.with_region(region, (0, 0, 75, 75), 0.75, coord_space="percent", core_bbox=(0, 0, 50, 50))
    pre = pre.with_region("face", (0, 0, 6, 4), 0.75, coord_space="pixels", core_bbox=(0, 0, 4, 3))
    frame = (np.ones((6, 8, 3), "u1"), "RGB8_SRGB")
    assert pre.input_size == (8, 6)
    assert pre.plan_cues(8, 6, format=PixelFormat.RGB8_SRGB).operation == "analyze_cues"
    model = PyCueModel("precomputed", lambda rgb: pre, kind=kind, scale=scale)
    assert model.name == "precomputed" and model.name in repr(model)
    result = analyze_cues(model, frame)
    assert len(result.cues()) == 1 and "CueEvaluation" in repr(result)
    cue = result.cue_by_key("custom")
    assert cue.kind == kind and cue.key == "custom" and cue.scale == scale
    assert kind in repr(cue)
    r, pixel_region = result.regions()
    assert r.kind == region and r.bbox == (0, 0, 0.75, 0.75) and r.confidence == 0.75
    assert pixel_region.core_bbox == (0, 0, 0.5, 0.5)
    assert region in repr(r)
    assert result.cue("custom").key == cue.key
    assert result.cue("unknown") is None
    grid_model = PyCueModel("grid", lambda rgb: (cue.to_numpy(), [r]))
    grid = analyze_cues(grid_model, frame)
    np.testing.assert_array_equal(grid.cue("saliency").to_numpy(), cue.to_numpy())
    assert grid.regions()[0].bbox == r.bbox


@pytest.mark.parametrize("result,message", [
    ((None, None), "None score"), ("wrong", "callable must return"),
    ((1.0, np.zeros((0, 3))), "non-zero|empty"), ((1.0, np.zeros((3, 2, 1))), "2D"),
])
def test_bad_metric_output(result, message):
    reference = (np.zeros((4, 6, 3), "u1"), "RGB8_SRGB")
    with pytest.raises(ValueError, match=message):
        score(PyMetric("bad", lambda a, b: result), reference, reference)
    with pytest.raises(ValueError, match="callable must return"):
        analyze_cues(PyCueModel("bad", lambda x: object()), reference)


@pytest.mark.parametrize("name", [
    "BGR8_SRGB", "BGRA8_SRGB", "GRAYA8_SRGB", "GRAY16_SRGB", "GRAYF32_LINEAR",
    "RGB16_DISPLAY_P3", "RGBA16_DISPLAY_P3", "RGB16_BT2100_HLG_1000",
    "RGB16_BT2100_HLG_SCENE", "RGBF32_SRGB", "RGBAF32_SRGB", "RGBAF32_LINEAR",
])
def test_passthrough_callback_receives_original_sample_layout(name):
    fmt = PixelFormat.from_name(name)
    dtype = {"u8": "u1", "u16": "u2", "f32": "f4"}[fmt.sample_type]
    shape = (4, 10, fmt.channels) if fmt.channels > 1 else (4, 10)
    pixels = np.arange(np.prod(shape), dtype=dtype).reshape(shape)[:, ::-2]

    def evaluate(ref, cand):
        np.testing.assert_array_equal(ref, pixels)
        np.testing.assert_array_equal(ref, cand)
        assert ref.dtype == pixels.dtype
        return 0.0

    metric = PyMetric("passthrough", evaluate)
    assert metric.input_format == "passthrough"
    assert score(metric, (pixels, fmt), (pixels, name)).primary_score().value == 0


def test_strided_planar_and_pillow_source():
    data = np.linspace(0, 1, 3 * 6 * 8, dtype=np.float32).reshape(3, 6, 8)[:, ::-2, ::2]
    source = Frame.from_numpy(data, format="RGBF32_LINEAR", planar=True)

    def planar(ref, cand):
        assert not np.shares_memory(ref, data)
        np.testing.assert_array_equal(ref, data)
        np.testing.assert_array_equal(cand, data)
        return 0.0

    assert score(PyMetric("planar", planar), source, (data, source.format)).primary_score().value == 0
    for arr in (
        np.arange(24, dtype=np.uint8).reshape(4, 6),
        np.arange(24, dtype=np.uint16).reshape(4, 6) * 512,
        np.zeros((4, 6, 4), dtype=np.uint8),
    ):
        image = Image.fromarray(arr)
        image.info["icc_profile"] = b""
        metric = PyMetric("pillow", lambda r, c: float(np.any(r != c)))
        assert score(metric, image, Frame.from_pil(image)).primary_score().value == 0


def test_icc_inputs_preserve_samples_until_explicit_conversion():
    original = np.full((4, 6, 3), (52, 128, 93), dtype=np.uint8)
    icc = zenpixels.builtin_icc_profile("display_p3")
    tagged = PixelFormat.RGB8_SRGB.with_icc(icc)
    frame = Frame.from_numpy(original, format=tagged)
    image = Image.fromarray(original)
    image.info["icc_profile"] = icc
    def evaluate(ref, cand):
        np.testing.assert_array_equal(ref, original)
        np.testing.assert_array_equal(ref, cand)
        return 0.0

    metric = PyMetric("pixels", evaluate)
    assert score(metric, frame, (original, tagged)).primary_score().value == 0
    assert score(metric, frame, image).primary_score().value == 0
    linear = PyMetric("linear", evaluate, input_format="linear_bt709")
    with pytest.raises(ValueError, match="configured CmsBackend"):
        score(linear, frame, image)


def test_bad_frame_admission():
    a = np.zeros((4, 6, 3), "u1")
    valid = (a, "RGB8_SRGB")
    meta = Frame.from_numpy(a, format=valid[1]).__zenpixels_meta__()
    for overrides, message in (
        ({"orientation": 9}, "EXIF orientation"),
        ({"is_planar": True}, "3-channel f32"),
        ({"is_planar": True, "format_name": "RGBF32_LINEAR"}, "float32 array"),
        ({"is_planar": True, "format_name": "RGBF32_LINEAR", "array": a.astype("f4")}, "requires shape"),
        ({"is_planar": True, "format_name": "RGBF32_LINEAR", "array": np.zeros((3, 0, 2), "f4")}, "non-zero"),
    ):
        image = SimpleNamespace(__zenpixels_meta__=lambda: dict(meta, **overrides))
        with pytest.raises(ValueError, match=message):
            score(Mse(), image, valid)
    for image, message in (
        ((a.astype("f4"), "RGB8_SRGB"), "dtype"),
        ((a[:0], "RGB8_SRGB"), "non-zero"),
        ((a[..., :2], "RGB8_SRGB"), "array shape"),
        ((a, "invalid"), "format"),
        (Image.new("P", (6, 4)), "unsupported PIL"),
        (Image.new("CMYK", (6, 4)), "without icc_profile"),
    ):
        with pytest.raises(ValueError, match=message):
            score(Mse(), image, valid)
    for value in ((a, object()), (a.tolist(), valid[1])):
        with pytest.raises(TypeError):
            score(Mse(), value, valid)


def test_metric_callback_without_inspectable_signature():
    a = (np.zeros((4, 6, 3), "u1"), "RGB8_SRGB")

    class Scalar:
        def item(self):
            return 0.25

    # Python cannot inspect some extension callables. Exercise the keyword,
    # positional diagnostics and two-argument fallbacks with the same score.
    def kwargs(r, c, **flags):
        assert flags == {"want_map": False, "want_score": True, "map_keys": None}
        return Scalar()

    def positional(r, c, diagnostics, /):
        assert diagnostics is False
        return Scalar()

    def two(r, c):
        return Scalar()

    for callback in (kwargs, positional, two):
        callback.__signature__ = "opaque signature"
        assert score(PyMetric("opaque", callback), a, a).primary_score().value == 0.25

    def broken(*args, **kwargs):
        raise RuntimeError("evaluation failed")

    broken.__signature__ = "opaque signature"
    with pytest.raises(ValueError, match="evaluation failed"):
        score(PyMetric("bad_eval", broken), a, a, max_threads=2)
    with pytest.raises(ValueError, match="evaluation failed"):
        prepare_reference(PyMetric("bad_prep", two, prepare_fn=broken), a)


def test_resource_plans_and_invalid_cue_specs():
    metric = PyMetric("scalar", lambda a, b: 0)
    frame = (np.zeros((4, 6, 3), "u1"), "RGB8_SRGB")
    for func in (plan_prepare, plan_score):
        plan = func(metric, 6, 4, map_key="diffmap", max_threads=2, concurrency=2)
        assert plan.wall_ms is None and plan.retained_host_bytes is None
        with pytest.raises(ValueError):
            func(metric, 0, 4, native_map=True)
    with pytest.raises(ValueError, match="name"):
        PyMetric("", lambda a, b: 0)
    with pytest.raises(ValueError, match="name"):
        PyCueModel("", lambda a: a)
    with pytest.raises(ValueError, match="cue scale"):
        PyCueModel("bad_scale", lambda a: a, scale="invalid")
    with pytest.raises(ValueError):
        PrecomputedCues(0, 4)
    with pytest.raises(ValueError, match="coord_space"):
        PrecomputedCues(6, 4).with_region("face", (0, 0, 1, 1), 1, coord_space="invalid")
    with pytest.raises(ValueError, match="region kind"):
        PrecomputedCues(6, 4).with_region("invalid", (0, 0, 1, 1), 1)
    with pytest.raises(ValueError, match="callable must return"):
        analyze_cues(PyCueModel("bad_output", lambda rgb: ()), frame)
