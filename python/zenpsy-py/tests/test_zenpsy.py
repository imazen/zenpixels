import math
import numpy as np
import pytest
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
    assert pmap.key == "tiny_conv_l2.map"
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

