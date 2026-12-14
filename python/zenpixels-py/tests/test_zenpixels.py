import numpy as np
import pytest
import torch
from PIL import Image

import zenpixels
from zenpixels import Frame, PixelFormat, builtin_icc_profile


def test_pixel_format_presets_and_properties():
    presets = [
        (PixelFormat.RGB8_SRGB, "RGB8_SRGB", 3, "u8", False, "bt709", "srgb"),
        (PixelFormat.RGBA8_SRGB, "RGBA8_SRGB", 4, "u8", True, "bt709", "srgb"),
        (PixelFormat.GRAY8_SRGB, "GRAY8_SRGB", 1, "u8", False, None, "srgb"),
        (PixelFormat.RGB16_SRGB, "RGB16_SRGB", 3, "u16", False, "bt709", "srgb"),
        (PixelFormat.RGBA16_SRGB, "RGBA16_SRGB", 4, "u16", True, "bt709", "srgb"),
        (PixelFormat.RGB8_DISPLAY_P3, "RGB8_DISPLAY_P3", 3, "u8", False, "display_p3", "srgb"),
        (PixelFormat.RGBA8_DISPLAY_P3, "RGBA8_DISPLAY_P3", 4, "u8", True, "display_p3", "srgb"),
        (PixelFormat.RGB16_BT2100_PQ, "RGB16_BT2100_PQ", 3, "u16", False, "bt2020", "pq"),
        (PixelFormat.RGBF32_LINEAR, "RGBF32_LINEAR", 3, "f32", False, "bt709", "linear"),
        (PixelFormat.RGBAF32_LINEAR, "RGBAF32_LINEAR", 4, "f32", True, "bt709", "linear"),
        (PixelFormat.RGBF32_SRGB, "RGBF32_SRGB", 3, "f32", False, "bt709", "srgb"),
        (PixelFormat.RGBAF32_SRGB, "RGBAF32_SRGB", 4, "f32", True, "bt709", "srgb"),
    ]
    for fmt, name, ch, st, alpha, primaries, transfer in presets:
        assert fmt.name == name
        assert fmt.channels == ch
        assert fmt.sample_type == st
        assert fmt.has_alpha is alpha
        assert fmt.icc_profile is None
        assert fmt.primaries == primaries
        assert fmt.transfer == transfer
        assert PixelFormat.from_name(name) == fmt
        assert PixelFormat.from_name(name.lower()) == fmt

    p3_icc = builtin_icc_profile("display_p3")
    icc_fmt = PixelFormat.RGB8_SRGB.with_icc(p3_icc)
    assert icc_fmt.icc_profile == p3_icc
    assert icc_fmt.channels == 3
    assert icc_fmt.sample_type == "u8"

    premul = PixelFormat.RGBA8_SRGB.with_alpha_mode("premultiplied")
    assert premul.has_alpha is True
    assert premul != PixelFormat.RGBA8_SRGB


def test_numpy_packed_strided_and_planar_roundtrips():
    # Grayscale (H, W) u8
    gray = np.arange(24, dtype=np.uint8).reshape(4, 6)
    f_gray = Frame.from_numpy(gray, format=PixelFormat.GRAY8_SRGB)
    assert (f_gray.width, f_gray.height) == (6, 4)
    assert not f_gray.is_planar
    assert np.array_equal(f_gray.to_numpy(), gray)

    # Packed RGB16 (H, W, 3) u16
    rgb16 = (np.arange(4 * 5 * 3, dtype=np.uint16).reshape(4, 5, 3)) * 500
    f_rgb16 = Frame.from_numpy(rgb16, format="RGB16_SRGB")
    assert np.array_equal(f_rgb16.to_numpy(), rgb16)

    # Strided / sliced NumPy view (non-contiguous + negative stride)
    big = np.arange(12 * 15 * 3, dtype=np.uint8).reshape(12, 15, 3) % 251
    sliced = big[1:11:2, 12:0:-3, :]
    assert not sliced.flags["C_CONTIGUOUS"]
    f_slice = Frame.from_numpy(sliced, format=PixelFormat.RGB8_SRGB)
    assert (f_slice.width, f_slice.height) == (sliced.shape[1], sliced.shape[0])
    assert np.array_equal(f_slice.to_numpy(), sliced)

    # Native (3, H, W) float32 planar without transposing to HWC
    planar_arr = np.linspace(0.0, 1.0, 3 * 8 * 10, dtype=np.float32).reshape(3, 8, 10)
    f_planar = Frame.from_numpy(planar_arr, format=PixelFormat.RGBF32_LINEAR, planar=True)
    assert f_planar.is_planar is True
    assert (f_planar.width, f_planar.height) == (10, 8)
    out_planar = f_planar.to_numpy()
    assert out_planar.shape == (3, 8, 10)
    assert out_planar.dtype == np.float32
    assert np.array_equal(out_planar, planar_arr)

    # Strided planar view
    planar_slice = planar_arr[:, ::2, ::-2]
    f_pslice = Frame.from_numpy(planar_slice, format=PixelFormat.RGBF32_LINEAR, planar=True)
    assert np.array_equal(f_pslice.to_numpy(), planar_slice)


def test_refuses_untagged_and_mismatched_arrays():
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(TypeError):
        Frame.from_numpy(arr)  # format is required keyword-only
    with pytest.raises(ValueError):
        Frame.from_numpy(arr, format=PixelFormat.RGBF32_LINEAR)  # dtype mismatch
    with pytest.raises(ValueError):
        Frame.from_numpy(arr, format=PixelFormat.RGBA8_SRGB)  # channel mismatch

    t = torch.zeros((3, 8, 8), dtype=torch.float32)
    with pytest.raises(TypeError):
        Frame.from_torch(t)  # format is required keyword-only


def test_pytorch_cpu_packed_and_planar_roundtrips():
    # Packed (H, W, 3) uint8 tensor
    t_hwc = torch.randint(0, 256, (12, 16, 3), dtype=torch.uint8)
    f_hwc = Frame.from_torch(t_hwc, format=PixelFormat.RGB8_SRGB)
    assert not f_hwc.is_planar
    t_back = f_hwc.to_torch()
    assert isinstance(t_back, torch.Tensor)
    assert t_back.dtype == torch.uint8
    assert tuple(t_back.shape) == (12, 16, 3)
    assert torch.equal(t_back, t_hwc)

    # Planar (3, H, W) float32 tensor — auto-detected planar=True!
    t_chw = torch.rand((3, 10, 14), dtype=torch.float32)
    f_chw = Frame.from_torch(t_chw, format=PixelFormat.RGBF32_LINEAR)
    assert f_chw.is_planar is True
    assert (f_chw.width, f_chw.height) == (14, 10)
    t_chw_back = f_chw.to_torch()
    assert tuple(t_chw_back.shape) == (3, 10, 14)
    assert t_chw_back.dtype == torch.float32
    assert torch.equal(t_chw_back, t_chw)


def test_pillow_modes_icc_exif_and_cmyk_refusal():
    p3_icc = builtin_icc_profile("display_p3")

    # RGB + ICC + EXIF orientation tag 274
    rgb = (np.arange(6 * 10 * 3) % 256).astype(np.uint8).reshape(6, 10, 3)
    pil_rgb = Image.fromarray(rgb, mode="RGB")
    pil_rgb.info["icc_profile"] = p3_icc
    exif = pil_rgb.getexif()
    exif[274] = 6  # Rotate90 CW
    pil_rgb.info["exif"] = exif.tobytes()

    f = Frame.from_pil(pil_rgb)
    assert (f.width, f.height) == (10, 6)
    assert f.icc_profile == p3_icc
    assert f.orientation == 6

    pil_round = f.to_pil()
    assert pil_round.mode == "RGB"
    assert pil_round.info.get("icc_profile") == p3_icc
    assert pil_round.getexif().get(274) == 6
    assert np.array_equal(np.asarray(pil_round), rgb)

    # Physically apply orientation -> swaps 10x6 -> 6x10 and resets orientation to 1
    f_baked = f.apply_orientation()
    assert (f_baked.width, f_baked.height) == (6, 10)
    assert f_baked.orientation == 1
    assert np.array_equal(f_baked.to_numpy(), np.rot90(rgb, k=-1))

    # RGBA, L, and I;16 roundtrips
    rgba = np.full((4, 5, 4), 180, dtype=np.uint8)
    f_rgba = Frame.from_pil(Image.fromarray(rgba, mode="RGBA"))
    assert f_rgba.format == PixelFormat.RGBA8_SRGB
    assert np.array_equal(np.asarray(f_rgba.to_pil()), rgba)

    gray8 = np.arange(20, dtype=np.uint8).reshape(4, 5)
    f_l = Frame.from_pil(Image.fromarray(gray8, mode="L"))
    assert f_l.format == PixelFormat.GRAY8_SRGB
    assert np.array_equal(np.asarray(f_l.to_pil()), gray8)

    gray16 = (np.arange(20, dtype=np.uint16).reshape(4, 5)) * 2000
    f_i16 = Frame.from_pil(Image.fromarray(gray16))
    assert f_i16.format.sample_type == "u16"
    assert f_i16.format.channels == 1
    assert np.array_equal(np.asarray(f_i16.to_pil()), gray16)

    # CMYK without ICC MUST be refused!
    cmyk = Image.fromarray(np.zeros((4, 4, 4), dtype=np.uint8), mode="CMYK")
    with pytest.raises(ValueError, match="CMYK"):
        Frame.from_pil(cmyk)


def test_lcms_display_p3_conversion_alpha_matte_planar_interop_and_crop():
    p3_icc = builtin_icc_profile("display_p3")

    # Pure Display P3 green [0, 255, 0] is outside sRGB gamut -> negative linear R in BT.709!
    p3_green = np.zeros((4, 4, 3), dtype=np.uint8)
    p3_green[:, :, 1] = 255
    p3_fmt = PixelFormat.RGB8_SRGB.with_icc(p3_icc)
    f_p3 = Frame.from_numpy(p3_green, format=p3_fmt)

    f_lin = f_p3.convert_to(PixelFormat.RGBF32_LINEAR, policy="working_linear")
    lin_arr = f_lin.to_numpy()
    assert lin_arr.dtype == np.float32
    assert lin_arr[0, 0, 0] < -0.05  # Wide-gamut P3 green has negative BT.709 red!
    assert lin_arr[0, 0, 1] > 0.95

    # Black-matte RGBA compositing: linear white with alpha=0.5 over (0, 0, 0) -> ~0.5 linear!
    rgba_lin = np.zeros((4, 4, 4), dtype=np.float32)
    rgba_lin[:, :, 0:3] = 1.0
    rgba_lin[:, :, 3] = 0.5
    f_rgba = Frame.from_numpy(rgba_lin, format=PixelFormat.RGBAF32_LINEAR)
    f_composited = f_rgba.convert_to(
        PixelFormat.RGBF32_LINEAR,
        policy="working_linear",
        alpha_matte=(0.0, 0.0, 0.0),
    )
    comp_arr = f_composited.to_numpy()
    assert comp_arr.shape == (4, 4, 3)
    assert np.allclose(comp_arr, 0.5, atol=1e-4)

    # Also test Display-P3 ICC RGBA16 -> linear BT.709 RGBF32 with black matte
    p3_rgba16 = np.zeros((4, 4, 4), dtype=np.uint16)
    p3_rgba16[:, :, 1] = 65535
    p3_rgba16[:, :, 3] = 32768
    f_p3_rgba = Frame.from_numpy(p3_rgba16, format=PixelFormat.RGBA16_SRGB.with_icc(p3_icc))
    f_p3_flat = f_p3_rgba.convert_to(
        PixelFormat.RGBF32_LINEAR,
        policy="working_linear",
        alpha_matte=(0.0, 0.0, 0.0),
    )
    flat_arr = f_p3_flat.to_numpy()
    assert flat_arr.shape == (4, 4, 3)
    assert flat_arr[0, 0, 1] > 0.45 and flat_arr[0, 0, 1] < 0.60

    # Lossless policy forbids precision loss (RGB16 -> RGB8)
    rgb16 = np.full((4, 4, 3), 32768, dtype=np.uint16)
    f16 = Frame.from_numpy(rgb16, format=PixelFormat.RGB16_SRGB)
    with pytest.raises(ValueError):
        f16.convert_to(PixelFormat.RGB8_SRGB, policy="lossless")
    f8 = f16.convert_to(PixelFormat.RGB8_SRGB, policy="permissive")
    assert f8.format == PixelFormat.RGB8_SRGB
    assert abs(int(f8.to_numpy()[0, 0, 0]) - 128) <= 1

    # Packed <-> Planar conversion
    f_to_planar = f_lin.convert_to(PixelFormat.RGBF32_LINEAR, policy="lossless", planar=True)
    assert f_to_planar.is_planar is True
    assert f_to_planar.to_numpy().shape == (3, 4, 4)
    assert np.allclose(np.transpose(f_to_planar.to_numpy(), (1, 2, 0)), lin_arr, atol=1e-6)

    f_back_packed = f_to_planar.convert_to(PixelFormat.RGBF32_LINEAR, policy="lossless", planar=False)
    assert f_back_packed.is_planar is False
    assert np.allclose(f_back_packed.to_numpy(), lin_arr, atol=1e-6)

    # Crop on packed & planar
    grad = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
    f_grad = Frame.from_numpy(grad, format=PixelFormat.RGB8_SRGB)
    f_crop = f_grad.crop(2, 3, 5, 4)
    assert (f_crop.width, f_crop.height) == (5, 4)
    assert np.array_equal(f_crop.to_numpy(), grad[3:7, 2:7, :])

    p_grad = np.arange(3 * 8 * 10, dtype=np.float32).reshape(3, 8, 10)
    f_pgrad = Frame.from_numpy(p_grad, format=PixelFormat.RGBF32_LINEAR, planar=True)
    f_pcrop = f_pgrad.crop(2, 3, 5, 4)
    assert f_pcrop.is_planar is True
    assert np.array_equal(f_pcrop.to_numpy(), p_grad[:, 3:7, 2:7])

    # Cross-wheel metadata protocol
    meta = f_p3.with_orientation(3).__zenpixels_meta__()
    assert meta["width"] == 4
    assert meta["height"] == 4
    assert meta["is_planar"] is False
    assert meta["sample_type"] == "u8"
    assert meta["channels"] == 3
    assert meta["icc_profile"] == p3_icc
    assert meta["orientation"] == 3
    assert np.array_equal(meta["array"], p3_green)


def test_planar_orientation_baking():
    planar_arr = np.arange(3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6)
    f = Frame.from_numpy(planar_arr, format=PixelFormat.RGBF32_LINEAR, planar=True, orientation=6)
    assert f.is_planar is True
    assert (f.width, f.height) == (6, 4)
    assert f.orientation == 6
    baked = f.apply_orientation()
    assert baked.is_planar is True
    assert (baked.width, baked.height) == (4, 6)
    assert baked.orientation == 1
    expected = np.stack([np.rot90(planar_arr[c], k=-1) for c in range(3)], axis=0)
    assert np.array_equal(baked.to_numpy(), expected)

