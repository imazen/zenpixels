# zenpixels for Python

Use a `Frame` to carry sample layout, color space, ICC profile, and EXIF
orientation across NumPy, PyTorch, and Pillow. Convert pixels explicitly
before passing them to an encoder or a model.

## Install from a checkout

From the repository root, in an active Python 3.9+ virtual environment with
Rust 1.89 or newer:

```sh
python -m pip install ./python/zenpixels-py ./python/zenpsy-py
```

Install `pillow` and `torch` when using their adapters. NumPy is installed
with the package. For development or to build a distributable wheel:

```sh
python -m pip install maturin
cd python/zenpixels-py
maturin develop --release
maturin build --release
```

## Import and convert

```python
from PIL import Image
from zenpixels import Frame, PixelFormat

with Image.open("photo.png") as image:
    source = Frame.from_pil(image).apply_orientation()

rgb = source.convert_to(
    PixelFormat.RGB8_SRGB, policy="codec_fit", alpha_matte=(0.0, 0.0, 0.0)
)
rgb.crop(0, 0, min(128, rgb.width), min(128, rgb.height)).to_pil().save("crop.png")
```

Pillow inputs in `L`, `RGB`, `RGBA`, and `I;16` preserve their ICC data
when present. RGB without a profile uses sRGB. CMYK requires an ICC profile.
The converter uses Little CMS via the Rust `lcms` backend for ICC transforms.
A matte is specified in linear BT.709, even when the output is encoded sRGB.
Bake orientation before display-coordinate cropping. Frame conversion does
not bake pending orientation.

Use `Frame.from_numpy(array, format=...)` for packed `H × W × C` arrays or
`H × W` grayscale. Use `planar=True` for `3 × H × W` RGB float32.
Non-contiguous and negative-stride NumPy views are copied in image order.
`Frame.from_torch(tensor, format=...)` detaches, moves to CPU, and imports
the pixels. It infers CHW for three-plane float32 tensors. Pass
`planar=False` for a packed float32 tensor with height 3.
`to_numpy()` exports a new array, and `to_torch()` wraps that CPU array.

Use `PixelFormat.RGB8_SRGB.with_icc(profile_bytes)` for an RGB array whose
profile is known. `builtin_icc_profile("display_p3")` supplies a standard
profile. Use `policy="working_linear"` with `RGBF32_LINEAR` for linear
BT.709 working data. The default `lossless` policy refuses conversions
that would sacrifice precision. Choose `codec_fit` when quantizing for an
encoder.

Run the [NumPy, PyTorch, and Pillow example](examples/numpy_torch_pillow_cms.py)
and the [alpha and orientation example](examples/alpha_matte_and_orientation.py):

```sh
python python/zenpixels-py/examples/numpy_torch_pillow_cms.py
python python/zenpixels-py/examples/alpha_matte_and_orientation.py
```
