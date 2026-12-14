"""Move tagged pixels from Pillow through a linear PyTorch tensor and back."""

import numpy as np
import torch
from PIL import Image

from zenpixels import Frame, PixelFormat, builtin_icc_profile


def main():
    rgb = np.full((12, 16, 3), (92, 162, 130), dtype=np.uint8)
    image = Image.fromarray(rgb[:, ::-1])
    image.info["icc_profile"] = builtin_icc_profile("display_p3")
    original = Frame.from_pil(image)
    linear = original.convert_to(PixelFormat.RGBF32_LINEAR, policy="working_linear", planar=True)
    tensor = linear.to_torch()
    assert tensor.dtype == torch.float32 and tensor.shape == (3, 12, 16)

    crop = Frame.from_torch(tensor[:, ::2, 2:10], format=linear.format)
    result = crop.convert_to(PixelFormat.RGB8_SRGB, policy="codec_fit")
    output = result.to_pil()
    assert output.size == (8, 6)
    print(f"{original.format} → {linear.format} → {result.format}, {output.size}")


if __name__ == "__main__":
    main()
