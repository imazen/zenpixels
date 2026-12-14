"""Bake EXIF rotation and composite transparent pixels in linear light."""

import numpy as np
from PIL import Image

from zenpixels import Frame, PixelFormat


def main():
    rgba = np.full((4, 6, 4), (255, 255, 255, 128), dtype=np.uint8)
    rgba[0, 0, 3] = 0
    image = Image.fromarray(rgba)
    image.getexif()[274] = 6
    frame = Frame.from_pil(image).apply_orientation()
    rgb = frame.convert_to(
        PixelFormat.RGBF32_LINEAR, policy="working_linear", alpha_matte=(0.0, 0.0, 0.0)
    )

    assert (rgb.width, rgb.height, rgb.orientation) == (4, 6, 1)
    np.testing.assert_array_equal(rgb.to_numpy()[0, -1], 0.0)
    np.testing.assert_allclose(rgb.to_numpy()[1, 0], 128 / 255, atol=1e-6)
    print(f"Baked {rgb.width}×{rgb.height} image on a black matte")


if __name__ == "__main__":
    main()
