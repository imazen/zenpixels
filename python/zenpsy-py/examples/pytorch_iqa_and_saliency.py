"""Score with a prepared Torch metric and request a saliency-weighted map."""

import numpy as np
import torch

from zenpixels import Frame, PixelFormat
from zenpsy import PyCueModel, PyMetric, analyze_cues, prepare_reference


class ColorError(torch.nn.Module):
    @staticmethod
    def prepare(reference):
        return torch.from_numpy(reference)

    def forward(self, reference, candidate, *, want_score=True, map_keys=None):
        error = (reference - torch.from_numpy(candidate)).square().mean(dim=2)
        value = error.mean() if want_score else None
        if map_keys is None:
            return value
        maps = {"diffmap": error, "green_error": (reference - torch.from_numpy(candidate))[:, :, 1].abs()}
        return value, {key: maps[key] for key in map_keys}


def main():
    original = np.full((24, 32, 3), 128, dtype=np.uint8)
    modified = original.copy()
    modified[8:16, :, 1] = 168
    reference = Frame.from_numpy(original, format=PixelFormat.RGB8_SRGB)
    candidate = Frame.from_numpy(modified, format=reference.format)
    model = ColorError()
    metric = PyMetric(
        "color_error", model, prepare_fn=model.prepare, scale="linear_energy",
        input_format="linear_bt709",
    )
    prepared = prepare_reference(metric, reference)
    loss = prepared.score(candidate).primary_score().value
    maps = prepared.score(candidate, map_keys=["diffmap", "green_error"], skip_scores=True)
    cue = PyCueModel("green_salience", lambda rgb: torch.from_numpy(rgb[:, :, 1].copy()).float() / 255)
    saliency = analyze_cues(cue, reference).cue("saliency")
    weighted = maps.map("diffmap").cue_weighted_mean_rect_density(saliency, 0, 0, 32, 24, 1.0)
    assert maps.primary_score() is None and 0 < weighted < loss
    print(f"Color error {loss:.6f}, saliency-weighted {weighted:.6f}")


if __name__ == "__main__":
    main()
