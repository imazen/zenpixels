"""Estimate memory and score a local edit before committing it."""

from math import isclose

import numpy as np

from zenpixels import Frame, PixelFormat
from zenpsy import Mse, plan_prepare, plan_score, prepare_reference


def main():
    fmt = PixelFormat.RGB8_SRGB
    reference = Frame.from_numpy(np.full((32, 48, 3), 120, dtype=np.uint8), format=fmt)
    candidate = Frame.from_numpy(np.full((32, 48, 3), 130, dtype=np.uint8), format=fmt)
    metric = Mse()
    plan = plan_prepare(metric, reference.width, reference.height, format=fmt)
    scoring = plan_score(metric, reference.width, reference.height, format=fmt)
    print(f"Reference cache {plan.retained_host_bytes} bytes")
    print(f"Two scoring lanes {scoring.total_host_bytes_for_concurrency(2)} bytes")

    prepared = prepare_reference(metric, reference)
    session = prepared.prepare_patch_session(candidate)
    patch = reference.crop(8, 8, 16, 16)
    before = session.current().primary_score().value
    probed = session.probe_patch(8, 8, patch).primary_score().value
    assert probed < before and session.current().primary_score().value == before
    assert isclose(session.apply_patch(8, 8, patch).primary_score().value, probed, rel_tol=1e-12)
    print(f"MSE {before:.6f} → {probed:.6f}")


if __name__ == "__main__":
    main()
