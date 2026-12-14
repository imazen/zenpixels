# zenpsy for Python

Score a reference and candidate with Rust image metrics, or run your own
Python or PyTorch metrics and cue models through the same checked evaluator.

## Install from a checkout

From the repository root, in an active Python 3.9+ virtual environment with
Rust 1.89 or newer:

```sh
python -m pip install ./python/zenpixels-py ./python/zenpsy-py
```

PyTorch and Pillow are optional. Install both for all examples and tests.
For development or to build a wheel:

```sh
python -m pip install maturin
cd python/zenpsy-py
maturin develop --release
maturin build --release
```

## Rust metrics from Python

```python
from zenpsy import Mse, prepare_reference, score

# reference and candidate are zenpixels.Frame objects with baked orientation.
metric = Mse()
loss = score(metric, reference, candidate).primary_score().value
prepared = prepare_reference(metric, reference)
evaluation = prepared.score(candidate, native_map=True)
region_loss = evaluation.primary_map().mean_rect_density(0, 0, 8, 8)
```

You can also pass Pillow images or `(array_or_tensor, pixel_format)`
pairs. `MeanAbsDiff()` exposes a density map and `Mse()` an additive-share
map. `mean_rect_density` normalizes these maps for regional comparisons.
`Psnr()` returns a score in dB without a spatial map. Scores alone are the
default.

A `PreparedReference` reuses reference work across candidates.
`prepare_patch_session(candidate)` creates a `PatchSession` for built-in
metrics. Use `probe_patch(x, y, patch)` to score a proposed edit and
`apply_patch(x, y, patch)` to commit it. `plan_prepare` and `plan_score`
return a `ResourcePlan` with memory estimates for sizing concurrent work.
See the [patch and planning example](examples/patch_session_and_resource_plan.py).

## Python metrics and cues in the Rust evaluator

`PyMetric(name, evaluate_fn, prepare_fn=...)` accepts a callable or a
`torch.nn.Module`. `prepare_fn(reference)` optionally returns reusable
state. The evaluator passes that state, or the original reference array,
as the first argument to `evaluate_fn(state, candidate)`.

- `input_format="linear_bt709"` requests packed linear RGB float32.
- `input_format="srgb8"` requests packed nonlinear sRGB uint8.
- `input_format="passthrough"` preserves the input encoding and layout.
  Omitting the argument also selects passthrough.

Convert ICC-tagged and CMYK inputs with `zenpixels.Frame.convert_to()` before
requesting a normalized callback format.

Return a scalar for score-only evaluation. Return `(scalar, map)` or
`(scalar, {key: map, ...})` for spatial outputs. The Rust
`MapRequest::NamedSet` is exposed as `map_keys=["diffmap", ...]`.
Callables can accept `want_score` and `map_keys` keyword arguments.
With `skip_scores=True`, a callable can return `None` as its scalar and
compute only the requested maps.

Use `analyze_cues(PyCueModel(name, callable), reference)` to run a model
that produces a saliency grid. Use `PrecomputedCues(width, height)` with
`with_cue` and `with_region` to reuse precomputed grids and regions.
A `CueView` can weight a metric map with
`MapView.cue_weighted_mean_rect_density`. The
[PyTorch example](examples/pytorch_iqa_and_saliency.py) shows both paths.

```sh
python python/zenpsy-py/examples/pytorch_iqa_and_saliency.py
python python/zenpsy-py/examples/patch_session_and_resource_plan.py
```

## Run coverage

From the checkout's `python` directory, after building both extensions:

```sh
pytest zenpixels-py/tests zenpsy-py/tests \
  --cov=zenpixels --cov=zenpsy --cov-branch --cov-report=term-missing --cov-fail-under=100
```

For native coverage, use a clean Cargo target directory. In each package
directory, load the instrumentation environment and build the extension:

```sh
source <(cargo llvm-cov show-env --sh)
maturin develop --release
pytest tests
cargo llvm-cov report --release --show-missing-lines
```
