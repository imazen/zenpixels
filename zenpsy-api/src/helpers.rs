//! Optional utilities for **metric implementers** (enabled via the
//! `implementer-helpers` Cargo feature).
//!
//! Provides ready-made RGB input validation ([`validate_rgb`], [`extract_rgb`]),
//! map-request validation ([`validate_map_request`]), and checked owned output
//! containers ([`Assessment`], [`MapData`]) so metric crates don't have to
//! re-implement boilerplate admission and result validation.
use crate::metric::admit;
use crate::zenpixels::{ColorSpace, PlaneBuf, PlaneFormat, PlaneRole, SampleType, formats};
use crate::*;
use alloc::vec::Vec;

// helper:input
/// Validated borrowed interpretation. Packing additionally validates active numeric samples.
#[non_exhaustive]
pub enum RgbInput<'v, 'p> {
    /// Encoded sRGB RGB8 rows, retaining the original pitch.
    Srgb(&'v zenpixels::PixelView<'p>),
    /// Linear-sRGB RGBF32 packed rows.
    LinearPacked(&'v zenpixels::PixelView<'p>),
    /// Full-resolution F32 R/G/B planes with independent pitches.
    LinearPlanar(&'v zenpixels::PlanarView<'p>),
}
/// Explicitly packed owned input, without inconsistent optional representations.
#[non_exhaustive]
pub enum RgbData {
    /// Encoded RGB8 samples, without row padding.
    Srgb(Vec<u8>),
    /// Interleaved linear F32 RGB samples, without row padding.
    Linear(Vec<f32>),
}
/// Owned packed RGB handoff with source pixel dimensions.
#[non_exhaustive]
pub struct ExtractedRgb {
    /// Source width in pixels.
    pub w: usize,
    /// Source height in pixels.
    pub h: usize,
    /// Sole owned sample representation.
    pub data: RgbData,
}
/// Preserve the originating kind, detail and trace while adding adapter context.
#[track_caller]
pub fn context(e: whereat::At<MetricError>, family: &'static str) -> whereat::At<MetricError> {
    e.map_error(|e| {
        if e.metric().is_some() {
            e
        } else {
            e.with_metric(family)
        }
    })
    .at()
}
/// Allocate empty storage with fallibly reserved capacity for `n` elements.
#[track_caller]
pub fn reserved<T>(n: usize) -> MetricResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    Ok(out)
}
/// Borrow admitted RGB interpretation without packing. Unsupported metadata and
/// pending orientation are refused. Numeric samples are checked during extraction.
pub fn validate_rgb<'v, 'p>(
    v: &'v FrameView<'p>,
    o: EvalOpts<'_>,
    minimum: (u32, u32),
) -> MetricResult<RgbInput<'v, 'p>> {
    admit(v, o)?;
    let (w, h) = v.size();
    if w < minimum.0 || h < minimum.1 {
        return fail(MetricError::new(ErrorKind::TooSmall));
    }
    match v {
        FrameView::Packed(p) if p.format() == &formats::RGB8_SRGB => Ok(RgbInput::Srgb(p)),
        FrameView::Packed(p) if p.format() == &formats::RGBF32_LINEAR => {
            Ok(RgbInput::LinearPacked(p))
        }
        FrameView::Planar(p)
            if p.color() == Some(&ColorSpace::LINEAR_SRGB)
                && p.planes().len() == 3
                && p.matrix_coefficients().is_none()
                && p.effective_range()
                    .is_none_or(|r| r == zenpixels::SignalRange::Full)
                && p.effective_alpha()
                    .is_none_or(|a| a == zenpixels::AlphaMode::None)
                && p.planes().iter().enumerate().all(|(i, v)| {
                    v.width() == w
                        && v.height() == h
                        && v.format()
                            == PlaneFormat::new(
                                [PlaneRole::R, PlaneRole::G, PlaneRole::B][i],
                                SampleType::F32,
                            )
                }) =>
        {
            Ok(RgbInput::LinearPlanar(p))
        }
        _ => fail(MetricError::new(ErrorKind::UnsupportedInput)),
    }
}
/// Explicitly pack admitted active rows, checking finite F32 samples, size
/// arithmetic and fallible allocation. The caller supplies its native minimum.
pub fn extract_rgb(
    v: &FrameView<'_>,
    o: EvalOpts<'_>,
    minimum: (u32, u32),
) -> MetricResult<ExtractedRgb> {
    let input = validate_rgb(v, o, minimum)?;
    let (w, h) = v.size();
    let n = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let data = match input {
        RgbInput::Srgb(p) => {
            let mut bytes = reserved(n)?;
            for y in 0..h {
                bytes.extend_from_slice(p.row(y));
            }
            RgbData::Srgb(bytes)
        }
        input => {
            let mut linear = reserved(n)?;
            match input {
                RgbInput::LinearPacked(p) => {
                    for y in 0..h {
                        for b in p.row(y).as_chunks::<4>().0 {
                            linear.push(f32::from_ne_bytes(*b));
                        }
                    }
                }
                RgbInput::LinearPlanar(p) => {
                    for y in 0..h {
                        for x in 0..w as usize {
                            for p in p.planes() {
                                let b = p.row(y);
                                let start = x * 4;
                                linear.push(f32::from_ne_bytes([
                                    b[start],
                                    b[start + 1],
                                    b[start + 2],
                                    b[start + 3],
                                ]));
                            }
                        }
                    }
                }
                _ => return fail(MetricError::new(ErrorKind::Internal)),
            }
            if linear.iter().any(|v| !v.is_finite()) {
                return fail(MetricError::new(ErrorKind::InvalidInput));
            }
            RgbData::Linear(linear)
        }
    };
    Ok(ExtractedRgb {
        w: w as usize,
        h: h as usize,
        data,
    })
}

// helper:map_request
/// The caller supplies exact available keys, including size-dependent component maps.
pub fn validate_map_request<'a>(
    o: EvalOpts<'_>,
    allowed: impl IntoIterator<Item = &'a str>,
) -> MetricResult<()> {
    match o.map_request() {
        MapRequest::None => Ok(()),
        req if req.is_invalid() => fail(MetricError::new(ErrorKind::InvalidConfig)),
        MapRequest::Native => {
            if allowed.into_iter().next().is_none() {
                return fail(MetricError::new(ErrorKind::NoMap));
            }
            Ok(())
        }
        MapRequest::Named(k) => {
            if !allowed.into_iter().any(|v| v == k) {
                return fail(MetricError::new(ErrorKind::NoMap));
            }
            Ok(())
        }
        MapRequest::NamedSet(keys) => {
            let allowed: Vec<&str> = allowed.into_iter().collect();
            if !keys.iter().all(|k| allowed.contains(k)) {
                return fail(MetricError::new(ErrorKind::NoMap));
            }
            Ok(())
        }
    }
}

// helper:assessment
/// Checked owned map storage. PlaneBuf adopts the native Vec without copying samples.
pub struct MapData {
    spec: ScoreSpec,
    plane: PlaneBuf,
    grid: MapGrid,
}
impl MapData {
    /// Adopt a native strided F32 map without copying samples, checking its
    /// descriptor, dimensions, stride and storage before it becomes observable.
    pub fn new(
        spec: ScoreSpec,
        values: Vec<f32>,
        size: (usize, usize),
        stride: usize,
        grid: MapGrid,
    ) -> MetricResult<Self> {
        if spec.key().is_empty() {
            return fail(MetricError::new(ErrorKind::InvalidConfig));
        }
        let w = u32::try_from(size.0)
            .map_err(|e| whereat::at(MetricError::from_detail(ErrorKind::InvalidConfig, e)))?;
        let h = u32::try_from(size.1)
            .map_err(|e| whereat::at(MetricError::from_detail(ErrorKind::InvalidConfig, e)))?;
        let plane = PlaneBuf::from_samples_strided(
            values,
            w,
            h,
            zenpixels::SampleStride(stride),
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e))?;
        Ok(Self { spec, plane, grid })
    }
    /// Borrow the validated map and its unchanged native placement.
    pub fn view(&self) -> MapView<'_> {
        MapView::new(&self.spec, self.plane.as_view(), self.grid)
    }
}
/// Checked owned native scalars/maps with private cardinality and geometry.
pub struct Assessment {
    scores: Vec<(ScoreSpec, f64)>,
    maps: Vec<MapData>,
}
impl Assessment {
    /// Check cardinality, keys, scalar validity and consistent native input grids.
    /// Descriptors supply explicit semantics; no perfect value is inferred.
    ///
    /// Outer score storage is reserved fallibly; static `ScoreSpec` descriptors
    /// clone without extra heap allocations, whereas runtime-owned `Cow::Owned`
    /// keys/units clone via `ScoreSpec::clone`.
    pub fn new(specs: &[ScoreSpec], values: Vec<f64>, maps: Vec<MapData>) -> MetricResult<Self> {
        if specs.len() != values.len() || specs.is_empty() {
            return fail(MetricError::new(ErrorKind::Internal).with_message("score cardinality"));
        }
        let mut scores = reserved(specs.len())?;
        for (i, (spec, value)) in specs.iter().zip(values).enumerate() {
            if spec.key().is_empty()
                || specs[..i].iter().any(|s| s.key() == spec.key())
                || (!value.is_finite() && !(value == f64::INFINITY && spec.positive_infinity()))
            {
                return fail(
                    MetricError::new(ErrorKind::Internal)
                        .with_message("invalid scalar descriptor/value"),
                );
            }
            scores.push((spec.clone(), value));
        }
        Self::validate_maps_list(&maps)?;
        Ok(Self { scores, maps })
    }
    /// Construct a score-free map-only assessment for callers that passed
    /// [`EvalOpts::with_skip_scores`]. Requires at least one map with unique
    /// keys and matching input dimensions.
    pub fn from_maps(maps: Vec<MapData>) -> MetricResult<Self> {
        if maps.is_empty() {
            return fail(MetricError::new(ErrorKind::Internal).with_message("empty map-only set"));
        }
        Self::validate_maps_list(&maps)?;
        Ok(Self {
            scores: Vec::new(),
            maps,
        })
    }
    fn validate_maps_list(maps: &[MapData]) -> MetricResult<()> {
        for (i, map) in maps.iter().enumerate() {
            if maps[..i].iter().any(|m| m.spec.key() == map.spec.key())
                || maps.first().is_some_and(|m| {
                    (m.grid.input_width(), m.grid.input_height())
                        != (map.grid.input_width(), map.grid.input_height())
                })
            {
                return fail(
                    MetricError::new(ErrorKind::Internal).with_message("inconsistent maps"),
                );
            }
        }
        Ok(())
    }
}
impl Evaluation for Assessment {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.scores.iter().map(|(s, v)| Score::new(s, *v))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.maps.iter().map(MapData::view)
    }
}
