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

/// Exact IEC 61966-2-1 sRGB `u8` -> linear `f32` LUT (`no_std`).
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
static SRGB8_TO_LINEAR: [f32; 256] = [
    0.0, 0.000303526984, 0.000607053967, 0.000910580951, 0.00121410793, 0.00151763492, 0.0018211619, 0.00212468888,
    0.00242821587, 0.00273174285, 0.00303526984, 0.00334653576, 0.00367650732, 0.00402471702, 0.00439144204, 0.00477695348,
    0.0051815167, 0.00560539162, 0.00604883302, 0.00651209079, 0.00699541019, 0.00749903204, 0.00802319299, 0.00856812562,
    0.0091340587, 0.00972121732, 0.010329823, 0.010960094, 0.0116122452, 0.0122864884, 0.0129830323, 0.013702083,
    0.0144438436, 0.0152085144, 0.0159962934, 0.0168073758, 0.0176419545, 0.0185002201, 0.019382361, 0.0202885631,
    0.0212190104, 0.0221738848, 0.0231533662, 0.0241576324, 0.0251868596, 0.0262412219, 0.0273208916, 0.0284260395,
    0.0295568344, 0.0307134437, 0.0318960331, 0.0331047666, 0.0343398068, 0.0356013149, 0.0368894504, 0.0382043716,
    0.0395462353, 0.0409151969, 0.0423114106, 0.0437350293, 0.0451862044, 0.0466650863, 0.0481718242, 0.049706566,
    0.0512694584, 0.052860647, 0.0544802764, 0.05612849, 0.0578054302, 0.0595112382, 0.0612460542, 0.0630100177,
    0.0648032667, 0.0666259386, 0.0684781698, 0.0703600957, 0.0722718507, 0.0742135684, 0.0761853815, 0.0781874218,
    0.0802198203, 0.0822827071, 0.0843762115, 0.086500462, 0.0886555863, 0.0908417112, 0.0930589628, 0.0953074666,
    0.0975873471, 0.0998987282, 0.102241733, 0.104616484, 0.107023103, 0.109461711, 0.111932428, 0.114435374,
    0.116970668, 0.119538428, 0.122138772, 0.124771818, 0.12743768, 0.130136477, 0.132868322, 0.13563333,
    0.138431615, 0.141263291, 0.144128471, 0.147027266, 0.14995979, 0.152926152, 0.155926464, 0.158960835,
    0.162029376, 0.165132195, 0.1682694, 0.171441101, 0.174647404, 0.177888416, 0.181164244, 0.184474995,
    0.187820772, 0.191201683, 0.19461783, 0.19806932, 0.201556254, 0.205078736, 0.20863687, 0.212230757,
    0.2158605, 0.2195262, 0.223227957, 0.226965874, 0.230740049, 0.234550582, 0.238397574, 0.242281122,
    0.246201327, 0.250158285, 0.254152094, 0.258182853, 0.262250658, 0.266355605, 0.270497791, 0.274677312,
    0.278894263, 0.28314874, 0.287440838, 0.29177065, 0.296138271, 0.300543794, 0.304987314, 0.309468923,
    0.313988713, 0.318546778, 0.323143209, 0.327778098, 0.332451536, 0.337163615, 0.341914425, 0.346704056,
    0.3515326, 0.356400144, 0.36130678, 0.366252596, 0.37123768, 0.376262123, 0.381326011, 0.386429434,
    0.391572478, 0.396755231, 0.40197778, 0.407240212, 0.412542613, 0.417885071, 0.42326767, 0.428690497,
    0.434153636, 0.439657174, 0.445201195, 0.450785783, 0.456411023, 0.462077, 0.467783796, 0.473531496,
    0.479320183, 0.48514994, 0.49102085, 0.496932995, 0.502886458, 0.508881321, 0.514917665, 0.520995573,
    0.527115126, 0.533276404, 0.539479489, 0.545724461, 0.552011402, 0.55834039, 0.564711506, 0.571124829,
    0.57758044, 0.584078418, 0.590618841, 0.597201788, 0.603827339, 0.610495571, 0.617206562, 0.623960392,
    0.630757136, 0.637596874, 0.644479682, 0.651405637, 0.658374817, 0.665387298, 0.672443157, 0.67954247,
    0.686685312, 0.693871761, 0.701101892, 0.70837578, 0.715693501, 0.723055129, 0.73046074, 0.737910409,
    0.74540421, 0.752942217, 0.760524505, 0.768151147, 0.775822218, 0.783537792, 0.79129794, 0.799102738,
    0.806952258, 0.814846572, 0.822785754, 0.830769877, 0.838799012, 0.846873232, 0.854992608, 0.863157213,
    0.871367119, 0.879622397, 0.887923118, 0.896269353, 0.904661174, 0.913098652, 0.921581856, 0.930110858,
    0.938685728, 0.947306537, 0.955973353, 0.964686248, 0.97344529, 0.98225055, 0.991102097, 1.0,
];

fn linear_rgb_transform(
    color: &ColorSpace,
    has_hdr: bool,
    hdr_anchor: Option<zenpixels::DiffuseWhite>,
) -> MetricResult<(Option<[[f32; 3]; 3]>, f32)> {
    let ColorSpace::Rgb {
        primaries,
        transfer: zenpixels::Transfer::Linear,
        range: zenpixels::SignalRange::Full,
        alpha: zenpixels::AlphaMode::None,
        diffuse_white,
        ..
    } = color
    else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    };
    let scale = match (hdr_anchor, *diffuse_white) {
        (None, Some(_)) => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
        (None, None) if has_hdr => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
        (None, None) | (Some(_), None) => 1.0,
        (Some(anchor), Some(dw)) => dw.nits() / anchor.nits(),
    };
    let gamut = if *primaries == zenpixels::Primaries::Bt709 {
        None
    } else {
        Some(
            primaries
                .gamut_matrix_to(zenpixels::Primaries::Bt709)
                .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::UnsupportedInput)))?,
        )
    };
    Ok((gamut, scale))
}

#[inline]
fn apply_linear_transform(px: [f32; 3], gamut: Option<[[f32; 3]; 3]>, scale: f32) -> [f32; 3] {
    let [r, g, b] = match gamut {
        Some(m) => [
            m[0][0] * px[0] + m[0][1] * px[1] + m[0][2] * px[2],
            m[1][0] * px[0] + m[1][1] * px[1] + m[1][2] * px[2],
            m[2][0] * px[0] + m[2][1] * px[1] + m[2][2] * px[2],
        ],
        None => px,
    };
    if scale != 1.0 {
        [r * scale, g * scale, b * scale]
    } else {
        [r, g, b]
    }
}

fn extract_linear_rgb(
    v: &FrameView<'_>,
    o: EvalOpts<'_>,
    minimum: (u32, u32),
    hdr_anchor: Option<zenpixels::DiffuseWhite>,
) -> MetricResult<(usize, usize, Vec<[f32; 3]>)> {
    admit(v, o)?;
    let (w, h) = v.size();
    if w < minimum.0 || h < minimum.1 {
        return fail(MetricError::new(ErrorKind::TooSmall));
    }
    let has_hdr = !v.hdr().is_empty();
    let (w_us, h_us) = (w as usize, h as usize);
    let n = w_us
        .checked_mul(h_us)
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let mut out = reserved(n)?;
    match v {
        FrameView::Packed(p) if p.format() == &formats::RGB8_SRGB && !has_hdr => {
            for y in 0..h {
                for px in p.row(y).as_chunks::<3>().0.iter().take(w_us) {
                    out.push([
                        SRGB8_TO_LINEAR[px[0] as usize],
                        SRGB8_TO_LINEAR[px[1] as usize],
                        SRGB8_TO_LINEAR[px[2] as usize],
                    ]);
                }
            }
        }
        FrameView::Packed(p) if p.format().layout() == zenpixels::SampleLayout::RGBF32 => {
            let (gamut, scale) = linear_rgb_transform(p.format().color(), has_hdr, hdr_anchor)?;
            for y in 0..h {
                for b in p.row(y).as_chunks::<12>().0.iter().take(w_us) {
                    let px = [
                        f32::from_ne_bytes([b[0], b[1], b[2], b[3]]),
                        f32::from_ne_bytes([b[4], b[5], b[6], b[7]]),
                        f32::from_ne_bytes([b[8], b[9], b[10], b[11]]),
                    ];
                    if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() {
                        return fail(MetricError::new(ErrorKind::InvalidInput));
                    }
                    out.push(apply_linear_transform(px, gamut, scale));
                }
            }
        }
        FrameView::Planar(p)
            if p.planes().len() == 3
                && p.matrix_coefficients().is_none()
                && p.effective_range()
                    .is_none_or(|r| r == zenpixels::SignalRange::Full)
                && p.effective_alpha()
                    .is_none_or(|a| a == zenpixels::AlphaMode::None)
                && p.planes().iter().enumerate().all(|(i, pl)| {
                    pl.width() == w
                        && pl.height() == h
                        && pl.format()
                            == PlaneFormat::new(
                                [PlaneRole::R, PlaneRole::G, PlaneRole::B][i],
                                SampleType::F32,
                            )
                }) =>
        {
            let Some(color) = p.color() else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let (gamut, scale) = linear_rgb_transform(color, has_hdr, hdr_anchor)?;
            let planes = p.planes();
            for y in 0..h {
                let (rb, gb, bb) = (planes[0].row(y), planes[1].row(y), planes[2].row(y));
                for x in 0..w_us {
                    let s = x * 4;
                    let px = [
                        f32::from_ne_bytes([rb[s], rb[s + 1], rb[s + 2], rb[s + 3]]),
                        f32::from_ne_bytes([gb[s], gb[s + 1], gb[s + 2], gb[s + 3]]),
                        f32::from_ne_bytes([bb[s], bb[s + 1], bb[s + 2], bb[s + 3]]),
                    ];
                    if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() {
                        return fail(MetricError::new(ErrorKind::InvalidInput));
                    }
                    out.push(apply_linear_transform(px, gamut, scale));
                }
            }
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
    }
    Ok((w_us, h_us, out))
}

/// Low-ceremony wrapper turning a plain linear-RGB scoring function into a
/// [`Metric`] + [`PrepareReference`] supporting `RGB8_SRGB`, linear `RGBF32`,
/// and 3-plane linear `F32` inputs (and optional linear HDR via
/// [`Self::with_linear_hdr`]) with zero `whereat`/`how-far` boilerplate.
#[derive(Clone)]
pub struct SimpleRgbMetric<F> {
    family: &'static str,
    spec: [ScoreSpec; 1],
    min_size: (u32, u32),
    symmetric: bool,
    hdr_diffuse_white: Option<zenpixels::DiffuseWhite>,
    score_fn: F,
}
impl<F> SimpleRgbMetric<F>
where
    F: Fn(usize, usize, &[[f32; 3]], &[[f32; 3]]) -> f64 + Clone + Send + Sync + 'static,
{
    /// Wrap a closure `(width, height, ref_linear_rgb, cand_linear_rgb) -> f64`.
    /// Defaults to SDR-only (rejecting HDR metadata and `DiffuseWhite` anchors).
    pub fn new(family: &'static str, spec: ScoreSpec, score_fn: F) -> Self {
        Self {
            family,
            spec: [spec],
            min_size: (1, 1),
            symmetric: false,
            hdr_diffuse_white: None,
            score_fn,
        }
    }
    /// Opt into linear-light HDR inputs anchored at `diffuse_white` (e.g.
    /// [`zenpixels::DiffuseWhite::BT2408`]). Accepts linear `RGBF32` / 3-plane
    /// `F32` frames with HDR metadata and/or `DiffuseWhite`, normalizing samples
    /// so `1.0` equals `diffuse_white` in linear BT.709 primaries. Non-linear
    /// HDR transfers (`Pq`, `Hlg`) remain refused with [`ErrorKind::UnsupportedInput`].
    pub const fn with_linear_hdr(mut self, diffuse_white: zenpixels::DiffuseWhite) -> Self {
        self.hdr_diffuse_white = Some(diffuse_white);
        self
    }
    /// Declare whether the metric is symmetric under swapping inputs.
    pub const fn with_symmetric(mut self, symmetric: bool) -> Self {
        self.symmetric = symmetric;
        self
    }
    /// Set the minimum `(width, height)` required by `score_fn`.
    pub const fn with_min_size(mut self, width: u32, height: u32) -> Self {
        self.min_size = (width, height);
        self
    }
}
/// Prepared linear-RGB reference owned by [`SimpleRgbMetric`].
pub struct SimpleRgbPrepared<F> {
    spec: [ScoreSpec; 1],
    min_size: (u32, u32),
    hdr_diffuse_white: Option<zenpixels::DiffuseWhite>,
    w: usize,
    h: usize,
    reference: Vec<[f32; 3]>,
    score_fn: F,
}
impl<F> Metric for SimpleRgbMetric<F>
where
    F: Fn(usize, usize, &[[f32; 3]], &[[f32; 3]]) -> f64 + Clone + Send + Sync + 'static,
{
    type Output = Assessment;
    fn id(&self) -> MetricId {
        let id = MetricId::new(
            self.family,
            Implementation::new(self.family, env!("CARGO_PKG_VERSION"), 1),
        );
        match self.hdr_diffuse_white {
            Some(dw) => id.with_config("hdr_diffuse_white_nits", alloc::format!("{}", dw.nits())),
            None => id,
        }
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &self.spec
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some(self.min_size)
    }
    fn is_symmetric(&self) -> bool {
        self.symmetric
    }
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        if opts.diagnostics() {
            return fail(MetricError::new(ErrorKind::NoMap));
        }
        let (rw, rh, r) =
            extract_linear_rgb(reference, opts, self.min_size, self.hdr_diffuse_white)?;
        let (cw, ch, c) =
            extract_linear_rgb(candidate, opts, self.min_size, self.hdr_diffuse_white)?;
        if (rw, rh) != (cw, ch) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let val = (self.score_fn)(rw, rh, &r, &c);
        Assessment::new(&self.spec, alloc::vec![val], Vec::new())
    }
}
impl<F> PrepareReference for SimpleRgbMetric<F>
where
    F: Fn(usize, usize, &[[f32; 3]], &[[f32; 3]]) -> f64 + Clone + Send + Sync + 'static,
{
    type Prepared = SimpleRgbPrepared<F>;
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        let (w, h, reference) =
            extract_linear_rgb(reference, opts, self.min_size, self.hdr_diffuse_white)?;
        Ok(SimpleRgbPrepared {
            spec: self.spec.clone(),
            min_size: self.min_size,
            hdr_diffuse_white: self.hdr_diffuse_white,
            w,
            h,
            reference,
            score_fn: self.score_fn.clone(),
        })
    }
}
impl<F> WarmReference for SimpleRgbPrepared<F>
where
    F: Fn(usize, usize, &[[f32; 3]], &[[f32; 3]]) -> f64 + Clone + Send + Sync + 'static,
{
    type Output = Assessment;
    fn score_specs(&self) -> &[ScoreSpec] {
        &self.spec
    }
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.evaluate_shared(candidate, opts)
    }
    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        if opts.diagnostics() {
            return fail(MetricError::new(ErrorKind::NoMap));
        }
        let (cw, ch, c) =
            extract_linear_rgb(candidate, opts, self.min_size, self.hdr_diffuse_white)?;
        if (cw, ch) != (self.w, self.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let val = (self.score_fn)(self.w, self.h, &self.reference, &c);
        Assessment::new(&self.spec, alloc::vec![val], Vec::new())
    }
}
