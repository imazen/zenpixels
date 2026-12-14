//! Optional input normalization into standard metric working spaces (`convert` feature).
use crate::{
    ErrorKind as K, EvalOpts, FrameView, MetricError, MetricResult, fail,
    frame::{NormalizedFrame, map_convert_err},
    metric::admit,
};
use alloc::vec::Vec;
use bytemuck::{allocation::try_zeroed_vec, cast_slice_mut};
use zenpixels::{AlphaMode as A, *};
use zenpixels_convert as zc;

/// Zero-copy borrow of a matching [`FrameView`] or an owned converted [`PixelBuf`].
pub type ConvertedFrame<'a> = NormalizedFrame<'a>;

/// Borrowed 3-plane strided linear BT.709 `f32` image (`[R, G, B]`).
#[derive(Clone, Copy, Debug)]
pub struct LinearPlanes<'a> {
    /// Channel buffers (`[R, G, B]`), each at least `(height - 1) * stride + width` elements.
    pub planes: [&'a [f32]; 3],
    /// Row stride in `f32` elements for each channel.
    pub strides: [usize; 3],
    /// Active width in pixels.
    pub width: usize,
    /// Active height in pixels.
    pub height: usize,
}
impl<'a> LinearPlanes<'a> {
    /// Borrow active samples of row `y` for channel `c` (`0 = R, 1 = G, 2 = B`).
    #[inline]
    pub fn row(&self, c: usize, y: usize) -> &'a [f32] {
        let start = y * self.strides[c];
        &self.planes[c][start..start + self.width]
    }
}

/// Normalize an opaque SDR [`FrameView`] to packed `RGB8_SRGB` (zero-copy when already matching).
#[track_caller]
pub fn to_srgb8<'a>(frame: &FrameView<'a>, opts: EvalOpts<'_>) -> MetricResult<ConvertedFrame<'a>> {
    let pol = zc::ConvertPolicy::codec_fit().with_icc_substitution(false);
    convert(frame, &formats::RGB8_SRGB, &pol, opts)
}

/// Normalize an opaque [`FrameView`] to linear BT.709 `RGBF32` (zero-copy when already matching).
#[track_caller]
pub fn to_linear_bt709<'a>(
    frame: &FrameView<'a>,
    hdr_diffuse_white: Option<DiffuseWhite>,
    opts: EvalOpts<'_>,
) -> MetricResult<ConvertedFrame<'a>> {
    let (dst, pol) = linear_bt709_target(hdr_diffuse_white);
    convert(frame, &dst, &pol, opts)
}

/// Normalize an opaque [`FrameView`] to 3-plane strided linear BT.709 `f32`.
///
/// Borrows `frame` zero-copy when it is already aligned strided 3-plane linear BT.709
/// `f32` (leaving `scratch` untouched). Otherwise streams through `zenpixels-convert`
/// directly into `scratch` (reusing its capacity across calls with zero full-frame
/// intermediate buffer).
#[track_caller]
pub fn to_linear_bt709_planes<'a>(
    frame: &FrameView<'a>,
    hdr_diffuse_white: Option<DiffuseWhite>,
    scratch: &'a mut [Vec<f32>; 3],
    opts: EvalOpts<'_>,
) -> MetricResult<LinearPlanes<'a>> {
    let (dst, pol) = linear_bt709_target(hdr_diffuse_white);
    let cs = validate_ingress(frame, hdr_diffuse_white.is_none(), opts)?;
    let (w, h) = frame.size();
    let (wu, hu) = (w as usize, h as usize);
    if let FrameView::Planar(p) = frame
        && p.planes().len() == 3
        && p.matrix_coefficients().is_none()
        && matches!(
            cs,
            ColorSpace::Rgb {
                primaries: Primaries::Bt709,
                transfer: Transfer::Linear,
                range: SignalRange::Full,
                ..
            }
        )
        && hdr_diffuse_white.is_none_or(|dw| cs.diffuse_white().unwrap_or(dw) == dw)
        && let (Some(pr), Some(pg), Some(pb)) = (
            p.plane_by_role(PlaneRole::R),
            p.plane_by_role(PlaneRole::G),
            p.plane_by_role(PlaneRole::B),
        )
        && [pr, pg, pb].iter().all(|pl| pl.size() == (w, h))
        && let (Ok(Some((r0, sr))), Ok(Some((g0, sg))), Ok(Some((b0, sb)))) = (
            pr.as_strided_samples::<f32>(),
            pg.as_strided_samples::<f32>(),
            pb.as_strided_samples::<f32>(),
        )
    {
        return Ok(LinearPlanes {
            planes: [r0, g0, b0],
            strides: [sr, sg, sb],
            width: wu,
            height: hu,
        });
    }
    let r = || whereat::at(MetricError::new(K::Resource));
    let n = wu.checked_mul(hu).ok_or_else(r)?;
    for buf in scratch.iter_mut() {
        buf.clear();
        buf.try_reserve(n).map_err(|_| r())?;
        buf.resize(n, 0.0);
    }
    let row_buf = try_zeroed_vec::<f32>(wu.checked_mul(3).ok_or_else(r)?).map_err(|_| r())?;
    let mut sink = PlanarF32Sink {
        dst_fmt: dst,
        w,
        h,
        row_buf,
        scratch,
        pending_y: None,
        non_finite: false,
    };
    zc::ConvertPlan::convert_signal_into_with_options(
        frame.as_signal(),
        &mut sink,
        &pol,
        PeakSource::Measured,
        zc::PlanarReconstructionOptions::default(),
        Some(opts.pulse()),
    )
    .map_err(map_convert_err)?;
    sink.flush();
    if sink.non_finite {
        return Err(whereat::at(MetricError::new(K::InvalidInput)));
    }
    Ok(LinearPlanes {
        planes: [&scratch[0], &scratch[1], &scratch[2]],
        strides: [wu, wu, wu],
        width: wu,
        height: hu,
    })
}

struct PlanarF32Sink<'s> {
    dst_fmt: PixelFormat,
    w: u32,
    h: u32,
    row_buf: Vec<f32>,
    scratch: &'s mut [Vec<f32>; 3],
    pending_y: Option<usize>,
    non_finite: bool,
}

impl PlanarF32Sink<'_> {
    fn flush(&mut self) {
        let Some(y) = self.pending_y.take() else {
            return;
        };
        let wu = self.w as usize;
        let base = y * wu;
        let [r_plane, g_plane, b_plane] = &mut *self.scratch;
        let r_dst = &mut r_plane[base..base + wu];
        let g_dst = &mut g_plane[base..base + wu];
        let b_dst = &mut b_plane[base..base + wu];
        let mut finite = true;
        for ((px, (ro, go)), bo) in self
            .row_buf
            .as_chunks::<3>()
            .0
            .iter()
            .zip(r_dst.iter_mut().zip(g_dst.iter_mut()))
            .zip(b_dst.iter_mut())
        {
            finite &= px[0].is_finite() & px[1].is_finite() & px[2].is_finite();
            *ro = px[0];
            *go = px[1];
            *bo = px[2];
        }
        if !finite {
            self.non_finite = true;
        }
    }
}

impl PixelSink for PlanarF32Sink<'_> {
    fn sink_width(&self) -> u32 {
        self.w
    }
    fn sink_height(&self) -> u32 {
        self.h
    }
    fn sink_format(&self) -> &PixelFormat {
        &self.dst_fmt
    }
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], whereat::At<BufferError>> {
        self.flush();
        if y >= self.h {
            return Err(whereat::at(BufferError::InvalidDimensions));
        }
        self.pending_y = Some(y as usize);
        Ok(cast_slice_mut(&mut self.row_buf))
    }
    fn sink_finish(&mut self, _: SampleClaims, _: HdrMetadata) {
        self.flush();
    }
}

fn linear_bt709_target(dw: Option<DiffuseWhite>) -> (PixelFormat, zc::ConvertPolicy) {
    let pol = zc::ConvertPolicy::working_linear().with_icc_substitution(false);
    let Some(dw) = dw else {
        return (formats::RGBF32_LINEAR.clone(), pol);
    };
    let cs = ColorSpace::LINEAR_SRGB.try_with_diffuse_white(dw).unwrap();
    (
        PixelFormat::new(SampleLayout::RGBF32, cs).unwrap(),
        pol.with_diffuse_white(dw),
    )
}

#[track_caller]
fn validate_ingress<'b>(
    f: &'b FrameView<'_>,
    sdr: bool,
    o: EvalOpts<'_>,
) -> MetricResult<&'b ColorSpace> {
    admit(f, o)?;
    let err = |k| whereat::at(MetricError::new(k));
    let (cs, a) = match f {
        FrameView::Packed(p) => (p.format().color(), p.format().color().alpha()),
        FrameView::Planar(p) => {
            let ha = p.plane_by_role(PlaneRole::Alpha).is_some();
            let a = p.effective_alpha().filter(|&x| !ha || x == A::Opaque);
            let a = a.unwrap_or(if ha { A::Straight } else { A::None });
            (p.color().ok_or_else(|| err(K::UnsupportedInput))?, a)
        }
    };
    if !matches!(a, A::None | A::Opaque | A::Undefined) {
        return fail(MetricError::new(K::UnsupportedInput).with_message("normalize alpha first"));
    }
    let bad_hdr = sdr && (!f.hdr().is_empty() || cs.is_hdr() || cs.diffuse_white().is_some());
    if cs.primaries() == Some(Primaries::Unknown)
        || cs.transfer() == Some(Transfer::Unknown)
        || bad_hdr
    {
        return Err(err(K::UnsupportedInput));
    }
    match f {
        FrameView::Packed(p) => {
            zc::PixelScanExt::check_samples(p, zc::SampleBounds::Format)
                .map_err(|_| err(K::InvalidInput))?;
        }
        FrameView::Planar(p) => {
            for pl in p.planes() {
                let st = pl.format().sample();
                if !st.is_float() {
                    continue;
                }
                for y in 0..pl.height() {
                    if y & 15 == 0 {
                        o.checkpoint()?;
                    }
                    let ok = match st {
                        SampleType::F32 => row_ok::<f32>(pl, y, f32::is_finite),
                        SampleType::F16 => row_ok::<F16Sample>(pl, y, |v| v.to_f32().is_finite()),
                        SampleType::F64 => row_ok::<f64>(pl, y, f64::is_finite),
                        _ => true,
                    };
                    if !ok {
                        return Err(err(K::InvalidInput));
                    }
                }
            }
        }
    }
    Ok(cs)
}

fn row_ok<S: StorageSample>(pl: &PlaneView<'_>, y: u32, pred: fn(S) -> bool) -> bool {
    pl.row_as::<S>(y).is_ok_and(|r| r.iter().copied().all(pred))
}

#[track_caller]
fn convert<'a>(
    f: &FrameView<'a>,
    dst: &PixelFormat,
    pol: &zc::ConvertPolicy,
    o: EvalOpts<'_>,
) -> MetricResult<ConvertedFrame<'a>> {
    validate_ingress(f, dst.color().diffuse_white().is_none(), o)?;
    if let FrameView::Packed(p) = f
        && p.format() == dst
    {
        return Ok(ConvertedFrame::borrowed(f.clone()));
    }
    let buf = zc::ConvertPlan::convert_signal_with_options(
        f.as_signal(),
        dst,
        pol,
        PeakSource::Measured,
        zc::PlanarReconstructionOptions::default(),
        Some(o.pulse()),
    )
    .map_err(map_convert_err)?;
    if dst.layout().sample().is_float() {
        zc::PixelScanExt::check_samples(&buf, zc::SampleBounds::Format)
            .map_err(|_| whereat::at(MetricError::new(K::InvalidInput)))?;
    }
    Ok(ConvertedFrame::owned(buf.with_hdr(f.hdr())))
}
