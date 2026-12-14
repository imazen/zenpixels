//! Optional input normalization into standard metric working spaces (`convert` feature).
use crate::{ErrorKind as K, EvalOpts, FrameView, MetricError, MetricResult, fail, metric::admit};
use alloc::vec::Vec;
use bytemuck::{allocation::try_zeroed_vec, cast_slice, cast_slice_mut, try_cast_slice};
use zenpixels::{AlphaMode as A, *};
use zenpixels_convert as zc;

/// Zero-copy borrow of a matching [`FrameView`] or an owned converted [`PixelBuf`].
#[derive(Clone, Debug)]
pub struct ConvertedFrame<'a>(Result<PixelBuf, FrameView<'a>>);
impl<'a> ConvertedFrame<'a> {
    /// Borrow the normalized frame as a [`FrameView`].
    pub fn as_view(&self) -> FrameView<'_> {
        match &self.0 {
            Ok(b) => FrameView::from(b.as_view()),
            Err(v) => v.clone(),
        }
    }
    /// `true` if conversion allocated a buffer; `false` on zero-copy passthrough.
    pub const fn is_converted(&self) -> bool {
        self.0.is_ok()
    }
    /// Extract the owned [`PixelBuf`] if converted, or `None` on zero-copy passthrough.
    pub fn into_owned(self) -> Option<PixelBuf> {
        self.0.ok()
    }
}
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
/// `f32` (leaving `scratch` untouched). Otherwise converts row-by-row directly into
/// `scratch` (reusing its capacity across calls with zero intermediate frame buffer).
#[track_caller]
pub fn to_linear_bt709_planes<'a>(
    frame: &FrameView<'a>,
    hdr_diffuse_white: Option<DiffuseWhite>,
    scratch: &'a mut [Vec<f32>; 3],
    opts: EvalOpts<'_>,
) -> MetricResult<LinearPlanes<'a>> {
    let (dst, pol) = linear_bt709_target(hdr_diffuse_white);
    let (cs, ha) = validate_ingress(frame, hdr_diffuse_white.is_none(), opts)?;
    let (w, h) = frame.size();
    let (wu, hu) = (w as usize, h as usize);
    let err = |k| whereat::at(MetricError::new(k));
    if let FrameView::Planar(p) = frame
        && p.planes().len() == 3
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
        && [pr, pg, pb].iter().all(|pl| {
            pl.format().sample() == SampleType::F32 && pl.width() == w && pl.height() == h
        })
        && let (Some((b0, s0)), Some((b1, s1)), Some((b2, s2))) =
            (pr.as_strided(), pg.as_strided(), pb.as_strided())
        && (s0 | s1 | s2) % 4 == 0
        && let (Ok(r0), Ok(g0), Ok(b0)) = (
            try_cast_slice::<u8, f32>(b0),
            try_cast_slice::<u8, f32>(b1),
            try_cast_slice::<u8, f32>(b2),
        )
    {
        let out = LinearPlanes {
            planes: [r0, g0, b0],
            strides: [s0 / 4, s1 / 4, s2 / 4],
            width: wu,
            height: hu,
        };
        for y in 0..hu {
            if y & 15 == 0 {
                opts.checkpoint()?;
            }
            for c in 0..3 {
                if out.row(c, y).iter().any(|v| !v.is_finite()) {
                    return Err(err(K::InvalidInput));
                }
            }
        }
        return Ok(out);
    }
    let r = || err(K::Resource);
    let int = |e| MetricError::from_located(K::Internal, e);
    let (src_fmt, mut p_row) = prepare_src(frame, ha, w)?;
    let plan = zc::RowPlan::build(&src_fmt, &dst, &pol, None).map_err(map_err)?;
    let mut rgb_row = try_zeroed_vec::<f32>(wu.checked_mul(3).ok_or_else(r)?).map_err(|_| r())?;
    let n = wu.checked_mul(hu).ok_or_else(r)?;
    for buf in scratch.iter_mut() {
        buf.clear();
        buf.try_reserve(n).map_err(|_| r())?;
    }
    let sl = src_fmt.layout();
    let f32_in = sl.sample() == SampleType::F32 && !sl.order().has_padding_slot();
    let o0 = zc::PlanarReconstructionOptions::default();
    for y in 0..h {
        opts.checkpoint()?;
        let src: &[u8] = match frame {
            FrameView::Packed(p) => p.row(y),
            FrameView::Planar(p) => {
                let b = cast_slice_mut(&mut p_row);
                let mut rv = PixelViewMut::new(b, w, 1, b.len(), &src_fmt).map_err(int)?;
                zc::reconstruct_planar_rows_into(p, y, &mut rv, &o0).map_err(map_err)?;
                cast_slice(&p_row)
            }
        };
        if f32_in && bad_f32(src) {
            return Err(err(K::InvalidInput));
        }
        plan.convert_row_at(y, src, cast_slice_mut(&mut rgb_row), w)
            .map_err(map_err)?;
        for px in rgb_row.as_chunks::<3>().0 {
            if !(px[0].is_finite() && px[1].is_finite() && px[2].is_finite()) {
                return Err(err(K::InvalidInput));
            }
            scratch[0].push(px[0]);
            scratch[1].push(px[1]);
            scratch[2].push(px[2]);
        }
    }
    Ok(LinearPlanes {
        planes: [&scratch[0], &scratch[1], &scratch[2]],
        strides: [wu, wu, wu],
        width: wu,
        height: hu,
    })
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
#[inline]
fn bad_f32(b: &[u8]) -> bool {
    b.as_chunks::<4>()
        .0
        .iter()
        .any(|x| !f32::from_ne_bytes(*x).is_finite())
}
#[track_caller]
fn validate_ingress<'b>(
    f: &'b FrameView<'_>,
    sdr: bool,
    o: EvalOpts<'_>,
) -> MetricResult<(&'b ColorSpace, bool)> {
    admit(f, o)?;
    let err = |k| whereat::at(MetricError::new(k));
    let (cs, a, ha) = match f {
        FrameView::Packed(p) => (p.format().color(), p.format().color().alpha(), false),
        FrameView::Planar(p) => {
            let ha = p.plane_by_role(PlaneRole::Alpha).is_some();
            let a = p.effective_alpha().filter(|&x| !ha || x == A::Opaque);
            let a = a.unwrap_or(if ha { A::Straight } else { A::None });
            (p.color().ok_or_else(|| err(K::UnsupportedInput))?, a, ha)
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
    Ok((cs, ha))
}
#[track_caller]
fn prepare_src(f: &FrameView<'_>, ha: bool, w: u32) -> MetricResult<(PixelFormat, Vec<f32>)> {
    let r = || whereat::at(MetricError::new(K::Resource));
    match f {
        FrameView::Packed(p) => Ok((p.format().clone(), Vec::new())),
        FrameView::Planar(p) => {
            let lay = [SampleLayout::RGBF32, SampleLayout::RGBAF32][usize::from(ha)];
            let fmt = zc::reconstructed_planar_format(p, lay).map_err(map_err)?;
            let n = (w as usize)
                .checked_mul(3 + usize::from(ha))
                .ok_or_else(r)?;
            Ok((fmt, try_zeroed_vec::<f32>(n).map_err(|_| r())?))
        }
    }
}
#[track_caller]
fn convert<'a>(
    f: &FrameView<'a>,
    dst: &PixelFormat,
    pol: &zc::ConvertPolicy,
    o: EvalOpts<'_>,
) -> MetricResult<ConvertedFrame<'a>> {
    let (_, ha) = validate_ingress(f, dst.color().diffuse_white().is_none(), o)?;
    let err = |k| whereat::at(MetricError::new(k));
    let int = |e| MetricError::from_located(K::Internal, e);
    let r = || err(K::Resource);
    let (w, h) = f.size();
    let f32_out = dst.layout().sample() == SampleType::F32;
    if let FrameView::Packed(p) = f
        && p.format() == dst
    {
        if f32_out && (0..h).any(|y| bad_f32(p.row(y))) {
            return Err(err(K::InvalidInput));
        }
        return Ok(ConvertedFrame(Err(f.clone())));
    }
    let (src_fmt, mut scratch) = prepare_src(f, ha, w)?;
    let plan = zc::RowPlan::build(&src_fmt, dst, pol, None).map_err(map_err)?;
    let rb = (w as usize).checked_mul(if f32_out { 12 } else { 3 });
    let mut out = try_zeroed_vec::<u8>(rb.and_then(|b| b.checked_mul(h as usize)).ok_or_else(r)?)
        .map_err(|_| r())?;
    let sl = src_fmt.layout();
    let f32_in = sl.sample() == SampleType::F32 && !sl.order().has_padding_slot();
    let o0 = zc::PlanarReconstructionOptions::default();
    for (y, dr) in out.chunks_exact_mut(rb.unwrap()).enumerate() {
        o.checkpoint()?;
        let src: &[u8] = match f {
            FrameView::Packed(p) => p.row(y as u32),
            FrameView::Planar(p) => {
                let b = cast_slice_mut(&mut scratch);
                let mut rv = PixelViewMut::new(b, w, 1, b.len(), &src_fmt).map_err(int)?;
                zc::reconstruct_planar_rows_into(p, y as u32, &mut rv, &o0).map_err(map_err)?;
                cast_slice(&scratch)
            }
        };
        let bad = f32_in && bad_f32(src);
        plan.convert_row_at(y as u32, src, dr, w).map_err(map_err)?;
        if bad || (f32_out && bad_f32(dr)) {
            return Err(err(K::InvalidInput));
        }
    }
    let buf = PixelBuf::from_bytes(out, w, h, dst.clone()).map_err(int)?;
    Ok(ConvertedFrame(Ok(buf.with_hdr(f.hdr()))))
}
#[track_caller]
fn map_err(e: At<zc::ConvertError>) -> At<MetricError> {
    use zc::ConvertError as C;
    let k = match e.error() {
        C::AllocationFailed => K::Resource,
        C::Cancelled(r) => K::Stopped(*r),
        C::DimensionMismatch => K::DimensionMismatch,
        C::InvalidFormat(_) | C::InvalidLayout(_) | C::Buffer(_) => K::InvalidInput,
        _ => K::UnsupportedInput,
    };
    MetricError::from_located(k, e)
}
