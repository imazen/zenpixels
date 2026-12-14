//! Optional input normalization into standard metric working spaces (`convert` feature).
use crate::{ErrorKind as K, EvalOpts, FrameView, MetricError, MetricResult, fail, metric::admit};
use bytemuck::{allocation::try_zeroed_vec, cast_slice, cast_slice_mut};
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
    let pol = zc::ConvertPolicy::working_linear().with_icc_substitution(false);
    let Some(dw) = hdr_diffuse_white else {
        return convert(frame, &formats::RGBF32_LINEAR, &pol, opts);
    };
    let cs = ColorSpace::LINEAR_SRGB.try_with_diffuse_white(dw).unwrap();
    let dst = PixelFormat::new(SampleLayout::RGBF32, cs).unwrap();
    convert(frame, &dst, &pol.with_diffuse_white(dw), opts)
}
#[track_caller]
fn convert<'a>(
    f: &FrameView<'a>,
    dst: &PixelFormat,
    pol: &zc::ConvertPolicy,
    o: EvalOpts<'_>,
) -> MetricResult<ConvertedFrame<'a>> {
    admit(f, o)?;
    let err = |k| whereat::at(MetricError::new(k));
    let int = |e| MetricError::from_located(K::Internal, e);
    let r = || err(K::Resource);
    let bad_f32 = |b: &[u8]| {
        let s = b.as_chunks::<4>().0;
        s.iter().any(|x| !f32::from_ne_bytes(*x).is_finite())
    };
    let (w, h) = f.size();
    let f32_out = dst.layout().sample() == SampleType::F32;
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
    let (pr, tr) = (cs.primaries(), cs.transfer());
    let sdr = dst.color().diffuse_white().is_none();
    let bad_hdr = sdr && (!f.hdr().is_empty() || cs.is_hdr() || cs.diffuse_white().is_some());
    if pr == Some(Primaries::Unknown) || tr == Some(Transfer::Unknown) || bad_hdr {
        return Err(err(K::UnsupportedInput));
    }
    let (src_fmt, mut scratch) = match f {
        FrameView::Packed(p) if p.format() == dst => {
            if f32_out && (0..h).any(|y| bad_f32(p.row(y))) {
                return Err(err(K::InvalidInput));
            }
            return Ok(ConvertedFrame(Err(f.clone())));
        }
        FrameView::Packed(p) => (p.format().clone(), alloc::vec::Vec::new()),
        FrameView::Planar(p) => {
            let lay = [SampleLayout::RGBF32, SampleLayout::RGBAF32][usize::from(ha)];
            let fmt = zc::reconstructed_planar_format(p, lay).map_err(map_err)?;
            let n = (w as usize)
                .checked_mul(3 + usize::from(ha))
                .ok_or_else(r)?;
            (fmt, try_zeroed_vec::<f32>(n).map_err(|_| r())?)
        }
    };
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
