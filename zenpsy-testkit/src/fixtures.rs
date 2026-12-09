//! Deterministic synthetic test images (packed RGB8, linear RGB f32, planar
//! RGB/HDR) with optional poisoned row padding to catch out-of-bounds reads.
//!
//! These fixtures test API contracts and edge cases, not perceptual accuracy.
use crate::{Failure, fail};
use zenpixels::*;
use zenpsy_api::FrameView;

#[derive(Clone)]
enum Samples {
    Bytes(Vec<u8>),
    Floats(Vec<f32>),
}
/// Owned packed witness with private validated geometry and fixed-length mutation.
#[derive(Clone)]
pub struct OwnedPackedFrame {
    data: Samples,
    w: u32,
    h: u32,
    stride: usize,
    format: PixelFormat,
    orientation: Orientation,
}
impl OwnedPackedFrame {
    /// Borrow active strided rows with their original interpretation.
    pub fn view(&self) -> FrameView<'_> {
        let data = match &self.data {
            Samples::Bytes(v) => v.as_slice(),
            Samples::Floats(v) => bytemuck::cast_slice(v),
        };
        FrameView::Packed(
            PixelView::new(data, self.w, self.h, self.stride, &self.format)
                .expect("validated fixture geometry")
                .with_orientation(self.orientation),
        )
    }
    /// Borrow a checked crop, retaining the original row pitch.
    pub fn crop(&self, r: PixelRect) -> Result<FrameView<'_>, Failure> {
        let FrameView::Packed(p) = self.view() else {
            unreachable!()
        };
        p.crop(r)
            .map(FrameView::Packed)
            .map_err(|e| fail("fixture", e.to_string()))
    }
    /// Replace pending orientation without rotating storage samples.
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.orientation = o;
        self
    }
    /// Mutable float storage, including padding, when this is a float fixture.
    pub fn floats_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.data {
            Samples::Floats(v) => Some(v),
            _ => None,
        }
    }
    /// Replace pixels in `r` with the matching rectangle from `src` (same dimensions & format).
    pub(crate) fn splice_rect(&mut self, r: PixelRect, src: &Self) -> Result<(), Failure> {
        if self.w != src.w || self.h != src.h || self.format != src.format {
            return Err(fail("fixture", "packed splice geometry/format mismatch"));
        }
        let bpp = self.format.layout().bytes_per_pixel();
        let x_bytes = r.x as usize * bpp;
        let row_bytes = r.width as usize * bpp;
        match (&mut self.data, &src.data) {
            (Samples::Bytes(dst), Samples::Bytes(src_b)) => {
                for dy in 0..r.height as usize {
                    let y = r.y as usize + dy;
                    let d_off = y * self.stride + x_bytes;
                    let s_off = y * src.stride + x_bytes;
                    dst[d_off..d_off + row_bytes].copy_from_slice(&src_b[s_off..s_off + row_bytes]);
                }
            }
            (Samples::Floats(dst), Samples::Floats(src_f)) => {
                let fpp = bpp / 4;
                let dst_stride = self.stride / 4;
                let src_stride = src.stride / 4;
                let x_f = r.x as usize * fpp;
                let row_f = r.width as usize * fpp;
                for dy in 0..r.height as usize {
                    let y = r.y as usize + dy;
                    let d_off = y * dst_stride + x_f;
                    let s_off = y * src_stride + x_f;
                    dst[d_off..d_off + row_f].copy_from_slice(&src_f[s_off..s_off + row_f]);
                }
            }
            _ => return Err(fail("fixture", "packed splice sample kind mismatch")),
        }
        Ok(())
    }
    /// Poison all retained source storage and immediately drop the owner.
    pub fn poison_and_drop(mut self) {
        match &mut self.data {
            Samples::Bytes(v) => v.fill(0xA5),
            Samples::Floats(v) => v.fill(f32::NAN),
        }
    }
}
/// Owned three-plane F32 witness with independent row pitches.
#[derive(Clone)]
pub struct OwnedPlanarFrame {
    planes: [Vec<f32>; 3],
    strides: [usize; 3],
    w: u32,
    h: u32,
    color: ColorSpace,
    orientation: Orientation,
}
impl OwnedPlanarFrame {
    /// Borrow three validated planes; no sample allocation or repacking occurs.
    pub fn view(&self) -> FrameView<'_> {
        let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
        let planes = core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples_strided(
                &self.planes[c],
                self.w,
                self.h,
                SampleStride(self.strides[c]),
                PlaneFormat::new(roles[c], SampleType::F32),
            )
            .expect("validated fixture geometry")
        });
        FrameView::Planar(
            PlanarView::new(self.w, self.h, &planes)
                .expect("validated fixture planes")
                .with_color(self.color.clone())
                .with_orientation(self.orientation),
        )
    }
    /// Borrow a checked crop with native per-plane pitches and phase.
    pub fn crop(&self, r: PixelRect) -> Result<FrameView<'_>, Failure> {
        let FrameView::Planar(p) = self.view() else {
            unreachable!()
        };
        p.crop(r)
            .map(FrameView::Planar)
            .map_err(|e| fail("fixture", e.to_string()))
    }
    /// Replace pending orientation without normalizing the samples.
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.orientation = o;
        self
    }
    /// Mutable per-plane samples, including padding; lengths cannot change.
    pub fn plane_mut(&mut self, c: usize) -> Option<&mut [f32]> {
        self.planes.get_mut(c).map(Vec::as_mut_slice)
    }
    /// Replace pixels in `r` with the matching rectangle from `src` across all 3 planes.
    pub(crate) fn splice_rect(&mut self, r: PixelRect, src: &Self) -> Result<(), Failure> {
        if self.w != src.w || self.h != src.h {
            return Err(fail("fixture", "planar splice geometry mismatch"));
        }
        let x0 = r.x as usize;
        let rw = r.width as usize;
        for c in 0..3 {
            for dy in 0..r.height as usize {
                let y = r.y as usize + dy;
                let d_off = y * self.strides[c] + x0;
                let s_off = y * src.strides[c] + x0;
                self.planes[c][d_off..d_off + rw]
                    .copy_from_slice(&src.planes[c][s_off..s_off + rw]);
            }
        }
        Ok(())
    }
    /// Poison all source samples and drop the owner.
    pub fn poison_and_drop(mut self) {
        for p in &mut self.planes {
            p.fill(f32::NAN)
        }
    }
}
/// Colour interpretations for optional planar witnesses; no HDR renderer is inferred.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum PlanarColor {
    /// Linear BT.709/sRGB primaries.
    LinearSrgb,
    /// Linear BT.2020 primaries.
    Bt2020Linear,
    /// BT.2020 PQ signal values.
    Bt2020Pq,
    /// BT.2020 HLG signal values, with rendering conditions left to the metric.
    Bt2020Hlg,
    /// Linear Display P3 primaries.
    DisplayP3Linear,
}
impl PlanarColor {
    fn color(self) -> ColorSpace {
        let (primaries, transfer) = match self {
            Self::LinearSrgb => (Primaries::Bt709, Transfer::Linear),
            Self::Bt2020Linear => (Primaries::Bt2020, Transfer::Linear),
            Self::Bt2020Pq => (Primaries::Bt2020, Transfer::Pq),
            Self::Bt2020Hlg => (Primaries::Bt2020, Transfer::Hlg(HlgMode::Scene)),
            Self::DisplayP3Linear => (Primaries::DisplayP3, Transfer::Linear),
        };
        ColorSpace::rgb(
            primaries,
            transfer,
            SignalRange::Full,
            AlphaMode::None,
            None,
        )
    }
}
fn length(w: u32, h: u32, pad: usize, channels: usize) -> Result<(usize, usize), Failure> {
    if w == 0 || h == 0 {
        return Err(fail("fixture", "empty dimensions"));
    }
    let stride = (w as usize)
        .checked_mul(channels)
        .and_then(|v| v.checked_add(pad))
        .ok_or_else(|| fail("fixture", "stride overflow"))?;
    let n = stride
        .checked_mul(h as usize)
        .filter(|n| *n <= 64 * 1024 * 1024)
        .ok_or_else(|| fail("fixture", "fixture exceeds 64M sample budget or overflows"))?;
    Ok((stride, n))
}
fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>, Failure> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| fail("fixture", e.to_string()))?;
    v.resize(n, value);
    Ok(v)
}
fn value(x: usize, y: usize, c: usize, distorted: bool) -> f32 {
    let base = 0.05 + 0.85 * ((x * 31 + y * 47 + c * 61 + x * y % 71) % 223) as f32 / 223.0;
    base + if distorted && (x + 3 * y + c).is_multiple_of(7) {
        0.013
    } else {
        0.0
    }
}
/// Deterministic encoded RGB8 with optional `0xA5` tail padding on every row.
pub fn rgb8(
    w: u32,
    h: u32,
    padding_bytes: usize,
    distorted: bool,
) -> Result<OwnedPackedFrame, Failure> {
    let (stride, n) = length(w, h, padding_bytes, 3)?;
    let mut v = filled(n, 0xA5)?;
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..3 {
                v[y * stride + 3 * x + c] = (value(x, y, c, distorted) * 240.0) as u8;
            }
        }
    }
    Ok(OwnedPackedFrame {
        data: Samples::Bytes(v),
        w,
        h,
        stride,
        format: PixelFormat::RGB8_SRGB,
        orientation: Orientation::Identity,
    })
}
/// Deterministic linear RGBF32 with NaN padding measured in float samples.
pub fn linear_rgb(
    w: u32,
    h: u32,
    padding_samples: usize,
    distorted: bool,
) -> Result<OwnedPackedFrame, Failure> {
    let (stride, n) = length(w, h, padding_samples, 3)?;
    let mut v = filled(n, f32::NAN)?;
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..3 {
                v[y * stride + 3 * x + c] = value(x, y, c, distorted);
            }
        }
    }
    Ok(OwnedPackedFrame {
        data: Samples::Floats(v),
        w,
        h,
        stride: stride * 4,
        format: PixelFormat::RGBF32_LINEAR,
        orientation: Orientation::Identity,
    })
}
/// Linear sRGB F32 planes with caller-selected independent padding samples.
pub fn linear_planar(
    w: u32,
    h: u32,
    padding: [usize; 3],
    distorted: bool,
) -> Result<OwnedPlanarFrame, Failure> {
    hdr_planar(w, h, padding, distorted, PlanarColor::LinearSrgb)
}
/// Optional HDR/P3 planar witness with explicit colour interpretation.
pub fn hdr_planar(
    w: u32,
    h: u32,
    padding: [usize; 3],
    distorted: bool,
    color: PlanarColor,
) -> Result<OwnedPlanarFrame, Failure> {
    let mut planes: [Vec<f32>; 3] = core::array::from_fn(|_| Vec::new());
    let mut strides = [0; 3];
    for c in 0..3 {
        let (stride, n) = length(w, h, padding[c], 1)?;
        strides[c] = stride;
        planes[c] = filled(n, f32::NAN)?;
        for y in 0..h as usize {
            for x in 0..w as usize {
                planes[c][y * stride + x] = value(x, y, c, distorted);
            }
        }
    }
    Ok(OwnedPlanarFrame {
        planes,
        strides,
        w,
        h,
        color: color.color(),
        orientation: Orientation::Identity,
    })
}
/// Every pending nonidentity orientation, in EXIF order.
pub const NON_IDENTITY_ORIENTATIONS: [Orientation; 7] = [
    Orientation::FlipH,
    Orientation::Rotate180,
    Orientation::FlipV,
    Orientation::Transpose,
    Orientation::Rotate90,
    Orientation::Transverse,
    Orientation::Rotate270,
];
/// An active NaN/infinity witness in packed linear RGB.
pub fn nonfinite_packed(w: u32, h: u32, sample: f32) -> Result<OwnedPackedFrame, Failure> {
    if sample.is_finite() {
        return Err(fail(
            "fixture",
            "nonfinite witness requires NaN or infinity",
        ));
    }
    let mut f = linear_rgb(w, h, 0, false)?;
    if let Some(v) = f.floats_mut() {
        v[0] = sample;
    }
    Ok(f)
}
/// An active NaN/infinity witness in planar linear RGB.
pub fn nonfinite_planar(w: u32, h: u32, sample: f32) -> Result<OwnedPlanarFrame, Failure> {
    if sample.is_finite() {
        return Err(fail(
            "fixture",
            "nonfinite witness requires NaN or infinity",
        ));
    }
    let mut f = linear_planar(w, h, [0; 3], false)?;
    if let Some(v) = f.plane_mut(0) {
        v[0] = sample;
    }
    Ok(f)
}

/// Standard contract sizes: ordinary, odd, and minimum-sized witnesses.
pub const STANDARD_SIZES: [(u32, u32); 3] = [(64, 64), (67, 53), (8, 8)];
/// Tight or padded encoded reference/distortion pair of arbitrary positive size.
pub fn rgb8_pair(
    w: u32,
    h: u32,
    padding: usize,
) -> Result<(OwnedPackedFrame, OwnedPackedFrame), Failure> {
    Ok((rgb8(w, h, padding, false)?, rgb8(w, h, padding, true)?))
}
/// Tight or padded packed linear reference/distortion pair.
pub fn linear_pair(
    w: u32,
    h: u32,
    padding: usize,
) -> Result<(OwnedPackedFrame, OwnedPackedFrame), Failure> {
    Ok((
        linear_rgb(w, h, padding, false)?,
        linear_rgb(w, h, padding, true)?,
    ))
}
/// Independently strided planar linear reference/distortion pair.
pub fn planar_pair(
    w: u32,
    h: u32,
    padding: [usize; 3],
) -> Result<(OwnedPlanarFrame, OwnedPlanarFrame), Failure> {
    Ok((
        linear_planar(w, h, padding, false)?,
        linear_planar(w, h, padding, true)?,
    ))
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Domain {
    Srgb,
    Linear,
    Planar,
}
#[derive(Clone)]
pub(crate) enum OwnedFrame {
    Packed(OwnedPackedFrame),
    Planar(OwnedPlanarFrame),
}
impl OwnedFrame {
    pub(crate) fn splice_rect(&mut self, r: PixelRect, src: &Self) -> Result<(), Failure> {
        match (self, src) {
            (Self::Packed(d), Self::Packed(s)) => d.splice_rect(r, s),
            (Self::Planar(d), Self::Planar(s)) => d.splice_rect(r, s),
            _ => Err(fail("fixture", "frame domain mismatch in splice_rect")),
        }
    }
    pub(crate) fn view(&self) -> FrameView<'_> {
        match self {
            Self::Packed(f) => f.view(),
            Self::Planar(f) => f.view(),
        }
    }
    pub(crate) fn crop(&self, r: PixelRect) -> Result<FrameView<'_>, Failure> {
        match self {
            Self::Packed(f) => f.crop(r),
            Self::Planar(f) => f.crop(r),
        }
    }
    pub(crate) fn oriented(self, o: Orientation) -> Self {
        match self {
            Self::Packed(f) => Self::Packed(f.with_orientation(o)),
            Self::Planar(f) => Self::Planar(f.with_orientation(o)),
        }
    }
    pub(crate) fn poison_and_drop(self) {
        match self {
            Self::Packed(f) => f.poison_and_drop(),
            Self::Planar(f) => f.poison_and_drop(),
        }
    }
}
impl Domain {
    pub(crate) fn make(
        self,
        size: (u32, u32),
        padded: bool,
        distorted: bool,
    ) -> Result<OwnedFrame, Failure> {
        let (w, h) = size;
        match self {
            Self::Srgb => rgb8(w, h, if padded { 7 } else { 0 }, distorted).map(OwnedFrame::Packed),
            Self::Linear => {
                linear_rgb(w, h, if padded { 5 } else { 0 }, distorted).map(OwnedFrame::Packed)
            }
            Self::Planar => linear_planar(w, h, if padded { [3, 5, 7] } else { [0; 3] }, distorted)
                .map(OwnedFrame::Planar),
        }
    }
}
pub(crate) fn domains(p: &crate::MetricProfile) -> impl Iterator<Item = (Domain, bool)> {
    [
        (Domain::Srgb, p.supports_srgb_packed),
        (Domain::Linear, p.supports_linear_packed),
        (Domain::Planar, p.supports_linear_planar),
    ]
    .into_iter()
}
