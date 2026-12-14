//! Borrowed image input views ([`FrameView`]) for packed and planar pixels.
use crate::resource::{FrameLayoutSpec, FrameSpec, ResourceQuery};
use crate::{ErrorKind, EvalOpts, MetricError, MetricResult, fail};
use alloc::vec::Vec;
use zenpixels::{
    HdrMetadata, PixelFormat, PixelRect, PixelView, PlanarView, PlaneFormat, PlaneRole, SampleType,
};

/// Borrowed image input for quality metrics, wrapping either packed pixels
/// ([`PixelView`]) or separate planes ([`PlanarView`]).
///
/// Construct with `FrameView::from(pixel_view)`, `FrameView::from(planar_view)`,
/// or `FrameView::from(image_signal_view)`.
///
/// `FrameView` preserves exact pixel layout, row strides, and color space.
/// Metrics never silently convert color spaces or apply pending EXIF rotations;
/// normalize orientation first (for example via `zenpixels-convert`) if needed.
#[derive(Clone, Debug)]
// Borrowed planar descriptors intentionally stay inline; boxing would make
// simple frame admission allocate.
#[allow(clippy::large_enum_variant)]
#[non_exhaustive]
pub enum FrameView<'a> {
    /// Packed samples with their original stride and pixel interpretation.
    Packed(PixelView<'a>),
    /// Native planes with independent strides and shared interpretation.
    Planar(PlanarView<'a>),
}

impl<'a> FrameView<'a> {
    /// Storage dimensions in pixels. Checked entry points refuse pending
    /// nonidentity orientation.
    pub fn size(&self) -> (u32, u32) {
        match self {
            Self::Packed(p) => (p.width(), p.height()),
            Self::Planar(p) => (p.width(), p.height()),
        }
    }

    /// Storage width in pixels.
    pub fn width(&self) -> u32 {
        self.size().0
    }

    /// Storage height in pixels.
    pub fn height(&self) -> u32 {
        self.size().1
    }

    /// Attached HDR display metadata (mastering display and content light
    /// levels), or an empty `HdrMetadata::default()` when none is attached.
    pub fn hdr(&self) -> HdrMetadata {
        match self {
            Self::Packed(p) => p.hdr(),
            Self::Planar(p) => p.hdr(),
        }
    }

    /// Borrow attached HDR display metadata, or `None` when none is attached.
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        match self {
            Self::Packed(p) => p.hdr_ref(),
            Self::Planar(p) => p.hdr_ref(),
        }
    }

    /// Zero-copy strided sub-view for `rect`, preserving interpretation and
    /// composing planar subsampling origin. Refuses pending nonidentity
    /// orientation or invalid/out-of-bounds rectangles.
    #[track_caller]
    pub fn crop(&self, rect: PixelRect) -> MetricResult<FrameView<'a>> {
        admit_orientation(self)?;
        if rect.width == 0 || rect.height == 0 {
            return fail(MetricError::new(ErrorKind::InvalidInput));
        }
        let (w, h) = self.size();
        if rect.x.checked_add(rect.width).is_none_or(|x| x > w)
            || rect.y.checked_add(rect.height).is_none_or(|y| y > h)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        match self {
            Self::Packed(p) => p
                .crop(rect)
                .map(Self::Packed)
                .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e)),
            Self::Planar(p) => p
                .crop(rect)
                .map(Self::Planar)
                .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e)),
        }
    }

    /// Borrow the underlying [`zenpixels::ImageSignalView`] (`Packed` or `Planar`).
    #[inline]
    pub fn as_signal(&self) -> zenpixels::ImageSignalView<'a> {
        match self {
            Self::Packed(p) => zenpixels::ImageSignalView::Packed(p.clone()),
            Self::Planar(p) => zenpixels::ImageSignalView::Planar(p.clone()),
        }
    }
}

impl<'a> From<PixelView<'a>> for FrameView<'a> {
    #[inline]
    fn from(view: PixelView<'a>) -> Self {
        Self::Packed(view)
    }
}

impl<'a> From<PlanarView<'a>> for FrameView<'a> {
    #[inline]
    fn from(view: PlanarView<'a>) -> Self {
        Self::Planar(view)
    }
}

impl<'a> From<zenpixels::ImageSignalView<'a>> for FrameView<'a> {
    /// Preserve primary interpretation while converting a [`zenpixels::ImageSignalView`] infallibly.
    #[inline]
    fn from(view: zenpixels::ImageSignalView<'a>) -> Self {
        match view {
            zenpixels::ImageSignalView::Packed(p) => Self::Packed(p),
            zenpixels::ImageSignalView::Planar(p) => Self::Planar(p),
        }
    }
}

impl<'a> From<FrameView<'a>> for zenpixels::ImageSignalView<'a> {
    /// Unwrap a [`FrameView`] back into its underlying [`zenpixels::ImageSignalView`] infallibly.
    #[inline]
    fn from(view: FrameView<'a>) -> Self {
        match view {
            FrameView::Packed(p) => Self::Packed(p),
            FrameView::Planar(p) => Self::Planar(p),
        }
    }
}

/// Zero-copy borrow of a [`FrameView`] or an owned normalized [`zenpixels::PixelBuf`].
#[cfg(any(feature = "alpha", feature = "convert"))]
#[derive(Clone, Debug)]
pub struct NormalizedFrame<'a>(Result<zenpixels::PixelBuf, FrameView<'a>>);

#[cfg(any(feature = "alpha", feature = "convert"))]
impl<'a> NormalizedFrame<'a> {
    #[inline]
    pub(crate) const fn borrowed(v: FrameView<'a>) -> Self {
        Self(Err(v))
    }

    #[inline]
    pub(crate) const fn owned(b: zenpixels::PixelBuf) -> Self {
        Self(Ok(b))
    }

    /// Borrow the normalized frame as a [`FrameView`] for scoring.
    #[inline]
    pub fn as_view(&self) -> FrameView<'_> {
        match &self.0 {
            Ok(b) => FrameView::from(b.as_view()),
            Err(v) => v.clone(),
        }
    }

    /// `true` if alpha normalization allocated a composited buffer; `false` on zero-copy passthrough.
    #[inline]
    pub const fn is_composited(&self) -> bool {
        self.0.is_ok()
    }

    /// `true` if conversion allocated a buffer; `false` on zero-copy passthrough.
    #[inline]
    pub const fn is_converted(&self) -> bool {
        self.0.is_ok()
    }

    /// Extract the owned [`zenpixels::PixelBuf`], or `None` on zero-copy passthrough.
    #[inline]
    pub fn into_owned(self) -> Option<zenpixels::PixelBuf> {
        self.0.ok()
    }
}

#[cfg(any(feature = "alpha", feature = "convert"))]
#[track_caller]
pub(crate) fn map_convert_err(
    err: whereat::At<zenpixels_convert::ConvertError>,
) -> whereat::At<MetricError> {
    use zenpixels_convert::ConvertError as C;
    let kind = match err.error() {
        C::AllocationFailed => ErrorKind::Resource,
        C::Cancelled(r) => ErrorKind::Stopped(*r),
        C::DimensionMismatch => ErrorKind::DimensionMismatch,
        C::InvalidFormat(_) | C::InvalidLayout(_) | C::Buffer(_) => ErrorKind::InvalidInput,
        _ => ErrorKind::UnsupportedInput,
    };
    MetricError::from_located(kind, err)
}

#[track_caller]
pub(crate) fn admit_query_geometry(w: u32, h: u32, query: &ResourceQuery<'_>) -> MetricResult<()> {
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput));
    }
    let px = u64::from(w) * u64::from(h);
    if query.max_pixels().is_some_and(|n| px > n) {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    if query.map_request().is_invalid() {
        return fail(MetricError::new(ErrorKind::InvalidConfig));
    }
    Ok(())
}

#[track_caller]
pub(crate) fn admit_spec_query(spec: &FrameSpec, query: &ResourceQuery<'_>) -> MetricResult<()> {
    admit_query_geometry(spec.width(), spec.height(), query)?;
    if !spec.orientation().is_identity() {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("normalize pending orientation before scoring"),
        );
    }
    Ok(())
}

#[track_caller]
pub(crate) fn admit_orientation(v: &FrameView<'_>) -> MetricResult<()> {
    let identity = match v {
        FrameView::Packed(p) => p.orientation().is_identity(),
        FrameView::Planar(p) => p.orientation().is_identity(),
    };
    if !identity {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("normalize pending orientation before scoring"),
        );
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct BoundPlane {
    format: PlaneFormat,
    size: (u32, u32),
    phase: (u32, u32),
}

impl BoundPlane {
    const fn placeholder() -> Self {
        Self {
            format: PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            size: (0, 0),
            phase: (0, 0),
        }
    }
}

/// Inline up to 4 planes (Gray/RGB/RGBA/YUV/YUVA/CMYK) to avoid heap allocation
/// in `prepare_reference`, `prepare_region`, and `prepare_patch_session`.
#[derive(Clone)]
enum BoundPlanes {
    Inline { planes: [BoundPlane; 4], len: u8 },
    Spilled(Vec<BoundPlane>),
}

impl BoundPlanes {
    fn from_iter_exact(
        len: usize,
        iter: impl Iterator<Item = MetricResult<BoundPlane>>,
    ) -> MetricResult<Self> {
        if len <= 4 {
            let mut planes = [BoundPlane::placeholder(); 4];
            let mut count = 0usize;
            for item in iter {
                let plane = item?;
                debug_assert!(count < 4);
                planes[count] = plane;
                count += 1;
            }
            Ok(Self::Inline {
                planes,
                len: count as u8,
            })
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource)))?;
            for item in iter {
                v.push(item?);
            }
            Ok(Self::Spilled(v))
        }
    }

    fn as_slice(&self) -> &[BoundPlane] {
        match self {
            Self::Inline { planes, len } => &planes[..usize::from(*len)],
            Self::Spilled(v) => v.as_slice(),
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn iter(&self) -> core::slice::Iter<'_, BoundPlane> {
        self.as_slice().iter()
    }
}

fn phase(f: PlaneFormat, origin: (u32, u32)) -> (u32, u32) {
    let (sx, sy) = f.subsampling_divisors();
    (origin.0 % u32::from(sx), origin.1 % u32::from(sy))
}

#[derive(Clone)]
enum Binding {
    Packed(PixelFormat),
    Planar {
        planes: BoundPlanes,
        origin: (u32, u32),
        chroma: zenpixels::ChromaSiting,
        color: Option<zenpixels::ColorSpace>,
        matrix: Option<zenpixels::MatrixCoefficients>,
        range: Option<zenpixels::SignalRange>,
        alpha: Option<zenpixels::AlphaMode>,
    },
}

#[derive(Clone)]
pub(crate) struct FrameBinding {
    size: (u32, u32),
    kind: Binding,
}

impl FrameBinding {
    pub(crate) fn new(v: &FrameView<'_>) -> MetricResult<Self> {
        admit_orientation(v)?;
        let kind = match v {
            FrameView::Packed(p) => Binding::Packed(p.format().clone()),
            FrameView::Planar(p) => {
                let origin = p.crop_origin();
                let planes = BoundPlanes::from_iter_exact(
                    p.planes().len(),
                    p.planes().iter().map(|v| {
                        Ok(BoundPlane {
                            format: v.format(),
                            size: (v.width(), v.height()),
                            phase: phase(v.format(), origin),
                        })
                    }),
                )?;
                Binding::Planar {
                    planes,
                    origin,
                    chroma: p.chroma_siting(),
                    color: p.color().cloned(),
                    matrix: p.matrix_coefficients(),
                    range: p.effective_range(),
                    alpha: p.effective_alpha(),
                }
            }
        };
        Ok(Self {
            size: v.size(),
            kind,
        })
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    pub(crate) fn to_frame_spec(&self) -> FrameSpec {
        let (w, h) = self.size;
        match &self.kind {
            Binding::Packed(fmt) => FrameSpec::packed(w, h, fmt.clone()),
            Binding::Planar {
                planes,
                origin,
                chroma,
                color,
                matrix,
                range,
                alpha,
            } => {
                let mut fmts = [PlaneFormat::new(PlaneRole::Y, SampleType::U8); 4];
                let mut spec = if planes.len() <= 4 {
                    for (i, p) in planes.iter().enumerate() {
                        fmts[i] = p.format;
                    }
                    FrameSpec::planar(w, h, &fmts[..planes.len()])
                } else {
                    let v: Vec<PlaneFormat> = planes.iter().map(|p| p.format).collect();
                    FrameSpec::planar(w, h, &v)
                };
                spec = spec.with_chroma_siting(*chroma).with_crop_origin(*origin);
                if let Some(c) = color {
                    spec = spec.with_color(c.clone());
                }
                if let Some(m) = matrix {
                    spec = spec.with_matrix(*m);
                }
                if let Some(r) = range {
                    spec = spec.with_range(*r);
                }
                if let Some(a) = alpha {
                    spec = spec.with_alpha(*a);
                }
                spec
            }
        }
    }

    #[track_caller]
    pub(crate) fn admit_spec(&self, spec: &FrameSpec) -> MetricResult<()> {
        if !spec.orientation().is_identity() {
            return fail(
                MetricError::new(ErrorKind::UnsupportedInput)
                    .with_message("normalize pending orientation before scoring"),
            );
        }
        if self.size != spec.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        match (&self.kind, spec.layout()) {
            (Binding::Packed(f), FrameLayoutSpec::Packed(v)) if f == v => Ok(()),
            (
                Binding::Planar {
                    planes,
                    chroma,
                    color,
                    matrix,
                    range,
                    alpha,
                    ..
                },
                FrameLayoutSpec::Planar(v),
            ) => {
                if planes.len() != v.planes().len()
                    || *chroma != v.chroma_siting()
                    || color.as_ref() != v.color()
                    || *matrix != v.matrix_coefficients()
                    || *range != v.signal_range()
                    || *alpha != v.alpha_mode()
                    || planes.iter().zip(v.planes()).any(|(b, p)| b.format != *p)
                {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                }
                if planes
                    .iter()
                    .zip(v.planes())
                    .any(|(b, p)| b.phase != phase(*p, v.crop_origin()))
                {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                }
                Ok(())
            }
            _ => fail(MetricError::new(ErrorKind::UnsupportedInput)),
        }
    }

    #[track_caller]
    pub(crate) fn admit_region_rect(
        &self,
        r: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<()> {
        admit_query_geometry(r.width, r.height, query)?;
        if r.x.checked_add(r.width).is_none_or(|x| x > self.size.0)
            || r.y.checked_add(r.height).is_none_or(|y| y > self.size.1)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        if let Binding::Planar { planes, origin, .. } = &self.kind {
            let overflow = || whereat::at(MetricError::new(ErrorKind::DimensionMismatch));
            let new_origin = (
                origin.0.checked_add(r.x).ok_or_else(overflow)?,
                origin.1.checked_add(r.y).ok_or_else(overflow)?,
            );
            for b in planes.iter() {
                b.format
                    .cropped_plane_dimensions(PixelRect::new(
                        new_origin.0,
                        new_origin.1,
                        r.width,
                        r.height,
                    ))
                    .ok_or_else(overflow)?;
            }
        }
        Ok(())
    }

    #[track_caller]
    pub(crate) fn admit_patch_query(
        &self,
        r: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<()> {
        admit_query_geometry(r.width, r.height, query)?;
        if r.x.checked_add(r.width).is_none_or(|x| x > self.size.0)
            || r.y.checked_add(r.height).is_none_or(|y| y > self.size.1)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let patch_spec = query.effective_candidate();
        if !patch_spec.orientation().is_identity() {
            return fail(
                MetricError::new(ErrorKind::UnsupportedInput)
                    .with_message("normalize pending orientation before scoring"),
            );
        }
        if patch_spec.size() != (r.width, r.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        if let Binding::Planar { planes, .. } = &self.kind {
            for b in planes.iter() {
                let (sx, sy) = b.format.subsampling_divisors();
                if sx > 1 || sy > 1 {
                    let sx_u = u32::from(sx);
                    let sy_u = u32::from(sy);
                    let x_end = r.x + r.width;
                    let y_end = r.y + r.height;
                    let aligned = r.x.is_multiple_of(sx_u)
                        && r.y.is_multiple_of(sy_u)
                        && (x_end.is_multiple_of(sx_u) || x_end == self.size.0)
                        && (y_end.is_multiple_of(sy_u) || y_end == self.size.1);
                    if !aligned {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_message(
                            "subsampled patch region must align to chroma grid or frame edge",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    #[track_caller]
    pub(crate) fn admit(&self, v: &FrameView<'_>) -> MetricResult<()> {
        admit_orientation(v)?;
        if self.size != v.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        match (&self.kind, v) {
            (Binding::Packed(f), FrameView::Packed(v)) if f == v.format() => Ok(()),
            (
                Binding::Planar {
                    planes,
                    chroma,
                    color,
                    matrix,
                    range,
                    alpha,
                    ..
                },
                FrameView::Planar(v),
            ) => {
                if planes.len() != v.planes().len()
                    || *chroma != v.chroma_siting()
                    || color.as_ref() != v.color()
                    || *matrix != v.matrix_coefficients()
                    || *range != v.effective_range()
                    || *alpha != v.effective_alpha()
                    || planes
                        .iter()
                        .zip(v.planes())
                        .any(|(b, p)| b.format != p.format())
                {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                }
                if planes
                    .iter()
                    .zip(v.planes())
                    .any(|(b, p)| b.size != (p.width(), p.height()))
                {
                    return fail(MetricError::new(ErrorKind::DimensionMismatch));
                }
                if planes
                    .iter()
                    .zip(v.planes())
                    .any(|(b, p)| b.phase != phase(p.format(), v.crop_origin()))
                {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                }
                Ok(())
            }
            _ => fail(MetricError::new(ErrorKind::UnsupportedInput)),
        }
    }

    /// Zero-allocation admission for a dirty-rectangle patch against the bound
    /// full frame, checking bounds, format, metadata, plane dimensions, and
    /// composed subsampling phase without heap allocation.
    #[track_caller]
    pub(crate) fn admit_patch(
        &self,
        r: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<()> {
        crate::metric::admit_geometry(r.width, r.height, opts)?;
        admit_orientation(patch)?;
        if r.x.checked_add(r.width).is_none_or(|x| x > self.size.0)
            || r.y.checked_add(r.height).is_none_or(|y| y > self.size.1)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        if patch.size() != (r.width, r.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        match (&self.kind, patch) {
            (Binding::Packed(f), FrameView::Packed(v)) if f == v.format() => Ok(()),
            (
                Binding::Planar {
                    planes,
                    origin,
                    chroma,
                    color,
                    matrix,
                    range,
                    alpha,
                },
                FrameView::Planar(v),
            ) => {
                if planes.len() != v.planes().len()
                    || *chroma != v.chroma_siting()
                    || color.as_ref() != v.color()
                    || *matrix != v.matrix_coefficients()
                    || *range != v.effective_range()
                    || *alpha != v.effective_alpha()
                {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                }
                let overflow = || whereat::at(MetricError::new(ErrorKind::DimensionMismatch));
                let new_origin = (
                    origin.0.checked_add(r.x).ok_or_else(overflow)?,
                    origin.1.checked_add(r.y).ok_or_else(overflow)?,
                );
                let full = r.x == 0 && r.y == 0 && (r.width, r.height) == self.size;
                for (b, p) in planes.iter().zip(v.planes()) {
                    if b.format != p.format() {
                        return fail(MetricError::new(ErrorKind::UnsupportedInput));
                    }
                    let (sx, sy) = b.format.subsampling_divisors();
                    if sx > 1 || sy > 1 {
                        let sx_u = u32::from(sx);
                        let sy_u = u32::from(sy);
                        let x_end = r.x + r.width;
                        let y_end = r.y + r.height;
                        let aligned = r.x.is_multiple_of(sx_u)
                            && r.y.is_multiple_of(sy_u)
                            && (x_end.is_multiple_of(sx_u) || x_end == self.size.0)
                            && (y_end.is_multiple_of(sy_u) || y_end == self.size.1);
                        if !aligned {
                            return fail(MetricError::new(ErrorKind::InvalidInput).with_message(
                                "subsampled patch region must align to chroma grid or frame edge",
                            ));
                        }
                    }
                    let expected_size = if full {
                        b.size
                    } else {
                        b.format
                            .cropped_plane_dimensions(PixelRect::new(
                                new_origin.0,
                                new_origin.1,
                                r.width,
                                r.height,
                            ))
                            .ok_or_else(overflow)?
                    };
                    if (p.width(), p.height()) != expected_size {
                        return fail(MetricError::new(ErrorKind::DimensionMismatch));
                    }
                    if phase(b.format, new_origin) != phase(p.format(), v.crop_origin()) {
                        return fail(MetricError::new(ErrorKind::UnsupportedInput));
                    }
                }
                Ok(())
            }
            _ => fail(MetricError::new(ErrorKind::UnsupportedInput)),
        }
    }

    pub(crate) fn region(&self, r: PixelRect, opts: EvalOpts<'_>) -> MetricResult<Self> {
        crate::metric::admit_geometry(r.width, r.height, opts)?;
        if r.x.checked_add(r.width).is_none_or(|x| x > self.size.0)
            || r.y.checked_add(r.height).is_none_or(|y| y > self.size.1)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let kind = match &self.kind {
            Binding::Packed(f) => Binding::Packed(f.clone()),
            Binding::Planar {
                planes,
                origin,
                chroma,
                color,
                matrix,
                range,
                alpha,
            } => {
                let overflow = || whereat::at(MetricError::new(ErrorKind::DimensionMismatch));
                let new_origin = (
                    origin.0.checked_add(r.x).ok_or_else(overflow)?,
                    origin.1.checked_add(r.y).ok_or_else(overflow)?,
                );
                let full = r.x == 0 && r.y == 0 && (r.width, r.height) == self.size;
                let child = BoundPlanes::from_iter_exact(
                    planes.len(),
                    planes.iter().map(|p| {
                        let size = if full {
                            p.size
                        } else {
                            p.format
                                .cropped_plane_dimensions(PixelRect::new(
                                    new_origin.0,
                                    new_origin.1,
                                    r.width,
                                    r.height,
                                ))
                                .ok_or_else(overflow)?
                        };
                        Ok(BoundPlane {
                            format: p.format,
                            size,
                            phase: phase(p.format, new_origin),
                        })
                    }),
                )?;
                Binding::Planar {
                    planes: child,
                    origin: new_origin,
                    chroma: *chroma,
                    color: color.clone(),
                    matrix: *matrix,
                    range: *range,
                    alpha: *alpha,
                }
            }
        };
        Ok(Self {
            size: (r.width, r.height),
            kind,
        })
    }
}
