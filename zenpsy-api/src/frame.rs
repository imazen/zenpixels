//! Unified, interpretation-preserving metric input and private prepared bindings.
use crate::{ErrorKind, EvalOpts, MetricError, MetricResult, fail};
use alloc::vec::Vec;
use zenpixels::{PixelFormat, PixelRect, PixelView, PlanarView, PlaneFormat};

/// A borrowed packed or native planar image. No conversion, orientation
/// normalization, white anchor, or display rendering is inferred.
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
impl FrameView<'_> {
    /// Storage dimensions in pixels. Checked entry points refuse pending
    /// nonidentity orientation.
    pub fn size(&self) -> (u32, u32) {
        match self {
            Self::Packed(p) => (p.width(), p.height()),
            Self::Planar(p) => (p.width(), p.height()),
        }
    }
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
struct BoundPlane {
    format: PlaneFormat,
    size: (u32, u32),
    phase: (u32, u32),
}
fn phase(f: PlaneFormat, origin: (u32, u32)) -> (u32, u32) {
    let (sx, sy) = f.subsampling_divisors();
    (origin.0 % u32::from(sx), origin.1 % u32::from(sy))
}
enum Binding {
    Packed(PixelFormat),
    Planar {
        planes: Vec<BoundPlane>,
        origin: (u32, u32),
        chroma: zenpixels::ChromaSiting,
        color: Option<zenpixels::ColorSpace>,
        matrix: Option<zenpixels::MatrixCoefficients>,
        range: Option<zenpixels::SignalRange>,
        alpha: Option<zenpixels::AlphaMode>,
    },
}
pub(crate) struct FrameBinding {
    size: (u32, u32),
    kind: Binding,
}
fn reserve_planes(n: usize) -> MetricResult<Vec<BoundPlane>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| whereat::at(MetricError::from_detail(ErrorKind::Resource, e)))?;
    Ok(v)
}
impl FrameBinding {
    pub(crate) fn new(v: &FrameView<'_>) -> MetricResult<Self> {
        admit_orientation(v)?;
        let kind = match v {
            FrameView::Packed(p) => Binding::Packed(p.format().clone()),
            FrameView::Planar(p) => {
                let origin = p.crop_origin();
                let mut planes = reserve_planes(p.planes().len())?;
                planes.extend(p.planes().iter().map(|v| BoundPlane {
                    format: v.format(),
                    size: (v.width(), v.height()),
                    phase: phase(v.format(), origin),
                }));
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
                let mut child = reserve_planes(planes.len())?;
                for p in planes {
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
                    child.push(BoundPlane {
                        format: p.format,
                        size,
                        phase: phase(p.format, new_origin),
                    });
                }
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

impl<'a> TryFrom<zenpixels::RasterView<'a>> for FrameView<'a> {
    type Error = whereat::At<MetricError>;
    /// Preserve primary interpretation while narrowing an erased resident raster.
    /// Cross-band rasters must first be supplied as contiguous strips or regions.
    fn try_from(view: zenpixels::RasterView<'a>) -> Result<Self, Self::Error> {
        let planar = matches!(view.info().signal, zenpixels::SignalInfo::Planar(_));
        if planar {
            view.into_planar_view().map(Self::Planar)
        } else {
            view.into_pixel_view().map(Self::Packed)
        }
        .map_err(|e| MetricError::from_located(ErrorKind::UnsupportedInput, e))
    }
}
