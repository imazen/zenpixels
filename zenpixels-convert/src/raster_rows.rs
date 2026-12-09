//! Concrete row reconstruction shared by eager and lazy gain-map routes.
use crate::{
    error::{ConvertError, err_at},
    planar::{PlanarReconstructionOptions, reconstruct_rows, reconstruction_format},
};
use whereat::At;
use zenpixels::{
    AlphaMode, ColorSpace, ImageSignalView, PixelFormat, PixelViewMut, PlanarView, PlaneRole,
    SignalRange,
};

pub(crate) fn raster_format(src: &ImageSignalView<'_>) -> Result<PixelFormat, At<ConvertError>> {
    match src {
        ImageSignalView::Packed(p) => Ok(p.format().clone()),
        ImageSignalView::Planar(p) => {
            let planar = reconstruction_view(p);
            let format = reconstruction_format(&planar)?;
            if matches!(p.color(), None | Some(ColorSpace::Untagged { .. })) {
                PixelFormat::new(
                    format.layout(),
                    ColorSpace::untagged(format.layout().channels() as u8, AlphaMode::None),
                )
                .map_err(|e| err_at((*e.error()).into()))
            } else {
                Ok(format)
            }
        }
    }
}

#[inline(never)]
pub(crate) fn copy_raster_row(
    src: &ImageSignalView<'_>,
    y: u32,
    format: &PixelFormat,
    dst: &mut [u8],
) -> Result<(), At<ConvertError>> {
    match src {
        ImageSignalView::Packed(p) => {
            let row = p.row(y);
            if row.len() != dst.len() {
                return Err(err_at(ConvertError::DimensionMismatch));
            }
            dst.copy_from_slice(row);
            Ok(())
        }
        ImageSignalView::Planar(p) => {
            let planar = reconstruction_view(p);
            let stride = dst.len();
            let mut out = PixelViewMut::new(dst, p.width(), 1, stride, format)
                .map_err(|e| err_at((*e.error()).into()))?;
            reconstruct_rows(
                &planar,
                y,
                &mut out,
                &PlanarReconstructionOptions::nearest(),
            )
        }
    }
}

fn reconstruction_view<'a>(src: &'a PlanarView<'_>) -> PlanarView<'a> {
    let mut planar = src.reborrow();
    if matches!(src.color(), None | Some(ColorSpace::Untagged { .. })) {
        let gray = planar
            .planes()
            .iter()
            .all(|p| p.format().role() == PlaneRole::Y);
        // Raw codes are normalized/reconstructed without transfer conversion. This
        // temporary working interpretation supplies only the primary/matrix model.
        planar = planar.with_color(if gray {
            ColorSpace::GRAY_SRGB
        } else {
            ColorSpace::SRGB
        });
        if planar.effective_range().is_none() {
            planar = planar.with_range_override(SignalRange::Full);
        }
    }
    planar
}
