//! Concrete row reconstruction shared by eager and lazy gain-map routes.
use crate::{
    error::{ConvertError, err_at},
    planar::{PlanarReconstructionOptions, reconstruct_rows, reconstruction_format},
};
use whereat::At;
use zenpixels::{
    AlphaMode, ColorSpace, PixelFormat, PixelViewMut, PlanarView, PlaneRole, RasterView,
    SignalRange,
};

pub(crate) fn raster_format(src: &RasterView<'_>) -> Result<PixelFormat, At<ConvertError>> {
    if let Some(f) = src.format() {
        return Ok(f.clone());
    }
    let planar = reconstruction_view(src)?;
    let format = reconstruction_format(&planar)?;
    if matches!(src.color(), None | Some(ColorSpace::Untagged { .. })) {
        PixelFormat::new(
            format.layout(),
            ColorSpace::Untagged {
                total_channels: format.layout().channels() as u8,
                alpha: AlphaMode::None,
            },
        )
        .map_err(|e| err_at((*e.error()).into()))
    } else {
        Ok(format)
    }
}

#[inline(never)]
pub(crate) fn copy_raster_row(
    src: &RasterView<'_>,
    y: u32,
    format: &PixelFormat,
    dst: &mut [u8],
) -> Result<(), At<ConvertError>> {
    if let Some(g) = src.interleaved() {
        let row = g.row_bytes_slice(y);
        if row.len() != dst.len() {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        dst.copy_from_slice(row);
        return Ok(());
    }
    let planar = reconstruction_view(src)?;
    let stride = dst.len();
    let mut out = PixelViewMut::new(dst, src.width(), 1, stride, format)
        .map_err(|e| err_at((*e.error()).into()))?;
    reconstruct_rows(
        &planar,
        y,
        &mut out,
        &PlanarReconstructionOptions::nearest(),
    )
}

fn reconstruction_view<'a>(src: &'a RasterView<'_>) -> Result<PlanarView<'a>, At<ConvertError>> {
    let mut planar = src
        .as_planar_view()
        .map_err(|e| err_at((*e.error()).into()))?;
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
    Ok(planar)
}
