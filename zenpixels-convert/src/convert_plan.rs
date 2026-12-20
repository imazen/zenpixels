//! High-level multi-representation conversion router (`ConvertPlan`) complementing
//! packed-only [`PixelPlan`].
//!
//! - [`ConvertPlan::convert_signal`] / [`ConvertPlan::convert_signal_into`] convert any
//!   [`ImageSignalView`] (`Packed` or `Planar`) into a target [`PixelFormat`] or existing
//!   [`PixelSink`]. `Packed` routes directly to [`PixelPlan`]; `Planar` takes a 1-pass
//!   SIMD-accelerated `planar_simd` fast path whenever bit-exact with `RowPlan`, and
//!   otherwise streams through bounded 16-row reconstruction + conversion (zero full-frame
//!   intermediate buffer).
//! - [`ConvertPlan::convert_image`] / [`ConvertPlan::convert_image_into`] convert an
//!   [`ImageView`] and **refuse** images carrying an unresolved [`ColorContribution::Separate`]
//!   spot channel or an unacknowledged [`GroupRole::GainMap`] (unless gain-map rendering is
//!   explicitly requested via `convert_image_with_gain_map` /
//!   `convert_image_into_with_gain_map` / `convert_gain_map` / `convert_gain_map_into`),
//!   preventing silent loss of uncomposited ink plates or HDR gain maps. Callers opting in to
//!   discard separate spots or gain maps convert [`ImageView::primary`] directly via
//!   [`ConvertPlan::convert_signal`] / [`ConvertPlan::convert_signal_into`] (or
//!   `image.primary().convert_to(...)`).

use how_far::Pulse;
use whereat::At;
#[cfg(feature = "gainmap")]
use zenpixels::GainMapView;
use zenpixels::{
    AlphaMode, ChannelKind, ColorContribution, ColorOrigin, GroupRole, HdrMetadata,
    ImageSignalView, ImageView, Orientation, PeakSource, PixelBuf, PixelFormat, PixelSink,
    PixelSource, PlanarView, SampleClaims, SampleType,
};

use crate::error::{ConvertError, err_at};
#[cfg(feature = "gainmap")]
use crate::gainmap::GainMapApplyConfig;
#[cfg(feature = "gainmap")]
use crate::lazy::LazyImageExt;
use crate::lazy::{IntoConvertError, LazyConvertExt};
use crate::plan::{PixelPlan, RefSink, RowPlan, finish_conversion};
use crate::planar::PlanarReconstructionOptions;
use crate::policy::{ConvertPolicy, DepthPolicy};
use crate::pulse::{check_pulse, live_pulse};

struct PlanarHeaderSource<'a> {
    planar: &'a PlanarView<'a>,
    format: &'a PixelFormat,
}

impl PixelSource for PlanarHeaderSource<'_> {
    fn source_width(&self) -> u32 {
        self.planar.width()
    }
    fn source_height(&self) -> u32 {
        self.planar.height()
    }
    fn source_format(&self) -> &PixelFormat {
        self.format
    }
    fn source_claims(&self) -> SampleClaims {
        SampleClaims::NONE
    }
    fn source_hdr(&self) -> HdrMetadata {
        self.planar.hdr()
    }
    fn source_origin(&self) -> Option<&ColorOrigin> {
        self.planar.origin()
    }
    fn source_orientation(&self) -> Orientation {
        self.planar.orientation()
    }
    fn source_row(&self, _: u32) -> &[u8] {
        &[]
    }
}

/// True when direct 1-pass `planar_simd` reconstruction into `dst` is 0-bit identical to
/// `reconstruct_planar_f32 -> RowPlan::convert_row` under `policy`.
fn can_fuse_planar_one_pass(
    planar: &PlanarView<'_>,
    dst: &PixelFormat,
    policy: &ConvertPolicy,
) -> bool {
    let layout = dst.layout();
    if !layout.packing().is_full()
        || !matches!(
            layout.sample(),
            SampleType::F32 | SampleType::U8 | SampleType::U16
        )
    {
        return false;
    }
    if matches!(layout.sample(), SampleType::U8 | SampleType::U16)
        && policy.depth != DepthPolicy::Round
    {
        return false;
    }
    if planar.plane_by_role(zenpixels::PlaneRole::Alpha).is_some()
        && !layout.order().has_alpha_slot()
    {
        return false;
    }
    let Ok(expected) = crate::planar::reconstructed_planar_format(planar, layout) else {
        return false;
    };
    crate::planar::validate_dst_color_compatible(
        expected.color(),
        dst.color(),
        planar.plane_by_role(zenpixels::PlaneRole::Alpha).is_some(),
        layout,
    )
    .is_ok()
}

/// Allocate an output `PixelBuf` for 1-pass planar reconstruction, skipping redundant
/// `AlphaMode::Opaque` pre-fill on freshly allocated `U8` buffers because reconstruction
/// overwrites every pixel (including alpha = 255).
fn alloc_planar_dst_buf(
    width: u32,
    height: u32,
    dst: &PixelFormat,
) -> Result<PixelBuf, At<ConvertError>> {
    let layout = dst.layout();
    if layout.sample() == SampleType::U8 && dst.color().alpha() == AlphaMode::Opaque {
        let total = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(layout.bytes_per_pixel()))
            .ok_or_else(|| err_at(zenpixels::BufferError::InvalidDimensions.into()))?;
        let data = bytemuck::allocation::try_zeroed_vec::<u8>(total)
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        PixelBuf::from_bytes(data, width, height, dst.clone())
            .map_err(|e| err_at((*e.error()).into()))
    } else {
        PixelBuf::new(width, height, dst.clone()).map_err(|e| err_at((*e.error()).into()))
    }
}

pub(crate) fn has_unrendered_group(image: &ImageView<'_>, allow_gain_map: bool) -> bool {
    image.groups_iter().any(|g| match g.role() {
        GroupRole::GainMap { .. } => !allow_gain_map,
        GroupRole::Channel {
            kind: ChannelKind::SpotColor(spot),
            ..
        } => spot.contribution() == ColorContribution::Separate,
        _ => false,
    })
}

/// High-level conversion entry point across packed, planar, and multi-layer images.
///
/// Use [`PixelPlan`] when you already have packed pixels (`PixelView` / `PixelBuf`).
/// Use `ConvertPlan` when handling polymorphic [`ImageSignalView`]s (packed or planar)
/// or multi-group [`ImageView`]s where attached gain maps and uncomposited
/// [`ColorContribution::Separate`] spot plates must never be silently dropped.
pub struct ConvertPlan;

impl ConvertPlan {
    /// Convert any [`ImageSignalView`] (`Packed` or `Planar`) to `dst` using default
    /// planar reconstruction (`PlanarReconstructionOptions::default()`) and automatic HDR peak resolution (`PeakSource::Measured`).
    #[inline]
    pub fn convert_signal(
        src: ImageSignalView<'_>,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_signal_with_options(
            src,
            dst,
            policy,
            PeakSource::Measured,
            PlanarReconstructionOptions::default(),
            None,
        )
    }

    /// Convert any [`ImageSignalView`] (`Packed` or `Planar`) to `dst` with explicit
    /// [`PeakSource`], [`PlanarReconstructionOptions`], and optional [`Pulse`].
    pub fn convert_signal_with_options(
        src: ImageSignalView<'_>,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        planar_options: PlanarReconstructionOptions,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        match src {
            ImageSignalView::Packed(pv) => {
                PixelPlan::convert_with_pulse(&pv, dst, policy, peak, pulse)
            }
            ImageSignalView::Planar(planar) => {
                let live = live_pulse(pulse);
                check_pulse(live)?;
                let f32_fmt = crate::planar::reconstruction_format(&planar)?;
                let mut effective_policy = policy.clone();
                effective_policy.source_claims = SampleClaims::NONE;
                let pixel_plan = PixelPlan::build(&f32_fmt, dst, &effective_policy, peak)?;
                if !pixel_plan.needs_measured_peak_pass(&effective_policy) {
                    let header_source = PlanarHeaderSource {
                        planar: &planar,
                        format: &f32_fmt,
                    };
                    let resolved_peak =
                        pixel_plan.resolve_peak_dyn(&header_source, &effective_policy, live)?;
                    let row_plan = RowPlan::build(&f32_fmt, dst, &effective_policy, resolved_peak)?;
                    if can_fuse_planar_one_pass(&planar, dst, &effective_policy) {
                        let mut out = alloc_planar_dst_buf(planar.width(), planar.height(), dst)?;
                        crate::planar::reconstruct_planar_into_with_pulse(
                            &planar,
                            &mut out.as_view_mut(),
                            &planar_options,
                            pulse,
                        )?;
                        finish_conversion(&row_plan, &header_source, &mut out, &effective_policy);
                        return Ok(out);
                    }
                }
                let strips = planar
                    .strips(16)
                    .map_err(IntoConvertError::into_convert_error)?;
                strips
                    .lazy_reconstruct(planar_options)?
                    .lazy_convert_with_peak(dst, policy, peak)?
                    .collect_buf(pulse)
            }
        }
    }

    /// Convert any [`ImageSignalView`] (`Packed` or `Planar`) directly into an existing
    /// [`PixelSink`] using default planar reconstruction (`PlanarReconstructionOptions::default()`) and `PeakSource::Measured`.
    #[inline]
    pub fn convert_signal_into<D: PixelSink + ?Sized>(
        src: ImageSignalView<'_>,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        Self::convert_signal_into_with_options(
            src,
            dst,
            policy,
            PeakSource::Measured,
            PlanarReconstructionOptions::default(),
            None,
        )
    }

    /// Convert any [`ImageSignalView`] (`Packed` or `Planar`) directly into an existing
    /// [`PixelSink`] with explicit [`PeakSource`], [`PlanarReconstructionOptions`], and
    /// optional [`Pulse`].
    pub fn convert_signal_into_with_options<D: PixelSink + ?Sized>(
        src: ImageSignalView<'_>,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
        planar_options: PlanarReconstructionOptions,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        match src {
            ImageSignalView::Packed(pv) => {
                PixelPlan::convert_into_with_pulse(&pv, dst, policy, peak, pulse)
            }
            ImageSignalView::Planar(planar) => {
                let live = live_pulse(pulse);
                check_pulse(live)?;
                let dst_fmt = dst.sink_format().clone();
                let f32_fmt = crate::planar::reconstruction_format(&planar)?;
                let mut effective_policy = policy.clone();
                effective_policy.source_claims = SampleClaims::NONE;
                let pixel_plan = PixelPlan::build(&f32_fmt, &dst_fmt, &effective_policy, peak)?;
                if !pixel_plan.needs_measured_peak_pass(&effective_policy) {
                    let header_source = PlanarHeaderSource {
                        planar: &planar,
                        format: &f32_fmt,
                    };
                    let resolved_peak =
                        pixel_plan.resolve_peak_dyn(&header_source, &effective_policy, live)?;
                    let row_plan =
                        RowPlan::build(&f32_fmt, &dst_fmt, &effective_policy, resolved_peak)?;
                    if can_fuse_planar_one_pass(&planar, &dst_fmt, &effective_policy) {
                        if (dst.sink_width(), dst.sink_height())
                            != (planar.width(), planar.height())
                        {
                            return Err(err_at(ConvertError::DimensionMismatch));
                        }
                        let mut sink = RefSink(dst);
                        crate::planar::reconstruct_planar_into_sink_with_pulse(
                            &planar,
                            &mut sink,
                            &planar_options,
                            pulse,
                        )?;
                        finish_conversion(&row_plan, &header_source, &mut sink, &effective_policy);
                        return Ok(());
                    }
                }
                let strips = planar
                    .strips(16)
                    .map_err(IntoConvertError::into_convert_error)?;
                strips
                    .lazy_reconstruct(planar_options)?
                    .lazy_convert_with_peak(&dst_fmt, policy, peak)?
                    .pipe_into(dst, pulse)
            }
        }
    }

    /// Convert a multi-group [`ImageView`] to `dst` without silently discarding a gain map or an
    /// unresolved [`ColorContribution::Separate`] spot channel.
    ///
    /// **Safety contract:** Always refuses images carrying a [`GroupRole::GainMap`] or a
    /// [`ChannelKind::SpotColor`] with [`ColorContribution::Separate`] with
    /// `Err(ConvertError::UnsupportedRoute)` (regardless of enabled features). Already-composited
    /// [`ColorContribution::Applied`] spot channels and non-rendering auxiliaries (`Depth`,
    /// `Matte`, `Thermal`, `Data`, other scalar channels) do not block primary conversion.
    ///
    /// To render dual-layer HDR images, use [`Self::convert_image_with_gain_map`] (with the
    /// `gainmap` feature) or [`Self::convert_gain_map`]. To intentionally discard separate spot
    /// channels or gain maps and convert only the primary signal, pass `image.primary()` to
    /// [`Self::convert_signal`] (or `image.primary().convert_to(...)`).
    pub fn convert_image(
        image: &ImageView<'_>,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        if has_unrendered_group(image, false) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        Self::convert_signal(image.primary(), dst, policy)
    }

    /// Convert a multi-group [`ImageView`] directly into an existing [`PixelSink`] without
    /// silently discarding a gain map or an unresolved [`ColorContribution::Separate`] spot
    /// channel.
    ///
    /// To intentionally discard separate spot channels or gain maps and convert only the primary
    /// signal, pass `image.primary()` to [`Self::convert_signal_into`].
    pub fn convert_image_into<D: PixelSink + ?Sized>(
        image: &ImageView<'_>,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        if has_unrendered_group(image, false) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        Self::convert_signal_into(image.primary(), dst, policy)
    }

    /// Convert a multi-group [`ImageView`] to `dst` with optional ISO 21496-1 gain-map rendering
    /// (`gainmap` feature enabled).
    ///
    /// **Safety contract:** Always refuses unresolved [`ColorContribution::Separate`] spot
    /// channels, and refuses an attached [`GroupRole::GainMap`] when `gain_map` is `None`,
    /// returning `Err(ConvertError::UnsupportedRoute)` instead of silently discarding uncomposited
    /// ink or the HDR gain map. Pass `Some(&GainMapApplyConfig::...)` to stream gain-map
    /// reconstruction into `dst` without a full-frame HDR intermediate.
    ///
    /// When a gain map is rendered, uses [`PlanarReconstructionOptions::nearest()`] by default so
    /// output is 0-bit identical to eager `apply_gain_map_with`; use
    /// [`Self::convert_image_with_options`] for explicit chroma upsampling control.
    #[cfg(feature = "gainmap")]
    pub fn convert_image_with_gain_map(
        image: &ImageView<'_>,
        gain_map: Option<&GainMapApplyConfig>,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let has_gain_map = image
            .groups_iter()
            .any(|g| matches!(g.role(), GroupRole::GainMap { .. }));
        let planar_options = if has_gain_map {
            PlanarReconstructionOptions::nearest()
        } else {
            PlanarReconstructionOptions::default()
        };
        Self::convert_image_with_options(
            image,
            gain_map,
            dst,
            policy,
            PeakSource::Measured,
            planar_options,
            None,
        )
    }

    /// Convert a multi-group [`ImageView`] with explicit [`PeakSource`],
    /// [`PlanarReconstructionOptions`], and optional [`Pulse`] (`gainmap` feature enabled).
    ///
    /// Refuses unresolved [`ColorContribution::Separate`] spot channels and unacknowledged
    /// [`GroupRole::GainMap`]s with `Err(ConvertError::UnsupportedRoute)`.
    #[cfg(feature = "gainmap")]
    pub fn convert_image_with_options(
        image: &ImageView<'_>,
        gain_map: Option<&GainMapApplyConfig>,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        planar_options: PlanarReconstructionOptions,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        if has_unrendered_group(image, gain_map.is_some()) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        if let Some(gm_cfg) = gain_map
            && image
                .groups_iter()
                .any(|g| matches!(g.role(), GroupRole::GainMap { .. }))
        {
            image
                .lazy_hdr(gm_cfg, planar_options)?
                .lazy_convert_with_peak(dst, policy, peak)?
                .collect_buf(pulse)
        } else {
            Self::convert_signal_with_options(
                image.primary(),
                dst,
                policy,
                peak,
                planar_options,
                pulse,
            )
        }
    }

    /// Convert a multi-group [`ImageView`] directly into an existing [`PixelSink`] with optional
    /// ISO 21496-1 gain-map rendering (`gainmap` feature enabled).
    ///
    /// Refuses unresolved [`ColorContribution::Separate`] spot channels and unacknowledged
    /// [`GroupRole::GainMap`]s with `Err(ConvertError::UnsupportedRoute)`.
    #[cfg(feature = "gainmap")]
    pub fn convert_image_into_with_gain_map<D: PixelSink + ?Sized>(
        image: &ImageView<'_>,
        gain_map: Option<&GainMapApplyConfig>,
        dst: &mut D,
        policy: &ConvertPolicy,
    ) -> Result<(), At<ConvertError>> {
        let has_gain_map = image
            .groups_iter()
            .any(|g| matches!(g.role(), GroupRole::GainMap { .. }));
        let planar_options = if has_gain_map {
            PlanarReconstructionOptions::nearest()
        } else {
            PlanarReconstructionOptions::default()
        };
        Self::convert_image_into_with_options(
            image,
            gain_map,
            dst,
            policy,
            PeakSource::Measured,
            planar_options,
            None,
        )
    }

    /// Convert a multi-group [`ImageView`] directly into an existing [`PixelSink`] with explicit
    /// [`PeakSource`], [`PlanarReconstructionOptions`], and optional [`Pulse`] (`gainmap` feature enabled).
    ///
    /// Refuses unresolved [`ColorContribution::Separate`] spot channels and unacknowledged
    /// [`GroupRole::GainMap`]s with `Err(ConvertError::UnsupportedRoute)`.
    #[cfg(feature = "gainmap")]
    pub fn convert_image_into_with_options<D: PixelSink + ?Sized>(
        image: &ImageView<'_>,
        gain_map: Option<&GainMapApplyConfig>,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
        planar_options: PlanarReconstructionOptions,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        if has_unrendered_group(image, gain_map.is_some()) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let dst_fmt = dst.sink_format().clone();
        if let Some(gm_cfg) = gain_map
            && image
                .groups_iter()
                .any(|g| matches!(g.role(), GroupRole::GainMap { .. }))
        {
            image
                .lazy_hdr(gm_cfg, planar_options)?
                .lazy_convert_with_peak(&dst_fmt, policy, peak)?
                .pipe_into(dst, pulse)
        } else {
            Self::convert_signal_into_with_options(
                image.primary(),
                dst,
                policy,
                peak,
                planar_options,
                pulse,
            )
        }
    }

    /// Stream-reconstruct and convert a static zero-`Vec` [`GainMapView`] directly to `dst`
    /// without allocating a full-frame intermediate HDR buffer (uses
    /// [`PlanarReconstructionOptions::nearest()`] by default for 0-bit parity with eager
    /// `apply_gain_map_with`).
    #[cfg(feature = "gainmap")]
    pub fn convert_gain_map(
        view: &GainMapView<'_>,
        gm_cfg: &GainMapApplyConfig,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        Self::convert_gain_map_with_options(
            view,
            gm_cfg,
            dst,
            policy,
            peak,
            PlanarReconstructionOptions::nearest(),
            pulse,
        )
    }

    /// Stream-reconstruct and convert a [`GainMapView`] directly to `dst` with explicit
    /// [`PlanarReconstructionOptions`].
    #[cfg(feature = "gainmap")]
    pub fn convert_gain_map_with_options(
        view: &GainMapView<'_>,
        gm_cfg: &GainMapApplyConfig,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
        planar_options: PlanarReconstructionOptions,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        view.lazy_hdr(gm_cfg, planar_options)?
            .lazy_convert_with_peak(dst, policy, peak)?
            .collect_buf(pulse)
    }

    /// Stream-reconstruct and convert a [`GainMapView`] directly into an existing [`PixelSink`]
    /// without allocating a full-frame intermediate HDR buffer (uses
    /// [`PlanarReconstructionOptions::nearest()`] by default).
    #[cfg(feature = "gainmap")]
    pub fn convert_gain_map_into<D: PixelSink + ?Sized>(
        view: &GainMapView<'_>,
        gm_cfg: &GainMapApplyConfig,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        Self::convert_gain_map_into_with_options(
            view,
            gm_cfg,
            dst,
            policy,
            peak,
            PlanarReconstructionOptions::nearest(),
            pulse,
        )
    }

    /// Stream-reconstruct and convert a [`GainMapView`] directly into an existing [`PixelSink`]
    /// with explicit [`PlanarReconstructionOptions`].
    #[cfg(feature = "gainmap")]
    pub fn convert_gain_map_into_with_options<D: PixelSink + ?Sized>(
        view: &GainMapView<'_>,
        gm_cfg: &GainMapApplyConfig,
        dst: &mut D,
        policy: &ConvertPolicy,
        peak: PeakSource,
        planar_options: PlanarReconstructionOptions,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let dst_fmt = dst.sink_format().clone();
        view.lazy_hdr(gm_cfg, planar_options)?
            .lazy_convert_with_peak(&dst_fmt, policy, peak)?
            .pipe_into(dst, pulse)
    }
}
