//! Zero-GAT lending strip conversion, planar reconstruction, gain-map application,
//! and forward planar capture (`LazyReconstruct`, `LazyConvert`, `LazyGainMap`,
//! `LazyCapture`) with bounded row scratch and direct destination fusion.
//!
//! Resident replay factories choose strips near 64 KiB. One-pass producers may
//! supply arbitrary strip heights; reusable scratch grows fallibly to the largest
//! supplied strip. Memory follows strip size and lookahead, not frame height.

use crate::error::err_at;
use crate::planar_capture::{
    CaptureScratch, PlanarCaptureOptions, PlanarCapturePlan, PlanarCaptureSpec,
};
use crate::pulse::{check_pulse, live_pulse, step_pulse};
use crate::{ConvertError, ConvertPolicy, PixelPlan, PlanarReconstructionOptions, RowPlan};
use alloc::borrow::Cow;
use how_far::Pulse;
use whereat::At;
use zenpixels::*;

/// Preserve a source failure as a located conversion failure.
pub trait IntoConvertError {
    /// Convert without losing cancellation or the underlying error category.
    fn into_convert_error(self) -> At<ConvertError>;
}
impl IntoConvertError for At<BufferError> {
    fn into_convert_error(self) -> At<ConvertError> {
        self.map_error(ConvertError::from)
    }
}
impl IntoConvertError for At<ConvertError> {
    fn into_convert_error(self) -> At<ConvertError> {
        self
    }
}

trait ErasedStrips {
    fn next(&mut self) -> Result<Option<StripEntry<'_>>, At<ConvertError>>;
}
struct Bridge<'a, S>(&'a mut S);
impl<S: StripSource> ErasedStrips for Bridge<'_, S>
where
    S::Error: IntoConvertError,
{
    fn next(&mut self) -> Result<Option<StripEntry<'_>>, At<ConvertError>> {
        self.0
            .next_strip()
            .map_err(IntoConvertError::into_convert_error)
    }
}

#[derive(Clone)]
struct Header {
    width: u32,
    height: u32,
    orientation: Orientation,
    claims: SampleClaims,
    hdr: HdrMetadata,
    origin: Option<ColorOrigin>,
}
impl Header {
    fn new(info: &FrameInfo<'_>) -> Self {
        Self {
            width: info.width,
            height: info.height,
            orientation: info.orientation,
            claims: info.claims,
            hdr: info.hdr.clone(),
            origin: info.origin.as_deref().cloned(),
        }
    }
    fn info<'a>(&'a self, format: &'a PixelFormat) -> FrameInfo<'a> {
        FrameInfo::new(
            self.width,
            self.height,
            SignalInfo::Packed(Cow::Borrowed(format)),
        )
        .with_orientation(self.orientation)
        .with_claims(self.claims)
        .with_hdr(self.hdr.clone())
        .with_origin(self.origin.as_ref().map(Cow::Borrowed))
    }
    fn view<'a>(
        &'a self,
        bytes: &'a [u8],
        rows: u32,
        format: &'a PixelFormat,
    ) -> Result<Strip<'a>, At<ConvertError>> {
        self.view_strided(
            bytes,
            rows,
            strip_bytes(self.width, rows, format.layout().bytes_per_pixel())?.0,
            format,
        )
    }
    fn view_strided<'a>(
        &'a self,
        bytes: &'a [u8],
        rows: u32,
        stride: usize,
        format: &'a PixelFormat,
    ) -> Result<Strip<'a>, At<ConvertError>> {
        let mut v = PixelView::new(bytes, self.width, rows, stride, format)
            .map_err(IntoConvertError::into_convert_error)?
            .with_assumed_claims(self.claims)
            .with_hdr(self.hdr.clone())
            .with_orientation(self.orientation);
        if let Some(origin) = &self.origin {
            v = v.with_origin(origin);
        }
        let band = v
            .bands()
            .next()
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        Ok(Strip::Packed(band))
    }
}

pub(crate) fn info_format(info: &FrameInfo<'_>) -> Result<PixelFormat, At<ConvertError>> {
    match &info.signal {
        SignalInfo::Packed(f) => Ok(f.as_ref().clone()),
        SignalInfo::Planar(p) => {
            // Derive the same checked 1x1 descriptor without allocating plane pixels.
            #[repr(align(64))]
            struct Sample([u8; 64]);
            let sample = Sample([0; 64]);
            let formats = p.planes.as_ref();
            let first = *formats
                .first()
                .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
            let plane = |format: PlaneFormat| {
                let row_bytes = format.bytes_per_element();
                let bytes = sample
                    .0
                    .get(..row_bytes)
                    .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                PlaneView::new(bytes, 1, 1, row_bytes, format)
                    .map_err(IntoConvertError::into_convert_error)
            };
            let template = plane(first)?;
            if formats.len() <= 5 {
                let mut planes = [template; 5];
                for (dst, &format) in planes.iter_mut().zip(formats) {
                    *dst = plane(format)?;
                }
                crate::planar::reconstruction_format_from_slice(&planes[..formats.len()], p)
            } else {
                let mut planes = alloc::vec::Vec::new();
                planes
                    .try_reserve_exact(formats.len())
                    .map_err(|_| err_at(ConvertError::AllocationFailed))?;
                for &format in formats {
                    planes.push(plane(format)?);
                }
                crate::planar::reconstruction_format_from_slice(&planes, p)
            }
        }
    }
}

fn scratch(bytes: usize) -> Result<AlignedSamples, At<ConvertError>> {
    AlignedSamples::zeroed_bytes(bytes).map_err(|_| err_at(ConvertError::AllocationFailed))
}

#[cfg(feature = "gainmap")]
pub(crate) fn strip_rows(width: u32, format: &PixelFormat) -> u32 {
    (65536
        / (width as usize)
            .saturating_mul(format.layout().bytes_per_pixel())
            .max(1))
    .max(1)
    .min(u32::MAX as usize) as u32
}

/// Row reconstruction; packed sources retain their exact pixel pointers.
pub struct LazyReconstruct<Src: StripSource>
where
    Src::Error: IntoConvertError,
{
    source: ReconstructSource<Src>,
    options: PlanarReconstructionOptions,
    header: Header,
    format: PixelFormat,
    scratch: AlignedSamples,
}
// Keep the planar window inline: boxing would add an allocation to this
// control layer and make packed zero-allocation construction harder to audit.
#[allow(clippy::large_enum_variant)]
enum ReconstructSource<S: StripSource>
where
    S::Error: IntoConvertError,
{
    Packed(S),
    Planar(Windowed<S>),
}
impl<S: StripSource> LazyReconstruct<S>
where
    S::Error: IntoConvertError,
{
    /// Prepare reconstruction without allocating a frame buffer.
    pub fn new(source: S, options: PlanarReconstructionOptions) -> Result<Self, At<ConvertError>> {
        let info = source.info();
        let header = Header::new(&info);
        let format = info_format(&info)?;
        let vertical_halo = match &info.signal {
            SignalInfo::Planar(p) if options.upsample == crate::ChromaUpsample::Bilinear => p
                .planes
                .as_ref()
                .iter()
                .map(|p| u32::from(p.subsampling_divisors().1))
                .max()
                .filter(|&sub| sub > 1)
                .unwrap_or(0),
            _ => 0,
        };
        let planar = matches!(info.signal, SignalInfo::Planar(_));
        let mut header = header;
        if planar {
            header.claims = SampleClaims::NONE;
        }
        let source = if planar {
            ReconstructSource::Planar(
                Windowed::new(
                    source,
                    WindowedConfig::new(16, vertical_halo)
                        .map_err(IntoConvertError::into_convert_error)?,
                )
                .map_err(IntoConvertError::into_convert_error)?,
            )
        } else {
            ReconstructSource::Packed(source)
        };
        Ok(Self {
            source,
            options,
            header,
            format,
            scratch: scratch(0)?,
        })
    }

    /// Write reconstructed rows directly to a caller-owned destination without copying through
    /// `self.scratch`.
    pub fn pipe_into<D: PixelSink + ?Sized>(
        mut self,
        dst: &mut D,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        if (dst.sink_width(), dst.sink_height()) != (self.header.width, self.header.height) {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        if dst.sink_format() != &self.format {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let identity_plan =
            RowPlan::build(&self.format, &self.format, &ConvertPolicy::lossless(), None)?;
        let mut sink = crate::plan::RefSink(dst);
        let row_bytes = (self.header.width as usize)
            .checked_mul(self.format.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(ConvertError::AllocationFailed))?;
        let mut next = 0u32;
        match &mut self.source {
            ReconstructSource::Packed(src) => {
                while let Some(entry) = src
                    .next_strip()
                    .map_err(IntoConvertError::into_convert_error)?
                {
                    if entry.start_y != next {
                        return Err(err_at(ConvertError::DimensionMismatch));
                    }
                    let view = entry
                        .strip
                        .into_pixel_view()
                        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                    if view.format() != &self.format
                        || view.width() != self.header.width
                        || view.height() > self.header.height.saturating_sub(next)
                    {
                        return Err(err_at(ConvertError::DimensionMismatch));
                    }
                    for row_src in view.rows() {
                        check_pulse(pulse)?;
                        let row_dst = sink
                            .sink_row_mut(next)
                            .map_err(IntoConvertError::into_convert_error)?;
                        row_dst[..row_bytes].copy_from_slice(&row_src[..row_bytes]);
                        next += 1;
                        step_pulse(pulse, 1)?;
                    }
                }
            }
            ReconstructSource::Planar(src) => {
                while let Some(window) = src.next_window().map_err(|e| match e {
                    StreamError::Source(e) => e.into_convert_error(),
                    StreamError::Buffer(e) => e.into_convert_error(),
                    _ => err_at(ConvertError::UnsupportedRoute),
                })? {
                    if window.core_start_y != next
                        || window.core.height > self.header.height.saturating_sub(next)
                    {
                        return Err(err_at(ConvertError::DimensionMismatch));
                    }
                    let planar = window
                        .window
                        .into_planar_view()
                        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                    for dy in 0..window.core.height {
                        check_pulse(pulse)?;
                        let row_dst = sink
                            .sink_row_mut(next)
                            .map_err(IntoConvertError::into_convert_error)?;
                        let stride = row_dst.len();
                        let mut row_view =
                            PixelViewMut::new(row_dst, self.header.width, 1, stride, &self.format)
                                .map_err(IntoConvertError::into_convert_error)?;
                        crate::planar::reconstruct_rows(
                            &planar,
                            window.core.y + dy,
                            &mut row_view,
                            &self.options,
                        )?;
                        next += 1;
                        step_pulse(pulse, 1)?;
                    }
                }
            }
        }
        if next != self.header.height {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let header_source = HeaderSource {
            header: &self.header,
            format: &self.format,
        };
        crate::plan::finish_conversion(
            &identity_plan,
            &header_source,
            &mut sink,
            &ConvertPolicy::lossless(),
        );
        Ok(())
    }

    /// Collect reconstruction into a tightly packed output [`PixelBuf`].
    pub fn collect_buf(self, pulse: Option<&dyn Pulse>) -> Result<PixelBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_buf(pulse)
    }

    /// Collect reconstruction directly into an intrinsically banded [`PixelBuf`].
    pub fn collect_banded(
        self,
        sizing: BandSizing,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_banded(sizing, pulse)
    }
}

impl<S: StripSource> StripSource for LazyReconstruct<S>
where
    S::Error: IntoConvertError,
{
    type Error = At<ConvertError>;
    fn info(&self) -> FrameInfo<'_> {
        self.header.info(&self.format)
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        match &mut self.source {
            ReconstructSource::Packed(src) => src
                .next_strip()
                .map_err(IntoConvertError::into_convert_error),
            ReconstructSource::Planar(src) => {
                let Some(window) = src.next_window().map_err(|e| match e {
                    StreamError::Source(e) => e.into_convert_error(),
                    StreamError::Buffer(e) => e.into_convert_error(),
                    _ => err_at(ConvertError::UnsupportedRoute),
                })?
                else {
                    return Ok(None);
                };
                let planar = window
                    .window
                    .into_planar_view()
                    .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
                let (stride, len) = strip_bytes(
                    self.header.width,
                    window.core.height,
                    self.format.layout().bytes_per_pixel(),
                )?;
                if self.scratch.len() < len {
                    self.scratch = scratch(len)?;
                }
                let mut dst = PixelViewMut::new(
                    &mut self.scratch.as_bytes_mut()[..len],
                    self.header.width,
                    window.core.height,
                    stride,
                    &self.format,
                )
                .map_err(IntoConvertError::into_convert_error)?;
                crate::planar::reconstruct_rows(&planar, window.core.y, &mut dst, &self.options)?;
                Ok(Some(StripEntry {
                    start_y: window.core_start_y,
                    strip: self.header.view(
                        &self.scratch.as_bytes()[..len],
                        window.core.height,
                        &self.format,
                    )?,
                }))
            }
        }
    }
}

impl<S: RewindStripSource> RewindStripSource for LazyReconstruct<S>
where
    S::Error: IntoConvertError,
{
    fn rewind(&mut self) -> Result<(), Self::Error> {
        match &mut self.source {
            ReconstructSource::Packed(s) => {
                s.rewind().map_err(IntoConvertError::into_convert_error)
            }
            ReconstructSource::Planar(w) => {
                w.rewind().map_err(IntoConvertError::into_convert_error)
            }
        }
    }
}

/// Compiled conversion over a one-pass or rewindable source. `pipe_into` fuses directly into sink rows.
pub struct LazyConvert<Src> {
    source: Src,
    plan: RowPlan,
    policy: ConvertPolicy,
    header: Header,
    format: PixelFormat,
    scratch: AlignedSamples,
    output_header: Header,
    next_y: u32,
}
impl<S: StripSource> LazyConvert<S>
where
    S::Error: IntoConvertError,
{
    /// Compile a row plan using an already resolved optional peak.
    pub fn new(
        source: S,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: Option<Nits>,
    ) -> Result<Self, At<ConvertError>> {
        let info = source.info();
        let header = Header::new(&info);
        let src = info_format(&info)?;
        if !matches!(info.signal, SignalInfo::Packed(_)) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let mut policy = policy.clone();
        policy.source_claims = crate::plan::merge_facts(policy.source_claims, info.claims);
        let plan = RowPlan::build(&src, dst, &policy, peak)?;
        let mut output_header = header.clone();
        crate::plan::finish_conversion(
            &plan,
            &HeaderSource {
                header: &header,
                format: plan.source_format(),
            },
            &mut HeaderSink {
                header: &mut output_header,
                format: dst,
            },
            &policy,
        );
        Ok(Self {
            source,
            plan,
            policy,
            header,
            format: dst.clone(),
            scratch: scratch(0)?,
            output_header,
            next_y: 0,
        })
    }

    /// Convert directly into destination rows, without an intermediate output strip.
    pub fn pipe_into<D: PixelSink + ?Sized>(
        mut self,
        dst: &mut D,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let header_source = HeaderSource {
            header: &self.header,
            format: self.plan.source_format(),
        };
        let mut sink = crate::plan::RefSink(dst);
        pipe_rows(
            &mut Bridge(&mut self.source),
            &self.plan,
            &self.header,
            &mut sink,
            pulse,
        )?;
        crate::plan::finish_conversion(&self.plan, &header_source, &mut sink, &self.policy);
        Ok(())
    }

    /// Collect into one tightly packed output [`PixelBuf`].
    pub fn collect_buf(self, pulse: Option<&dyn Pulse>) -> Result<PixelBuf, At<ConvertError>> {
        let mut out = PixelBuf::new(self.header.width, self.header.height, self.format.clone())
            .map_err(IntoConvertError::into_convert_error)?;
        self.pipe_into(&mut out, pulse)?;
        Ok(out)
    }

    /// Collect directly into an intrinsically banded [`PixelBuf`] partitioned by `sizing`.
    pub fn collect_banded(
        self,
        sizing: BandSizing,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let mut out = PixelBuf::new_banded(
            self.header.width,
            self.header.height,
            self.format.clone(),
            sizing,
        )
        .map_err(IntoConvertError::into_convert_error)?;
        self.pipe_into(&mut out, pulse)?;
        Ok(out)
    }
}

#[inline(never)]
fn pipe_rows(
    source: &mut dyn ErasedStrips,
    plan: &RowPlan,
    header: &Header,
    sink: &mut dyn PixelSink,
    pulse: Option<&dyn Pulse>,
) -> Result<(), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    if (sink.sink_width(), sink.sink_height()) != (header.width, header.height) {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    if sink.sink_format() != plan.destination_format() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let mut next = 0;
    while let Some(entry) = source.next()? {
        if entry.start_y != next {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let src = entry
            .strip
            .into_pixel_view()
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        if src.format() != plan.source_format()
            || src.width() != header.width
            || src.height() > header.height.saturating_sub(next)
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        for row_src in src.rows() {
            check_pulse(pulse)?;
            let row = sink
                .sink_row_mut(next)
                .map_err(IntoConvertError::into_convert_error)?;
            plan.convert_row_at(next, row_src, row, header.width)?;
            next += 1;
            step_pulse(pulse, 1)?;
        }
    }
    if next != header.height {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    Ok(())
}

impl<S: StripSource> StripSource for LazyConvert<S>
where
    S::Error: IntoConvertError,
{
    type Error = At<ConvertError>;
    fn info(&self) -> FrameInfo<'_> {
        self.output_header.info(&self.format)
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let Some(entry) = self
            .source
            .next_strip()
            .map_err(IntoConvertError::into_convert_error)?
        else {
            if self.next_y != self.header.height {
                return Err(err_at(ConvertError::DimensionMismatch));
            }
            return Ok(None);
        };
        if entry.start_y != self.next_y
            || entry.strip.width() != self.header.width
            || entry.strip.height() == 0
            || entry.strip.height() > self.header.height.saturating_sub(self.next_y)
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        self.next_y += entry.strip.height();
        let Strip::Packed(band) = entry.strip else {
            return Err(err_at(ConvertError::UnsupportedRoute));
        };
        if self.plan.is_identity() && self.plan.source_format() == &self.format {
            return Ok(Some(StripEntry {
                start_y: entry.start_y,
                strip: self.output_header.view_strided(
                    band.as_bytes(),
                    band.height(),
                    band.stride_bytes(),
                    &self.format,
                )?,
            }));
        }
        let (_, len) = strip_bytes(
            band.width(),
            band.height(),
            self.format.layout().bytes_per_pixel(),
        )?;
        if self.scratch.len() < len {
            self.scratch = scratch(len)?;
        }
        convert_strip(
            &self.plan,
            &band,
            entry.start_y,
            &mut self.scratch.as_bytes_mut()[..len],
        )?;
        Ok(Some(StripEntry {
            start_y: entry.start_y,
            strip: self.output_header.view(
                &self.scratch.as_bytes()[..len],
                band.height(),
                &self.format,
            )?,
        }))
    }
}

impl<S: RewindStripSource> RewindStripSource for LazyConvert<S>
where
    S::Error: IntoConvertError,
{
    fn rewind(&mut self) -> Result<(), Self::Error> {
        self.source
            .rewind()
            .map_err(IntoConvertError::into_convert_error)?;
        self.next_y = 0;
        Ok(())
    }
}

#[inline(never)]
fn convert_strip(
    plan: &RowPlan,
    src: &BandView<'_>,
    start_y: u32,
    dst: &mut [u8],
) -> Result<(), At<ConvertError>> {
    let stride = src.width() as usize * plan.destination_format().layout().bytes_per_pixel();
    for (y, row) in src.rows().enumerate() {
        plan.convert_row_at(
            start_y + y as u32,
            row,
            &mut dst[y * stride..(y + 1) * stride],
            src.width(),
        )?;
    }
    Ok(())
}

/// Streaming forward packed-to-planar capture (`Strip::Packed` -> `Strip::Planar`) with
/// O(width) rolling window scratch and **0-bit parity** against full-frame
/// [`PlanarCapturePlan::capture_to_buf`].
pub struct LazyCapture<Src: StripSource>
where
    Src::Error: IntoConvertError,
{
    windowed: Windowed<Src>,
    plan: PlanarCapturePlan,
    base_origin: (u32, u32),
    header: Header,
    planes: alloc::vec::Vec<PlaneFormat>,
    siting: ChromaSiting,
    color: ColorSpace,
    matrix: MatrixCoefficients,
    range: SignalRange,
    alpha: Option<AlphaMode>,
    scratch: CaptureScratch<'static>,
    out_planar: Option<PlanarBuf>,
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_u32(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 {
        1
    } else {
        (a / gcd_u32(a, b)).saturating_mul(b).max(1)
    }
}

impl<S: StripSource> LazyCapture<S>
where
    S::Error: IntoConvertError,
{
    /// Prepare streaming forward packed-to-planar capture without allocating a full frame.
    pub fn new(
        source: S,
        spec: PlanarCaptureSpec,
        policy: &ConvertPolicy,
        options: PlanarCaptureOptions,
        peak: Option<Nits>,
    ) -> Result<Self, At<ConvertError>> {
        let info = source.info();
        if !matches!(info.signal, SignalInfo::Packed(_)) {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let src_format = info_format(&info)?;
        let mut header = Header::new(&info);
        if spec.visible_rect.width != info.width || spec.visible_rect.height != info.height {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let mut effective = policy.clone();
        effective.source_claims = crate::plan::merge_facts(policy.source_claims, info.claims);
        let plan = PlanarCapturePlan::build_with_options(
            &src_format,
            spec.clone(),
            &effective,
            options,
            peak,
        )?;
        let (siting, color, matrix, range, alpha, dst_hdr) = plan.resolved_planar_info();
        if !dst_hdr {
            header.hdr = HdrMetadata::default();
        }
        header.claims = SampleClaims::NONE;
        header.origin = None;

        // Align core_rows and halo_radius to the LCM of all vertical subsampling divisors
        // (e.g. core_rows = 16, halo_radius = 2 for 4:2:0) so every window's `window_start_y`
        // is phase-aligned and every interior chroma filter sees exact full-frame neighbors!
        let lcm_vy = spec
            .planes
            .iter()
            .map(|p| u32::from(p.subsampling_divisors().1))
            .fold(1u32, lcm_u32);
        let core_rows = (16u32 / lcm_vy).max(1) * lcm_vy;
        let halo_radius = if lcm_vy > 1 { lcm_vy } else { 0 };

        let windowed = Windowed::new(
            source,
            WindowedConfig::new(core_rows, halo_radius)
                .map_err(IntoConvertError::into_convert_error)?,
        )
        .map_err(IntoConvertError::into_convert_error)?;
        let cap_scratch = CaptureScratch::with_capacity_f64s(plan.required_scratch_f64s())?;
        let base_origin = (spec.visible_rect.x, spec.visible_rect.y);
        let mut planes = alloc::vec::Vec::new();
        planes
            .try_reserve_exact(spec.planes.len())
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        planes.extend_from_slice(&spec.planes);

        Ok(Self {
            windowed,
            plan,
            base_origin,
            header,
            planes,
            siting,
            color,
            matrix,
            range,
            alpha,
            scratch: cap_scratch,
            out_planar: None,
        })
    }

    /// Borrow the underlying compiled [`PlanarCapturePlan`].
    #[inline]
    #[must_use]
    pub fn plan(&self) -> &PlanarCapturePlan {
        &self.plan
    }

    /// Collect all captured planar strips into a single owned [`PlanarBuf`].
    pub fn collect_planar(mut self) -> Result<PlanarBuf, At<ConvertError>> {
        let mut out = PlanarBuf::new_zeroed_with_origin(
            self.header.width,
            self.header.height,
            self.base_origin,
            &self.planes,
            RowAlign::Tight,
        )
        .map_err(IntoConvertError::into_convert_error)?
        .with_chroma_siting(self.siting)
        .with_color(self.color.clone())
        .with_matrix_coefficients(self.matrix)
        .with_range_override(self.range)
        .with_hdr(self.header.hdr.clone())
        .with_orientation(self.header.orientation);
        if let Some(a) = self.alpha {
            out = out.with_alpha_override(a);
        }
        let full_origin = self.base_origin;
        let full_width = self.header.width;
        let mut dst_view = out.as_view_mut();
        while let Some(entry) = self.next_strip()? {
            let Strip::Planar(strip) = entry.strip else {
                return Err(err_at(ConvertError::UnsupportedRoute));
            };
            let strip_rect = PixelRect::new(
                full_origin.0,
                full_origin.1 + entry.start_y,
                full_width,
                strip.height(),
            );
            for (dst_plane, src_plane) in
                dst_view.planes_mut().iter_mut().zip(strip.planes().iter())
            {
                let fmt = dst_plane.format();
                let vy = u32::from(fmt.subsampling_divisors().1);
                let full_y0 = full_origin.1 / vy;
                let strip_y0 = strip_rect.y / vy;
                let dst_row_start = strip_y0 - full_y0;
                for (r, srow) in src_plane.rows().enumerate() {
                    dst_plane
                        .row_mut(dst_row_start + r as u32)
                        .copy_from_slice(srow);
                }
            }
        }
        Ok(out)
    }
}

impl<S: StripSource> StripSource for LazyCapture<S>
where
    S::Error: IntoConvertError,
{
    type Error = At<ConvertError>;

    fn info(&self) -> FrameInfo<'_> {
        FrameInfo::new(
            self.header.width,
            self.header.height,
            SignalInfo::Planar(
                PlanarInfo::new(Cow::Borrowed(&self.planes))
                    .with_crop_origin(self.base_origin)
                    .with_chroma_siting(self.siting)
                    .with_color(Some(Cow::Borrowed(&self.color)))
                    .with_matrix_coefficients(Some(self.matrix))
                    .with_range_override(Some(self.range))
                    .with_alpha_override(self.alpha),
            ),
        )
        .with_orientation(self.header.orientation)
        .with_claims(self.header.claims)
        .with_hdr(self.header.hdr.clone())
        .with_origin(self.header.origin.as_ref().map(Cow::Borrowed))
    }

    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let Some(window) = self.windowed.next_window().map_err(|e| match e {
            StreamError::Source(e) => e.into_convert_error(),
            StreamError::Buffer(e) => e.into_convert_error(),
            _ => err_at(ConvertError::UnsupportedRoute),
        })?
        else {
            return Ok(None);
        };
        let src_pv = window
            .window
            .into_pixel_view()
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        let win_origin = (
            self.base_origin.0,
            self.base_origin.1 + window.window_start_y,
        );
        let win_rect = PixelRect::new(win_origin.0, win_origin.1, src_pv.width(), src_pv.height());

        // Reuse `self.out_planar` in place when dimensions match and `try_set_crop_origin`
        // accepts the new origin (0 heap allocations on interior strips).
        let can_reuse = self.out_planar.as_mut().is_some_and(|buf| {
            buf.size() == (src_pv.width(), src_pv.height())
                && buf.try_set_crop_origin(win_origin).is_ok()
        });
        if !can_reuse {
            let mut win_buf = PlanarBuf::new_zeroed_with_origin(
                src_pv.width(),
                src_pv.height(),
                win_origin,
                &self.planes,
                RowAlign::Tight,
            )
            .map_err(IntoConvertError::into_convert_error)?
            .with_chroma_siting(self.siting)
            .with_color(self.color.clone())
            .with_matrix_coefficients(self.matrix)
            .with_range_override(self.range)
            .with_hdr(self.header.hdr.clone());
            if let Some(a) = self.alpha {
                win_buf = win_buf.with_alpha_override(a);
            }
            self.out_planar = Some(win_buf);
        }

        let win_buf = self.out_planar.as_mut().expect("just populated");
        self.plan.set_visible_rect(win_rect);
        self.plan
            .execute(src_pv, &mut win_buf.as_view_mut(), &mut self.scratch)?;
        let cropped = self
            .out_planar
            .as_ref()
            .expect("just populated")
            .as_view()
            .crop(window.core)
            .map_err(IntoConvertError::into_convert_error)?;
        Ok(Some(StripEntry {
            start_y: window.core_start_y,
            strip: Strip::Planar(cropped),
        }))
    }
}

impl<S: RewindStripSource> RewindStripSource for LazyCapture<S>
where
    S::Error: IntoConvertError,
{
    fn rewind(&mut self) -> Result<(), Self::Error> {
        self.windowed
            .rewind()
            .map_err(IntoConvertError::into_convert_error)
    }
}

struct HeaderSource<'a> {
    header: &'a Header,
    format: &'a PixelFormat,
}
impl PixelSource for HeaderSource<'_> {
    fn source_width(&self) -> u32 {
        self.header.width
    }
    fn source_height(&self) -> u32 {
        self.header.height
    }
    fn source_format(&self) -> &PixelFormat {
        self.format
    }
    fn source_claims(&self) -> SampleClaims {
        self.header.claims
    }
    fn source_hdr(&self) -> HdrMetadata {
        self.header.hdr.clone()
    }
    fn source_origin(&self) -> Option<&ColorOrigin> {
        self.header.origin.as_ref()
    }
    fn source_orientation(&self) -> Orientation {
        self.header.orientation
    }
    fn source_row(&self, _: u32) -> &[u8] {
        &[]
    }
}

mod sealed {
    pub trait Sealed {}
    impl<T: zenpixels::StripSource> Sealed for T {}
}

/// Lazy strip operations over any [`StripSource`] (one-pass or [`RewindStripSource`]).
pub trait LazyConvertExt: sealed::Sealed + Sized {
    /// Reconstruct planar input; packed input remains borrowed.
    fn lazy_reconstruct(
        self,
        options: PlanarReconstructionOptions,
    ) -> Result<LazyReconstruct<Self>, At<ConvertError>>
    where
        Self: StripSource,
        Self::Error: IntoConvertError,
    {
        LazyReconstruct::new(self, options)
    }

    /// Forward packed-to-planar streaming capture (`Strip::Packed` -> `Strip::Planar`).
    fn lazy_capture(
        self,
        spec: PlanarCaptureSpec,
        policy: &ConvertPolicy,
        options: PlanarCaptureOptions,
        peak: Option<Nits>,
    ) -> Result<LazyCapture<Self>, At<ConvertError>>
    where
        Self: StripSource,
        Self::Error: IntoConvertError,
    {
        LazyCapture::new(self, spec, policy, options, peak)
    }

    /// Apply a resident gain map to forward base strips.
    #[cfg(feature = "gainmap")]
    fn lazy_gain_map<'g>(
        self,
        map: ImageSignalView<'g>,
        metadata: GainMapMetadata,
        alternate: Option<ColorSpace>,
        config: &crate::gainmap::GainMapApplyConfig,
        planar_options: PlanarReconstructionOptions,
    ) -> Result<LazyGainMap<'g, Self>, At<ConvertError>>
    where
        Self: StripSource,
        Self::Error: IntoConvertError,
    {
        LazyGainMap::new(self, map, metadata, alternate, config, planar_options)
    }

    /// Convert using a resolved peak.
    fn lazy_convert(
        self,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: Option<Nits>,
    ) -> Result<LazyConvert<Self>, At<ConvertError>>
    where
        Self: StripSource,
        Self::Error: IntoConvertError,
    {
        LazyConvert::new(self, dst, policy, peak)
    }

    /// Measure HDR peak only if planning requires it, rewind the cursor in place (0 GATs,
    /// warm scratch reuse), and return a streaming [`LazyConvert<Self>`].
    fn lazy_convert_with_peak(
        mut self,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<LazyConvert<Self>, At<ConvertError>>
    where
        Self: RewindStripSource,
        Self::Error: IntoConvertError,
    {
        let info = self.info();
        let src = info_format(&info)?;
        let height = info.height;
        let header = Header::new(&info);
        let mut effective = policy.clone();
        effective.source_claims = crate::plan::merge_facts(policy.source_claims, info.claims);
        let pixel_plan = PixelPlan::build(&src, dst, &effective, peak)?;
        let resolved = if pixel_plan.needs_measured_peak_pass(&effective) {
            self.rewind()
                .map_err(IntoConvertError::into_convert_error)?;
            let measured = measure_pass(&mut Bridge(&mut self), &pixel_plan, &effective, height)?;
            self.rewind()
                .map_err(IntoConvertError::into_convert_error)?;
            measured
        } else {
            let source = HeaderSource {
                header: &header,
                format: &src,
            };
            pixel_plan.resolve_peak_dyn(&source, &effective, None)?
        };
        LazyConvert::new(self, dst, &effective, resolved)
    }
}
impl<T: StripSource> LazyConvertExt for T {}

/// Streaming gain-map reconstruction with a resident packed or planar gain map.
#[cfg(feature = "gainmap")]
pub struct LazyGainMap<'g, BaseSrc: StripSource>
where
    BaseSrc::Error: IntoConvertError,
{
    base: LazyReconstruct<BaseSrc>,
    applier: crate::gainmap::GainMapApplier,
    provider: crate::gainmap::RasterGainRows<'g>,
    header: Header,
    format: PixelFormat,
    scratch: AlignedSamples,
}
#[cfg(feature = "gainmap")]
impl<'g, S: StripSource> LazyGainMap<'g, S>
where
    S::Error: IntoConvertError,
{
    /// Prepare row-wise gain application, automatically reconstructing planar base rows.
    pub fn new(
        source: S,
        map: ImageSignalView<'g>,
        metadata: GainMapMetadata,
        alternate: Option<ColorSpace>,
        config: &crate::gainmap::GainMapApplyConfig,
        planar_options: PlanarReconstructionOptions,
    ) -> Result<Self, At<ConvertError>> {
        use crate::gainmap::{GainMapApplier, GainMapLayer, GainMapOrientation};
        let base = LazyReconstruct::new(source, planar_options)?;
        let info = base.info();
        if map.orientation() != info.orientation {
            return Err(err_at(ConvertError::Buffer(
                BufferError::IncompatibleLayout,
            )));
        }
        if info.orientation != Orientation::Identity
            && config.orientation != GainMapOrientation::Passthrough
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let mut header = Header::new(&info);
        let base_format = info_format(&info)?;
        let map_format = crate::raster_rows::raster_format(&map)?;
        let applier = GainMapApplier::new(
            GainMapLayer::new(base_format, info.width, info.height),
            GainMapLayer::new(map_format, map.width(), map.height()),
            metadata,
            alternate.as_ref(),
            config,
        )?;
        let format = applier.destination_format().clone();
        header.claims = SampleClaims::NONE;
        header.hdr = HdrMetadata::default();
        header.origin = None;
        let provider = crate::gainmap::RasterGainRows::new(map)?;
        Ok(Self {
            base,
            applier,
            provider,
            header,
            format,
            scratch: scratch(0)?,
        })
    }

    /// Write HDR rows directly to a caller-owned destination.
    pub fn pipe_into<D: PixelSink + ?Sized>(
        self,
        dst: &mut D,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .pipe_into(dst, pulse)
    }

    /// Collect HDR rows directly into an intrinsically banded [`PixelBuf`].
    pub fn collect_banded(
        self,
        sizing: BandSizing,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_banded(sizing, pulse)
    }

    /// Collect the HDR rows into one tightly packed [`PixelBuf`].
    pub fn collect_buf(self, pulse: Option<&dyn Pulse>) -> Result<PixelBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_buf(pulse)
    }
}
#[cfg(feature = "gainmap")]
impl<S: StripSource> StripSource for LazyGainMap<'_, S>
where
    S::Error: IntoConvertError,
{
    type Error = At<ConvertError>;
    fn info(&self) -> FrameInfo<'_> {
        self.header.info(&self.format)
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let Some(entry) = self.base.next_strip()? else {
            return Ok(None);
        };
        let Strip::Packed(band) = entry.strip else {
            return Err(err_at(ConvertError::UnsupportedRoute));
        };
        let (stride, len) = strip_bytes(
            self.header.width,
            band.height(),
            self.format.layout().bytes_per_pixel(),
        )?;
        if self.scratch.len() < len {
            self.scratch = scratch(len)?;
        }
        gain_strip(
            &mut self.applier,
            &mut self.provider,
            &band,
            entry.start_y,
            &mut self.scratch.as_bytes_mut()[..len],
            stride,
        )?;
        Ok(Some(StripEntry {
            start_y: entry.start_y,
            strip: self.header.view(
                &self.scratch.as_bytes()[..len],
                band.height(),
                &self.format,
            )?,
        }))
    }
}
#[cfg(feature = "gainmap")]
impl<S: RewindStripSource> RewindStripSource for LazyGainMap<'_, S>
where
    S::Error: IntoConvertError,
{
    fn rewind(&mut self) -> Result<(), Self::Error> {
        self.base.rewind()
    }
}
#[cfg(feature = "gainmap")]
#[inline(never)]
fn gain_strip(
    applier: &mut crate::gainmap::GainMapApplier,
    provider: &mut crate::gainmap::RasterGainRows<'_>,
    src: &BandView<'_>,
    start_y: u32,
    dst: &mut [u8],
    stride: usize,
) -> Result<(), At<ConvertError>> {
    for (y, row) in src.rows().enumerate() {
        let gy_base = start_y + y as u32;
        provider.prepare(applier, gy_base)?;
        applier.apply_row_with_provider(
            gy_base,
            row,
            |gy| provider.row(gy),
            &mut dst[y * stride..(y + 1) * stride],
        )?;
    }
    Ok(())
}

#[cfg(feature = "gainmap")]
mod image_sealed {
    pub trait Sealed {}
    impl Sealed for zenpixels::ImageView<'_> {}
    impl Sealed for zenpixels::GainMapView<'_> {}
}

/// Gain-map image streaming without a full-frame HDR intermediate.
#[cfg(feature = "gainmap")]
pub trait LazyImageExt<'image>: image_sealed::Sealed {
    /// Apply the attached gain map in forward stored-row order.
    fn lazy_hdr(
        &self,
        config: &crate::gainmap::GainMapApplyConfig,
        planar_options: PlanarReconstructionOptions,
    ) -> Result<LazyGainMap<'image, ResidentStrips<'image>>, At<ConvertError>>;
}
#[cfg(feature = "gainmap")]
impl<'image> LazyImageExt<'image> for ImageView<'image> {
    fn lazy_hdr(
        &self,
        config: &crate::gainmap::GainMapApplyConfig,
        planar_options: PlanarReconstructionOptions,
    ) -> Result<LazyGainMap<'image, ResidentStrips<'image>>, At<ConvertError>> {
        let (map, metadata, alternate) = crate::gainmap::image_gain_map(self)?;
        let primary = self.primary();
        let format = crate::raster_rows::raster_format(&primary)?;
        let rows = strip_rows(primary.width(), &format);
        let source = primary
            .into_strip_source(rows)
            .map_err(IntoConvertError::into_convert_error)?;
        LazyGainMap::new(source, map, metadata, alternate, config, planar_options)
    }
}
#[cfg(feature = "gainmap")]
impl<'image> LazyImageExt<'image> for GainMapView<'image> {
    fn lazy_hdr(
        &self,
        config: &crate::gainmap::GainMapApplyConfig,
        planar_options: PlanarReconstructionOptions,
    ) -> Result<LazyGainMap<'image, ResidentStrips<'image>>, At<ConvertError>> {
        let base = self.base().clone();
        let format = crate::raster_rows::raster_format(&base)?;
        let rows = strip_rows(base.width(), &format);
        let source = base
            .into_strip_source(rows)
            .map_err(IntoConvertError::into_convert_error)?;
        LazyGainMap::new(
            source,
            self.gain_map().clone(),
            self.metadata().clone(),
            self.alternate_color().cloned(),
            config,
            planar_options,
        )
    }
}

struct HeaderSink<'a> {
    header: &'a mut Header,
    format: &'a PixelFormat,
}
impl PixelSink for HeaderSink<'_> {
    fn sink_width(&self) -> u32 {
        self.header.width
    }
    fn sink_height(&self) -> u32 {
        self.header.height
    }
    fn sink_format(&self) -> &PixelFormat {
        self.format
    }
    fn sink_row_mut(&mut self, _: u32) -> Result<&mut [u8], At<BufferError>> {
        Err(zenpixels::At::wrap(BufferError::IncompatibleLayout))
    }
    fn sink_finish(&mut self, claims: SampleClaims, hdr: HdrMetadata) {
        self.header.claims = claims;
        self.header.hdr = hdr;
    }
    fn sink_set_origin(&mut self, origin: ColorOrigin) {
        self.header.origin = Some(origin);
    }
    fn sink_set_orientation(&mut self, orientation: Orientation) {
        self.header.orientation = orientation;
    }
}

#[inline(never)]
fn measure_pass(
    source: &mut dyn ErasedStrips,
    plan: &PixelPlan,
    policy: &ConvertPolicy,
    height: u32,
) -> Result<Option<Nits>, At<ConvertError>> {
    let mut peak = None;
    let mut next = 0;
    while let Some(entry) = source.next()? {
        if entry.start_y != next
            || entry.strip.height() == 0
            || entry.strip.height() > height.saturating_sub(next)
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let view = entry
            .strip
            .into_pixel_view()
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        let measured = plan.resolve_peak_dyn(&view, policy, None)?;
        if measured.is_some_and(|n| peak.is_none_or(|p: Nits| n.nits() > p.nits())) {
            peak = measured;
        }
        next += view.height();
    }
    if next != height {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    Ok(peak)
}

// Check before allocation so wider output rows cannot wrap on 32-bit targets.
#[inline(never)]
fn strip_bytes(
    width: u32,
    rows: u32,
    bytes_per_pixel: usize,
) -> Result<(usize, usize), At<ConvertError>> {
    let stride = (width as usize)
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| err_at(ConvertError::AllocationFailed))?;
    let bytes = stride
        .checked_mul(rows as usize)
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| err_at(ConvertError::AllocationFailed))?;
    Ok((stride, bytes))
}

#[cfg(test)]
mod allocation_geometry {
    use super::*;
    #[test]
    fn planar_info_format_matches_eager_without_plane_allocations() {
        for formats in [
            alloc::vec![PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
            alloc::vec![
                PlaneFormat::new(PlaneRole::Y, SampleType::U16),
                PlaneFormat::new(PlaneRole::CbCr, SampleType::U16).with_subsampling(2, 2)
            ],
            alloc::vec![
                PlaneFormat::new(PlaneRole::R, SampleType::F32),
                PlaneFormat::new(PlaneRole::G, SampleType::F32),
                PlaneFormat::new(PlaneRole::B, SampleType::F32),
                PlaneFormat::new(PlaneRole::Alpha, SampleType::F32)
            ],
        ] {
            let p = PlanarBuf::new_zeroed(7, 5, &formats, RowAlign::Tight)
                .unwrap()
                .with_color(ColorSpace::SRGB)
                .with_matrix_coefficients(MatrixCoefficients::BT709)
                .with_chroma_siting(ChromaSiting::Center);
            let view = p.as_view();
            let expected = crate::planar::reconstruction_format(&view).unwrap();
            let cursor = view.strips(1).unwrap();
            let measured = allocation_counter::measure(|| {
                assert_eq!(info_format(&cursor.info()).unwrap(), expected);
            });
            assert_eq!(measured.count_total, 0);
        }
    }
    #[test]
    fn producer_sized_scratch_is_checked_without_allocating() {
        assert_eq!(strip_bytes(1025, 64, 16).unwrap(), (16400, 1049600));
        assert_eq!(
            *strip_bytes(u32::MAX, u32::MAX, 16).unwrap_err().error(),
            ConvertError::AllocationFailed
        );
        #[cfg(target_pointer_width = "32")]
        assert_eq!(
            *strip_bytes(u32::MAX, 1, 16).unwrap_err().error(),
            ConvertError::AllocationFailed
        );
    }
}

#[cfg(test)]
#[path = "lazy_parity_tests.rs"]
mod lazy_parity_tests;
