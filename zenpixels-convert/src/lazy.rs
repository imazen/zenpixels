//! Lending strip conversion with bounded row scratch and direct destination fusion.
//!
//! Resident replay factories choose strips near 64 KiB. One-pass producers may
//! supply arbitrary strip heights; reusable scratch grows fallibly to the largest
//! supplied strip. Memory follows strip size and lookahead, not frame height.
use crate::error::err_at;
use crate::pulse::{check_pulse, live_pulse, step_pulse};
use crate::{ConvertError, ConvertPolicy, ImagePlan, PlanarReconstructionOptions, RowPlan};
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
    fn new(info: &RasterInfo<'_>) -> Self {
        Self {
            width: info.width,
            height: info.height,
            orientation: info.orientation,
            claims: info.claims,
            hdr: info.hdr.as_ref().copied().unwrap_or_default(),
            origin: info.origin.as_deref().cloned(),
        }
    }
    fn info<'a>(&'a self, format: &'a PixelFormat) -> RasterInfo<'a> {
        RasterInfo {
            width: self.width,
            height: self.height,
            orientation: self.orientation,
            claims: self.claims,
            hdr: HdrCow::from_borrowed(&self.hdr),
            origin: self.origin.as_ref().map(Cow::Borrowed),
            signal: SignalInfo::Interleaved {
                layout: format.layout(),
                domain: SignalDomain::Color(ColorCow::Borrowed(format.color())),
                format: Some(FormatCow::Borrowed(format)),
            },
        }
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
            .with_hdr_ref(&self.hdr)
            .with_orientation(self.orientation);
        if let Some(origin) = &self.origin {
            v = v.with_origin(origin);
        }
        RasterView::from(v)
            .into_strip()
            .map_err(IntoConvertError::into_convert_error)
    }
}
fn info_format(info: &RasterInfo<'_>) -> Result<PixelFormat, At<ConvertError>> {
    match &info.signal {
        SignalInfo::Interleaved {
            format: Some(f), ..
        } => Ok(f.as_format().clone()),
        SignalInfo::Planar(p) => {
            // Derive the same checked 1x1 descriptor without allocating plane pixels.
            #[repr(align(64))]
            struct Sample([u8; 64]);
            let sample = Sample([0; 64]);
            let formats = p.planes.as_slice();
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
            let mut planes = [template; 5];
            for (dst, &format) in planes.iter_mut().zip(formats) {
                *dst = plane(format)?;
            }
            let mut dummy = PlanarView::new(1, 1, &planes[..formats.len()])
                .map_err(IntoConvertError::into_convert_error)?;
            if let Some(c) = &p.color {
                dummy = dummy.with_color_ref(c.as_color());
            }
            dummy = dummy.with_chroma_siting(p.chroma_siting);
            if let Some(m) = p.matrix_coefficients {
                dummy = dummy.with_matrix_coefficients(m);
            }
            if let Some(r) = p.range_override {
                dummy = dummy.with_range_override(r);
            }
            if let Some(a) = p.alpha_override {
                dummy = dummy.with_alpha_override(a);
            }
            crate::planar::reconstruction_format(&dummy)
        }
        _ => Err(err_at(ConvertError::UnsupportedRoute)),
    }
}
fn scratch(bytes: usize) -> Result<AlignedSamples, At<ConvertError>> {
    AlignedSamples::zeroed_bytes(bytes).map_err(|_| err_at(ConvertError::AllocationFailed))
}
fn strip_rows(width: u32, format: &PixelFormat) -> u32 {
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
                .as_slice()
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
    fn into_source(self) -> S {
        match self.source {
            ReconstructSource::Packed(s) => s,
            ReconstructSource::Planar(w) => w.into_source(),
        }
    }
}
impl<S: StripSource> StripSource for LazyReconstruct<S>
where
    S::Error: IntoConvertError,
{
    type Error = At<ConvertError>;
    fn info(&self) -> RasterInfo<'_> {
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
                })?
                else {
                    return Ok(None);
                };
                let planar = window
                    .window
                    .into_planar_view()
                    .map_err(IntoConvertError::into_convert_error)?;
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
impl<S: StripSource + IntoStripSource> IntoStripSource for LazyReconstruct<S>
where
    S::Error: IntoConvertError,
    <S::Source as StripSource>::Error: IntoConvertError,
{
    type Source = LazyReconstruct<S::Source>;
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        let options = self.options;
        let s = self.into_source().into_strip_source(max_rows)?;
        LazyReconstruct::new(s, options).map_err(convert_to_buffer)
    }
}
fn convert_to_buffer(e: At<ConvertError>) -> At<BufferError> {
    e.map_error(|e| match e {
        ConvertError::Buffer(b) => b,
        ConvertError::AllocationFailed => BufferError::AllocationFailed,
        _ => BufferError::IncompatibleLayout,
    })
}

/// Compiled conversion over a one-pass source. `pipe_into` fuses directly into sink rows.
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
        if !matches!(info.signal, SignalInfo::Interleaved { .. }) {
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
    /// Collect into one tightly packed output allocation.
    pub fn collect_buf(self, pulse: Option<&dyn Pulse>) -> Result<PixelBuf, At<ConvertError>> {
        let mut out = PixelBuf::new(self.header.width, self.header.height, self.format.clone())
            .map_err(IntoConvertError::into_convert_error)?;
        self.pipe_into(&mut out, pulse)?;
        Ok(out)
    }
    /// Collect directly into bounded output bands.
    pub fn collect_banded(
        self,
        sizing: BandSizing,
        pulse: Option<&dyn Pulse>,
    ) -> Result<BandedBuf, At<ConvertError>> {
        let mut out = BandedBuf::new(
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
            .map_err(IntoConvertError::into_convert_error)?;
        if src.format() != plan.source_format()
            || src.width() != header.width
            || src.height() > header.height.saturating_sub(next)
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        for y in 0..src.height() {
            check_pulse(pulse)?;
            let row = sink
                .sink_row_mut(next)
                .map_err(IntoConvertError::into_convert_error)?;
            plan.convert_row_at(next, src.row(y), row, header.width)?;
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
    fn info(&self) -> RasterInfo<'_> {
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
        let src = entry
            .strip
            .into_pixel_view()
            .map_err(IntoConvertError::into_convert_error)?;
        if self.plan.is_identity() && self.plan.source_format() == &self.format {
            return Ok(Some(StripEntry {
                start_y: entry.start_y,
                strip: self.output_header.view_strided(
                    src.as_strided_bytes(),
                    src.height(),
                    src.stride_bytes(),
                    &self.format,
                )?,
            }));
        }
        let (_, len) = strip_bytes(
            src.width(),
            src.height(),
            self.format.layout().bytes_per_pixel(),
        )?;
        if self.scratch.len() < len {
            self.scratch = scratch(len)?;
        }
        convert_strip(
            &self.plan,
            &src,
            entry.start_y,
            &mut self.scratch.as_bytes_mut()[..len],
        )?;
        Ok(Some(StripEntry {
            start_y: entry.start_y,
            strip: self.output_header.view(
                &self.scratch.as_bytes()[..len],
                src.height(),
                &self.format,
            )?,
        }))
    }
}
#[inline(never)]
fn convert_strip(
    plan: &RowPlan,
    src: &PixelView<'_>,
    start_y: u32,
    dst: &mut [u8],
) -> Result<(), At<ConvertError>> {
    let stride = src.width() as usize * plan.destination_format().layout().bytes_per_pixel();
    for y in 0..src.height() {
        plan.convert_row_at(
            start_y + y,
            src.row(y),
            &mut dst[y as usize * stride..(y as usize + 1) * stride],
            src.width(),
        )?;
    }
    Ok(())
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
        self.header.hdr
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

/// Lazy strip operations. Factories open a fresh cursor for each measured-peak pass.
pub trait LazyConvertExt: Sized {
    /// Borrow clipped halo windows from a one-pass source.
    fn windowed(self, config: WindowedConfig) -> Result<Windowed<Self>, At<BufferError>>
    where
        Self: StripSource,
    {
        Windowed::new(self, config)
    }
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
    /// Apply a resident gain map to forward base strips.
    #[cfg(feature = "gainmap")]
    fn lazy_gain_map<'g>(
        self,
        map: &'g RasterView<'_>,
        metadata: GainMapMetadata,
        alternate: Option<&'g ColorSpace>,
        config: &crate::gainmap::GainMapApplyConfig,
    ) -> Result<LazyGainMap<'g, Self>, At<ConvertError>>
    where
        Self: StripSource,
        Self::Error: IntoConvertError,
    {
        LazyGainMap::new(self, map, metadata, alternate, config)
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
    /// Measure only if planning requires it, then open a fresh conversion cursor.
    fn lazy_convert_with_peak(
        self,
        dst: &PixelFormat,
        policy: &ConvertPolicy,
        peak: PeakSource,
    ) -> Result<LazyConvert<Self::Source>, At<ConvertError>>
    where
        Self: IntoStripSource + OpenStripSource,
        <Self::Source as StripSource>::Error: IntoConvertError,
        Self::ReplayError: IntoConvertError,
    {
        let mut pass = self
            .open_strips(32)
            .map_err(IntoConvertError::into_convert_error)?;
        let info = pass.info();
        let src = info_format(&info)?;
        let width = info.width;
        let height = info.height;
        let header = Header::new(&info);
        let mut effective = policy.clone();
        effective.source_claims = crate::plan::merge_facts(policy.source_claims, info.claims);
        let image_plan = ImagePlan::build(&src, dst, &effective, peak)?;
        let needs = image_plan.needs_measured_peak_pass(&effective);
        let resolved = if needs {
            measure_pass(&mut Bridge(&mut pass), &image_plan, &effective, height)?
        } else {
            let source = HeaderSource {
                header: &header,
                format: &src,
            };
            image_plan.resolve_peak_dyn(&source, &effective, None)?
        };
        drop(pass);
        let cursor = self
            .into_strip_source(strip_rows(width, dst))
            .map_err(IntoConvertError::into_convert_error)?;
        LazyConvert::new(cursor, dst, &effective, resolved)
    }
}
impl<T> LazyConvertExt for T {}

impl<S: StripSource + OpenStripSource> OpenStripSource for LazyReconstruct<S>
where
    S::Error: IntoConvertError,
    S::ReplayError: IntoConvertError,
{
    type ReplayError = At<ConvertError>;
    type Cursor<'a>
        = LazyReconstruct<S::Cursor<'a>>
    where
        Self: 'a;
    fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
        let source = match &self.source {
            ReconstructSource::Packed(s) => s,
            ReconstructSource::Planar(w) => w.source(),
        };
        LazyReconstruct::new(source.open_strips(max_rows)?, self.options).map_err(convert_to_buffer)
    }
}
impl<S: StripSource> LazyReconstruct<S>
where
    S::Error: IntoConvertError,
{
    /// Write reconstructed rows directly to a caller-owned destination.
    pub fn pipe_into<D: PixelSink + ?Sized>(
        self,
        dst: &mut D,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .pipe_into(dst, pulse)
    }
    /// Collect reconstruction into a tightly packed output buffer.
    pub fn collect_buf(self, pulse: Option<&dyn Pulse>) -> Result<PixelBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_buf(pulse)
    }
    /// Collect reconstruction directly into output bands.
    pub fn collect_banded(
        self,
        sizing: BandSizing,
        pulse: Option<&dyn Pulse>,
    ) -> Result<BandedBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_banded(sizing, pulse)
    }
}

/// Streaming gain-map reconstruction with a resident packed or planar gain map.
#[cfg(feature = "gainmap")]
pub struct LazyGainMap<'g, BaseSrc: StripSource>
where
    BaseSrc::Error: IntoConvertError,
{
    base: LazyReconstruct<BaseSrc>,
    map: RasterView<'g>,
    metadata: GainMapMetadata,
    alternate: Option<&'g ColorSpace>,
    config: crate::gainmap::GainMapApplyConfig,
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
        map: &'g RasterView<'_>,
        metadata: GainMapMetadata,
        alternate: Option<&'g ColorSpace>,
        config: &crate::gainmap::GainMapApplyConfig,
    ) -> Result<Self, At<ConvertError>> {
        Self::from_raster(source, map.as_view(), metadata, alternate, config)
    }
    fn from_raster(
        source: S,
        map: RasterView<'g>,
        metadata: GainMapMetadata,
        alternate: Option<&'g ColorSpace>,
        config: &crate::gainmap::GainMapApplyConfig,
    ) -> Result<Self, At<ConvertError>> {
        use crate::gainmap::{GainMapApplier, GainMapLayer, GainMapOrientation};
        let base = LazyReconstruct::new(source, PlanarReconstructionOptions::nearest())?;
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
            alternate,
            config,
        )?;
        let format = applier.destination_format().clone();
        header.claims = SampleClaims::NONE;
        header.hdr = HdrMetadata::default();
        header.origin = None;
        let provider = crate::gainmap::RasterGainRows::new(
            map.crop(PixelRect::new(0, 0, map.width(), map.height()))
                .map_err(IntoConvertError::into_convert_error)?,
        )?;
        Ok(Self {
            base,
            map,
            metadata,
            alternate,
            config: config.clone(),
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
    /// Collect HDR rows into bounded output bands.
    pub fn collect_banded(
        self,
        sizing: BandSizing,
        pulse: Option<&dyn Pulse>,
    ) -> Result<BandedBuf, At<ConvertError>> {
        let format = self.format.clone();
        self.lazy_convert(&format, &ConvertPolicy::lossless(), None)?
            .collect_banded(sizing, pulse)
    }
    /// Collect the HDR rows into one output allocation.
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
    fn info(&self) -> RasterInfo<'_> {
        self.header.info(&self.format)
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let Some(entry) = self.base.next_strip()? else {
            return Ok(None);
        };
        let src = entry
            .strip
            .into_pixel_view()
            .map_err(IntoConvertError::into_convert_error)?;
        let (stride, len) = strip_bytes(
            self.header.width,
            src.height(),
            self.format.layout().bytes_per_pixel(),
        )?;
        if self.scratch.len() < len {
            self.scratch = scratch(len)?;
        }
        gain_strip(
            &mut self.applier,
            &mut self.provider,
            &src,
            entry.start_y,
            &mut self.scratch.as_bytes_mut()[..len],
            stride,
        )?;
        Ok(Some(StripEntry {
            start_y: entry.start_y,
            strip: self
                .header
                .view(&self.scratch.as_bytes()[..len], src.height(), &self.format)?,
        }))
    }
}
#[cfg(feature = "gainmap")]
#[inline(never)]
fn gain_strip(
    applier: &mut crate::gainmap::GainMapApplier,
    provider: &mut crate::gainmap::RasterGainRows<'_>,
    src: &PixelView<'_>,
    start_y: u32,
    dst: &mut [u8],
    stride: usize,
) -> Result<(), At<ConvertError>> {
    for y in 0..src.height() {
        provider.prepare(applier, start_y + y)?;
        applier.apply_row_with_provider(
            start_y + y,
            src.row(y),
            |gy| provider.row(gy),
            &mut dst[y as usize * stride..(y as usize + 1) * stride],
        )?;
    }
    Ok(())
}
#[cfg(feature = "gainmap")]
impl<'g, S: StripSource + IntoStripSource> IntoStripSource for LazyGainMap<'g, S>
where
    S::Error: IntoConvertError,
    <S::Source as StripSource>::Error: IntoConvertError,
{
    type Source = LazyGainMap<'g, S::Source>;
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        LazyGainMap::from_raster(
            self.base.into_source().into_strip_source(
                max_rows
                    .max(1)
                    .min(strip_rows(self.header.width, &self.format)),
            )?,
            self.map,
            self.metadata,
            self.alternate,
            &self.config,
        )
        .map_err(convert_to_buffer)
    }
}
#[cfg(feature = "gainmap")]
impl<'g, S: StripSource + OpenStripSource> OpenStripSource for LazyGainMap<'g, S>
where
    S::Error: IntoConvertError,
    S::ReplayError: IntoConvertError,
{
    type ReplayError = At<ConvertError>;
    type Cursor<'a>
        = LazyGainMap<'a, S::Cursor<'a>>
    where
        Self: 'a;
    fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
        let source = match &self.base.source {
            ReconstructSource::Packed(s) => s,
            ReconstructSource::Planar(w) => w.source(),
        };
        LazyGainMap::new(
            source.open_strips(
                max_rows
                    .max(1)
                    .min(strip_rows(self.header.width, &self.format)),
            )?,
            &self.map,
            self.metadata,
            self.alternate,
            &self.config,
        )
        .map_err(convert_to_buffer)
    }
}

/// Gain-map image streaming without a full-frame HDR intermediate.
#[cfg(feature = "gainmap")]
pub trait LazyImageExt<'image> {
    /// Apply the attached gain map in forward stored-row order.
    fn lazy_hdr(
        &self,
        config: &crate::gainmap::GainMapApplyConfig,
    ) -> Result<LazyGainMap<'_, ResidentStrips<'image>>, At<ConvertError>>;
}
#[cfg(feature = "gainmap")]
impl<'image> LazyImageExt<'image> for ImageView<'image> {
    fn lazy_hdr(
        &self,
        config: &crate::gainmap::GainMapApplyConfig,
    ) -> Result<LazyGainMap<'_, ResidentStrips<'image>>, At<ConvertError>> {
        let (map, metadata, alternate) = crate::gainmap::image_gain_map(self)?;
        let primary = self.primary();
        let format = info_format(&primary.info())?;
        let rows = strip_rows(primary.width(), &format);
        let source = primary
            .into_strip_source(rows)
            .map_err(IntoConvertError::into_convert_error)?;
        LazyGainMap::new(source, map, metadata, alternate, config)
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
    plan: &ImagePlan,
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
            .map_err(IntoConvertError::into_convert_error)?;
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
// Reuse the already resolved row plan (including tone-map peak) on fresh input.
impl<S: StripSource + IntoStripSource> IntoStripSource for LazyConvert<S>
where
    S::Error: IntoConvertError,
    <S::Source as StripSource>::Error: IntoConvertError,
{
    type Source = LazyConvert<S::Source>;
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        Ok(LazyConvert {
            source: self.source.into_strip_source(max_rows)?,
            plan: self.plan,
            policy: self.policy,
            header: self.header,
            format: self.format,
            scratch: scratch(0).map_err(convert_to_buffer)?,
            output_header: self.output_header,
            next_y: 0,
        })
    }
}
impl<S: StripSource + OpenStripSource> OpenStripSource for LazyConvert<S>
where
    S::Error: IntoConvertError,
    S::ReplayError: IntoConvertError,
{
    type ReplayError = At<ConvertError>;
    type Cursor<'a>
        = LazyConvert<S::Cursor<'a>>
    where
        Self: 'a;
    fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
        Ok(LazyConvert {
            source: self.source.open_strips(max_rows)?,
            plan: self.plan.clone(),
            policy: self.policy.clone(),
            header: self.header.clone(),
            format: self.format.clone(),
            scratch: scratch(0).map_err(convert_to_buffer)?,
            output_header: self.output_header.clone(),
            next_y: 0,
        })
    }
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
            let p = PlanarBuf::new(7, 5, &formats)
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
