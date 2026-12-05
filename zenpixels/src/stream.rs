//! Lending row strips and clipped halo windows over resident and one-pass signals.
use crate::dynamic::{RawSignalRef, raw_crop_signal, raw_size};
use crate::grid::*;
use crate::pixel_ops::err_at;
use crate::planar::{from_iter_inline, try_map_inline};
use crate::raster::*;
use crate::{
    AlignedSamples, AlphaMode, At, BufferError, ChromaSiting, ColorOrigin, FormatCow, HdrMetadata,
    MatrixCoefficients, Orientation, PixelRect, PlaneFormat, SampleClaims, SampleLayout,
    SignalRange,
};
use alloc::{borrow::Cow, collections::VecDeque, sync::Arc};
use core::fmt;
/// Complete primary-planar interpretation, including parent-frame subsampling phase.
#[derive(Clone, Debug)]
pub struct PlanarInfo<'a> {
    /// Primary component formats, always one through five.
    pub planes: InlinePlanes<PlaneFormat>,
    /// Absolute luma crop origin.
    pub crop_origin: (u32, u32),
    /// Declared chroma sample position.
    pub chroma_siting: ChromaSiting,
    /// Current color interpretation, when declared.
    pub color: Option<ColorCow<'a>>,
    /// YCbCr matrix declaration.
    pub matrix_coefficients: Option<MatrixCoefficients>,
    /// Explicit range declaration.
    pub range_override: Option<SignalRange>,
    /// Explicit alpha association.
    pub alpha_override: Option<AlphaMode>,
}
/// Physical layout and semantic domain of a complete raster.
#[derive(Clone, Debug)]
pub enum SignalInfo<'a> {
    /// Interleaved pixels or explicitly raw numerical values.
    Interleaved {
        /// Physical sample layout.
        layout: SampleLayout,
        /// Color or raw-data domain.
        domain: SignalDomain<'a>,
        /// Packed format when the signal declares one.
        format: Option<FormatCow<'a>>,
    },
    /// Primary component planes.
    Planar(PlanarInfo<'a>),
}
/// Complete frame facts, independent of how its row strips arrive.
#[derive(Clone, Debug)]
pub struct RasterInfo<'a> {
    /// Stored width in luma pixels.
    pub width: u32,
    /// Stored height in luma rows.
    pub height: u32,
    /// Physical and semantic signal declaration.
    pub signal: SignalInfo<'a>,
    /// Pending display orientation.
    pub orientation: Orientation,
    /// Caller-proven sample evidence.
    pub claims: SampleClaims,
    /// Optional HDR metadata.
    pub hdr: HdrCow<'a>,
    /// Original container color declarations.
    pub origin: Option<Cow<'a, ColorOrigin>>,
}
/// One contiguous borrowed primary-signal strip.
#[derive(Debug)]
pub struct StripEntry<'a> {
    /// Starting luma row relative to the declared frame.
    pub start_y: u32,
    /// Contiguous pixel or primary-plane descriptors; pixels remain borrowed.
    pub strip: Strip<'a>,
}
/// One-pass lending source. Returned views borrow until the next mutable source operation.
pub trait StripSource {
    /// Source-specific failure.
    type Error;
    /// Complete frame declaration, available before consuming strips.
    fn info(&self) -> RasterInfo<'_>;
    /// Next non-empty strip. `None` is strict end of frame; callers check once past its height.
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error>;
}
/// Replayable resident source factory. Every call starts a fresh one-pass cursor.
pub trait IntoStripSource {
    /// Fresh one-pass cursor; implementations on shared references are replayable.
    type Source: StripSource;
    /// Consume this source handle into a cursor with a positive maximum strip height.
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>>;
}
/// Source failures remain distinct from validation and allocation failures.
#[derive(Debug)]
pub enum StreamError<E> {
    /// The underlying one-pass source failed.
    Source(E),
    /// Invalid geometry, contradictory samples, premature EOF or allocation failure.
    Buffer(At<BufferError>),
}
impl<E: fmt::Display> fmt::Display for StreamError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(e) => write!(f, "strip source: {e}"),
            Self::Buffer(e) => e.fmt(f),
        }
    }
}
impl<E: core::error::Error + 'static> core::error::Error for StreamError<E> {}
/// Positive core strip height and symmetric vertical halo. Real edges are clipped, never padded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowedConfig {
    /// Requested non-overlapping core height.
    pub core_rows: u32,
    /// Maximum context above and below each core.
    pub halo_radius: u32,
}
impl WindowedConfig {
    /// Validate a positive core strip height.
    #[inline]
    pub fn new(core_rows: u32, halo_radius: u32) -> Result<Self, At<BufferError>> {
        raw_validate_config(Self {
            core_rows,
            halo_radius,
        })
    }
}
/// Borrowed clipped context and the non-overlapping core it supports.
#[derive(Debug)]
pub struct WindowedStrip<'a> {
    /// Real context samples, with no synthetic border rows.
    pub window: Strip<'a>,
    /// Core rectangle relative to `window`.
    pub core: PixelRect,
    /// Context's first luma row relative to the complete frame.
    pub window_start_y: u32,
    /// Core's first luma row relative to the complete frame.
    pub core_start_y: u32,
}
#[inline(never)]
fn raw_validate_config(c: WindowedConfig) -> Result<WindowedConfig, At<BufferError>> {
    if c.core_rows == 0
        || c.core_rows
            .checked_add(c.halo_radius)
            .and_then(|n| n.checked_add(c.halo_radius))
            .is_none()
    {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    Ok(c)
}
#[inline(never)]
fn raw_window_rect(
    size: (u32, u32),
    next: &mut u32,
    c: WindowedConfig,
) -> Option<(PixelRect, PixelRect, u32)> {
    if *next >= size.1 {
        return None;
    }
    let y = *next;
    let h = c.core_rows.min(size.1 - y);
    let start = y.saturating_sub(c.halo_radius);
    let end = (y + h).saturating_add(c.halo_radius).min(size.1);
    *next = y + h;
    Some((
        PixelRect::new(0, start, size.0, end - start),
        PixelRect::new(0, y - start, size.0, h),
        y,
    ))
}
/// Resident strip cursor; no pixel copies or descriptor allocations.
#[derive(Debug)]
pub struct ResidentStrips<'a> {
    view: RasterView<'a>,
    next_y: u32,
    max_rows: u32,
}
impl StripSource for ResidentStrips<'_> {
    type Error = At<BufferError>;
    #[inline]
    fn info(&self) -> RasterInfo<'_> {
        raw_info(&self.view)
    }
    #[inline]
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        raw_resident_strip(&self.view, &mut self.next_y, self.max_rows)
    }
}
/// Resident halo windows; one reusable aligned seam allocation is shared by all planes.
pub struct Windows<'a> {
    view: RasterView<'a>,
    next_y: u32,
    cfg: WindowedConfig,
    scratch: AlignedSamples,
}
impl Windows<'_> {
    /// Borrow the next clipped window, stitching only when it crosses a physical seam.
    #[inline]
    pub fn next_window(&mut self) -> Result<Option<WindowedStrip<'_>>, At<BufferError>> {
        raw_resident_window(&self.view, &mut self.next_y, self.cfg, &mut self.scratch)
    }
}
impl<'a> RasterView<'a> {
    /// Complete frame declaration without allocating or bumping reference counts.
    #[inline]
    pub fn info(&self) -> RasterInfo<'_> {
        raw_info(self)
    }
    /// Replayable resident row-strip cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        raw_resident_cursor(self.as_view(), max_rows)
    }
    /// Resident clipped halo windows with a reusable seam stitcher.
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        raw_windows(self.as_view(), cfg)
    }
}
impl RasterBuf {
    /// Complete borrowed frame declaration.
    #[inline]
    pub fn info(&self) -> RasterInfo<'_> {
        raw_info_owned(self)
    }
    /// Replayable resident row-strip cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        raw_resident_cursor(self.as_view(), max_rows)
    }
    /// Resident clipped halo windows.
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        raw_windows(self.as_view(), cfg)
    }
}
macro_rules! resident_packed {
    ($t:ty) => {
        impl $t {
            /// Replayable primary-signal strips borrowing resident pixels.
            #[inline]
            pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
                raw_resident_cursor(self.as_view().into(), max_rows)
            }
            /// Clipped halo windows borrowing resident pixels except at band seams.
            #[inline]
            pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
                raw_windows(self.as_view().into(), cfg)
            }
        }
    };
}
resident_packed!(PixelBuf);
resident_packed!(BandedBuf);
resident_packed!(PlanarBuf);
resident_packed!(BandedPlanarBuf);
resident_packed!(PixelView<'_>);
macro_rules! resident_banded_view {
    ($t:ty, $borrow:path) => {
        impl $t {
            /// Replayable resident strips without copying sample storage.
            #[inline]
            pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
                raw_resident_cursor($borrow(self), max_rows)
            }
            /// Clipped halo windows over resident bands.
            #[inline]
            pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
                raw_windows($borrow(self), cfg)
            }
        }
    };
}
resident_banded_view!(BandedView<'_>, raw_borrow_banded);
resident_banded_view!(BandedPlanarView<'_>, raw_borrow_banded_planar);
impl PlanarView<'_> {
    /// Replayable primary-signal strips borrowing resident pixels.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        raw_resident_cursor(self.reborrow().into(), max_rows)
    }
    /// Clipped resident halo windows.
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        raw_windows(self.reborrow().into(), cfg)
    }
}
macro_rules! source_factory {
    ($t:ty) => {
        impl<'a> IntoStripSource for &'a $t {
            type Source = ResidentStrips<'a>;
            #[inline]
            fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
                self.strips(max_rows)
            }
        }
    };
}
source_factory!(RasterBuf);
source_factory!(PixelBuf);
source_factory!(BandedBuf);
source_factory!(PlanarBuf);
source_factory!(BandedPlanarBuf);
source_factory!(RasterView<'_>);
impl<'a> IntoStripSource for RasterView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        raw_resident_cursor(self, max_rows)
    }
}
#[inline(never)]
fn raw_resident_cursor(
    view: RasterView<'_>,
    max_rows: u32,
) -> Result<ResidentStrips<'_>, At<BufferError>> {
    if max_rows == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    Ok(ResidentStrips {
        view,
        next_y: 0,
        max_rows,
    })
}
#[inline(never)]
fn raw_windows(view: RasterView<'_>, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
    Ok(Windows {
        view,
        next_y: 0,
        cfg: raw_validate_config(cfg)?,
        scratch: AlignedSamples::zeroed_bytes(0).map_err(|e| err_at(e.into()))?,
    })
}
#[inline(never)]
fn raw_info_owned(p: &RasterBuf) -> RasterInfo<'_> {
    let signal = crate::dynamic::raw_borrow_owned_data(&p.signal);
    raw_info_signal(
        signal,
        p.width(),
        p.height(),
        p.metadata.claims,
        p.metadata.orientation,
        p.metadata.hdr.as_deref(),
        p.metadata.origin.as_deref(),
    )
}
#[inline(never)]
fn raw_info<'s>(p: &'s RasterView<'_>) -> RasterInfo<'s> {
    let v = p.as_view();
    raw_info_signal(
        v.signal,
        p.width(),
        p.height(),
        p.attached_claims(),
        p.orientation(),
        p.hdr_ref(),
        p.origin(),
    )
}
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn raw_info_signal<'a>(
    signal: RawSignalRef<'a>,
    width: u32,
    height: u32,
    claims: SampleClaims,
    orientation: Orientation,
    hdr: Option<&'a HdrMetadata>,
    origin: Option<&'a ColorOrigin>,
) -> RasterInfo<'a> {
    let signal = match signal {
        AnySignalData::Interleaved(s) => {
            let (domain, format) = match s.color {
                AnyColor::Format(f) => match f {
                    FormatCow::Borrowed(f) => (
                        SignalDomain::Color(ColorCow::Borrowed(f.color())),
                        Some(FormatCow::Borrowed(f)),
                    ),
                    FormatCow::Owned(f) => (
                        SignalDomain::Color(ColorCow::Owned(Arc::new(f.color().clone()))),
                        Some(FormatCow::Owned(f)),
                    ),
                },
                AnyColor::Color(c) => (SignalDomain::Color(c), None),
                AnyColor::Raw => (SignalDomain::RawData, None),
            };
            SignalInfo::Interleaved {
                layout: s.grid.layout(),
                domain,
                format,
            }
        }
        AnySignalData::Planar(s) => SignalInfo::Planar(PlanarInfo {
            planes: from_iter_inline(
                s.planes.as_slice().iter().map(|g| g.layout()),
                s.planes.as_slice().len(),
            ),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range_override: s.range,
            alpha_override: s.alpha,
        }),
    };
    RasterInfo {
        width,
        height,
        signal,
        orientation,
        claims,
        hdr: hdr.map_or(HdrCow::Empty, HdrCow::Borrowed),
        origin: origin.map(Cow::Borrowed),
    }
}
#[inline(never)]
fn raw_resident_strip<'s>(
    view: &'s RasterView<'_>,
    next: &mut u32,
    max_rows: u32,
) -> Result<Option<StripEntry<'s>>, At<BufferError>> {
    if *next >= view.height() {
        return Ok(None);
    }
    let view = view.as_view();
    let y = *next;
    let h = raw_fragment_height(&view.signal, y, max_rows.min(view.height() - y))?;
    let cropped = raw_crop_signal(&view.signal, PixelRect::new(0, y, view.width(), h))?;
    let strip = raw_contiguous_strip(cropped, view.metadata)?;
    *next += h;
    Ok(Some(StripEntry { start_y: y, strip }))
}
#[inline(never)]
fn raw_fragment_height(s: &RawSignalRef<'_>, y: u32, max: u32) -> Result<u32, At<BufferError>> {
    let size = raw_size(s);
    let r = raw_crop_signal(s, PixelRect::new(0, y, size.0, max))?;
    let mut h = max;
    match &r {
        AnySignalData::Interleaved(s) => {
            h = h.min(s.grid.band_views().next().expect("positive grid").height())
        }
        AnySignalData::Planar(s) => {
            for g in s.planes.as_slice() {
                let n = g.band_views().next().expect("positive plane").height();
                let sy = u32::from(g.layout().subsampling_divisors().1);
                let end = (s.crop_origin.1 / sy)
                    .checked_add(n)
                    .and_then(|n| n.checked_mul(sy))
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                h = h.min(end - s.crop_origin.1);
            }
        }
    }
    Ok(h)
}
// Borrow the actual band descriptor, rather than requiring tightly packed rows.
#[inline(never)]
fn raw_contig_grid<'a>(
    g: Grid<AnyRef<'a>, SampleLayout>,
) -> Result<Grid<Slice<'a>, SampleLayout>, At<BufferError>> {
    let raw = match g.backing {
        AnyRef::Slice(b) => {
            return Ok(Grid {
                backing: b,
                width: g.width,
                height: (),
                layout: g.layout,
            });
        }
        AnyRef::Banded(b) => b,
    };
    let gy = raw.rect.y;
    let b = &raw.bands[(gy / raw.band_rows.get()) as usize];
    let local = gy % raw.band_rows.get();
    if local + g.height() > b.height {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let start = b.storage.byte_offset
        + (local as usize) * b.storage.stride_bytes
        + (raw.rect.x as usize) * g.bytes_per_element();
    Grid::<Slice<'_>>::new(
        &b.storage.slab.as_bytes()[start..],
        g.width(),
        g.height(),
        b.storage.stride_bytes,
        g.layout(),
    )
}
#[inline(never)]
fn raw_contig_plane<'a>(
    g: Grid<AnyRef<'a>, PlaneFormat>,
) -> Result<Grid<Slice<'a>, PlaneFormat>, At<BufferError>> {
    let layout = g.layout;
    let dyn_grid = Grid {
        backing: g.backing,
        width: g.width,
        height: (),
        layout: layout.sample_layout(),
    };
    let p = raw_contig_grid(dyn_grid)?;
    Ok(Grid {
        backing: p.backing,
        width: p.width,
        height: (),
        layout,
    })
}
#[inline(never)]
fn raw_contiguous_strip<'a>(
    s: RawSignalRef<'a>,
    metadata: BorrowedMetadata<'a>,
) -> Result<Strip<'a>, At<BufferError>> {
    let signal = match s {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: raw_contig_grid(s.grid)?,
            color: s.color,
        }),
        AnySignalData::Planar(s) => {
            let n = s.planes.as_slice().len();
            let mut iter = s.planes.into_iter().map(raw_contig_plane);
            macro_rules! p {
                () => {
                    iter.next().expect("positive plane count")?
                };
            }
            let planes = match n {
                1 => InlinePlanes::One([p!()]),
                2 => InlinePlanes::Two([p!(), p!()]),
                3 => InlinePlanes::Three([p!(), p!(), p!()]),
                4 => InlinePlanes::Four([p!(), p!(), p!(), p!()]),
                5 => InlinePlanes::Five([p!(), p!(), p!(), p!(), p!()]),
                _ => unreachable!(),
            };
            AnySignalData::Planar(PlanarData {
                width: s.width,
                height: s.height,
                planes,
                crop_origin: s.crop_origin,
                chroma_siting: s.chroma_siting,
                color: s.color,
                matrix_coefficients: s.matrix_coefficients,
                range: s.range,
                alpha: s.alpha,
            })
        }
    };
    Ok(Raster {
        signal,
        metadata,
        groups: NoGroups,
    })
}
impl<'a> From<Strip<'a>> for RasterView<'a> {
    #[inline]
    fn from(s: Strip<'a>) -> Self {
        raw_erase_strip(s)
    }
}
#[inline(never)]
fn raw_erase_strip(s: Strip<'_>) -> RasterView<'_> {
    let signal = match s.signal {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: s.grid.into(),
            color: s.color,
        }),
        AnySignalData::Planar(s) => {
            let n = s.planes.as_slice().len();
            AnySignalData::Planar(PlanarData {
                width: s.width,
                height: s.height,
                planes: from_iter_inline(s.planes.into_iter().map(Into::into), n),
                crop_origin: s.crop_origin,
                chroma_siting: s.chroma_siting,
                color: s.color,
                matrix_coefficients: s.matrix_coefficients,
                range: s.range,
                alpha: s.alpha,
            })
        }
    };
    Raster {
        signal,
        metadata: s.metadata,
        groups: NoGroups,
    }
}
impl Strip<'_> {
    /// Stored luma width.
    #[inline]
    pub fn width(&self) -> u32 {
        match &self.signal {
            AnySignalData::Interleaved(s) => s.grid.width(),
            AnySignalData::Planar(s) => s.width,
        }
    }
    /// Stored luma height.
    #[inline]
    pub fn height(&self) -> u32 {
        match &self.signal {
            AnySignalData::Interleaved(s) => s.grid.height(),
            AnySignalData::Planar(s) => s.height,
        }
    }
    /// Borrow a topology-erased signal without copying pixels.
    #[inline]
    pub fn as_view(&self) -> RasterView<'_> {
        raw_borrow_strip(self)
    }
}
#[inline(never)]
fn raw_borrow_strip<'s>(p: &'s Strip<'_>) -> RasterView<'s> {
    let signal = match &p.signal {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: s.grid.as_any_view(),
            color: raw_borrow_any_color(&s.color),
        }),
        AnySignalData::Planar(s) => AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: from_iter_inline(
                s.planes.as_slice().iter().map(|g| g.as_any_view()),
                s.planes.as_slice().len(),
            ),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color.as_ref().map(|c| ColorCow::Borrowed(c.as_color())),
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
    };
    Raster {
        signal,
        metadata: BorrowedMetadata {
            claims: p.metadata.claims,
            hdr: p
                .metadata
                .hdr
                .as_ref()
                .map_or(HdrCow::Empty, HdrCow::Borrowed),
            origin: p.metadata.origin,
            orientation: p.metadata.orientation,
        },
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_borrow_any_color<'s>(c: &'s AnyColor<'_>) -> AnyColor<'s> {
    match c {
        AnyColor::Format(f) => AnyColor::Format(FormatCow::Borrowed(f.as_format())),
        AnyColor::Color(c) => AnyColor::Color(ColorCow::Borrowed(c.as_color())),
        AnyColor::Raw => AnyColor::Raw,
    }
}
#[inline(never)]
fn raw_resident_window<'s>(
    view: &'s RasterView<'_>,
    next: &mut u32,
    cfg: WindowedConfig,
    scratch: &'s mut AlignedSamples,
) -> Result<Option<WindowedStrip<'s>>, At<BufferError>> {
    let mut cursor = *next;
    let Some((rect, core, y)) = raw_window_rect(view.size(), &mut cursor, cfg) else {
        return Ok(None);
    };
    let view = view.as_view();
    let signal = raw_crop_signal(&view.signal, rect)?;
    let contiguous = raw_fragment_height(&signal, 0, rect.height)? == rect.height;
    let window = if contiguous {
        raw_contiguous_strip(signal, view.metadata)?
    } else {
        raw_stitch_signal(&signal, view.metadata, scratch)?
    };
    *next = cursor;
    Ok(Some(WindowedStrip {
        window,
        core,
        window_start_y: rect.y,
        core_start_y: y,
    }))
}
#[inline(never)]
fn raw_scratch_extents(s: &RawSignalRef<'_>) -> Result<([usize; 5], usize), At<BufferError>> {
    let mut offsets = [0; 5];
    let mut total = 0usize;
    match s {
        AnySignalData::Interleaved(s) => {
            total = s
                .grid
                .row_bytes()
                .checked_mul(s.grid.height() as usize)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?
        }
        AnySignalData::Planar(s) => {
            for (i, g) in s.planes.as_slice().iter().enumerate() {
                total = total
                    .checked_add(63)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?
                    / 64
                    * 64;
                offsets[i] = total;
                total = total
                    .checked_add(
                        g.row_bytes()
                            .checked_mul(g.height() as usize)
                            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
                    )
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            }
        }
    }
    Ok((offsets, total))
}
#[inline(never)]
fn raw_ensure_scratch(s: &mut AlignedSamples, n: usize) -> Result<(), At<BufferError>> {
    if s.len() < n {
        *s = AlignedSamples::zeroed_bytes(n).map_err(|e| err_at(e.into()))?;
    }
    Ok(())
}
#[inline(never)]
fn raw_stitch_signal<'s>(
    s: &RawSignalRef<'s>,
    metadata: BorrowedMetadata<'s>,
    scratch: &'s mut AlignedSamples,
) -> Result<Strip<'s>, At<BufferError>> {
    let (offsets, total) = raw_scratch_extents(s)?;
    raw_ensure_scratch(scratch, total)?;
    let dst = scratch.as_bytes_mut();
    match s {
        AnySignalData::Interleaved(s) => {
            for (y, row) in dst[..total]
                .chunks_exact_mut(s.grid.row_bytes())
                .enumerate()
            {
                row.copy_from_slice(s.grid.row(y as u32));
            }
        }
        AnySignalData::Planar(s) => {
            for (i, g) in s.planes.as_slice().iter().enumerate() {
                let n = g.row_bytes() * g.height() as usize;
                for (y, row) in dst[offsets[i]..offsets[i] + n]
                    .chunks_exact_mut(g.row_bytes())
                    .enumerate()
                {
                    row.copy_from_slice(g.row(y as u32));
                }
            }
        }
    }
    raw_strip_from_bytes(s, metadata, scratch.as_bytes(), offsets)
}
#[inline(never)]
fn raw_strip_from_bytes<'s>(
    s: &RawSignalRef<'s>,
    metadata: BorrowedMetadata<'s>,
    bytes: &'s [u8],
    offsets: [usize; 5],
) -> Result<Strip<'s>, At<BufferError>> {
    let signal = match s {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: Grid::<Slice<'_>>::new(
                bytes,
                s.grid.width(),
                s.grid.height(),
                s.grid.row_bytes(),
                s.grid.layout(),
            )?,
            color: s.color.clone(),
        }),
        AnySignalData::Planar(s) => {
            let mut i = 0;
            let planes =
                try_map_inline(s.planes.as_slice(), |g: &Grid<AnyRef<'s>, PlaneFormat>| {
                    let data = &bytes[offsets[i]..offsets[i] + g.row_bytes() * g.height() as usize];
                    i += 1;
                    Grid::<Slice<'_>, PlaneFormat>::new(
                        data,
                        g.width(),
                        g.height(),
                        g.row_bytes(),
                        g.layout(),
                    )
                })?;
            let _ = i;
            AnySignalData::Planar(PlanarData {
                width: s.width,
                height: s.height,
                planes,
                crop_origin: s.crop_origin,
                chroma_siting: s.chroma_siting,
                color: s.color.clone(),
                matrix_coefficients: s.matrix_coefficients,
                range: s.range,
                alpha: s.alpha,
            })
        }
    };
    Ok(Raster {
        signal,
        metadata,
        groups: NoGroups,
    })
}
/// One-pass lazy windows. Retains only chunks intersecting the live halo plus one boundary witness.
pub struct Windowed<Src: StripSource> {
    source: Src,
    state: RawWindowState,
}
struct RawWindowState {
    info: RasterInfo<'static>,
    cfg: WindowedConfig,
    next_core: u32,
    next_input: u32,
    eof: bool,
    failed: bool,
    chunks: VecDeque<OwnedChunk>,
    scratch: AlignedSamples,
}
struct OwnedChunk {
    start_y: u32,
    raster: RasterBuf,
}
trait ErasedSource {
    fn next(&mut self) -> Result<Option<StripEntry<'_>>, At<BufferError>>;
}
struct SourceBridge<'a, S: StripSource> {
    source: &'a mut S,
    error: Option<S::Error>,
}
impl<S: StripSource> ErasedSource for SourceBridge<'_, S> {
    #[inline]
    fn next(&mut self) -> Result<Option<StripEntry<'_>>, At<BufferError>> {
        match self.source.next_strip() {
            Ok(v) => Ok(v),
            Err(e) => {
                self.error = Some(e);
                Err(err_at(BufferError::IncompatibleLayout))
            }
        }
    }
}
impl<Src: StripSource> Windowed<Src> {
    /// Validate frame facts and prepare a one-pass clipped-window cursor.
    #[inline]
    pub fn new(source: Src, cfg: WindowedConfig) -> Result<Self, At<BufferError>> {
        let state = raw_lazy_init(source.info(), cfg)?;
        Ok(Self { source, state })
    }
    /// Borrow the next halo window; source errors preserve their original type.
    #[inline]
    pub fn next_window(&mut self) -> Result<Option<WindowedStrip<'_>>, StreamError<Src::Error>> {
        let mut bridge = SourceBridge {
            source: &mut self.source,
            error: None,
        };
        let result = raw_lazy_next(&mut self.state, &mut bridge);
        raw_stream_result(result, bridge.error)
    }
    /// Recover the source after the cursor is no longer needed.
    #[inline]
    pub fn into_source(self) -> Src {
        self.source
    }
}
#[inline]
fn raw_stream_result<T, E>(
    result: Result<T, At<BufferError>>,
    source: Option<E>,
) -> Result<T, StreamError<E>> {
    match source {
        Some(e) => Err(StreamError::Source(e)),
        None => result.map_err(StreamError::Buffer),
    }
}
#[inline(never)]
fn raw_own_info(i: RasterInfo<'_>) -> RasterInfo<'static> {
    let signal = match i.signal {
        SignalInfo::Interleaved {
            layout,
            domain,
            format,
        } => SignalInfo::Interleaved {
            layout,
            domain: match domain {
                SignalDomain::Color(c) => {
                    SignalDomain::Color(ColorCow::Owned(Arc::new(c.as_color().clone())))
                }
                SignalDomain::RawData => SignalDomain::RawData,
            },
            format: format.map(|f| FormatCow::Owned(Arc::new(f.as_format().clone()))),
        },
        SignalInfo::Planar(p) => SignalInfo::Planar(PlanarInfo {
            planes: p.planes,
            crop_origin: p.crop_origin,
            chroma_siting: p.chroma_siting,
            color: p
                .color
                .map(|c| ColorCow::Owned(Arc::new(c.as_color().clone()))),
            matrix_coefficients: p.matrix_coefficients,
            range_override: p.range_override,
            alpha_override: p.alpha_override,
        }),
    };
    RasterInfo {
        width: i.width,
        height: i.height,
        signal,
        orientation: i.orientation,
        claims: i.claims,
        hdr: i
            .hdr
            .as_ref()
            .copied()
            .map_or(HdrCow::Empty, HdrCow::from_owned),
        origin: i.origin.map(|o| Cow::Owned(o.into_owned())),
    }
}
#[inline(never)]
fn raw_lazy_init(
    info: RasterInfo<'_>,
    cfg: WindowedConfig,
) -> Result<RawWindowState, At<BufferError>> {
    let cfg = raw_validate_config(cfg)?;
    raw_validate_info(&info)?;
    if info.width == 0 || info.height == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let info = raw_own_info(info);
    raw_window_plane_geometry(&info, PixelRect::new(0, 0, info.width, info.height))?;
    Ok(RawWindowState {
        info,
        cfg,
        next_core: 0,
        next_input: 0,
        eof: false,
        failed: false,
        chunks: VecDeque::new(),
        scratch: AlignedSamples::zeroed_bytes(0).map_err(|e| err_at(e.into()))?,
    })
}
#[derive(Clone, Copy, Default)]
struct WindowPlane {
    offset: usize,
    row_bytes: usize,
    width: u32,
    height: u32,
    first_row: u32,
}
#[inline(never)]
fn raw_window_plane_geometry(
    info: &RasterInfo<'_>,
    r: PixelRect,
) -> Result<([WindowPlane; 5], usize), At<BufferError>> {
    crate::grid::raw_check_crop((info.width, info.height), r)?;
    let mut planes = [WindowPlane::default(); 5];
    let n = match &info.signal {
        SignalInfo::Interleaved { layout, .. } => {
            let rb = crate::grid::raw_row_bytes(r.width, layout.bytes_per_pixel())?;
            planes[0] = WindowPlane {
                offset: 0,
                row_bytes: rb,
                width: r.width,
                height: r.height,
                first_row: r.y,
            };
            1
        }
        SignalInfo::Planar(p) => {
            let ox = p
                .crop_origin
                .0
                .checked_add(r.x)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let oy = p
                .crop_origin
                .1
                .checked_add(r.y)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            for (i, &f) in p.planes.as_slice().iter().enumerate() {
                f.validate().map_err(|e| err_at(e.into()))?;
                let (w, h) = f
                    .cropped_plane_dimensions(PixelRect::new(ox, oy, r.width, r.height))
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let rb = crate::grid::raw_row_bytes(w, f.bytes_per_element())?;
                planes[i] = WindowPlane {
                    offset: 0,
                    row_bytes: rb,
                    width: w,
                    height: h,
                    first_row: oy / u32::from(f.subsampling_divisors().1),
                };
            }
            p.planes.as_slice().len()
        }
    };
    Ok((planes, n))
}
#[inline(never)]
fn raw_window_planes(
    info: &RasterInfo<'_>,
    r: PixelRect,
) -> Result<([WindowPlane; 5], usize, usize), At<BufferError>> {
    let (mut planes, n) = raw_window_plane_geometry(info, r)?;
    let mut total = 0usize;
    for plane in &mut planes[..n] {
        total = total
            .checked_add(63)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?
            / 64
            * 64;
        plane.offset = total;
        total = total
            .checked_add(
                plane
                    .row_bytes
                    .checked_mul(plane.height as usize)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
            )
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    }
    Ok((planes, n, total))
}

#[inline(never)]
fn raw_lazy_next<'s>(
    state: &'s mut RawWindowState,
    source: &mut dyn ErasedSource,
) -> Result<Option<WindowedStrip<'s>>, At<BufferError>> {
    if state.failed {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    // Refuse an unaddressable actual window before pulling or retaining input.
    let mut next = state.next_core;
    let pending = raw_window_rect((state.info.width, state.info.height), &mut next, state.cfg);
    let layout = match pending
        .map(|(rect, _, _)| raw_window_planes(&state.info, rect))
        .transpose()
    {
        Ok(layout) => layout,
        Err(error) => {
            state.failed = true;
            return Err(error);
        }
    };
    let result = raw_lazy_advance(state, source);
    if result.is_err() {
        state.failed = true;
    }
    result?;
    if state.next_core >= state.info.height {
        return Ok(None);
    }
    let (rect, core, y) = pending.expect("remaining core");
    let (planes, n, total) = layout.expect("remaining window geometry");
    raw_ensure_scratch(&mut state.scratch, total)?;
    raw_copy_chunks(&state.chunks, &planes[..n], state.scratch.as_bytes_mut())?;
    state.next_core = next;
    raw_trim_chunks(state, rect.y);
    let window = raw_lazy_strip(&state.info, rect, &planes[..n], state.scratch.as_bytes())?;
    Ok(Some(WindowedStrip {
        window,
        core,
        window_start_y: rect.y,
        core_start_y: y,
    }))
}
#[inline(never)]
fn raw_lazy_advance(
    state: &mut RawWindowState,
    source: &mut dyn ErasedSource,
) -> Result<(), At<BufferError>> {
    let required = state
        .next_core
        .saturating_add(state.cfg.core_rows)
        .min(state.info.height)
        .saturating_add(state.cfg.halo_radius)
        .min(state.info.height);
    while state.next_input < required {
        let entry = source
            .next()?
            .ok_or_else(|| err_at(BufferError::InsufficientData))?;
        raw_admit_chunk(state, entry)?;
    }
    if state.next_input == state.info.height && !state.eof {
        if source.next()?.is_some() {
            return Err(err_at(BufferError::OutOfBounds));
        }
        state.eof = true;
    }
    Ok(())
}
#[inline(never)]
fn raw_admit_chunk(
    state: &mut RawWindowState,
    entry: StripEntry<'_>,
) -> Result<(), At<BufferError>> {
    let strip = entry.strip.as_view();
    let end = entry
        .start_y
        .checked_add(strip.height())
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    if entry.start_y != state.next_input
        || strip.width() != state.info.width
        || strip.height() == 0
        || end > state.info.height
    {
        return Err(err_at(BufferError::OutOfBounds));
    }
    raw_validate_chunk_info(&state.info, &strip, entry.start_y)?;
    raw_window_planes(
        &state.info,
        PixelRect::new(0, entry.start_y, strip.width(), strip.height()),
    )?;
    if let Some(previous) = state.chunks.back() {
        raw_check_shared_chroma(previous, &strip)?;
    }
    let raster = strip.to_owned()?;
    state
        .chunks
        .try_reserve(1)
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    state.chunks.push_back(OwnedChunk {
        start_y: entry.start_y,
        raster,
    });
    state.next_input = end;
    Ok(())
}
#[inline(never)]
fn raw_validate_chunk_info(
    info: &RasterInfo<'_>,
    strip: &RasterView<'_>,
    start_y: u32,
) -> Result<(), At<BufferError>> {
    if info.orientation != strip.orientation()
        || info.hdr.as_ref() != strip.hdr_ref()
        || info.origin.as_deref() != strip.origin()
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let okay = match (&info.signal, &strip.signal) {
        (
            SignalInfo::Interleaved {
                layout,
                domain,
                format,
            },
            AnySignalData::Interleaved(s),
        ) => {
            let c = match domain {
                SignalDomain::Color(c) => Some(c.as_color()),
                SignalDomain::RawData => None,
            };
            *layout == s.grid.layout()
                && c == strip.color()
                && format.as_ref().map(FormatCow::as_format) == strip.format()
        }
        (SignalInfo::Planar(p), AnySignalData::Planar(s)) => {
            let origin = p
                .crop_origin
                .1
                .checked_add(start_y)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            p.crop_origin.0 == s.crop_origin.0
                && origin == s.crop_origin.1
                && p.chroma_siting == s.chroma_siting
                && p.matrix_coefficients == s.matrix_coefficients
                && p.range_override == s.range
                && p.alpha_override == s.alpha
                && p.color.as_ref().map(ColorCow::as_color)
                    == s.color.as_ref().map(ColorCow::as_color)
                && p.planes.as_slice().iter().copied().eq(s
                    .planes
                    .as_slice()
                    .iter()
                    .map(|g| g.layout()))
        }
        _ => false,
    };
    if !okay {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    Ok(())
}
#[inline(never)]
fn raw_check_shared_chroma(
    previous: &OwnedChunk,
    next: &RasterView<'_>,
) -> Result<(), At<BufferError>> {
    if let (AnySignalData::Planar(a), AnySignalData::Planar(b)) =
        (&previous.raster.signal, &next.signal)
    {
        for (pa, pb) in a.planes.iter().zip(b.planes.as_slice()) {
            let sy = u32::from(pa.layout().subsampling_divisors().1);
            let a_first = a.crop_origin.1 / sy;
            let b_first = b.crop_origin.1 / sy;
            let a_end = a_first
                .checked_add(pa.height())
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            if b_first < a_end && pa.row(b_first - a_first) != pb.row(0) {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
        }
    }
    Ok(())
}
#[inline(never)]
fn raw_copy_chunks(
    chunks: &VecDeque<OwnedChunk>,
    planes: &[WindowPlane],
    dst: &mut [u8],
) -> Result<(), At<BufferError>> {
    for (i, p) in planes.iter().enumerate() {
        for local in 0..p.height {
            let absolute = p.first_row + local;
            let row = chunks
                .iter()
                .find_map(|chunk| raw_chunk_row(chunk, i, absolute))
                .ok_or_else(|| err_at(BufferError::InsufficientData))?;
            if row.len() != p.row_bytes {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
            let start = p.offset + (local as usize) * p.row_bytes;
            dst[start..start + p.row_bytes].copy_from_slice(row);
        }
    }
    Ok(())
}
#[inline(never)]
fn raw_chunk_row(c: &OwnedChunk, i: usize, absolute: u32) -> Option<&[u8]> {
    match &c.raster.signal {
        AnySignalData::Interleaved(s) => {
            let local = absolute.checked_sub(c.start_y)?;
            if i == 0 && local < s.grid.height() {
                Some(s.grid.row(local))
            } else {
                None
            }
        }
        AnySignalData::Planar(s) => {
            let p = s.planes.get(i)?;
            let sy = u32::from(p.layout().subsampling_divisors().1);
            let local = absolute.checked_sub(s.crop_origin.1 / sy)?;
            if local < p.height() {
                Some(p.row(local))
            } else {
                None
            }
        }
    }
}
#[inline(never)]
fn raw_trim_chunks(s: &mut RawWindowState, start: u32) {
    while s.chunks.len() > 1 {
        let next = &s.chunks[1];
        if next.start_y > start {
            break;
        }
        s.chunks.pop_front();
    }
}
#[inline(never)]
fn raw_lazy_strip<'s>(
    info: &'s RasterInfo<'_>,
    r: PixelRect,
    planes: &[WindowPlane],
    bytes: &'s [u8],
) -> Result<Strip<'s>, At<BufferError>> {
    let signal = match &info.signal {
        SignalInfo::Interleaved {
            layout,
            domain,
            format,
        } => {
            let p = planes[0];
            let color = if let Some(f) = format {
                AnyColor::Format(FormatCow::Borrowed(f.as_format()))
            } else {
                match domain {
                    SignalDomain::Color(c) => AnyColor::Color(ColorCow::Borrowed(c.as_color())),
                    SignalDomain::RawData => AnyColor::Raw,
                }
            };
            AnySignalData::Interleaved(InterleavedData {
                grid: Grid::<Slice<'_>>::new(bytes, p.width, p.height, p.row_bytes, *layout)?,
                color,
            })
        }
        SignalInfo::Planar(s) => {
            let mut index = 0;
            let out = try_map_inline(s.planes.as_slice(), |f: &PlaneFormat| {
                let p = planes[index];
                index += 1;
                Grid::<Slice<'_>, PlaneFormat>::new(
                    &bytes[p.offset..p.offset + p.row_bytes * p.height as usize],
                    p.width,
                    p.height,
                    p.row_bytes,
                    *f,
                )
            })?;
            let _ = index;
            AnySignalData::Planar(PlanarData {
                width: r.width,
                height: r.height,
                planes: out,
                crop_origin: (s.crop_origin.0 + r.x, s.crop_origin.1 + r.y),
                chroma_siting: s.chroma_siting,
                color: s.color.as_ref().map(|c| ColorCow::Borrowed(c.as_color())),
                matrix_coefficients: s.matrix_coefficients,
                range: s.range_override,
                alpha: s.alpha_override,
            })
        }
    };
    Ok(Raster {
        signal,
        metadata: BorrowedMetadata {
            claims: info.claims,
            hdr: info.hdr.as_ref().map_or(HdrCow::Empty, HdrCow::Borrowed),
            origin: info.origin.as_deref(),
            orientation: info.orientation,
        },
        groups: NoGroups,
    })
}

impl<'a> RasterView<'a> {
    /// Validate that every plane fits one contiguous fragment, retaining the sample lifetime.
    #[inline]
    pub fn into_strip(self) -> Result<Strip<'a>, At<BufferError>> {
        raw_contiguous_strip(self.signal, self.metadata)
    }
}

#[inline(never)]
fn raw_validate_info(info: &RasterInfo<'_>) -> Result<(), At<BufferError>> {
    if info.width == 0 || info.height == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    match &info.signal {
        SignalInfo::Interleaved {
            layout,
            domain,
            format,
        } => {
            layout.validate().map_err(|e| err_at(e.into()))?;
            if let Some(f) = format {
                if f.as_format().layout() != *layout {
                    return Err(err_at(BufferError::IncompatibleLayout));
                }
                match domain {
                    SignalDomain::Color(c) if c.as_color() == f.as_format().color() => (),
                    _ => return Err(err_at(BufferError::IncompatibleLayout)),
                }
            }
        }
        SignalInfo::Planar(p) => {
            let mut planes = [crate::planar::RawPlaneInfo {
                format: PlaneFormat::new(crate::PlaneRole::Y, crate::SampleType::U8),
                width: 0,
                height: 0,
            }; 5];
            for (i, &f) in p.planes.as_slice().iter().enumerate() {
                let (width, height) = f
                    .cropped_plane_dimensions(PixelRect::new(
                        p.crop_origin.0,
                        p.crop_origin.1,
                        info.width,
                        info.height,
                    ))
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                planes[i] = crate::planar::RawPlaneInfo {
                    format: f,
                    width,
                    height,
                };
            }
            crate::planar::raw_validate_planes(
                info.width,
                info.height,
                p.crop_origin,
                &planes[..p.planes.as_slice().len()],
            )?;
        }
    }
    Ok(())
}

impl<'a> Strip<'a> {
    /// Recover a packed specialization without copying pixels or allocating.
    pub fn into_pixel_view(self) -> Result<crate::PixelView<'a>, At<BufferError>> {
        match self.signal {
            AnySignalData::Interleaved(InterleavedData {
                grid,
                color: AnyColor::Format(color),
            }) => Ok(Raster {
                signal: InterleavedData { grid, color },
                metadata: self.metadata,
                groups: NoGroups,
            }),
            _ => Err(err_at(BufferError::IncompatibleLayout)),
        }
    }
    /// Recover a primary-planar specialization without copying pixels or allocating.
    pub fn into_planar_view(self) -> Result<crate::PlanarView<'a>, At<BufferError>> {
        match self.signal {
            AnySignalData::Planar(signal) => Ok(Raster {
                signal,
                metadata: self.metadata,
                groups: NoGroups,
            }),
            _ => Err(err_at(BufferError::IncompatibleLayout)),
        }
    }
}
impl<'a> RasterView<'a> {
    /// Borrow a packed specialization when its rows share one physical fragment.
    pub fn as_pixel_view(&self) -> Result<crate::PixelView<'_>, At<BufferError>> {
        self.as_view().into_strip()?.into_pixel_view()
    }
    /// Borrow a planar specialization when each plane shares one physical fragment.
    pub fn as_planar_view(&self) -> Result<crate::PlanarView<'_>, At<BufferError>> {
        self.as_view().into_strip()?.into_planar_view()
    }
}

impl<'a> RasterView<'a> {
    /// Recover a packed specialization retaining the original borrowed lifetime.
    pub fn into_pixel_view(self) -> Result<crate::PixelView<'a>, At<BufferError>> {
        self.into_strip()?.into_pixel_view()
    }
    /// Recover a planar specialization retaining the original borrowed lifetime.
    pub fn into_planar_view(self) -> Result<crate::PlanarView<'a>, At<BufferError>> {
        self.into_strip()?.into_planar_view()
    }
}

impl IntoStripSource for ResidentStrips<'_> {
    type Source = Self;
    fn into_strip_source(self, max_rows: u32) -> Result<Self, At<BufferError>> {
        raw_resident_cursor(self.view, max_rows)
    }
}
impl<'a> IntoStripSource for crate::PixelView<'a> {
    type Source = ResidentStrips<'a>;
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        raw_resident_cursor(self.into(), max_rows)
    }
}

/// Borrowing factory for repeatable passes without cloning pixels or fallible state.
pub trait OpenStripSource {
    /// Error shared by every fresh cursor.
    type ReplayError;
    /// Fresh cursor borrowing this source.
    type Cursor<'a>: StripSource<Error = Self::ReplayError>
    where
        Self: 'a;
    /// Open a fresh forward pass with a bounded requested strip height.
    fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>>;
}
impl OpenStripSource for ResidentStrips<'_> {
    type ReplayError = At<BufferError>;
    type Cursor<'a>
        = ResidentStrips<'a>
    where
        Self: 'a;
    fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
        self.view.strips(max_rows)
    }
}
macro_rules! resident_replay {
    ($($t:ty),* $(,)?) => {$(
        impl OpenStripSource for $t {
            type ReplayError = At<BufferError>;
            type Cursor<'a> = ResidentStrips<'a> where Self: 'a;
            #[inline]
            fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
                self.strips(max_rows)
            }
        }
    )*};
}
resident_replay!(
    RasterView<'_>,
    PixelView<'_>,
    PlanarView<'_>,
    BandedView<'_>,
    BandedPlanarView<'_>,
    RasterBuf,
    PixelBuf,
    PlanarBuf,
    BandedBuf,
    BandedPlanarBuf
);
impl<T: OpenStripSource + ?Sized> OpenStripSource for &T {
    type ReplayError = T::ReplayError;
    type Cursor<'a>
        = T::Cursor<'a>
    where
        Self: 'a;
    #[inline]
    fn open_strips(&self, max_rows: u32) -> Result<Self::Cursor<'_>, At<BufferError>> {
        T::open_strips(self, max_rows)
    }
}
macro_rules! view_source {
    ($($t:ty),* $(,)?) => {$(
        impl<'a> IntoStripSource for $t {
            type Source = ResidentStrips<'a>;
            #[inline]
            fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
                raw_resident_cursor(self.into(), max_rows)
            }
        }
    )*};
}
view_source!(PlanarView<'a>, BandedView<'a>, BandedPlanarView<'a>);
source_factory!(PixelView<'_>);
source_factory!(PlanarView<'_>);
source_factory!(BandedView<'_>);
source_factory!(BandedPlanarView<'_>);
impl<S: StripSource> Windowed<S> {
    /// Borrow the upstream source for opening an independent replay pass.
    pub fn source(&self) -> &S {
        &self.source
    }
}

#[inline(never)]
fn raw_borrow_banded<'s>(p: &'s BandedView<'_>) -> RasterView<'s> {
    Raster {
        signal: AnySignalData::Interleaved(InterleavedData {
            grid: p.signal.grid.as_any_view(),
            color: AnyColor::Format(FormatCow::Borrowed(p.signal.color)),
        }),
        metadata: raw_reborrow_metadata(&p.metadata),
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_borrow_banded_planar<'s>(p: &'s BandedPlanarView<'_>) -> RasterView<'s> {
    let s = &p.signal;
    Raster {
        signal: AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: from_iter_inline(
                s.planes.as_slice().iter().map(Grid::as_any_view),
                s.planes.as_slice().len(),
            ),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color.as_ref().map(|c| ColorCow::Borrowed(c.as_color())),
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
        metadata: raw_reborrow_metadata(&p.metadata),
        groups: NoGroups,
    }
}
fn raw_reborrow_metadata<'s>(m: &'s BorrowedMetadata<'_>) -> BorrowedMetadata<'s> {
    BorrowedMetadata {
        claims: m.claims,
        hdr: m.hdr.as_ref().map_or(HdrCow::Empty, HdrCow::Borrowed),
        origin: m.origin,
        orientation: m.orientation,
    }
}
