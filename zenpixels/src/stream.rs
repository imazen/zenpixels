//! Zero-GAT lending strip streaming (`StripSource`, `IntoStripSource`, `RewindStripSource`),
//! bounded clipped halo windows (`Windowed<S>`, `Windows<'a>`), and reusable 64B-aligned
//! [`StreamScratch`] buffers.
//!
//! Two orthogonal zero-GAT replay capabilities replace PR #188's GAT `OpenStripSource`:
//! - **Lock-free `&self` fan-out:** `&'a PixelBuf`, `&'a PlanarBuf`, `&'a ImageBuf`, and views
//!   implement [`IntoStripSource`] via `.strips(max_rows)` so multiple threads can stream
//!   independently from one cached frame.
//! - **Mutable single-cursor rewind:** [`RewindStripSource::rewind`] resets any seekable or
//!   resident cursor (including `TempFileSource`, `Read + Seek` decoders, and scratch-reusing
//!   [`Windowed<S>`]) without reallocating scratch memory.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt;
use whereat::At;

use crate::cicp::MatrixCoefficients;
use crate::claims::SampleClaims;
use crate::color::{AlphaMode, ColorOrigin, ColorSpace, HdrMetadata, PixelFormat, SignalRange};
use crate::groups::{ImageBuf, ImageSignal, ImageSignalView, ImageView};
use crate::layout::{PixelRect, PlaneFormat};
use crate::orientation::Orientation;
use crate::pixel::{BandView, PixelBuf, PixelView};
use crate::pixel_ops::{BufferError, err_at};
use crate::planar::{PlanarBuf, PlanarView, raw_plane_crop};
use crate::plane::{PlaneView, plane_row_bytes};
use crate::sample::ChromaSiting;
use crate::storage::{AlignedSamples, BufferPool, PixelStorage};

/// One contiguous borrowed primary-signal strip (always single-slab, covariant in `'a`).
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // PlanarView is intentionally stack-inline for zero-alloc streaming
pub enum Strip<'a> {
    /// Contiguous packed color rows with infallible `(as_bytes(), stride_bytes())`.
    Packed(BandView<'a>),
    /// Contiguous 1..=3 primary component planes (each single-slab).
    Planar(PlanarView<'a>),
}

impl<'a> Strip<'a> {
    /// Active width in luma pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        match self {
            Self::Packed(b) => b.width(),
            Self::Planar(p) => p.width(),
        }
    }

    /// Active height in luma rows.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        match self {
            Self::Packed(b) => b.height(),
            Self::Planar(p) => p.height(),
        }
    }

    /// `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width(), self.height())
    }

    /// Borrow packed [`BandView<'a>`] if `Packed`.
    #[inline]
    #[must_use]
    pub fn as_packed(&self) -> Option<&BandView<'a>> {
        match self {
            Self::Packed(b) => Some(b),
            Self::Planar(_) => None,
        }
    }

    /// Consume into [`PixelView<'a>`] if `Packed`.
    #[inline]
    #[must_use]
    pub fn into_pixel_view(self) -> Option<PixelView<'a>> {
        match self {
            Self::Packed(b) => Some(b.into_pixel_view()),
            Self::Planar(_) => None,
        }
    }

    /// Borrow [`PlanarView<'a>`] if `Planar`.
    #[inline]
    #[must_use]
    pub fn as_planar(&self) -> Option<&PlanarView<'a>> {
        match self {
            Self::Planar(p) => Some(p),
            Self::Packed(_) => None,
        }
    }

    /// Consume into [`PlanarView<'a>`] if `Planar`.
    #[inline]
    #[must_use]
    pub fn into_planar_view(self) -> Option<PlanarView<'a>> {
        match self {
            Self::Planar(p) => Some(p),
            Self::Packed(_) => None,
        }
    }

    /// Zero-copy crop within this strip.
    pub fn crop(&self, rect: PixelRect) -> Result<Strip<'a>, At<BufferError>> {
        match self {
            Self::Packed(b) => {
                let v = b.clone().into_pixel_view().crop(rect)?;
                let band = v.bands().next().expect("single-slab cropped band");
                Ok(Self::Packed(band))
            }
            Self::Planar(p) => Ok(Self::Planar(p.crop(rect)?)),
        }
    }
}

/// Complete planar frame declaration up front before consuming strips.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PlanarInfo<'a> {
    /// Plane formats (`1..=255`; `1..=4` stack-inline).
    pub planes: Cow<'a, [PlaneFormat]>,
    /// Absolute luma crop origin preserving chroma phase.
    pub crop_origin: (u32, u32),
    /// Chroma sample siting.
    pub chroma_siting: ChromaSiting,
    /// Optional color interpretation.
    pub color: Option<Cow<'a, ColorSpace>>,
    /// Matrix coefficients (YCbCr / ICtCp / Identity).
    pub matrix_coefficients: Option<MatrixCoefficients>,
    /// Explicit signal range override.
    pub range_override: Option<SignalRange>,
    /// Explicit alpha mode override.
    pub alpha_override: Option<AlphaMode>,
}

impl<'a> PlanarInfo<'a> {
    /// Construct a planar frame declaration with default `(0, 0)` crop origin and unknown siting.
    #[inline]
    #[must_use]
    pub const fn new(planes: Cow<'a, [PlaneFormat]>) -> Self {
        Self {
            planes,
            crop_origin: (0, 0),
            chroma_siting: ChromaSiting::Unknown,
            color: None,
            matrix_coefficients: None,
            range_override: None,
            alpha_override: None,
        }
    }

    /// Set the absolute luma crop origin.
    #[inline]
    #[must_use]
    pub const fn with_crop_origin(mut self, crop_origin: (u32, u32)) -> Self {
        self.crop_origin = crop_origin;
        self
    }

    /// Set chroma sample siting.
    #[inline]
    #[must_use]
    pub const fn with_chroma_siting(mut self, chroma_siting: ChromaSiting) -> Self {
        self.chroma_siting = chroma_siting;
        self
    }

    /// Set the optional color interpretation.
    #[inline]
    #[must_use]
    pub fn with_color(mut self, color: Option<Cow<'a, ColorSpace>>) -> Self {
        self.color = color;
        self
    }

    /// Set matrix coefficients (YCbCr / ICtCp / Identity).
    #[inline]
    #[must_use]
    pub const fn with_matrix_coefficients(
        mut self,
        matrix_coefficients: Option<MatrixCoefficients>,
    ) -> Self {
        self.matrix_coefficients = matrix_coefficients;
        self
    }

    /// Set explicit signal range override.
    #[inline]
    #[must_use]
    pub const fn with_range_override(mut self, range_override: Option<SignalRange>) -> Self {
        self.range_override = range_override;
        self
    }

    /// Set explicit alpha mode override.
    #[inline]
    #[must_use]
    pub const fn with_alpha_override(mut self, alpha_override: Option<AlphaMode>) -> Self {
        self.alpha_override = alpha_override;
        self
    }
}

/// Physical layout and semantic signal declaration for a complete streaming frame.
#[derive(Clone, Debug)]
pub enum SignalInfo<'a> {
    /// Packed interleaved color pixels.
    Packed(Cow<'a, PixelFormat>),
    /// Multi-plane primary signal.
    Planar(PlanarInfo<'a>),
}

/// Complete frame facts declared up front by any [`StripSource`] before yielding strips.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FrameInfo<'a> {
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
    /// Descriptive HDR metadata.
    pub hdr: HdrMetadata,
    /// Original container color provenance, if attached.
    pub origin: Option<Cow<'a, ColorOrigin>>,
}

impl<'a> FrameInfo<'a> {
    /// Construct a frame declaration with identity orientation, no claims, empty HDR metadata, and no origin.
    #[inline]
    #[must_use]
    pub fn new(width: u32, height: u32, signal: SignalInfo<'a>) -> Self {
        Self {
            width,
            height,
            signal,
            orientation: Orientation::Identity,
            claims: SampleClaims::NONE,
            hdr: HdrMetadata::default(),
            origin: None,
        }
    }

    /// Set pending display orientation.
    #[inline]
    #[must_use]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Set caller-proven sample evidence.
    #[inline]
    #[must_use]
    pub const fn with_claims(mut self, claims: SampleClaims) -> Self {
        self.claims = claims;
        self
    }

    /// Set descriptive HDR metadata.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = hdr;
        self
    }

    /// Set original container color provenance.
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: Option<Cow<'a, ColorOrigin>>) -> Self {
        self.origin = origin;
        self
    }
}

impl FrameInfo<'_> {
    /// Extract packed [`PixelFormat`] reference if this frame is `SignalInfo::Packed`.
    #[inline]
    #[must_use]
    pub fn packed_format(&self) -> Option<&PixelFormat> {
        match &self.signal {
            SignalInfo::Packed(f) => Some(f.as_ref()),
            SignalInfo::Planar(_) => None,
        }
    }

    /// Extract [`PlanarInfo`] reference if this frame is `SignalInfo::Planar`.
    #[inline]
    #[must_use]
    pub fn planar_info(&self) -> Option<&PlanarInfo<'_>> {
        match &self.signal {
            SignalInfo::Planar(p) => Some(p),
            SignalInfo::Packed(_) => None,
        }
    }
}

/// One contiguous borrowed primary-signal strip paired with its global luma `start_y`.
#[derive(Clone, Debug)]
pub struct StripEntry<'a> {
    /// Zero-based luma row index relative to the complete frame.
    pub start_y: u32,
    /// Contiguous packed or planar strip.
    pub strip: Strip<'a>,
}

/// One-pass lending strip producer. Returned [`StripEntry<'_>`] borrows until the next
/// mutable call on `self`.
pub trait StripSource {
    /// Source-specific failure type.
    type Error;

    /// Complete frame declaration, available before consuming any strips.
    fn info(&self) -> FrameInfo<'_>;

    /// Yield the next non-empty contiguous strip, or `Ok(None)` at exact end of frame.
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error>;

    /// Map errors produced by this strip source using `f`.
    #[inline]
    fn map_err<E, F>(self, f: F) -> MapErr<Self, F>
    where
        Self: Sized,
        F: FnMut(Self::Error) -> E,
    {
        MapErr {
            source: self,
            map: f,
        }
    }

    /// Borrow bounded clipped vertical halo windows over this strip source.
    #[inline]
    fn windowed(self, config: WindowedConfig) -> Result<Windowed<Self>, At<BufferError>>
    where
        Self: Sized,
    {
        Windowed::new(self, config)
    }
}

/// Strip source adapter returned by [`StripSource::map_err`].
pub struct MapErr<S, F> {
    source: S,
    map: F,
}

impl<S: fmt::Debug, F> fmt::Debug for MapErr<S, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MapErr")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl<S, F> MapErr<S, F> {
    /// Consume the adapter and return the wrapped strip source.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> S {
        self.source
    }
}

impl<S, F, E> StripSource for MapErr<S, F>
where
    S: StripSource,
    F: FnMut(S::Error) -> E,
{
    type Error = E;

    #[inline]
    fn info(&self) -> FrameInfo<'_> {
        self.source.info()
    }

    #[inline]
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        self.source.next_strip().map_err(&mut self.map)
    }
}

impl<S, F, E> RewindStripSource for MapErr<S, F>
where
    S: RewindStripSource,
    F: FnMut(S::Error) -> E,
{
    #[inline]
    fn rewind(&mut self) -> Result<(), Self::Error> {
        self.source.rewind().map_err(&mut self.map)
    }
}

/// Replayable resident strip factory. Implementations on shared references (`&'a PixelBuf`,
/// `&'a PlanarBuf`, `&'a ImageBuf`) support lock-free concurrent multi-thread fan-out.
pub trait IntoStripSource {
    /// Concrete strip cursor type.
    type Source: StripSource;

    /// Open a strip cursor bounded by `max_rows` rows per strip (must be `>= 1`).
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>>;
}

/// Zero-GAT mutable multi-pass strip source.
///
/// Replaces PR #188's GAT `OpenStripSource`: supports resident buffers, `TempFileSource`,
/// `Read + Seek` decoders, and scratch-reusing adapters (`Windowed<S>`, `MapErr<S, F>`)
/// with one simple `&mut self` method.
pub trait RewindStripSource: StripSource {
    /// Reset cursor position back to row `0`, reusing any allocated scratch buffers in place.
    fn rewind(&mut self) -> Result<(), Self::Error>;
}

/// Error returned by strip adapters distinguishing source errors from buffer/geometry errors.
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamError<E> {
    /// Underlying source error.
    Source(E),
    /// Invalid geometry, contradictory shared chroma row, premature EOF, or OOM.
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

/// Reusable 64-byte aligned scratch workspace shared across streaming frames/tiles so
/// steady-state frames `2..N` perform zero heap allocations.
#[derive(Debug)]
pub struct StreamScratch {
    pool: Option<BufferPool>,
    bytes: PixelStorage,
    f32s: Vec<f32>,
}

impl Default for StreamScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamScratch {
    /// Create an empty reusable scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pool: None,
            bytes: PixelStorage::from_aligned(
                AlignedSamples::zeroed_bytes(0).expect("empty aligned samples"),
            ),
            f32s: Vec::new(),
        }
    }

    /// Create a scratch workspace backed by a [`BufferPool`].
    #[must_use]
    pub fn with_pool(pool: BufferPool) -> Self {
        Self {
            pool: Some(pool),
            bytes: PixelStorage::from_aligned(
                AlignedSamples::zeroed_bytes(0).expect("empty aligned samples"),
            ),
            f32s: Vec::new(),
        }
    }

    /// Clear logical state while retaining allocated capacity for the next frame.
    #[inline]
    pub fn reset(&mut self) {
        self.f32s.clear();
    }

    /// Current retained byte capacity.
    #[inline]
    #[must_use]
    pub fn byte_capacity(&self) -> usize {
        self.bytes.byte_capacity()
    }

    /// Ensure at least `len` zeroed 64B-aligned bytes are available, reusing existing capacity
    /// when large enough (0 allocations on steady-state reuse).
    pub fn prepare_bytes(&mut self, len: usize) -> Result<&mut [u8], At<BufferError>> {
        if self.bytes.try_reuse_capacity(len, 64, false) {
            return self.bytes.try_cow_bytes_mut().map_err(|e| err_at(e.into()));
        }
        self.bytes = match &self.pool {
            Some(pool) => pool.checkout_storage(len),
            None => PixelStorage::zeroed_aligned64_bytes(len),
        }
        .map_err(|e| err_at(e.into()))?;
        self.bytes.try_cow_bytes_mut().map_err(|e| err_at(e.into()))
    }

    /// Ensure at least `len` `f32` elements are available, reusing capacity without reallocating.
    pub fn prepare_f32(&mut self, len: usize) -> Result<&mut [f32], At<BufferError>> {
        if self.f32s.len() < len {
            let add = len - self.f32s.len();
            self.f32s
                .try_reserve(add)
                .map_err(|_| err_at(BufferError::AllocationFailed))?;
            self.f32s.resize(len, 0.0);
        }
        Ok(&mut self.f32s[..len])
    }
}

/// Positive core strip height and symmetric vertical halo radius (real edges clipped, never padded).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct WindowedConfig {
    /// Requested non-overlapping core height in luma rows.
    pub core_rows: u32,
    /// Maximum vertical context above and below each core in luma rows.
    pub halo_radius: u32,
}

impl WindowedConfig {
    /// Validate positive `core_rows` and non-overflowing `core_rows + 2 * halo_radius`.
    pub fn new(core_rows: u32, halo_radius: u32) -> Result<Self, At<BufferError>> {
        if core_rows == 0
            || core_rows
                .checked_add(halo_radius)
                .and_then(|n| n.checked_add(halo_radius))
                .is_none()
        {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        Ok(Self {
            core_rows,
            halo_radius,
        })
    }
}

/// Borrowed clipped context window paired with the non-overlapping core rectangle it supports.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WindowedStrip<'a> {
    /// Real context samples (no synthetic border padding).
    pub window: Strip<'a>,
    /// Core rectangle relative to `window`.
    pub core: PixelRect,
    /// First luma row of `window` relative to the complete frame.
    pub window_start_y: u32,
    /// First luma row of `core` relative to the complete frame.
    pub core_start_y: u32,
}

impl<'a> WindowedStrip<'a> {
    /// Construct a [`WindowedStrip`] pairing a context window with its non-overlapping core rect.
    #[inline]
    #[must_use]
    pub const fn new(
        window: Strip<'a>,
        core: PixelRect,
        window_start_y: u32,
        core_start_y: u32,
    ) -> Self {
        Self {
            window,
            core,
            window_start_y,
            core_start_y,
        }
    }
}

/// Resident zero-copy strip cursor over any [`PixelBuf`], [`PixelView`], [`PlanarBuf`],
/// [`PlanarView`], [`ImageBuf`], or [`ImageView`]. Implements both [`StripSource`] and
/// [`RewindStripSource`].
#[derive(Clone, Debug)]
pub struct ResidentStrips<'a> {
    view: ImageSignalView<'a>,
    plane_formats: Option<crate::planar::InlinePlanes<PlaneFormat>>,
    next_y: u32,
    max_rows: u32,
}

impl<'a> ResidentStrips<'a> {
    pub(crate) fn new(view: ImageSignalView<'a>, max_rows: u32) -> Result<Self, At<BufferError>> {
        if max_rows == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let plane_formats = match &view {
            ImageSignalView::Planar(p) => Some(crate::planar::InlinePlanes::from_iter(
                p.planes().iter().map(crate::PlaneView::format),
                p.planes().len(),
            )),
            ImageSignalView::Packed(_) => None,
        };
        Ok(Self {
            view,
            plane_formats,
            next_y: 0,
            max_rows,
        })
    }
}

impl StripSource for ResidentStrips<'_> {
    type Error = At<BufferError>;

    #[inline]
    fn info(&self) -> FrameInfo<'_> {
        match &self.view {
            ImageSignalView::Packed(p) => FrameInfo {
                width: p.width(),
                height: p.height(),
                signal: SignalInfo::Packed(Cow::Borrowed(p.format())),
                orientation: p.orientation(),
                claims: p.attached_claims(),
                hdr: p.hdr(),
                origin: p.origin().map(Cow::Borrowed),
            },
            ImageSignalView::Planar(p) => FrameInfo {
                width: p.width(),
                height: p.height(),
                signal: SignalInfo::Planar(PlanarInfo {
                    planes: Cow::Borrowed(
                        self.plane_formats
                            .as_ref()
                            .map_or(&[][..], crate::planar::InlinePlanes::as_slice),
                    ),
                    crop_origin: p.crop_origin(),
                    chroma_siting: p.chroma_siting(),
                    color: p.color().map(Cow::Borrowed),
                    matrix_coefficients: p.matrix_coefficients(),
                    range_override: p.range_override(),
                    alpha_override: p.alpha_override(),
                }),
                orientation: p.orientation(),
                claims: p.attached_claims(),
                hdr: p.hdr(),
                origin: p.origin().map(Cow::Borrowed),
            },
        }
    }

    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let total_h = self.view.height();
        if self.next_y >= total_h {
            return Ok(None);
        }
        let start_y = self.next_y;
        let req_h = self.max_rows.min(total_h - start_y);
        match &self.view {
            ImageSignalView::Packed(p) => {
                // Find the band containing `start_y` and clamp to that contiguous band's end
                // so the returned `BandView` is always single-slab with zero copying!
                let mut chosen: Option<BandView<'_>> = None;
                for band in p.bands() {
                    let b_end = band.start_y() + band.height();
                    if start_y >= band.start_y() && start_y < b_end {
                        let local_y = start_y - band.start_y();
                        let h = req_h.min(b_end - start_y);
                        chosen = Some(band.sub_rows_owned(local_y, h, start_y));
                        break;
                    }
                }
                let band = chosen.ok_or_else(|| err_at(BufferError::OutOfBounds))?;
                self.next_y = start_y + band.height();
                Ok(Some(StripEntry {
                    start_y,
                    strip: Strip::Packed(band),
                }))
            }
            ImageSignalView::Planar(p) => {
                if !p.is_banded() {
                    let sub = p.sub_rows(start_y, req_h)?;
                    self.next_y = start_y + req_h;
                    return Ok(Some(StripEntry {
                        start_y,
                        strip: Strip::Planar(sub),
                    }));
                }
                // Banded planar: clamp strip height to the co-registered band containing `start_y`.
                for pb in p.bands() {
                    let b_end = pb.start_y + pb.view.height();
                    if start_y >= pb.start_y && start_y < b_end {
                        let local_y = start_y - pb.start_y;
                        let h = req_h.min(b_end - start_y);
                        let sub = pb.view.sub_rows(local_y, h)?;
                        self.next_y = start_y + h;
                        return Ok(Some(StripEntry {
                            start_y,
                            strip: Strip::Planar(sub),
                        }));
                    }
                }
                Err(err_at(BufferError::OutOfBounds))
            }
        }
    }
}

impl RewindStripSource for ResidentStrips<'_> {
    #[inline]
    fn rewind(&mut self) -> Result<(), Self::Error> {
        self.next_y = 0;
        Ok(())
    }
}

/// Clipped vertical halo window iterator over any [`StripSource`] (one-pass or rewindable).
///
/// Maintains a bounded rolling ring buffer of size `core_rows + 2 * halo_radius` inside a
/// reusable [`StreamScratch`], clips real image edges, and rejects premature EOF or
/// contradictory overlapping shared chroma rows at strip seams.
pub struct Windowed<S> {
    source: S,
    cfg: WindowedConfig,
    scratch: StreamScratch,
    width: u32,
    height: u32,
    next_core_y: u32,
    received_y: u32,
    eof: bool,
    // Ring buffer state for packed or planar rows.
    packed_format: Option<PixelFormat>,
    planar_info: Option<OwnedPlanarHeader>,
    /// Packed row ring: row `y` lives at slot `y % ring_rows`.
    ring_rows: usize,
    ring_row_bytes: usize,
    ring_bytes: Vec<u8>,
    /// Per-plane ring buffers for planar sources: `(plane_ring_rows, row_bytes, plane_buf, valid_y)`.
    plane_rings: Vec<PlaneRing>,
    /// Contiguous assembled window buffer handed out by `next_window(&mut self)`.
    out_buf: Vec<u8>,
}

#[derive(Clone, Debug)]
struct OwnedPlanarHeader {
    planes: Vec<PlaneFormat>,
    crop_origin: (u32, u32),
    chroma_siting: ChromaSiting,
    color: Option<ColorSpace>,
    matrix_coefficients: Option<MatrixCoefficients>,
    range_override: Option<SignalRange>,
    alpha_override: Option<AlphaMode>,
    orientation: Orientation,
    claims: SampleClaims,
    hdr: HdrMetadata,
    origin: Option<ColorOrigin>,
}

#[derive(Debug)]
struct PlaneRing {
    format: PlaneFormat,
    width: u32,
    row_bytes: usize,
    ring_rows: usize,
    data: Vec<u8>,
    /// Tracks which absolute plane row index currently occupies each ring slot (for seam validation).
    slot_y: Vec<Option<u32>>,
}

impl<S: StripSource> Windowed<S> {
    /// Wrap `source` in a clipped halo window adapter with fresh [`StreamScratch`].
    pub fn new(source: S, cfg: WindowedConfig) -> Result<Self, At<BufferError>> {
        Self::with_scratch(source, cfg, StreamScratch::new())
    }

    /// Wrap `source` reusing an existing [`StreamScratch`].
    pub fn with_scratch(
        source: S,
        cfg: WindowedConfig,
        scratch: StreamScratch,
    ) -> Result<Self, At<BufferError>> {
        let cfg = WindowedConfig::new(cfg.core_rows, cfg.halo_radius)?;
        let info = source.info();
        let width = info.width;
        let height = info.height;
        if width == 0 || height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let max_win = cfg
            .core_rows
            .saturating_add(cfg.halo_radius.saturating_mul(2))
            .min(height) as usize;
        match info.signal {
            SignalInfo::Packed(fmt) => {
                let fmt = fmt.into_owned();
                let rb = (width as usize)
                    .checked_mul(fmt.layout().bytes_per_pixel())
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let ring_rows = max_win.max(1);
                let ring_len = ring_rows
                    .checked_mul(rb)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let ring_bytes = bytemuck::allocation::try_zeroed_vec(ring_len)
                    .map_err(|()| err_at(BufferError::AllocationFailed))?;
                Ok(Self {
                    source,
                    cfg,
                    scratch,
                    width,
                    height,
                    next_core_y: 0,
                    received_y: 0,
                    eof: false,
                    packed_format: Some(fmt),
                    planar_info: None,
                    ring_rows,
                    ring_row_bytes: rb,
                    ring_bytes,
                    plane_rings: Vec::new(),
                    out_buf: Vec::new(),
                })
            }
            SignalInfo::Planar(pi) => {
                let header = OwnedPlanarHeader {
                    planes: pi.planes.into_owned(),
                    crop_origin: pi.crop_origin,
                    chroma_siting: pi.chroma_siting,
                    color: pi.color.map(Cow::into_owned),
                    matrix_coefficients: pi.matrix_coefficients,
                    range_override: pi.range_override,
                    alpha_override: pi.alpha_override,
                    orientation: info.orientation,
                    claims: info.claims,
                    hdr: info.hdr,
                    origin: info.origin.map(Cow::into_owned),
                };
                let mut plane_rings = Vec::new();
                plane_rings
                    .try_reserve_exact(header.planes.len())
                    .map_err(|_| err_at(BufferError::AllocationFailed))?;
                let full_rect =
                    PixelRect::new(header.crop_origin.0, header.crop_origin.1, width, height);
                for &pf in &header.planes {
                    let (pw, ph) = pf
                        .cropped_plane_dimensions(full_rect)
                        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                    let (_, sy) = pf.subsampling_divisors();
                    let rb = plane_row_bytes(pw, pf)?;
                    let p_ring_rows = (max_win.div_ceil(usize::from(sy)) + 2)
                        .min(ph as usize)
                        .max(1);
                    let total = p_ring_rows
                        .checked_mul(rb)
                        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                    let data = bytemuck::allocation::try_zeroed_vec(total)
                        .map_err(|()| err_at(BufferError::AllocationFailed))?;
                    let mut slot_y = Vec::new();
                    slot_y
                        .try_reserve_exact(p_ring_rows)
                        .map_err(|_| err_at(BufferError::AllocationFailed))?;
                    slot_y.resize(p_ring_rows, None);
                    plane_rings.push(PlaneRing {
                        format: pf,
                        width: pw,
                        row_bytes: rb,
                        ring_rows: p_ring_rows,
                        data,
                        slot_y,
                    });
                }
                Ok(Self {
                    source,
                    cfg,
                    scratch,
                    width,
                    height,
                    next_core_y: 0,
                    received_y: 0,
                    eof: false,
                    packed_format: None,
                    planar_info: Some(header),
                    ring_rows: max_win.max(1),
                    ring_row_bytes: 0,
                    ring_bytes: Vec::new(),
                    plane_rings,
                    out_buf: Vec::new(),
                })
            }
        }
    }

    /// Borrow frame info from the underlying source.
    #[inline]
    pub fn info(&self) -> FrameInfo<'_> {
        self.source.info()
    }

    /// Borrow the reusable [`StreamScratch`].
    #[inline]
    pub fn scratch_mut(&mut self) -> &mut StreamScratch {
        &mut self.scratch
    }

    /// Borrow the underlying [`StripSource`].
    #[inline]
    #[must_use]
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Consume and return the underlying [`StripSource`].
    #[inline]
    #[must_use]
    pub fn into_source(self) -> S {
        self.source
    }

    /// Consume and return `(source, scratch)` for reuse on the next frame.
    #[inline]
    pub fn into_parts(self) -> (S, StreamScratch) {
        (self.source, self.scratch)
    }

    /// Pull the next clipped [`WindowedStrip<'_>`].
    pub fn next_window(&mut self) -> Result<Option<WindowedStrip<'_>>, StreamError<S::Error>> {
        if self.next_core_y >= self.height {
            if !self.eof {
                // Verify strict EOF: reject excess strips or trailing source errors after frame height.
                match self.source.next_strip().map_err(StreamError::Source)? {
                    None => self.eof = true,
                    Some(_) => {
                        return Err(StreamError::Buffer(err_at(BufferError::InvalidDimensions)));
                    }
                }
            }
            return Ok(None);
        }
        let core_y = self.next_core_y;
        let core_h = self.cfg.core_rows.min(self.height - core_y);
        let win_start = core_y.saturating_sub(self.cfg.halo_radius);
        let win_end = (core_y + core_h)
            .saturating_add(self.cfg.halo_radius)
            .min(self.height);

        // Pump upstream strips until we have buffered through `win_end`.
        while self.received_y < win_end {
            if self.eof {
                return Err(StreamError::Buffer(err_at(BufferError::InsufficientData)));
            }
            let Some(entry) = self.source.next_strip().map_err(StreamError::Source)? else {
                self.eof = true;
                return Err(StreamError::Buffer(err_at(BufferError::InsufficientData)));
            };
            if entry.start_y != self.received_y || entry.strip.width() != self.width {
                return Err(StreamError::Buffer(err_at(BufferError::InvalidDimensions)));
            }
            let sh = entry.strip.height();
            if sh == 0 || self.received_y.saturating_add(sh) > self.height {
                return Err(StreamError::Buffer(err_at(BufferError::InvalidDimensions)));
            }
            ingest_strip_into(
                self.width,
                self.next_core_y,
                self.received_y,
                self.cfg.halo_radius,
                self.packed_format.is_some(),
                self.planar_info.as_ref(),
                &mut self.ring_rows,
                self.ring_row_bytes,
                &mut self.ring_bytes,
                &mut self.plane_rings,
                entry.start_y,
                &entry.strip,
            )
            .map_err(StreamError::Buffer)?;
            self.received_y += sh;
        }

        // If this is the final core and we reached frame height, verify strict EOF on the source
        // only when caller advances past the final window (done naturally on next call).
        self.next_core_y = core_y + core_h;

        let win_h = win_end - win_start;
        let core = PixelRect::new(0, core_y - win_start, self.width, core_h);

        if let Some(ref fmt) = self.packed_format {
            let total = (win_h as usize)
                .checked_mul(self.ring_row_bytes)
                .ok_or_else(|| StreamError::Buffer(err_at(BufferError::InvalidDimensions)))?;
            let dst = self
                .scratch
                .prepare_bytes(total)
                .map_err(StreamError::Buffer)?;
            for i in 0..win_h as usize {
                let abs_y = (win_start as usize) + i;
                let slot = abs_y % self.ring_rows;
                let s0 = slot * self.ring_row_bytes;
                let d0 = i * self.ring_row_bytes;
                dst[d0..d0 + self.ring_row_bytes]
                    .copy_from_slice(&self.ring_bytes[s0..s0 + self.ring_row_bytes]);
            }
            let info = self.source.info();
            let pv = PixelView::new(dst, self.width, win_h, self.ring_row_bytes, fmt.clone())
                .map_err(StreamError::Buffer)?
                .with_orientation(info.orientation)
                .with_hdr(info.hdr)
                .with_assumed_claims(info.claims);
            let band = pv.bands().next().expect("single-slab window");
            Ok(Some(WindowedStrip {
                window: Strip::Packed(band),
                core,
                window_start_y: win_start,
                core_start_y: core_y,
            }))
        } else {
            let header = self
                .planar_info
                .as_ref()
                .expect("planar header validated in new");
            let new_origin = (header.crop_origin.0, header.crop_origin.1 + win_start);
            let mut offsets = [(0usize, 0usize, 0u32, 0u32); 5]; // (offset, rb, pw, ph)
            let mut cursor = 0usize;
            for (i, pr) in self.plane_rings.iter().enumerate() {
                let rect =
                    raw_plane_crop(pr.format, header.crop_origin, new_origin, self.width, win_h)
                        .map_err(StreamError::Buffer)?;
                let len = (rect.height as usize)
                    .checked_mul(pr.row_bytes)
                    .ok_or_else(|| StreamError::Buffer(err_at(BufferError::InvalidDimensions)))?;
                let aligned_len = len
                    .checked_next_multiple_of(64)
                    .ok_or_else(|| StreamError::Buffer(err_at(BufferError::InvalidDimensions)))?;
                offsets[i] = (cursor, pr.row_bytes, rect.width, rect.height);
                cursor = cursor
                    .checked_add(aligned_len)
                    .ok_or_else(|| StreamError::Buffer(err_at(BufferError::InvalidDimensions)))?;
            }
            let dst = self
                .scratch
                .prepare_bytes(cursor)
                .map_err(StreamError::Buffer)?;
            for (i, pr) in self.plane_rings.iter().enumerate() {
                let rect =
                    raw_plane_crop(pr.format, header.crop_origin, new_origin, self.width, win_h)
                        .map_err(StreamError::Buffer)?;
                let (base, rb, _, ph) = offsets[i];
                for r in 0..ph {
                    let abs_py = (rect.y + r) as usize;
                    let slot = abs_py % pr.ring_rows;
                    let s0 = slot * rb;
                    let d0 = base + (r as usize) * rb;
                    dst[d0..d0 + rb].copy_from_slice(&pr.data[s0..s0 + rb]);
                }
            }
            // Build stack-inline PlaneViews over `self.scratch`'s aligned bytes (0 heap allocs).
            let bytes = self.scratch.bytes.as_bytes();
            let n = self.plane_rings.len();
            let (base0, rb0, pw0, ph0) = offsets[0];
            let len0 = (ph0 as usize) * rb0;
            let first = PlaneView::new(
                &bytes[base0..base0 + len0],
                pw0,
                ph0,
                rb0,
                self.plane_rings[0].format,
            )
            .map_err(StreamError::Buffer)?;
            let mut pviews = [first; 5];
            for i in 1..n {
                let (base, rb, pw, ph) = offsets[i];
                let len = (ph as usize) * rb;
                pviews[i] = PlaneView::new(
                    &bytes[base..base + len],
                    pw,
                    ph,
                    rb,
                    self.plane_rings[i].format,
                )
                .map_err(StreamError::Buffer)?;
            }
            let mut planar = PlanarView::new_with_crop_origin(
                self.width,
                win_h,
                new_origin,
                header.chroma_siting,
                &pviews[..n],
            )
            .map_err(StreamError::Buffer)?
            .with_orientation(header.orientation)
            .with_hdr(header.hdr.clone())
            .with_assumed_claims(header.claims);
            if let Some(m) = header.matrix_coefficients {
                planar = planar.with_matrix_coefficients(m);
            }
            if let Some(r) = header.range_override {
                planar = planar.with_range_override(r);
            }
            if let Some(a) = header.alpha_override {
                planar = planar.with_alpha_override(a);
            }
            if let Some(ref c) = header.color {
                planar = planar.with_color(c.clone());
            }
            if let Some(ref o) = header.origin {
                planar = planar.with_origin(o);
            }
            Ok(Some(WindowedStrip {
                window: Strip::Planar(planar),
                core,
                window_start_y: win_start,
                core_start_y: core_y,
            }))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ingest_strip_into(
    width: u32,
    next_core_y: u32,
    received_y: u32,
    halo_radius: u32,
    is_packed: bool,
    planar_info: Option<&OwnedPlanarHeader>,
    ring_rows: &mut usize,
    ring_row_bytes: usize,
    ring_bytes: &mut Vec<u8>,
    plane_rings: &mut [PlaneRing],
    start_y: u32,
    strip: &Strip<'_>,
) -> Result<(), At<BufferError>> {
    match strip {
        Strip::Packed(band) => {
            if !is_packed {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
            let bh = band.height();
            let keep_start = next_core_y.saturating_sub(halo_radius);
            let needed = (start_y + bh).saturating_sub(keep_start) as usize;
            if needed > *ring_rows {
                // Grow ring fallibly to hold all live halo + incoming producer rows without clobbering.
                let new_rows = needed;
                let new_len = new_rows
                    .checked_mul(ring_row_bytes)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let mut new_buf = bytemuck::allocation::try_zeroed_vec(new_len)
                    .map_err(|()| err_at(BufferError::AllocationFailed))?;
                for y in keep_start..received_y {
                    let old_slot = (y as usize) % *ring_rows;
                    let new_slot = (y as usize) % new_rows;
                    let os = old_slot * ring_row_bytes;
                    let ns = new_slot * ring_row_bytes;
                    new_buf[ns..ns + ring_row_bytes]
                        .copy_from_slice(&ring_bytes[os..os + ring_row_bytes]);
                }
                *ring_rows = new_rows;
                *ring_bytes = new_buf;
            }
            for (i, row) in band.rows().enumerate() {
                let abs_y = (start_y as usize) + i;
                let slot = abs_y % *ring_rows;
                let off = slot * ring_row_bytes;
                ring_bytes[off..off + ring_row_bytes].copy_from_slice(row);
            }
            Ok(())
        }
        Strip::Planar(planar) => {
            let Some(header) = planar_info else {
                return Err(err_at(BufferError::IncompatibleLayout));
            };
            if planar.planes().len() != plane_rings.len() {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
            let strip_origin = (header.crop_origin.0, header.crop_origin.1 + start_y);
            for (pr, src_plane) in plane_rings.iter_mut().zip(planar.planes().iter()) {
                if src_plane.format() != pr.format || src_plane.width() != pr.width {
                    return Err(err_at(BufferError::IncompatibleLayout));
                }
                let rect = raw_plane_crop(
                    pr.format,
                    header.crop_origin,
                    strip_origin,
                    width,
                    planar.height(),
                )?;
                if src_plane.height() != rect.height {
                    return Err(err_at(BufferError::InvalidDimensions));
                }
                let keep_luma_y = next_core_y.saturating_sub(halo_radius);
                let (_, sy) = pr.format.subsampling_divisors();
                let keep_plane_y = ((header.crop_origin.1 + keep_luma_y) / u32::from(sy))
                    .saturating_sub(header.crop_origin.1 / u32::from(sy));
                let needed_plane_rows =
                    (rect.y + rect.height).saturating_sub(keep_plane_y) as usize;
                if needed_plane_rows > pr.ring_rows {
                    let new_rows = needed_plane_rows + 2;
                    let new_len = new_rows
                        .checked_mul(pr.row_bytes)
                        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                    let mut new_buf = bytemuck::allocation::try_zeroed_vec(new_len)
                        .map_err(|()| err_at(BufferError::AllocationFailed))?;
                    let mut new_slot_y = Vec::new();
                    new_slot_y
                        .try_reserve_exact(new_rows)
                        .map_err(|_| err_at(BufferError::AllocationFailed))?;
                    new_slot_y.resize(new_rows, None);
                    for (old_idx, maybe_y) in pr.slot_y.iter().enumerate() {
                        if let Some(ay) = *maybe_y {
                            let ns = (ay as usize) % new_rows;
                            new_buf[ns * pr.row_bytes..(ns + 1) * pr.row_bytes].copy_from_slice(
                                &pr.data[old_idx * pr.row_bytes..(old_idx + 1) * pr.row_bytes],
                            );
                            new_slot_y[ns] = Some(ay);
                        }
                    }
                    pr.ring_rows = new_rows;
                    pr.data = new_buf;
                    pr.slot_y = new_slot_y;
                }
                for (r, row) in src_plane.rows().enumerate() {
                    let abs_py = rect.y + r as u32;
                    let slot = (abs_py as usize) % pr.ring_rows;
                    let dst = &mut pr.data[slot * pr.row_bytes..(slot + 1) * pr.row_bytes];
                    if pr.slot_y[slot] == Some(abs_py) {
                        // Shared chroma row at an odd strip seam: verify bit-exact agreement!
                        if dst != row {
                            return Err(err_at(BufferError::IncompatibleLayout));
                        }
                    } else {
                        dst.copy_from_slice(row);
                        pr.slot_y[slot] = Some(abs_py);
                    }
                }
            }
            Ok(())
        }
    }
}

impl<S: RewindStripSource> Windowed<S> {
    /// Reset this window adapter and its underlying [`RewindStripSource`] back to row `0`,
    /// keeping all allocated ring and scratch buffers warm (0 reallocations).
    pub fn rewind(&mut self) -> Result<(), S::Error> {
        self.source.rewind()?;
        self.next_core_y = 0;
        self.received_y = 0;
        self.eof = false;
        self.out_buf.clear();
        for pr in &mut self.plane_rings {
            pr.slot_y.fill(None);
        }
        Ok(())
    }
}

/// Resident clipped halo windows over an owned or borrowed image (borrows resident memory
/// directly whenever single-slab with zero heap allocation, stitching across band seams when banded).
pub struct Windows<'a> {
    inner: WindowsInner<'a>,
}

#[allow(clippy::large_enum_variant)]
enum WindowsInner<'a> {
    Direct {
        view: ImageSignalView<'a>,
        cfg: WindowedConfig,
        next_core_y: u32,
    },
    Banded(Windowed<ResidentStrips<'a>>),
}

impl<'a> Windows<'a> {
    pub(crate) fn new(
        view: ImageSignalView<'a>,
        cfg: WindowedConfig,
    ) -> Result<Self, At<BufferError>> {
        let cfg = WindowedConfig::new(cfg.core_rows, cfg.halo_radius)?;
        let is_banded = match &view {
            ImageSignalView::Packed(p) => p.is_banded(),
            ImageSignalView::Planar(p) => p.is_banded(),
        };
        if !is_banded {
            return Ok(Self {
                inner: WindowsInner::Direct {
                    view,
                    cfg,
                    next_core_y: 0,
                },
            });
        }
        let strip_h = cfg
            .core_rows
            .saturating_add(cfg.halo_radius.saturating_mul(2))
            .max(1);
        let cursor = ResidentStrips::new(view, strip_h)?;
        Ok(Self {
            inner: WindowsInner::Banded(Windowed::new(cursor, cfg)?),
        })
    }

    /// Borrow the next clipped [`WindowedStrip<'_>`].
    pub fn next_window(&mut self) -> Result<Option<WindowedStrip<'_>>, At<BufferError>> {
        match &mut self.inner {
            WindowsInner::Direct {
                view,
                cfg,
                next_core_y,
            } => {
                let height = view.height();
                let width = view.width();
                if *next_core_y >= height {
                    return Ok(None);
                }
                let core_y = *next_core_y;
                let core_h = cfg.core_rows.min(height - core_y);
                let win_start = core_y.saturating_sub(cfg.halo_radius);
                let win_end = (core_y + core_h)
                    .saturating_add(cfg.halo_radius)
                    .min(height);
                let win_h = win_end - win_start;
                *next_core_y = core_y + core_h;
                let core = PixelRect::new(0, core_y - win_start, width, core_h);
                let window = match view {
                    ImageSignalView::Packed(p) => {
                        let sub = p.sub_rows(win_start, win_h)?;
                        let band = sub.bands().next().expect("single-slab window");
                        Strip::Packed(band)
                    }
                    ImageSignalView::Planar(p) => Strip::Planar(p.sub_rows(win_start, win_h)?),
                };
                Ok(Some(WindowedStrip {
                    window,
                    core,
                    window_start_y: win_start,
                    core_start_y: core_y,
                }))
            }
            WindowsInner::Banded(w) => match w.next_window() {
                Ok(w) => Ok(w),
                Err(StreamError::Source(e)) | Err(StreamError::Buffer(e)) => Err(e),
            },
        }
    }

    /// Rewind back to row `0` reusing scratch capacity.
    #[inline]
    pub fn rewind(&mut self) -> Result<(), At<BufferError>> {
        match &mut self.inner {
            WindowsInner::Direct { next_core_y, .. } => {
                *next_core_y = 0;
                Ok(())
            }
            WindowsInner::Banded(w) => w.rewind(),
        }
    }
}

// ---------------------------------------------------------------------------
// `.strips(max_rows)`, `.windows(cfg)`, and `IntoStripSource` on all carriers
// ---------------------------------------------------------------------------

impl PixelBuf {
    /// Open a zero-copy, rewindable, lock-free [`ResidentStrips<'_>`] cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Packed(self.as_view()), max_rows)
    }

    /// Open clipped halo [`Windows<'_>`] over this buffer.
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        Windows::new(ImageSignalView::Packed(self.as_view()), cfg)
    }
}

impl<'a> PixelView<'a> {
    /// Open a zero-copy, rewindable [`ResidentStrips<'_>`] cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Packed(self.reborrow()), max_rows)
    }

    /// Open clipped halo [`Windows<'_>`].
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        Windows::new(ImageSignalView::Packed(self.reborrow()), cfg)
    }
}

impl PlanarBuf {
    /// Open a zero-copy, rewindable, lock-free [`ResidentStrips<'_>`] cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Planar(self.as_view()), max_rows)
    }

    /// Open clipped halo [`Windows<'_>`].
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        Windows::new(ImageSignalView::Planar(self.as_view()), cfg)
    }
}

impl<'a> PlanarView<'a> {
    /// Open a zero-copy, rewindable [`ResidentStrips<'_>`] cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Planar(self.reborrow()), max_rows)
    }

    /// Open clipped halo [`Windows<'_>`].
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        Windows::new(ImageSignalView::Planar(self.reborrow()), cfg)
    }
}

impl ImageSignal {
    /// Open a zero-copy, rewindable [`ResidentStrips<'_>`] cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        ResidentStrips::new(self.as_view(), max_rows)
    }

    /// Open clipped halo [`Windows<'_>`].
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        Windows::new(self.as_view(), cfg)
    }
}

impl<'a> ImageSignalView<'a> {
    /// Open a zero-copy, rewindable [`ResidentStrips<'a>`] cursor.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'a>, At<BufferError>> {
        ResidentStrips::new(self.clone(), max_rows)
    }

    /// Open clipped halo [`Windows<'a>`].
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'a>, At<BufferError>> {
        Windows::new(self.clone(), cfg)
    }
}

impl ImageBuf {
    /// Open a zero-copy, rewindable [`ResidentStrips<'_>`] cursor over the primary signal.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'_>, At<BufferError>> {
        self.primary().strips(max_rows)
    }

    /// Open clipped halo [`Windows<'_>`] over the primary signal.
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'_>, At<BufferError>> {
        self.primary().windows(cfg)
    }
}

impl<'a> ImageView<'a> {
    /// Open a zero-copy, rewindable [`ResidentStrips<'a>`] cursor over the primary signal.
    #[inline]
    pub fn strips(&self, max_rows: u32) -> Result<ResidentStrips<'a>, At<BufferError>> {
        self.primary().strips(max_rows)
    }

    /// Open clipped halo [`Windows<'a>`] over the primary signal.
    #[inline]
    pub fn windows(&self, cfg: WindowedConfig) -> Result<Windows<'a>, At<BufferError>> {
        self.primary().windows(cfg)
    }
}

macro_rules! impl_into_strip_ref {
    ($(#[$meta:meta])* $t:ty) => {
        $(#[$meta])*
        impl<'a> IntoStripSource for &'a $t {
            type Source = ResidentStrips<'a>;
            #[inline]
            fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
                self.strips(max_rows)
            }
        }
    };
}

impl_into_strip_ref!(PixelBuf);
impl_into_strip_ref!(PlanarBuf);
impl_into_strip_ref!(ImageSignal);
impl_into_strip_ref!(
    /// Streams only primary samples. Use [`ImageBuf::single_signal`] to reject grouped input.
    ImageBuf
);

impl<'a> IntoStripSource for PixelView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Packed(self), max_rows)
    }
}

impl<'a> IntoStripSource for PlanarView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Planar(self), max_rows)
    }
}

impl<'a> IntoStripSource for ImageSignalView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(self, max_rows)
    }
}

/// Streams only primary samples. Use [`ImageView::single_signal`] to reject grouped input.
impl<'a> IntoStripSource for ImageView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(self.primary(), max_rows)
    }
}

impl<'a> IntoStripSource for &PixelView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Packed(self.clone()), max_rows)
    }
}

impl<'a> IntoStripSource for &PlanarView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(ImageSignalView::Planar(self.clone()), max_rows)
    }
}

impl<'a> IntoStripSource for &ImageSignalView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(self.clone(), max_rows)
    }
}

/// Streams only primary samples. Use [`ImageView::single_signal`] to reject grouped input.
impl<'a> IntoStripSource for &ImageView<'a> {
    type Source = ResidentStrips<'a>;
    #[inline]
    fn into_strip_source(self, max_rows: u32) -> Result<Self::Source, At<BufferError>> {
        ResidentStrips::new(self.primary(), max_rows)
    }
}
