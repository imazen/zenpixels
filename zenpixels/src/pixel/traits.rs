//! Uniform packed row-source and row-sink traits (`PixelSource` & `PixelSink`)
//! implemented across single-slab and banded [`PixelBuf`], [`PixelView`], [`PixelViewMut`],
//! [`BandView`], [`BandViewMut`], and [`PixelCow`].

use whereat::At;

use crate::claims::SampleClaims;
use crate::color::{ColorOrigin, HdrMetadata, PixelFormat};
use crate::orientation::Orientation;
use crate::pixel::{BandView, BandViewMut, PixelBuf, PixelCow, PixelView, PixelViewMut};
use crate::pixel_ops::BufferError;

/// Uniform read interface across [`PixelView`], [`PixelViewMut`], [`PixelBuf`],
/// [`BandView`], [`BandViewMut`], and [`PixelCow`].
pub trait PixelSource {
    /// Frame width in pixels.
    fn source_width(&self) -> u32;
    /// Frame height in rows.
    fn source_height(&self) -> u32;
    /// Authoritative image specification.
    fn source_format(&self) -> &PixelFormat;
    /// Attached sample claims.
    fn source_claims(&self) -> SampleClaims;
    /// Descriptive HDR metadata.
    fn source_hdr(&self) -> HdrMetadata;
    /// Original container color provenance, if attached.
    fn source_origin(&self) -> Option<&ColorOrigin> {
        None
    }
    /// Pending EXIF display orientation (defaults to [`Orientation::Identity`]).
    fn source_orientation(&self) -> Orientation {
        Orientation::Identity
    }
    /// Active bytes of row `y`.
    fn source_row(&self, y: u32) -> &[u8];
}

/// Uniform write interface across [`PixelViewMut`], [`PixelBuf`], and [`BandViewMut`].
pub trait PixelSink {
    /// Frame width in pixels.
    fn sink_width(&self) -> u32;
    /// Frame height in rows.
    fn sink_height(&self) -> u32;
    /// Authoritative destination specification.
    fn sink_format(&self) -> &PixelFormat;
    /// Fallibly borrow mutable active bytes of row `y`.
    ///
    /// Owned sinks backed by immutable external or shared storage perform copy-on-write
    /// promotion fallibly, returning [`BufferError::AllocationFailed`] on OOM
    /// without mutating backing storage or metadata.
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>>;
    /// Propagate output claims & HDR metadata on owned sinks (no-op on borrowed views).
    fn sink_finish(&mut self, _claims: SampleClaims, _hdr: HdrMetadata) {}
    /// Propagate original container color provenance onto owned sinks (no-op on borrowed views).
    fn sink_set_origin(&mut self, _origin: ColorOrigin) {}
    /// Propagate pending EXIF display orientation onto sinks.
    fn sink_set_orientation(&mut self, _orientation: Orientation) {}
}

impl PixelSource for PixelView<'_> {
    #[inline]
    fn source_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        self.attached_claims()
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    #[inline]
    fn source_origin(&self) -> Option<&ColorOrigin> {
        self.origin()
    }
    #[inline]
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}

impl PixelSource for PixelViewMut<'_> {
    #[inline]
    fn source_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        SampleClaims::NONE
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    #[inline]
    fn source_origin(&self) -> Option<&ColorOrigin> {
        self.origin()
    }
    #[inline]
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}

impl PixelSource for PixelBuf {
    #[inline]
    fn source_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        self.attached_claims()
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    #[inline]
    fn source_origin(&self) -> Option<&ColorOrigin> {
        Some(self.origin())
    }
    #[inline]
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}

impl PixelSource for BandView<'_> {
    #[inline]
    fn source_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        self.attached_claims()
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    #[inline]
    fn source_origin(&self) -> Option<&ColorOrigin> {
        self.origin()
    }
    #[inline]
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}

impl PixelSource for PixelCow<'_> {
    #[inline]
    fn source_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        match self {
            Self::Borrowed(v) => v.attached_claims(),
            Self::Owned(b) => b.attached_claims(),
        }
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        match self {
            Self::Borrowed(v) => v.hdr(),
            Self::Owned(b) => b.hdr(),
        }
    }
    #[inline]
    fn source_origin(&self) -> Option<&ColorOrigin> {
        match self {
            Self::Borrowed(v) => v.origin(),
            Self::Owned(b) => Some(b.origin()),
        }
    }
    #[inline]
    fn source_orientation(&self) -> Orientation {
        match self {
            Self::Borrowed(v) => v.orientation(),
            Self::Owned(b) => b.orientation(),
        }
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        match self {
            Self::Borrowed(v) => v.row(y),
            Self::Owned(b) => b.row(y),
        }
    }
}

impl<T: PixelSource + ?Sized> PixelSource for &T {
    #[inline]
    fn source_width(&self) -> u32 {
        (**self).source_width()
    }
    #[inline]
    fn source_height(&self) -> u32 {
        (**self).source_height()
    }
    #[inline]
    fn source_format(&self) -> &PixelFormat {
        (**self).source_format()
    }
    #[inline]
    fn source_claims(&self) -> SampleClaims {
        (**self).source_claims()
    }
    #[inline]
    fn source_hdr(&self) -> HdrMetadata {
        (**self).source_hdr()
    }
    #[inline]
    fn source_origin(&self) -> Option<&ColorOrigin> {
        (**self).source_origin()
    }
    #[inline]
    fn source_orientation(&self) -> Orientation {
        (**self).source_orientation()
    }
    #[inline]
    fn source_row(&self, y: u32) -> &[u8] {
        (**self).source_row(y)
    }
}

impl PixelSink for PixelViewMut<'_> {
    #[inline]
    fn sink_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn sink_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn sink_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        Ok(self.row_mut(y))
    }
    #[inline]
    fn sink_set_orientation(&mut self, orientation: Orientation) {
        self.set_orientation(orientation);
    }
}

impl PixelSink for BandViewMut<'_> {
    #[inline]
    fn sink_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn sink_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn sink_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        Ok(self.row_mut(y))
    }
}

impl PixelSink for PixelBuf {
    #[inline]
    fn sink_width(&self) -> u32 {
        self.width()
    }
    #[inline]
    fn sink_height(&self) -> u32 {
        self.height()
    }
    #[inline]
    fn sink_format(&self) -> &PixelFormat {
        self.format()
    }
    #[inline]
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        self.try_cow_row_mut(y)
    }
    #[inline]
    fn sink_finish(&mut self, claims: SampleClaims, hdr: HdrMetadata) {
        self.assume_claims(claims);
        self.set_hdr(hdr);
    }
    #[inline]
    fn sink_set_origin(&mut self, origin: ColorOrigin) {
        self.set_origin(origin);
    }
    #[inline]
    fn sink_set_orientation(&mut self, orientation: Orientation) {
        self.set_orientation(orientation);
    }
}

impl<T: PixelSink + ?Sized> PixelSink for &mut T {
    #[inline]
    fn sink_width(&self) -> u32 {
        (**self).sink_width()
    }
    #[inline]
    fn sink_height(&self) -> u32 {
        (**self).sink_height()
    }
    #[inline]
    fn sink_format(&self) -> &PixelFormat {
        (**self).sink_format()
    }
    #[inline]
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        (**self).sink_row_mut(y)
    }
    #[inline]
    fn sink_finish(&mut self, claims: SampleClaims, hdr: HdrMetadata) {
        (**self).sink_finish(claims, hdr);
    }
    #[inline]
    fn sink_set_origin(&mut self, origin: ColorOrigin) {
        (**self).sink_set_origin(origin);
    }
    #[inline]
    fn sink_set_orientation(&mut self, orientation: Orientation) {
        (**self).sink_set_orientation(orientation);
    }
}
