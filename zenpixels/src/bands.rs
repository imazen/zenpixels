//! Shared internal band topology, zero-alloc cropping, and scanline iterators
//! backing both [`crate::PixelBuf`]/[`crate::PixelView`] and [`crate::PlaneBuf`]/[`crate::PlaneView`].

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::iter::FusedIterator;
use core::num::NonZeroU32;
use whereat::At;

use crate::pixel_ops::{BufferError, err_at, required_bytes};
use crate::storage::{BufferPool, PixelStorage, StorageError};

/// Controls horizontal band height for bounded-chunk allocations in
/// [`crate::PixelBuf::new_banded`], [`crate::PlaneBuf::new_banded`], and
/// [`crate::PlanarBuf::new_banded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BandSizing {
    /// Target maximum bytes per horizontal band (at least 1 row per band).
    MaxBandBytes(usize),
    /// Fixed nominal rows per band (must be >= 1; final band may be shorter).
    RowsPerBand(u32),
}

impl BandSizing {
    /// Default 16 MiB per-band cap (safe under WASM and container cgroup limits).
    pub const DEFAULT_16_MIB: Self = Self::MaxBandBytes(16 * 1024 * 1024);

    /// Alias for [`Self::DEFAULT_16_MIB`].
    pub const DEFAULT: Self = Self::DEFAULT_16_MIB;

    /// Resolve nominal rows per band for a given row byte stride, total height, and optional
    /// row alignment multiple (`row_granularity`, e.g. `max_subsampling_y` for planar buffers).
    pub(crate) fn resolve_rows_per_band(
        self,
        stride_bytes: usize,
        height: u32,
        row_granularity: u32,
    ) -> Result<NonZeroU32, At<BufferError>> {
        let gran = row_granularity.max(1);
        let h = height.max(1);
        let raw_rows: u32 = match self {
            Self::MaxBandBytes(max_bytes) => {
                if max_bytes == 0 {
                    return Err(err_at(BufferError::InvalidDimensions));
                }
                let stride = stride_bytes.max(1);
                let fit = (max_bytes / stride).max(1);
                let capped = fit.min(h as usize) as u32;
                // Round down to a multiple of `gran`, ensuring at least `gran.min(h)`.
                let aligned = (capped / gran) * gran;
                if aligned == 0 { gran.min(h) } else { aligned }
            }
            Self::RowsPerBand(r) => {
                if r == 0 {
                    return Err(err_at(BufferError::InvalidDimensions));
                }
                let v = r.min(h);
                let aligned = v.div_ceil(gran).saturating_mul(gran).min(h);
                aligned.max(1)
            }
        };
        NonZeroU32::new(raw_rows).ok_or_else(|| err_at(BufferError::InvalidDimensions))
    }
}

impl Default for BandSizing {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_16_MIB
    }
}

/// One owned contiguous horizontal band slab.
#[derive(Clone, Debug)]
pub(crate) struct OwnedBand {
    pub(crate) slab: PixelStorage,
    pub(crate) byte_offset: usize,
    pub(crate) stride_bytes: usize,
    pub(crate) start_y: u32,
    pub(crate) height: u32,
}

impl OwnedBand {
    #[inline]
    pub(crate) fn slice_for_crop(
        &self,
        crop_x_bytes: usize,
        local_start_y: u32,
        rows: u32,
        row_bytes: usize,
    ) -> &[u8] {
        let base = self.byte_offset + (local_start_y as usize) * self.stride_bytes + crop_x_bytes;
        let len = required_bytes(rows, self.stride_bytes, row_bytes).expect("validated band crop");
        &self.slab.as_bytes()[base..base + len]
    }

    #[inline]
    pub(crate) fn slice_mut_for_crop(
        &mut self,
        crop_x_bytes: usize,
        local_start_y: u32,
        rows: u32,
        row_bytes: usize,
    ) -> &mut [u8] {
        let base = self.byte_offset + (local_start_y as usize) * self.stride_bytes + crop_x_bytes;
        let len = required_bytes(rows, self.stride_bytes, row_bytes).expect("validated band crop");
        let bytes = self
            .slab
            .try_cow_bytes_mut()
            .expect("mutable band pre-promoted");
        &mut bytes[base..base + len]
    }
}

/// Borrowed raw band descriptor (internal; `Copy` & covariant in `'a`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawBandSlice<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) stride_bytes: usize,
    pub(crate) start_y: u32,
    pub(crate) height: u32,
}

/// Owned backing for both `PixelBuf` and `PlaneBuf`.
///
/// `Banded` is 32 B on 64-bit, smaller than `Single` (56 B), so intrinsic band support
/// adds **zero bytes** to `size_of::<PixelBuf>()` and `size_of::<PlaneBuf>()`.
#[derive(Debug)]
pub(crate) enum BufBacking {
    Single {
        slab: PixelStorage,
        byte_offset: usize,
        stride_bytes: usize,
    },
    Banded {
        bands: Box<[OwnedBand]>,
        crop_x_bytes: usize,
        crop_y: u32,
    },
}

impl BufBacking {
    #[inline]
    pub(crate) fn try_clone(&self) -> Result<Self, StorageError> {
        match self {
            Self::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => Ok(Self::Single {
                slab: slab.try_clone()?,
                byte_offset: *byte_offset,
                stride_bytes: *stride_bytes,
            }),
            Self::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let mut out = Vec::new();
                out.try_reserve_exact(bands.len())
                    .map_err(|_| StorageError::AllocationFailed)?;
                for b in bands.iter() {
                    out.push(OwnedBand {
                        slab: b.slab.try_clone()?,
                        byte_offset: b.byte_offset,
                        stride_bytes: b.stride_bytes,
                        start_y: b.start_y,
                        height: b.height,
                    });
                }
                Ok(Self::Banded {
                    bands: out.into_boxed_slice(),
                    crop_x_bytes: *crop_x_bytes,
                    crop_y: *crop_y,
                })
            }
        }
    }

    #[inline]
    pub(crate) fn band_count(&self) -> usize {
        match self {
            Self::Single { .. } => 1,
            Self::Banded { bands, .. } => bands.len(),
        }
    }

    #[inline]
    pub(crate) fn is_banded(&self) -> bool {
        self.band_count() > 1
    }

    #[inline]
    pub(crate) fn as_view_backing(&self, height: u32, row_bytes: usize) -> ViewBacking<'_> {
        match self {
            Self::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                let req = required_bytes(height, *stride_bytes, row_bytes)
                    .expect("validated owned buffer");
                ViewBacking::Single {
                    data: &slab.as_bytes()[*byte_offset..*byte_offset + req],
                    stride_bytes: *stride_bytes,
                }
            }
            Self::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                if bands.len() == 1 {
                    let b = &bands[0];
                    ViewBacking::Single {
                        data: b.slice_for_crop(*crop_x_bytes, *crop_y, height, row_bytes),
                        stride_bytes: b.stride_bytes,
                    }
                } else {
                    ViewBacking::OwnedBands {
                        bands,
                        crop_x_bytes: *crop_x_bytes,
                        crop_y: *crop_y,
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn ensure_mutable(
        &mut self,
        height: u32,
        row_bytes: usize,
    ) -> Result<(), At<BufferError>> {
        match self {
            Self::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                let req = required_bytes(height, *stride_bytes, row_bytes)
                    .expect("validated owned buffer");
                slab.try_cow_active_extent_mut(byte_offset, req)
                    .map_err(|e| err_at(e.into()))?;
            }
            Self::Banded { bands, .. } => {
                for b in bands.iter_mut() {
                    let req = required_bytes(b.height, b.stride_bytes, row_bytes)
                        .expect("validated band");
                    b.slab
                        .try_cow_active_extent_mut(&mut b.byte_offset, req)
                        .map_err(|e| err_at(e.into()))?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn try_as_view_mut_backing(
        &mut self,
        height: u32,
        row_bytes: usize,
    ) -> Result<ViewMutBacking<'_>, At<BufferError>> {
        self.ensure_mutable(height, row_bytes)?;
        Ok(match self {
            Self::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                let req = required_bytes(height, *stride_bytes, row_bytes)
                    .expect("validated owned buffer");
                let bytes = slab.try_cow_bytes_mut().expect("promoted above");
                ViewMutBacking::Single {
                    data: &mut bytes[*byte_offset..*byte_offset + req],
                    stride_bytes: *stride_bytes,
                }
            }
            Self::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                if bands.len() == 1 {
                    let b = &mut bands[0];
                    let stride = b.stride_bytes;
                    ViewMutBacking::Single {
                        data: b.slice_mut_for_crop(*crop_x_bytes, *crop_y, height, row_bytes),
                        stride_bytes: stride,
                    }
                } else {
                    ViewMutBacking::OwnedBands {
                        bands,
                        crop_x_bytes: *crop_x_bytes,
                        crop_y: *crop_y,
                    }
                }
            }
        })
    }

    /// Allocate a banded backing with `sizing`, optionally checking out slabs from `pool`.
    pub(crate) fn alloc_banded(
        height: u32,
        stride_bytes: usize,
        min_align: usize,
        sizing: BandSizing,
        row_granularity: u32,
        pool: Option<&BufferPool>,
    ) -> Result<Self, At<BufferError>> {
        let band_rows = sizing.resolve_rows_per_band(stride_bytes, height, row_granularity)?;
        let step = band_rows.get();
        let count = height.div_ceil(step) as usize;
        if count <= 1 {
            let total = (height as usize)
                .checked_mul(stride_bytes)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let slab = match pool {
                Some(p) => p.checkout_storage(total),
                None => PixelStorage::zeroed_aligned(min_align, total),
            }
            .map_err(|e| err_at(e.into()))?;
            return Ok(Self::Single {
                slab,
                byte_offset: 0,
                stride_bytes,
            });
        }
        let mut bands = Vec::new();
        bands
            .try_reserve_exact(count)
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        let mut y = 0u32;
        while y < height {
            let bh = step.min(height - y);
            let total = (bh as usize)
                .checked_mul(stride_bytes)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let slab = match pool {
                Some(p) => p.checkout_storage(total),
                None => PixelStorage::zeroed_aligned(min_align, total),
            }
            .map_err(|e| err_at(e.into()))?;
            bands.push(OwnedBand {
                slab,
                byte_offset: 0,
                stride_bytes,
                start_y: y,
                height: bh,
            });
            y += bh;
        }
        Ok(Self::Banded {
            bands: bands.into_boxed_slice(),
            crop_x_bytes: 0,
            crop_y: 0,
        })
    }
}

/// Borrowed immutable view backing (`Copy`, covariant in `'a`, 0 heap alloc).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ViewBacking<'a> {
    Single {
        data: &'a [u8],
        stride_bytes: usize,
    },
    OwnedBands {
        bands: &'a [OwnedBand],
        crop_x_bytes: usize,
        crop_y: u32,
    },
    BorrowedBands {
        bands: &'a [RawBandSlice<'a>],
        crop_x_bytes: usize,
        crop_y: u32,
    },
}

impl<'a> ViewBacking<'a> {
    #[inline]
    pub(crate) const fn band_count(&self) -> usize {
        match self {
            Self::Single { .. } => 1,
            Self::OwnedBands { bands, .. } => bands.len(),
            Self::BorrowedBands { bands, .. } => bands.len(),
        }
    }

    #[inline]
    pub(crate) fn as_strided(&self) -> Option<(&'a [u8], usize)> {
        match *self {
            Self::Single { data, stride_bytes } => Some((data, stride_bytes)),
            _ => None,
        }
    }

    /// Locate `(band_index, local_y)` for logical row `y` (0-based within this view).
    #[inline]
    fn locate_owned(bands: &[OwnedBand], crop_y: u32, y: u32) -> (usize, u32) {
        let base_start = bands[0].start_y;
        let abs_y = base_start + crop_y + y;
        let idx = bands.partition_point(|b| b.start_y + b.height <= abs_y);
        (idx, abs_y - bands[idx].start_y)
    }

    #[inline]
    fn locate_borrowed(bands: &[RawBandSlice<'_>], crop_y: u32, y: u32) -> (usize, u32) {
        let base_start = bands[0].start_y;
        let abs_y = base_start + crop_y + y;
        let idx = bands.partition_point(|b| b.start_y + b.height <= abs_y);
        (idx, abs_y - bands[idx].start_y)
    }

    #[inline]
    pub(crate) fn row(&self, y: u32, height: u32, row_bytes: usize) -> &'a [u8] {
        assert!(
            y < height,
            "row index {y} out of bounds for height {height}"
        );
        match *self {
            Self::Single { data, stride_bytes } => {
                let start = (y as usize) * stride_bytes;
                &data[start..start + row_bytes]
            }
            Self::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let (idx, local_y) = Self::locate_owned(bands, crop_y, y);
                let b = &bands[idx];
                let start = b.byte_offset + (local_y as usize) * b.stride_bytes + crop_x_bytes;
                &b.slab.as_bytes()[start..start + row_bytes]
            }
            Self::BorrowedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let (idx, local_y) = Self::locate_borrowed(bands, crop_y, y);
                let b = &bands[idx];
                let start = (local_y as usize) * b.stride_bytes + crop_x_bytes;
                &b.data[start..start + row_bytes]
            }
        }
    }

    /// Return the `idx`-th contiguous band `(start_y, height, data, stride_bytes)` within this view.
    #[inline]
    pub(crate) fn band_slice(
        &self,
        idx: usize,
        total_height: u32,
        row_bytes: usize,
    ) -> Option<(u32, u32, &'a [u8], usize)> {
        match *self {
            Self::Single { data, stride_bytes } => {
                if idx == 0 {
                    Some((0, total_height, data, stride_bytes))
                } else {
                    None
                }
            }
            Self::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let b = bands.get(idx)?;
                let base_y = bands[0].start_y + crop_y;
                let end_y = base_y + total_height;
                let b_start = b.start_y.max(base_y);
                let b_end = (b.start_y + b.height).min(end_y);
                if b_end <= b_start {
                    return None;
                }
                let local_y = b_start - b.start_y;
                let rows = b_end - b_start;
                let data = b.slice_for_crop(crop_x_bytes, local_y, rows, row_bytes);
                Some((b_start - base_y, rows, data, b.stride_bytes))
            }
            Self::BorrowedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let b = bands.get(idx)?;
                let base_y = bands[0].start_y + crop_y;
                let end_y = base_y + total_height;
                let b_start = b.start_y.max(base_y);
                let b_end = (b.start_y + b.height).min(end_y);
                if b_end <= b_start {
                    return None;
                }
                let local_y = b_start - b.start_y;
                let rows = b_end - b_start;
                let off = (local_y as usize) * b.stride_bytes + crop_x_bytes;
                let len = required_bytes(rows, b.stride_bytes, row_bytes)
                    .expect("validated borrowed band crop");
                Some((
                    b_start - base_y,
                    rows,
                    &b.data[off..off + len],
                    b.stride_bytes,
                ))
            }
        }
    }

    /// Zero-allocation crop of `self` to `[x_bytes.., y..y+new_h]`.
    pub(crate) fn crop(&self, x_bytes: usize, y: u32, new_h: u32, new_row_bytes: usize) -> Self {
        match *self {
            Self::Single { data, stride_bytes } => {
                let start = (y as usize) * stride_bytes + x_bytes;
                let len = required_bytes(new_h, stride_bytes, new_row_bytes)
                    .expect("validated crop extent");
                Self::Single {
                    data: &data[start..start + len],
                    stride_bytes,
                }
            }
            Self::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let (first, first_local_y) = Self::locate_owned(bands, crop_y, y);
                let (last, _) = Self::locate_owned(bands, crop_y, y + new_h - 1);
                let sub = &bands[first..=last];
                let nx = crop_x_bytes + x_bytes;
                if sub.len() == 1 {
                    let b = &sub[0];
                    Self::Single {
                        data: b.slice_for_crop(nx, first_local_y, new_h, new_row_bytes),
                        stride_bytes: b.stride_bytes,
                    }
                } else {
                    Self::OwnedBands {
                        bands: sub,
                        crop_x_bytes: nx,
                        crop_y: first_local_y,
                    }
                }
            }
            Self::BorrowedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let (first, first_local_y) = Self::locate_borrowed(bands, crop_y, y);
                let (last, _) = Self::locate_borrowed(bands, crop_y, y + new_h - 1);
                let sub = &bands[first..=last];
                let nx = crop_x_bytes + x_bytes;
                if sub.len() == 1 {
                    let b = &sub[0];
                    let off = (first_local_y as usize) * b.stride_bytes + nx;
                    let len = required_bytes(new_h, b.stride_bytes, new_row_bytes)
                        .expect("validated crop extent");
                    Self::Single {
                        data: &b.data[off..off + len],
                        stride_bytes: b.stride_bytes,
                    }
                } else {
                    Self::BorrowedBands {
                        bands: sub,
                        crop_x_bytes: nx,
                        crop_y: first_local_y,
                    }
                }
            }
        }
    }
}

/// Borrowed mutable view backing (0 heap alloc).
#[derive(Debug)]
pub(crate) enum ViewMutBacking<'a> {
    Single {
        data: &'a mut [u8],
        stride_bytes: usize,
    },
    OwnedBands {
        bands: &'a mut [OwnedBand],
        crop_x_bytes: usize,
        crop_y: u32,
    },
}

impl<'a> ViewMutBacking<'a> {
    #[inline]
    pub(crate) fn band_count(&self) -> usize {
        match self {
            Self::Single { .. } => 1,
            Self::OwnedBands { bands, .. } => bands.len(),
        }
    }

    #[inline]
    pub(crate) fn as_view_backing(&self) -> ViewBacking<'_> {
        match self {
            Self::Single { data, stride_bytes } => ViewBacking::Single {
                data,
                stride_bytes: *stride_bytes,
            },
            Self::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => ViewBacking::OwnedBands {
                bands,
                crop_x_bytes: *crop_x_bytes,
                crop_y: *crop_y,
            },
        }
    }

    #[inline]
    pub(crate) fn as_strided_mut(&mut self) -> Option<(&mut [u8], usize)> {
        match self {
            Self::Single { data, stride_bytes } => Some((data, *stride_bytes)),
            Self::OwnedBands { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn into_strided_mut(self) -> Option<(&'a mut [u8], usize)> {
        match self {
            Self::Single { data, stride_bytes } => Some((data, stride_bytes)),
            Self::OwnedBands { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn row_mut(&mut self, y: u32, height: u32, row_bytes: usize) -> &mut [u8] {
        assert!(
            y < height,
            "row index {y} out of bounds for height {height}"
        );
        match self {
            Self::Single { data, stride_bytes } => {
                let start = (y as usize) * *stride_bytes;
                &mut data[start..start + row_bytes]
            }
            Self::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let (idx, local_y) = ViewBacking::locate_owned(bands, *crop_y, y);
                let b = &mut bands[idx];
                let start = b.byte_offset + (local_y as usize) * b.stride_bytes + *crop_x_bytes;
                let bytes = b
                    .slab
                    .try_cow_bytes_mut()
                    .expect("mutable view pre-promoted");
                &mut bytes[start..start + row_bytes]
            }
        }
    }

    pub(crate) fn into_crop(
        self,
        x_bytes: usize,
        y: u32,
        new_h: u32,
        new_row_bytes: usize,
    ) -> Self {
        match self {
            Self::Single { data, stride_bytes } => {
                let start = (y as usize) * stride_bytes + x_bytes;
                let len = required_bytes(new_h, stride_bytes, new_row_bytes)
                    .expect("validated crop extent");
                Self::Single {
                    data: &mut data[start..start + len],
                    stride_bytes,
                }
            }
            Self::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let (first, first_local_y) = ViewBacking::locate_owned(bands, crop_y, y);
                let (last, _) = ViewBacking::locate_owned(bands, crop_y, y + new_h - 1);
                let sub = &mut bands[first..=last];
                let nx = crop_x_bytes + x_bytes;
                if sub.len() == 1 {
                    let b = &mut sub[0];
                    let stride = b.stride_bytes;
                    Self::Single {
                        data: b.slice_mut_for_crop(nx, first_local_y, new_h, new_row_bytes),
                        stride_bytes: stride,
                    }
                } else {
                    Self::OwnedBands {
                        bands: sub,
                        crop_x_bytes: nx,
                        crop_y: first_local_y,
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-branch scanline iterators (`Rows<'a>` and `RowsMut<'a>`)
// ---------------------------------------------------------------------------

/// Contiguous-slab row cursor supporting tight-tail external slices
/// (`len == (h - 1) * stride + row_bytes`) under `#![forbid(unsafe_code)]`.
#[derive(Clone, Debug)]
struct BandRowCursor<'a> {
    rem: &'a [u8],
    rows_left: usize,
    stride_bytes: usize,
    row_bytes: usize,
}

impl<'a> BandRowCursor<'a> {
    #[inline]
    const fn empty(row_bytes: usize) -> Self {
        Self {
            rem: &[],
            rows_left: 0,
            stride_bytes: 0,
            row_bytes,
        }
    }

    #[inline]
    fn new(data: &'a [u8], rows: u32, stride_bytes: usize, row_bytes: usize) -> Self {
        Self {
            rem: data,
            rows_left: rows as usize,
            stride_bytes,
            row_bytes,
        }
    }

    #[inline]
    fn next_row(&mut self) -> Option<&'a [u8]> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let (row, rest) = self.rem.split_at(self.row_bytes);
        if self.rows_left > 0 {
            self.rem = &rest[self.stride_bytes - self.row_bytes..];
        } else {
            self.rem = &[];
        }
        Some(row)
    }

    #[inline]
    fn next_row_back(&mut self) -> Option<&'a [u8]> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let start = self.rows_left * self.stride_bytes;
        let row = &self.rem[start..start + self.row_bytes];
        if self.rows_left > 0 {
            let new_end = (self.rows_left - 1) * self.stride_bytes + self.row_bytes;
            self.rem = &self.rem[..new_end];
        } else {
            self.rem = &[];
        }
        Some(row)
    }
}

/// Scanline iterator yielding active immutable `&'a [u8]` rows of exact length `row_bytes()`
/// (trailing stride padding stripped).
///
/// Works identically across single-slab and multi-band buffers with zero per-row division
/// and handles unpadded final rows safely under `#![forbid(unsafe_code)]`.
#[derive(Clone, Debug)]
pub struct Rows<'a> {
    backing: ViewBacking<'a>,
    total_height: u32,
    row_bytes: usize,
    front_band: usize,
    back_band: usize, // exclusive upper index of remaining bands
    front: BandRowCursor<'a>,
    back: BandRowCursor<'a>,
    remaining: usize,
}

impl<'a> Rows<'a> {
    #[inline]
    pub(crate) fn new(backing: ViewBacking<'a>, height: u32, row_bytes: usize) -> Self {
        let band_count = backing.band_count();
        let (front, front_band) =
            if let Some((_, bh, data, stride)) = backing.band_slice(0, height, row_bytes) {
                (BandRowCursor::new(data, bh, stride, row_bytes), 1)
            } else {
                (BandRowCursor::empty(row_bytes), band_count)
            };
        Self {
            backing,
            total_height: height,
            row_bytes,
            front_band,
            back_band: band_count,
            front,
            back: BandRowCursor::empty(row_bytes),
            remaining: height as usize,
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_front(&mut self) -> Option<&'a [u8]> {
        while self.front_band < self.back_band {
            let idx = self.front_band;
            self.front_band += 1;
            if let Some((_, bh, data, stride)) =
                self.backing
                    .band_slice(idx, self.total_height, self.row_bytes)
            {
                self.front = BandRowCursor::new(data, bh, stride, self.row_bytes);
                if let Some(row) = self.front.next_row() {
                    return Some(row);
                }
            }
        }
        self.back.next_row()
    }

    #[cold]
    #[inline(never)]
    fn advance_back(&mut self) -> Option<&'a [u8]> {
        while self.back_band > self.front_band {
            self.back_band -= 1;
            let idx = self.back_band;
            if let Some((_, bh, data, stride)) =
                self.backing
                    .band_slice(idx, self.total_height, self.row_bytes)
            {
                self.back = BandRowCursor::new(data, bh, stride, self.row_bytes);
                if let Some(row) = self.back.next_row_back() {
                    return Some(row);
                }
            }
        }
        self.front.next_row_back()
    }
}

impl<'a> Iterator for Rows<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        if let Some(row) = self.front.next_row() {
            Some(row)
        } else {
            self.advance_front()
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl DoubleEndedIterator for Rows<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        if let Some(row) = self.back.next_row_back() {
            Some(row)
        } else {
            self.advance_back()
        }
    }
}

impl ExactSizeIterator for Rows<'_> {}
impl FusedIterator for Rows<'_> {}

/// Contiguous-slab mutable row cursor supporting tight-tail external slices under `#![forbid(unsafe_code)]`.
#[derive(Debug)]
struct BandRowCursorMut<'a> {
    rem: &'a mut [u8],
    rows_left: usize,
    stride_bytes: usize,
    row_bytes: usize,
}

impl<'a> BandRowCursorMut<'a> {
    #[inline]
    fn empty(row_bytes: usize) -> Self {
        Self {
            rem: &mut [],
            rows_left: 0,
            stride_bytes: 0,
            row_bytes,
        }
    }

    #[inline]
    fn new(data: &'a mut [u8], rows: u32, stride_bytes: usize, row_bytes: usize) -> Self {
        Self {
            rem: data,
            rows_left: rows as usize,
            stride_bytes,
            row_bytes,
        }
    }

    #[inline]
    fn next_row(&mut self) -> Option<&'a mut [u8]> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let mem = core::mem::take(&mut self.rem);
        let (row, rest) = mem.split_at_mut(self.row_bytes);
        if self.rows_left > 0 {
            self.rem = &mut rest[self.stride_bytes - self.row_bytes..];
        }
        Some(row)
    }

    #[inline]
    fn next_row_back(&mut self) -> Option<&'a mut [u8]> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let mem = core::mem::take(&mut self.rem);
        let start = self.rows_left * self.stride_bytes;
        if self.rows_left > 0 {
            let (head, tail) = mem.split_at_mut(start);
            let new_end = (self.rows_left - 1) * self.stride_bytes + self.row_bytes;
            self.rem = &mut head[..new_end];
            Some(&mut tail[..self.row_bytes])
        } else {
            Some(&mut mem[..self.row_bytes])
        }
    }
}

/// Scanline iterator yielding disjoint active mutable `&'a mut [u8]` rows of exact length
/// `row_bytes()` (trailing stride padding stripped).
///
/// Works identically across single-slab and multi-band buffers with zero per-row division,
/// allows holding multiple rows concurrently (e.g. `.zip()`), and handles unpadded final
/// rows safely under `#![forbid(unsafe_code)]`.
#[derive(Debug)]
pub struct RowsMut<'a> {
    rest_bands: &'a mut [OwnedBand],
    crop_x_bytes: usize,
    base_y: u32,
    end_y: u32,
    row_bytes: usize,
    front: BandRowCursorMut<'a>,
    back: BandRowCursorMut<'a>,
    remaining: usize,
}

impl<'a> RowsMut<'a> {
    pub(crate) fn new(backing: ViewMutBacking<'a>, height: u32, row_bytes: usize) -> Self {
        match backing {
            ViewMutBacking::Single { data, stride_bytes } => Self {
                rest_bands: &mut [],
                crop_x_bytes: 0,
                base_y: 0,
                end_y: height,
                row_bytes,
                front: BandRowCursorMut::new(data, height, stride_bytes, row_bytes),
                back: BandRowCursorMut::empty(row_bytes),
                remaining: height as usize,
            },
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let base_y = bands.first().map_or(0, |b| b.start_y + crop_y);
                let end_y = base_y + height;
                let mut it = Self {
                    rest_bands: bands,
                    crop_x_bytes,
                    base_y,
                    end_y,
                    row_bytes,
                    front: BandRowCursorMut::empty(row_bytes),
                    back: BandRowCursorMut::empty(row_bytes),
                    remaining: height as usize,
                };
                it.load_next_front_band();
                it
            }
        }
    }

    fn load_next_front_band(&mut self) -> bool {
        loop {
            let bands = core::mem::take(&mut self.rest_bands);
            let Some((first, tail)) = bands.split_first_mut() else {
                return false;
            };
            self.rest_bands = tail;
            let b_start = first.start_y.max(self.base_y);
            let b_end = (first.start_y + first.height).min(self.end_y);
            if b_end <= b_start {
                continue;
            }
            let local_y = b_start - first.start_y;
            let rows = b_end - b_start;
            let stride = first.stride_bytes;
            let data = first.slice_mut_for_crop(self.crop_x_bytes, local_y, rows, self.row_bytes);
            self.front = BandRowCursorMut::new(data, rows, stride, self.row_bytes);
            return true;
        }
    }

    fn load_next_back_band(&mut self) -> bool {
        loop {
            let bands = core::mem::take(&mut self.rest_bands);
            let Some((last, head)) = bands.split_last_mut() else {
                return false;
            };
            self.rest_bands = head;
            let b_start = last.start_y.max(self.base_y);
            let b_end = (last.start_y + last.height).min(self.end_y);
            if b_end <= b_start {
                continue;
            }
            let local_y = b_start - last.start_y;
            let rows = b_end - b_start;
            let stride = last.stride_bytes;
            let data = last.slice_mut_for_crop(self.crop_x_bytes, local_y, rows, self.row_bytes);
            self.back = BandRowCursorMut::new(data, rows, stride, self.row_bytes);
            return true;
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_front(&mut self) -> Option<&'a mut [u8]> {
        if self.load_next_front_band() {
            self.front.next_row()
        } else {
            self.back.next_row()
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_back(&mut self) -> Option<&'a mut [u8]> {
        if self.load_next_back_band() {
            self.back.next_row_back()
        } else {
            self.front.next_row_back()
        }
    }
}

impl<'a> Iterator for RowsMut<'a> {
    type Item = &'a mut [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        if let Some(row) = self.front.next_row() {
            Some(row)
        } else {
            self.advance_front()
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl DoubleEndedIterator for RowsMut<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        if let Some(row) = self.back.next_row_back() {
            Some(row)
        } else {
            self.advance_back()
        }
    }
}

impl ExactSizeIterator for RowsMut<'_> {}
impl FusedIterator for RowsMut<'_> {}
