//! Concrete owned interleaved color pixel buffer (`PixelBuf`) with intrinsic 16 MiB band
//! support, zero-`Box` [`BufferPool`] checkout, in-place [`PixelBuf::try_reconfigure`] reuse,
//! scanline-first `.rows()` / `.rows_mut()`, and `.bands()` / `.bands_mut()`.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::num::NonZeroU32;
use whereat::At;

use crate::bands::{BandSizing, BufBacking, Rows, RowsMut};
use crate::claims::SampleClaims;
use crate::color::{AlphaMode, ColorOrigin, ColorSpace, HdrMetadata, PixelFormat};
use crate::layout::{ChannelOrder, InteropTarget, PixelRect, RowAlign, SampleLayout};
use crate::orientation::Orientation;
use crate::pixel::{
    Bands, BandsMut, FormatSlot, HdrSlot, InPlaceTransformDecision, InPlaceTransformInput,
    OriginSlot, PixelBufParts, PixelView, PixelViewMut, RowsAs, RowsAsMut,
};
use crate::pixel_ops::{
    BitPackingAccess, BitPackingRead, BitPackingTransform, BufFill, BufferError, TypedElement,
    cast_slice_err, check_alpha_all_max, check_storage_sample, check_typed_element, err_at,
    fill_alpha_max_unconditional, fill_opaque_alpha, fill_white_pixels, required_bytes,
    validate_geometry,
};
use crate::plane::{PixelElement, TypedGridBuf, TypedGridView, TypedGridViewMut};
use crate::storage::{BufferPool, ByteStorage, ByteStorageMut, PixelStorage, StorageSample};

static DEFAULT_ORIGIN: ColorOrigin = ColorOrigin::assumed();

/// Concrete owned interleaved 2D color image buffer carrying [`PixelStorage`],
/// dimensions, [`PixelFormat`], [`Orientation`], [`HdrMetadata`], [`ColorOrigin`],
/// and [`SampleClaims`].
///
/// Supports both single contiguous slabs (`PixelBuf::new`, `PixelBuf::new_aligned`,
/// `PixelBuf::new_pooled`) and bounded horizontal bands (`PixelBuf::new_banded`) inside
/// the **same** concrete type with zero struct size overhead.
#[derive(Debug)]
pub struct PixelBuf {
    pub(crate) backing: BufBacking,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: PixelFormat,
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: Option<Arc<HdrMetadata>>,
    pub(crate) origin: Option<Arc<ColorOrigin>>,
    pub(crate) orientation: Orientation,
}

impl Clone for PixelBuf {
    fn clone(&self) -> Self {
        self.try_clone().expect("PixelBuf clone allocation failed")
    }
}

impl PixelBuf {
    /// Fallibly clone pixels and metadata without aborting on OOM.
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        Ok(Self {
            backing: self.backing.try_clone().map_err(|e| err_at(e.into()))?,
            width: self.width,
            height: self.height,
            format: self.format.clone(),
            claims: self.claims,
            hdr: self.hdr.clone(),
            origin: self.origin.clone(),
            orientation: self.orientation,
        })
    }

    /// Allocate a tightly packed black-filled buffer (sets alpha to maximum when `AlphaMode::Opaque`).
    #[inline]
    pub fn new(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_fill(width, height, format, RowAlign::Tight, BufFill::Black)
    }

    /// Allocate a tightly packed signal-white-filled buffer.
    #[inline]
    pub fn new_signal_white(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_fill(width, height, format, RowAlign::Tight, BufFill::SignalWhite)
    }

    /// Allocate a black-filled buffer with explicit [`RowAlign`].
    #[inline]
    pub fn new_aligned(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_fill(width, height, format, align, BufFill::Black)
    }

    /// Allocate a tightly packed black-filled buffer using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    #[inline]
    pub fn new_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        Self::new_aligned_in(width, height, format, RowAlign::Tight, alloc)
    }

    /// Allocate a black-filled buffer with explicit [`RowAlign`] using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    pub fn new_aligned_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let stride = spec
            .layout()
            .aligned_stride(w.get(), align)
            .map_err(|e| err_at(e.into()))?;
        let row_bytes = (w.get() as usize)
            .checked_mul(spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let total = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => stride
                .checked_mul(h.get() as usize)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
            _ => required_bytes(h.get(), stride, row_bytes).map_err(err_at)?,
        };
        let alloc_align = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => 64,
            _ => spec.layout().min_alignment(),
        };
        let mut storage = PixelStorage::zeroed_aligned_in(alloc_align, total, alloc)
            .map_err(|e| err_at(e.into()))?;
        let claims = apply_fill_to_slab(
            storage.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?,
            w.get(),
            h.get(),
            stride,
            &spec,
            BufFill::Black,
        );
        Ok(Self {
            backing: BufBacking::Single {
                slab: storage,
                byte_offset: 0,
                stride_bytes: stride,
            },
            width: w.get(),
            height: h.get(),
            format: spec,
            claims,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        })
    }

    /// Allocate a buffer with explicit [`RowAlign`] and [`BufFill`].
    pub fn new_with_fill(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
        fill: BufFill,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let stride = spec
            .layout()
            .aligned_stride(w.get(), align)
            .map_err(|e| err_at(e.into()))?;
        let row_bytes = (w.get() as usize)
            .checked_mul(spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let total = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => stride
                .checked_mul(h.get() as usize)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
            _ => required_bytes(h.get(), stride, row_bytes).map_err(err_at)?,
        };
        let mut storage = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => {
                PixelStorage::zeroed_aligned64_bytes(total)
            }
            _ => PixelStorage::zeroed_bytes(spec.layout().sample(), total),
        }
        .map_err(|e| err_at(e.into()))?;
        let claims = apply_fill_to_slab(
            storage.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?,
            w.get(),
            h.get(),
            stride,
            &spec,
            fill,
        );
        Ok(Self {
            backing: BufBacking::Single {
                slab: storage,
                byte_offset: 0,
                stride_bytes: stride,
            },
            width: w.get(),
            height: h.get(),
            format: spec,
            claims,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        })
    }

    /// Allocate a tightly packed raw zeroed buffer (refuses `AlphaMode::Opaque` because zero alpha
    /// would contradict the opaque invariant).
    #[inline]
    pub fn new_raw_zeroed(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_raw_zeroed_aligned(width, height, format, RowAlign::Tight)
    }

    /// Allocate a raw zeroed buffer with explicit [`RowAlign`] (refuses `AlphaMode::Opaque`).
    pub fn new_raw_zeroed_aligned(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        if spec.color().alpha() == AlphaMode::Opaque && spec.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::UnverifiedOpaqueAlpha));
        }
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let stride = spec
            .layout()
            .aligned_stride(w.get(), align)
            .map_err(|e| err_at(e.into()))?;
        let row_bytes = (w.get() as usize)
            .checked_mul(spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let total = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => stride
                .checked_mul(h.get() as usize)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
            _ => required_bytes(h.get(), stride, row_bytes).map_err(err_at)?,
        };
        let storage = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => {
                PixelStorage::zeroed_aligned64_bytes(total)
            }
            _ => PixelStorage::zeroed_bytes(spec.layout().sample(), total),
        }
        .map_err(|e| err_at(e.into()))?;
        let claims = SampleClaims::for_black_format(&spec);
        Ok(Self {
            backing: BufBacking::Single {
                slab: storage,
                byte_offset: 0,
                stride_bytes: stride,
            },
            width: w.get(),
            height: h.get(),
            format: spec,
            claims,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        })
    }

    /// Allocate a black-filled buffer validated for zero-copy `target` interop.
    pub fn new_for_interop(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        target: InteropTarget,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        if !spec.supports_interop(target) {
            return Err(err_at(BufferError::InteropUnsupported));
        }
        Self::new(width, height, spec)
    }

    /// Allocate a gigapixel-safe horizontally banded [`PixelBuf`] capped by `sizing`
    /// (default [`BandSizing::DEFAULT_16_MIB`]).
    #[inline]
    pub fn new_banded(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        Self::new_banded_aligned(width, height, format, RowAlign::Tight, sizing)
    }

    /// Allocate a horizontally banded [`PixelBuf`] with explicit [`RowAlign`] and [`BandSizing`].
    pub fn new_banded_aligned(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        Self::alloc_banded_inner(width, height, format.into(), align, sizing, None)
    }

    /// Check out a 64B-aligned single-slab [`PixelBuf`] directly from a [`BufferPool`]
    /// (**zero `Box::new`**; zero heap allocations on pool hit).
    pub fn new_pooled(
        pool: &BufferPool,
        width: u32,
        height: u32,
        align: RowAlign,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let stride = spec
            .layout()
            .aligned_stride(w.get(), align)
            .map_err(|e| err_at(e.into()))?;
        let total = stride
            .checked_mul(h.get() as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let mut storage = pool.checkout_storage(total).map_err(|e| err_at(e.into()))?;
        let claims = apply_fill_to_slab(
            storage.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?,
            w.get(),
            h.get(),
            stride,
            &spec,
            BufFill::Black,
        );
        Ok(Self {
            backing: BufBacking::Single {
                slab: storage,
                byte_offset: 0,
                stride_bytes: stride,
            },
            width: w.get(),
            height: h.get(),
            format: spec,
            claims,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        })
    }

    /// Check out a horizontally banded [`PixelBuf`] whose band slabs come from a [`BufferPool`].
    pub fn new_pooled_banded(
        pool: &BufferPool,
        width: u32,
        height: u32,
        align: RowAlign,
        format: impl Into<PixelFormat>,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        Self::alloc_banded_inner(width, height, format.into(), align, sizing, Some(pool))
    }

    fn alloc_banded_inner(
        width: u32,
        height: u32,
        spec: PixelFormat,
        align: RowAlign,
        sizing: BandSizing,
        pool: Option<&BufferPool>,
    ) -> Result<Self, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let stride = spec
            .layout()
            .aligned_stride(w.get(), align)
            .map_err(|e| err_at(e.into()))?;
        let alloc_align = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => 64,
            _ => spec.layout().min_alignment(),
        };
        let mut backing = BufBacking::alloc_banded(h.get(), stride, alloc_align, sizing, 1, pool)?;
        if spec.color().alpha() == AlphaMode::Opaque && spec.layout().order().has_alpha_slot() {
            match &mut backing {
                BufBacking::Single {
                    slab, stride_bytes, ..
                } => {
                    fill_opaque_alpha(
                        slab.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?,
                        w.get(),
                        h.get(),
                        *stride_bytes,
                        &spec,
                    );
                }
                BufBacking::Banded { bands, .. } => {
                    for b in bands.iter_mut() {
                        fill_opaque_alpha(
                            b.slab.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?,
                            w.get(),
                            b.height,
                            b.stride_bytes,
                            &spec,
                        );
                    }
                }
            }
        }
        let claims = SampleClaims::for_black_format(&spec);
        Ok(Self {
            backing,
            width: w.get(),
            height: h.get(),
            format: spec,
            claims,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        })
    }

    /// Attempt to reuse this single-slab buffer's allocated capacity in place for a new
    /// `(width, height, align, format)` with **zero heap allocation** (ideal for frame tail strips).
    ///
    /// Clears cached [`SampleClaims`] and fills opaque alpha when `AlphaMode::Opaque`.
    /// Returns `Ok(true)` if reused in place, or `Ok(false)` if capacity/alignment does not fit
    /// (leaving `self` unchanged).
    pub fn try_reconfigure(
        &mut self,
        width: u32,
        height: u32,
        align: RowAlign,
        format: impl Into<PixelFormat>,
    ) -> Result<bool, At<BufferError>> {
        let spec: PixelFormat = format.into();
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let stride = spec
            .layout()
            .aligned_stride(w.get(), align)
            .map_err(|e| err_at(e.into()))?;
        let row_bytes = (w.get() as usize)
            .checked_mul(spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let req = required_bytes(h.get(), stride, row_bytes).map_err(err_at)?;
        let alloc_align = match align {
            RowAlign::Cache64 | RowAlign::PixelCache64 => 64,
            _ => spec.layout().min_alignment(),
        };
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = &mut self.backing
        else {
            return Ok(false);
        };
        if !slab.try_reuse_capacity(req, alloc_align, true) {
            return Ok(false);
        }
        let claims = apply_fill_to_slab(
            slab.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?,
            w.get(),
            h.get(),
            stride,
            &spec,
            BufFill::Black,
        );
        *byte_offset = 0;
        *stride_bytes = stride;
        self.width = w.get();
        self.height = h.get();
        self.format = spec;
        self.claims = claims;
        self.origin = None;
        self.hdr = None;
        self.orientation = Orientation::Identity;
        Ok(true)
    }

    /// Adopt tightly packed `Vec<u8>` zero-copy.
    #[inline]
    pub fn from_bytes(
        data: Vec<u8>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::from_bytes_recover(data, width, height, format).map_err(|(e, _)| e)
    }

    /// Adopt tightly packed `Vec<u8>` zero-copy when aligned (or copy into aligned storage when
    /// `data` has insufficient alignment for `format`), returning `data` untouched on failure.
    pub fn from_bytes_recover(
        data: Vec<u8>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, Vec<u8>)> {
        let spec: PixelFormat = format.into();
        let Some(stride) = (width as usize).checked_mul(spec.layout().bytes_per_pixel()) else {
            return Err((err_at(BufferError::InvalidDimensions), data));
        };
        let (w, h, req) = match crate::pixel_ops::validate_strided_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride,
            spec.layout().bytes_per_pixel(),
            1,
        ) {
            Ok((w, h, _, req)) => (w, h, req),
            Err(e) => return Err((e, data)),
        };
        let min_align = spec.layout().min_alignment();
        let storage = if (data.as_ptr() as usize) % min_align == 0 {
            match PixelStorage::adopt_vec(data, min_align) {
                Ok(s) => s,
                Err(v) => return Err((err_at(BufferError::AlignmentViolation), v)),
            }
        } else {
            let mut aligned = match PixelStorage::zeroed_aligned(min_align, req) {
                Ok(s) => s,
                Err(e) => return Err((err_at(e.into()), data)),
            };
            aligned
                .try_cow_bytes_mut()
                .expect("fresh owned storage is mutable")
                .copy_from_slice(&data[..req]);
            aligned
        };
        Ok(Self::from_raw_single(storage, 0, w, h, stride, spec))
    }

    /// Adopt tightly packed typed `Vec<P>` zero-copy.
    #[inline]
    pub fn from_typed<P: TypedElement>(
        data: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::from_typed_recover(data, width, height, format).map_err(|(e, _)| e)
    }

    /// Adopt tightly packed typed `Vec<P>` zero-copy, returning `data` on error.
    pub fn from_typed_recover<P: TypedElement>(
        data: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, Vec<P>)> {
        let spec: PixelFormat = format.into();
        if let Err(e) = check_typed_element::<P>(spec.layout(), BitPackingAccess::Fail) {
            return Err((e, data));
        }
        Self::from_pod_bytes_recover(data, width, height, spec)
    }

    /// Adopt tightly packed scalar `Vec<S>` zero-copy.
    pub fn from_samples<S: StorageSample>(
        data: Vec<S>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        check_storage_sample::<S>(spec.layout(), BitPackingAccess::PassThrough)?;
        if spec.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        Self::from_pod_bytes(data, width, height, spec)
    }

    /// Adopt tightly packed scalar `Vec<S, A>` backed by a custom [`core::alloc::Allocator`]
    /// zero-copy (recoverable via [`Self::into_external_mut`]).
    #[cfg(feature = "allocator-api")]
    pub fn from_samples_in<S: StorageSample, A: core::alloc::Allocator + Send + Sync + 'static>(
        data: Vec<S, A>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        check_storage_sample::<S>(spec.layout(), BitPackingAccess::PassThrough)?;
        if spec.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride = (width as usize)
            .checked_mul(spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let raw: &[u8] = bytemuck::cast_slice(&data);
        let (w, h, _, _) =
            validate_geometry(raw.len(), raw.as_ptr(), width, height, stride, &spec)?;
        let storage = PixelStorage::adopt_vec_in(data, spec.layout().min_alignment())
            .map_err(|_| err_at(BufferError::AlignmentViolation))?;
        Ok(Self::from_raw_single(storage, 0, w, h, stride, spec))
    }

    /// Adopt tightly packed typed `Vec<P, A>` backed by a custom [`core::alloc::Allocator`]
    /// zero-copy (recoverable via [`Self::into_external_mut`]).
    #[cfg(feature = "allocator-api")]
    pub fn from_typed_in<P: TypedElement, A: core::alloc::Allocator + Send + Sync + 'static>(
        data: Vec<P, A>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        check_typed_element::<P>(spec.layout(), BitPackingAccess::Fail)?;
        let stride = (width as usize)
            .checked_mul(spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let raw: &[u8] = bytemuck::cast_slice(&data);
        let (w, h, _, _) =
            validate_geometry(raw.len(), raw.as_ptr(), width, height, stride, &spec)?;
        let storage = PixelStorage::adopt_vec_in(data, spec.layout().min_alignment())
            .map_err(|_| err_at(BufferError::AlignmentViolation))?;
        Ok(Self::from_raw_single(storage, 0, w, h, stride, spec))
    }

    /// Adopt tightly packed typed pixel `Vec<P>` (`[u8; 3]`, `[f32; 4]`, `Rgbx`, `rgb::Rgb<u8>`, …)
    /// with explicit [`ColorSpace`].
    pub fn from_pixels_with_color<P: PixelElement>(
        data: Vec<P>,
        width: u32,
        height: u32,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        let spec = PixelFormat::new(P::LAYOUT, color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        Self::from_pod_bytes(data, width, height, spec)
    }

    /// Adopt any tightly packed POD `Vec<P>` zero-copy.
    #[inline]
    pub fn from_pod_bytes<P: bytemuck::Pod + Send + Sync + 'static>(
        data: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::from_pod_bytes_recover(data, width, height, format).map_err(|(e, _)| e)
    }

    fn from_pod_bytes_recover<P: bytemuck::Pod + Send + Sync + 'static>(
        data: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, Vec<P>)> {
        let spec: PixelFormat = format.into();
        let Some(stride) = (width as usize).checked_mul(spec.layout().bytes_per_pixel()) else {
            return Err((err_at(BufferError::InvalidDimensions), data));
        };
        let raw: &[u8] = bytemuck::cast_slice(&data);
        let (w, h) = match validate_geometry(raw.len(), raw.as_ptr(), width, height, stride, &spec)
        {
            Ok((w, h, _, _)) => (w, h),
            Err(e) => return Err((e, data)),
        };
        let storage = match PixelStorage::adopt_vec(data, spec.layout().min_alignment()) {
            Ok(s) => s,
            Err(v) => return Err((err_at(BufferError::AlignmentViolation), v)),
        };
        Ok(Self::from_raw_single(storage, 0, w, h, stride, spec))
    }

    /// Construct from owned [`PixelStorage`] with explicit `byte_offset` and `stride_bytes`.
    pub fn from_storage_parts(
        storage: PixelStorage,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec: PixelFormat = format.into();
        let slice = storage
            .as_bytes()
            .get(byte_offset..)
            .ok_or_else(|| err_at(BufferError::InsufficientData))?;
        let (w, h, _, _) = validate_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            &spec,
        )?;
        Ok(Self::from_raw_single(
            storage,
            byte_offset,
            w,
            h,
            stride_bytes,
            spec,
        ))
    }

    /// Reconstruct from decomposed [`PixelBufParts`] (clears claims to `SampleClaims::NONE`).
    #[inline]
    pub fn from_parts(parts: PixelBufParts) -> Result<Self, At<BufferError>> {
        Self::from_parts_recover(parts).map_err(|(e, _)| e)
    }

    /// Reconstruct from [`PixelBufParts`], returning `parts` untouched on validation failure.
    #[allow(clippy::result_large_err)]
    pub fn from_parts_recover(
        parts: PixelBufParts,
    ) -> Result<Self, (At<BufferError>, PixelBufParts)> {
        let Some(slice) = parts.storage.as_bytes().get(parts.byte_offset..) else {
            return Err((err_at(BufferError::InsufficientData), parts));
        };
        let (w, h) = match validate_geometry(
            slice.len(),
            slice.as_ptr(),
            parts.width,
            parts.height,
            parts.stride_bytes,
            &parts.format,
        ) {
            Ok((w, h, _, _)) => (w, h),
            Err(e) => return Err((e, parts)),
        };
        let hdr = if parts.hdr.is_empty() {
            None
        } else {
            Some(Arc::new(parts.hdr))
        };
        let origin = if parts.origin == DEFAULT_ORIGIN {
            None
        } else {
            Some(Arc::new(parts.origin))
        };
        Ok(Self {
            backing: BufBacking::Single {
                slab: parts.storage,
                byte_offset: parts.byte_offset,
                stride_bytes: parts.stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format: parts.format,
            claims: SampleClaims::NONE,
            hdr,
            origin,
            orientation: parts.orientation,
        })
    }

    /// Adopt immutable external storage zero-copy.
    #[inline]
    pub fn from_external<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Adopt immutable external storage at `byte_offset` zero-copy.
    pub fn from_external_with_byte_offset<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        let spec: PixelFormat = format.into();
        let Some(slice) = storage.as_bytes().get(byte_offset..) else {
            return Err((err_at(BufferError::InsufficientData), storage));
        };
        match validate_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            &spec,
        ) {
            Ok((w, h, _, _)) => Ok(Self::from_raw_single(
                PixelStorage::from_external(storage),
                byte_offset,
                w,
                h,
                stride_bytes,
                spec,
            )),
            Err(e) => Err((e, storage)),
        }
    }

    /// Adopt mutable external storage zero-copy.
    #[inline]
    pub fn from_external_mut<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_mut_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Adopt mutable external storage at `byte_offset` zero-copy.
    pub fn from_external_mut_with_byte_offset<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        let spec: PixelFormat = format.into();
        let Some(slice) = storage.as_bytes().get(byte_offset..) else {
            return Err((err_at(BufferError::InsufficientData), storage));
        };
        match validate_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            &spec,
        ) {
            Ok((w, h, _, _)) => Ok(Self::from_raw_single(
                PixelStorage::from_external_mut(storage),
                byte_offset,
                w,
                h,
                stride_bytes,
                spec,
            )),
            Err(e) => Err((e, storage)),
        }
    }

    pub(crate) fn from_view_tight(view: &PixelView<'_>) -> Result<Self, At<BufferError>> {
        let rb = view.row_bytes();
        let total = (view.height() as usize)
            .checked_mul(rb)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let slab =
            PixelStorage::from_rows(view.format().layout().min_alignment(), total, view.rows())
                .map_err(|e| err_at(e.into()))?;
        let mut buf = Self {
            backing: BufBacking::Single {
                slab,
                byte_offset: 0,
                stride_bytes: rb,
            },
            width: view.width(),
            height: view.height(),
            format: view.format().clone(),
            claims: view.attached_claims(),
            hdr: view.hdr_ref().map(|h| Arc::new(h.clone())),
            origin: view.origin().map(|o| Arc::new(o.clone())),
            orientation: view.orientation(),
        };
        if buf.hdr.as_ref().is_some_and(|h| h.is_empty()) {
            buf.hdr = None;
        }
        Ok(buf)
    }

    #[inline]
    fn from_raw_single(
        slab: PixelStorage,
        byte_offset: usize,
        width: NonZeroU32,
        height: NonZeroU32,
        stride_bytes: usize,
        format: PixelFormat,
    ) -> Self {
        Self {
            backing: BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            },
            width: width.get(),
            height: height.get(),
            format,
            claims: SampleClaims::NONE,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        }
    }

    /// Active width in pixels (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active height in rows (`const fn`).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// `(width, height)` (`const fn`).
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Active bytes per row (`width * bytes_per_pixel`).
    #[inline]
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.layout().bytes_per_pixel()
    }

    /// Tight (unpadded) active byte footprint (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Copy active pixel bytes from `src` into `self` across strides and bands (zero allocations).
    ///
    /// Requires matching `(width, height)` and [`SampleLayout`].
    pub fn copy_from(&mut self, src: PixelView<'_>) -> Result<(), At<BufferError>> {
        self.as_view_mut().copy_from(src)
    }

    /// Number of contiguous horizontal bands backing this buffer (`1` for single-slab).
    #[inline]
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.backing.band_count()
    }

    /// Whether this buffer is split across multiple horizontal bands.
    #[inline]
    #[must_use]
    pub fn is_banded(&self) -> bool {
        self.backing.is_banded()
    }

    /// Byte offset inside the underlying single slab (`0` when banded).
    #[inline]
    #[must_use]
    pub fn byte_offset(&self) -> usize {
        match &self.backing {
            BufBacking::Single { byte_offset, .. } => *byte_offset,
            BufBacking::Banded { .. } => 0,
        }
    }

    /// Authoritative pixel format.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        &self.format
    }

    /// Whether backed by external storage (single-slab).
    #[inline]
    #[must_use]
    pub fn is_external(&self) -> bool {
        match &self.backing {
            BufBacking::Single { slab, .. } => slab.is_external(),
            BufBacking::Banded { bands, .. } => bands.iter().any(|b| b.slab.is_external()),
        }
    }

    /// Whether mutable access can borrow in place without CoW promotion.
    #[inline]
    #[must_use]
    pub fn is_mutable_in_place(&self) -> bool {
        match &self.backing {
            BufBacking::Single { slab, .. } => slab.is_mutable_in_place(),
            BufBacking::Banded { bands, .. } => bands.iter().all(|b| b.slab.is_mutable_in_place()),
        }
    }

    /// Borrow an immutable or mutable external owner by concrete type (single-slab).
    #[inline]
    #[must_use]
    pub fn external_ref<S: 'static>(&self) -> Option<&S> {
        match &self.backing {
            BufBacking::Single { slab, .. } => slab.external_ref(),
            BufBacking::Banded { .. } => None,
        }
    }

    /// Recover an immutable external owner zero-copy (single-slab).
    #[allow(clippy::result_large_err)]
    pub fn into_external<S: 'static>(self) -> Result<S, Self> {
        match self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => slab.into_external().map_err(|slab| Self {
                backing: BufBacking::Single {
                    slab,
                    byte_offset,
                    stride_bytes,
                },
                ..self
            }),
            other => Err(Self {
                backing: other,
                ..self
            }),
        }
    }

    /// Recover a mutable external owner zero-copy (single-slab).
    #[allow(clippy::result_large_err)]
    pub fn into_external_mut<S: 'static>(self) -> Result<S, Self> {
        match self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => slab.into_external_mut().map_err(|slab| Self {
                backing: BufBacking::Single {
                    slab,
                    byte_offset,
                    stride_bytes,
                },
                ..self
            }),
            other => Err(Self {
                backing: other,
                ..self
            }),
        }
    }

    /// Fallibly promote any immutable external or shared slabs into mutable storage.
    #[inline]
    pub fn make_mut(&mut self) -> Result<(), At<BufferError>> {
        let rb = self.row_bytes();
        self.backing.ensure_mutable(self.height, rb)
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        self.claims
    }

    /// Attach caller-assumed [`SampleClaims`].
    #[inline]
    pub fn assume_claims(&mut self, claims: SampleClaims) {
        self.claims = claims;
    }

    /// Descriptive HDR metadata by value.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        self.hdr.as_deref().cloned().unwrap_or_default()
    }

    /// Borrow HDR metadata if non-empty.
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.hdr.as_deref()
    }

    /// Attach HDR metadata (builder).
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.set_hdr(hdr);
        self
    }

    /// Replace HDR metadata in place.
    #[inline]
    pub fn set_hdr(&mut self, hdr: HdrMetadata) {
        self.hdr = if hdr.is_empty() {
            None
        } else {
            Some(Arc::new(hdr))
        };
    }

    /// Container color provenance.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> &ColorOrigin {
        self.origin.as_deref().unwrap_or(&DEFAULT_ORIGIN)
    }

    /// Attach container color provenance (builder).
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: ColorOrigin) -> Self {
        self.set_origin(origin);
        self
    }

    /// Set container color provenance in place.
    #[inline]
    pub fn set_origin(&mut self, origin: ColorOrigin) {
        self.origin = Some(Arc::new(origin));
    }

    /// Pending EXIF display orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Display dimensions after pending [`Orientation`].
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.orientation.output_dimensions(self.width, self.height)
    }

    /// Set pending orientation (builder).
    #[inline]
    #[must_use]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Set pending orientation in place.
    #[inline]
    pub fn set_orientation(&mut self, orientation: Orientation) {
        self.orientation = orientation;
    }

    /// Compose pending orientation.
    #[inline]
    #[must_use]
    pub const fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.orientation = self.orientation.then(delta);
        self
    }

    /// Layout-checked zero-copy format swap (alias for [`Self::relabel_format`]).
    #[inline]
    pub fn with_format(self, format: impl Into<PixelFormat>) -> Result<Self, At<BufferError>> {
        self.relabel_format(format)
    }

    /// Relabel color metadata (or same-sample/packing channel order such as RGB8 ↔ BGR8) without
    /// touching pixel bytes.
    pub fn relabel_format(
        mut self,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        self.relabel_format_in_place(format)?;
        Ok(self)
    }

    /// Relabel color metadata (or same-sample/packing channel order such as RGB8 ↔ BGR8) in place
    /// without touching pixel bytes, on both single-slab and banded buffers.
    pub fn relabel_format_in_place(
        &mut self,
        format: impl Into<PixelFormat>,
    ) -> Result<(), At<BufferError>> {
        let new_spec: PixelFormat = format.into();
        if self.format.layout().sample() != new_spec.layout().sample()
            || self.format.layout().packing() != new_spec.layout().packing()
            || self.format.layout().bytes_per_pixel() != new_spec.layout().bytes_per_pixel()
        {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let color_changed = self.format.color() != new_spec.color();
        let same_claims_domain = self.format.layout() == new_spec.layout()
            && self.format.color().range() == new_spec.color().range()
            && self.format.color().alpha() == new_spec.color().alpha()
            && core::mem::discriminant(self.format.color())
                == core::mem::discriminant(new_spec.color());
        self.format = new_spec;
        if !same_claims_domain {
            self.claims = SampleClaims::NONE;
        }
        if color_changed {
            self.origin = None;
        }
        Ok(())
    }

    /// Relabel color space on existing [`SampleLayout`].
    pub fn relabel_color(self, color: ColorSpace) -> Result<Self, At<BufferError>> {
        let new_spec = PixelFormat::new(self.format.layout(), color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        self.relabel_format(new_spec)
    }

    /// Reinterpret existing bytes under a potentially different [`PixelFormat`] (same dimensions).
    pub fn reinterpret_bytes(
        mut self,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let new_spec: PixelFormat = format.into();
        for band in self.bands() {
            validate_geometry(
                band.as_bytes().len(),
                band.as_bytes().as_ptr(),
                self.width,
                band.height(),
                band.stride_bytes(),
                &new_spec,
            )?;
        }
        self.format = new_spec;
        self.claims = SampleClaims::NONE;
        self.origin = None;
        Ok(self)
    }

    /// Verify every alpha sample equals maximum and promote alpha mode to `AlphaMode::Opaque`.
    pub fn into_opaque_verified(mut self) -> Result<Self, At<BufferError>> {
        if !self.format.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        if !self.claims.all_opaque {
            let layout = self.format.layout();
            for band in self.bands() {
                if !check_alpha_all_max(
                    band.as_bytes(),
                    band.width(),
                    band.height(),
                    band.stride_bytes(),
                    layout,
                ) {
                    return Err(err_at(BufferError::UnverifiedOpaqueAlpha));
                }
            }
        }
        let new_color = self.format.color().clone().with_alpha(AlphaMode::Opaque);
        self.format = PixelFormat::new(self.format.layout(), new_color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        self.claims = self.claims.with_all_opaque(true);
        Ok(self)
    }

    /// Fill every alpha sample to canonical maximum and set `AlphaMode::Opaque`.
    pub fn into_opaque_filled(mut self) -> Result<Self, At<BufferError>> {
        if !self.format.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let layout = self.format.layout();
        self.make_mut()?;
        for mut band in self.bands_mut() {
            let (w, h, stride) = (band.width(), band.height(), band.stride_bytes());
            fill_alpha_max_unconditional(band.as_bytes_mut(), w, h, stride, layout);
        }
        let new_color = self.format.color().clone().with_alpha(AlphaMode::Opaque);
        self.format = PixelFormat::new(layout, new_color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        self.claims = self.claims.with_all_opaque(true);
        Ok(self)
    }

    /// Trust caller assertion that alpha is already opaque and mark `AlphaMode::Opaque`.
    pub fn assume_opaque(mut self) -> Result<Self, At<BufferError>> {
        if !self.format.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let new_color = self.format.color().clone().with_alpha(AlphaMode::Opaque);
        self.format = PixelFormat::new(self.format.layout(), new_color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        self.claims = self.claims.with_all_opaque(true);
        Ok(self)
    }

    /// Borrow as an O(1), zero-allocation, covariant [`PixelView<'_>`] (0 atomic ops!).
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PixelView<'_> {
        PixelView {
            backing: self.backing.as_view_backing(self.height, self.row_bytes()),
            width: self.width,
            height: self.height,
            format: FormatSlot::Borrowed(&self.format),
            claims: self.claims,
            hdr: HdrSlot::from_option_ref(self.hdr.as_deref()),
            origin: OriginSlot::from_option_ref(self.origin.as_deref()),
            orientation: self.orientation,
        }
    }

    /// Fallibly borrow as a mutable [`PixelViewMut<'_>`], clearing cached [`SampleClaims`].
    pub fn try_cow_view_mut(&mut self) -> Result<PixelViewMut<'_>, At<BufferError>> {
        let rb = self.row_bytes();
        let backing = self.backing.try_as_view_mut_backing(self.height, rb)?;
        self.claims = SampleClaims::NONE;
        Ok(PixelViewMut {
            backing,
            width: self.width,
            height: self.height,
            format: FormatSlot::Borrowed(&self.format),
            hdr: HdrSlot::from_option_ref(self.hdr.as_deref()),
            origin: OriginSlot::from_option_ref(self.origin.as_deref()),
            orientation: self.orientation,
        })
    }

    /// Borrow as a mutable [`PixelViewMut<'_>`], clearing cached [`SampleClaims`].
    #[inline]
    pub fn as_view_mut(&mut self) -> PixelViewMut<'_> {
        self.try_cow_view_mut()
            .expect("PixelBuf CoW promotion failed")
    }

    /// Borrow `(data, stride_bytes)` when single-slab (`band_count() == 1`).
    #[inline]
    #[must_use]
    pub fn as_strided(&self) -> Option<(&[u8], usize)> {
        self.as_view().as_strided()
    }

    /// Borrow `(data, stride_bytes)` mutably when single-slab, clearing cached [`SampleClaims`].
    pub fn as_strided_mut(&mut self) -> Option<(&mut [u8], usize)> {
        if self.is_banded() {
            return None;
        }
        let rb = self.row_bytes();
        let h = self.height;
        self.claims = SampleClaims::NONE;
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = &mut self.backing
        else {
            return None;
        };
        let req = required_bytes(h, *stride_bytes, rb).expect("validated PixelBuf");
        let bytes = slab
            .try_cow_bytes_mut()
            .expect("PixelBuf CoW promotion failed");
        Some((&mut bytes[*byte_offset..*byte_offset + req], *stride_bytes))
    }

    /// Iterate active `&[u8]` scanlines across all bands.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'_> {
        self.as_view().rows()
    }

    /// Iterate typed `&[P]` scanlines across all bands.
    #[inline]
    pub fn rows_as<P: TypedElement>(&self) -> Result<RowsAs<'_, P>, At<BufferError>> {
        self.as_view().rows_as()
    }

    /// Iterate disjoint mutable `&mut [u8]` scanlines across all bands (clears cached [`SampleClaims`]).
    #[inline]
    pub fn rows_mut(&mut self) -> RowsMut<'_> {
        let rb = self.row_bytes();
        let h = self.height;
        self.claims = SampleClaims::NONE;
        let backing = self
            .backing
            .try_as_view_mut_backing(h, rb)
            .expect("PixelBuf CoW promotion failed");
        RowsMut::new(backing, h, rb)
    }

    /// Iterate disjoint mutable typed `&mut [P]` scanlines across all bands (clears claims).
    pub fn rows_as_mut<P: TypedElement>(&mut self) -> Result<RowsAsMut<'_, P>, At<BufferError>> {
        let layout = self.format.layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        let elem_align = core::mem::align_of::<P>();
        let elem_size = core::mem::size_of::<P>();
        if elem_size == 0 || self.row_bytes() % elem_size != 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        for band in self.bands() {
            if (band.as_bytes().as_ptr() as usize) % elem_align != 0
                || (band.height() > 1 && band.stride_bytes() % elem_align != 0)
            {
                return Err(err_at(BufferError::AlignmentViolation));
            }
        }
        Ok(RowsAsMut {
            inner: self.rows_mut(),
            _marker: PhantomData,
        })
    }

    /// Iterate contiguous [`crate::BandView<'_>`] slabs.
    #[inline]
    #[must_use]
    pub fn bands(&self) -> Bands<'_> {
        self.as_view().bands()
    }

    /// Iterate contiguous mutable [`crate::BandViewMut<'_>`] slabs (clears cached [`SampleClaims`]).
    pub fn bands_mut(&mut self) -> BandsMut<'_> {
        let rb = self.row_bytes();
        let h = self.height;
        self.backing
            .ensure_mutable(h, rb)
            .expect("PixelBuf CoW promotion failed");
        self.claims = SampleClaims::NONE;
        let w = self.width;
        let format = FormatSlot::Borrowed(&self.format);
        match &mut self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                let req = required_bytes(h, *stride_bytes, rb).expect("validated PixelBuf");
                let bytes = slab.try_cow_bytes_mut().expect("promoted above");
                BandsMut {
                    single: Some((&mut bytes[*byte_offset..*byte_offset + req], *stride_bytes)),
                    bands: &mut [],
                    crop_x_bytes: 0,
                    base_y: 0,
                    end_y: h,
                    width: w,
                    height: h,
                    format,
                }
            }
            BufBacking::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let base_y = bands.first().map_or(0, |b| b.start_y + *crop_y);
                BandsMut {
                    single: None,
                    bands,
                    crop_x_bytes: *crop_x_bytes,
                    base_y,
                    end_y: base_y + h,
                    width: w,
                    height: h,
                    format,
                }
            }
        }
    }

    /// Active immutable bytes of row `y`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[u8] {
        self.as_view().row(y)
    }

    /// Fallibly borrow mutable active bytes of row `y` (clears claims only after CoW succeeds).
    pub fn try_cow_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        assert!(y < self.height, "row index {y} out of bounds");
        let rb = self.row_bytes();
        let h = self.height;
        self.backing.ensure_mutable(h, rb)?;
        self.claims = SampleClaims::NONE;
        Ok(match &mut self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                let start = *byte_offset + (y as usize) * *stride_bytes;
                let bytes = slab.try_cow_bytes_mut().expect("promoted above");
                &mut bytes[start..start + rb]
            }
            BufBacking::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let abs_y = bands[0].start_y + *crop_y + y;
                let idx = bands.partition_point(|b| b.start_y + b.height <= abs_y);
                let b = &mut bands[idx];
                let local_y = abs_y - b.start_y;
                let start = b.byte_offset + (local_y as usize) * b.stride_bytes + *crop_x_bytes;
                let bytes = b.slab.try_cow_bytes_mut().expect("promoted above");
                &mut bytes[start..start + rb]
            }
        })
    }

    /// Mutable active bytes of row `y` (clears cached [`SampleClaims`]).
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        self.try_cow_row_mut(y)
            .expect("PixelBuf CoW promotion failed")
    }

    /// Checked typed slice for row `y`.
    #[inline]
    pub fn row_as<P: TypedElement>(&self, y: u32) -> Result<&[P], At<BufferError>> {
        self.as_view().row_as(y)
    }

    /// Checked typed slice for row `y` under explicit [`BitPackingAccess`].
    #[inline]
    pub fn row_as_with<P: TypedElement>(
        &self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&[P], At<BufferError>> {
        self.as_view().row_as_with(y, access)
    }

    /// Checked scalar sample slice for row `y`.
    #[inline]
    pub fn row_samples<S: StorageSample>(&self, y: u32) -> Result<&[S], At<BufferError>> {
        self.as_view().row_samples(y)
    }

    /// Checked scalar sample slice for row `y` under explicit [`BitPackingAccess`].
    #[inline]
    pub fn row_samples_with<S: StorageSample>(
        &self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&[S], At<BufferError>> {
        self.as_view().row_samples_with(y, access)
    }

    /// Raw POD row cast.
    #[inline]
    pub fn row_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
        y: u32,
    ) -> Result<&[P], At<BufferError>> {
        self.as_view().row_transmute(y)
    }

    /// Visit rows with explicit [`BitPackingRead`] handling.
    #[inline]
    pub fn visit_rows_with_packing<S, Norm, F>(
        &self,
        policy: BitPackingRead<Norm>,
        f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Norm: FnMut(crate::BitPacking, &mut [S]),
        F: FnMut(u32, &[S]) -> Result<(), At<BufferError>>,
    {
        self.as_view().visit_rows_with_packing(policy, f)
    }

    /// Whether pixels occupy one tightly packed flat slice.
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.as_view().is_contiguous()
    }

    /// Borrow all active pixels as one flat byte slice when tightly contiguous.
    #[inline]
    #[must_use]
    pub fn as_contiguous_bytes(&self) -> Option<&[u8]> {
        self.as_view().as_contiguous_bytes()
    }

    /// Borrow contiguous typed elements when tightly packed.
    #[inline]
    pub fn as_contiguous_typed<P: TypedElement>(&self) -> Result<&[P], At<BufferError>> {
        self.as_view().as_contiguous_typed()
    }

    /// Borrow contiguous typed elements under explicit [`BitPackingAccess`].
    #[inline]
    pub fn as_contiguous_typed_with<P: TypedElement>(
        &self,
        access: BitPackingAccess,
    ) -> Result<&[P], At<BufferError>> {
        self.as_view().as_contiguous_typed_with(access)
    }

    /// Borrow contiguous scalar samples when tightly packed.
    #[inline]
    pub fn as_contiguous_samples<S: StorageSample>(&self) -> Result<&[S], At<BufferError>> {
        self.as_view().as_contiguous_samples()
    }

    /// Borrow contiguous scalar samples under explicit [`BitPackingAccess`].
    #[inline]
    pub fn as_contiguous_samples_with<S: StorageSample>(
        &self,
        access: BitPackingAccess,
    ) -> Result<&[S], At<BufferError>> {
        self.as_view().as_contiguous_samples_with(access)
    }

    /// Raw POD contiguous slice cast.
    #[inline]
    pub fn as_contiguous_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
    ) -> Result<&[P], At<BufferError>> {
        self.as_view().as_contiguous_transmute()
    }

    /// Fallibly borrow mutable typed row `y`.
    #[inline]
    pub fn try_cow_row_as_mut<P: TypedElement>(
        &mut self,
        y: u32,
    ) -> Result<&mut [P], At<BufferError>> {
        self.try_cow_row_as_mut_with(y, BitPackingAccess::Fail)
    }

    /// Fallibly borrow mutable typed row `y` under explicit [`BitPackingAccess`].
    pub fn try_cow_row_as_mut_with<P: TypedElement>(
        &mut self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.format.layout(), access)?;
        let row = self.try_cow_row_mut(y)?;
        let len = row.len();
        bytemuck::try_cast_slice_mut(row).map_err(|e| cast_slice_err::<P>(e, len, "row"))
    }

    /// Fallibly borrow mutable scalar sample row `y`.
    #[inline]
    pub fn try_cow_row_samples_mut<S: StorageSample>(
        &mut self,
        y: u32,
    ) -> Result<&mut [S], At<BufferError>> {
        self.try_cow_row_samples_mut_with(y, BitPackingAccess::Fail)
    }

    /// Fallibly borrow mutable scalar sample row `y` under explicit [`BitPackingAccess`].
    pub fn try_cow_row_samples_mut_with<S: StorageSample>(
        &mut self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.format.layout(), access)?;
        let row = self.try_cow_row_mut(y)?;
        let len = row.len();
        bytemuck::try_cast_slice_mut(row).map_err(|e| cast_slice_err::<S>(e, len, "row"))
    }

    /// Fallibly borrow mutable raw-POD row `y`.
    pub fn try_cow_row_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
        y: u32,
    ) -> Result<&mut [P], At<BufferError>> {
        let row = self.try_cow_row_mut(y)?;
        let len = row.len();
        bytemuck::try_cast_slice_mut(row).map_err(|e| cast_slice_err::<P>(e, len, "row"))
    }

    /// Fallibly borrow contiguous mutable typed pixels when tightly packed.
    #[inline]
    pub fn try_cow_contiguous_typed_mut<P: TypedElement>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        self.try_cow_contiguous_typed_mut_with(BitPackingAccess::Fail)
    }

    /// Fallibly borrow contiguous mutable typed pixels under explicit [`BitPackingAccess`].
    pub fn try_cow_contiguous_typed_mut_with<P: TypedElement>(
        &mut self,
        access: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.format.layout(), access)?;
        if !self.is_contiguous() {
            return Err(err_at(if self.is_banded() {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        }
        self.make_mut()?;
        let Some((bytes, _)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<P>(e, len, "buffer"))
    }

    /// Fallibly borrow contiguous mutable scalar samples when tightly packed.
    #[inline]
    pub fn try_cow_contiguous_samples_mut<S: StorageSample>(
        &mut self,
    ) -> Result<&mut [S], At<BufferError>> {
        self.try_cow_contiguous_samples_mut_with(BitPackingAccess::Fail)
    }

    /// Fallibly borrow contiguous mutable scalar samples under explicit [`BitPackingAccess`].
    pub fn try_cow_contiguous_samples_mut_with<S: StorageSample>(
        &mut self,
        access: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.format.layout(), access)?;
        if !self.is_contiguous() {
            return Err(err_at(if self.is_banded() {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        }
        self.make_mut()?;
        let Some((bytes, _)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<S>(e, len, "buffer"))
    }

    /// Fallibly borrow contiguous mutable raw POD slice when tightly packed.
    pub fn try_cow_contiguous_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        if !self.is_contiguous() {
            return Err(err_at(if self.is_banded() {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        }
        self.make_mut()?;
        let Some((bytes, _)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<P>(e, len, "buffer"))
    }

    /// Mutate rows with explicit [`BitPackingTransform`], refusing non-Full layouts before CoW/claim clear.
    pub fn mutate_rows_with_packing<S, Pre, Post, F>(
        &mut self,
        policy: BitPackingTransform<Pre, Post>,
        f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Pre: FnMut(crate::BitPacking, &mut [S]),
        Post: FnMut(crate::BitPacking, &mut [S]),
        F: FnMut(u32, &mut [S]) -> Result<(), At<BufferError>>,
    {
        let layout = self.format.layout();
        if layout.sample() != S::SAMPLE_TYPE || layout.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        if !layout.packing().is_full() && matches!(policy, BitPackingTransform::Fail) {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let mut view_mut = self.try_cow_view_mut()?;
        view_mut.mutate_rows_with_packing(policy, f)
    }

    /// Zero-copy borrowed horizontal strip.
    #[inline]
    pub fn sub_rows(&self, start_y: u32, row_count: u32) -> Result<PixelView<'_>, At<BufferError>> {
        self.as_view().sub_rows(start_y, row_count)
    }

    /// Zero-copy mutable horizontal strip.
    #[inline]
    pub fn sub_rows_mut(
        &mut self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PixelViewMut<'_>, At<BufferError>> {
        let w = self.width;
        self.crop_view_mut(PixelRect::new(0, start_y, w, row_count))
    }

    /// Zero-copy borrowed crop.
    #[inline]
    pub fn crop_view(&self, rect: PixelRect) -> Result<PixelView<'_>, At<BufferError>> {
        self.as_view().crop(rect)
    }

    /// Zero-copy mutable crop (validates bounds before CoW promotion and claim invalidation).
    pub fn crop_view_mut(&mut self, rect: PixelRect) -> Result<PixelViewMut<'_>, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let end_x = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let end_y = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        if end_x > self.width || end_y > self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        self.try_cow_view_mut()?.into_crop(rect)
    }

    /// Zero-copy owned crop retaining backing storage (works on single-slab and banded buffers).
    pub fn into_crop(mut self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let end_x = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let end_y = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        if end_x > self.width || end_y > self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpp = self.format.layout().bytes_per_pixel();
        let x_bytes = (rect.x as usize) * bpp;
        match &mut self.backing {
            BufBacking::Single {
                byte_offset,
                stride_bytes,
                ..
            } => {
                *byte_offset += (rect.y as usize) * *stride_bytes + x_bytes;
            }
            BufBacking::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let abs_first = bands[0].start_y + *crop_y + rect.y;
                let abs_last = abs_first + rect.height - 1;
                let first = bands.partition_point(|b| b.start_y + b.height <= abs_first);
                let last = bands.partition_point(|b| b.start_y + b.height <= abs_last);
                let new_crop_y = abs_first - bands[first].start_y;
                let new_crop_x = *crop_x_bytes + x_bytes;
                if first > 0 || last + 1 < bands.len() {
                    let mut kept = Vec::new();
                    kept.try_reserve_exact(last - first + 1)
                        .map_err(|_| err_at(BufferError::AllocationFailed))?;
                    let old = core::mem::replace(bands, Vec::new().into_boxed_slice()).into_vec();
                    for (i, b) in old.into_iter().enumerate() {
                        if i >= first && i <= last {
                            kept.push(b);
                        }
                    }
                    *bands = kept.into_boxed_slice();
                }
                *crop_x_bytes = new_crop_x;
                *crop_y = new_crop_y;
            }
        }
        self.width = rect.width;
        self.height = rect.height;
        Ok(self)
    }

    /// Scoped mutation that preserves or updates [`SampleClaims`] atomically.
    pub fn mutate_with_claims<F>(&mut self, f: F) -> Result<(), At<BufferError>>
    where
        F: FnOnce(PixelViewMut<'_>, SampleClaims) -> Result<SampleClaims, At<BufferError>>,
    {
        let prior = self.claims;
        let view_mut = self.try_cow_view_mut()?;
        let next = f(view_mut, prior)?;
        self.claims = next;
        Ok(())
    }

    /// Atomically transform single-slab bytes and metadata in place with zero reallocation.
    pub fn transform_in_place<F>(&mut self, f: F) -> Result<(), At<BufferError>>
    where
        F: FnOnce(&mut [u8], InPlaceTransformInput<'_>) -> InPlaceTransformDecision,
    {
        if self.is_banded() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        self.make_mut()?;
        let prior_claims = self.claims;
        self.claims = SampleClaims::NONE;
        let (width, height) = (self.width, self.height);
        let origin_ref: &ColorOrigin = self.origin.as_deref().unwrap_or(&DEFAULT_ORIGIN);
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = &mut self.backing
        else {
            unreachable!("checked non-banded");
        };
        let input = InPlaceTransformInput {
            width,
            height,
            stride_bytes: *stride_bytes,
            format: &self.format,
            origin: origin_ref,
            claims: prior_claims,
        };
        let bytes = slab.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?;
        let active = &mut bytes[*byte_offset..];
        match f(active, input) {
            InPlaceTransformDecision::Unchanged => {
                self.claims = prior_claims;
                Ok(())
            }
            InPlaceTransformDecision::Updated(out) => {
                validate_geometry(
                    active.len(),
                    active.as_ptr(),
                    width,
                    height,
                    out.stride_bytes,
                    &out.format,
                )?;
                *stride_bytes = out.stride_bytes;
                self.format = out.format;
                self.set_origin(out.origin);
                self.claims = out.claims;
                Ok(())
            }
        }
    }

    /// Compact rows into tightly packed single-slab storage (`stride_bytes == row_bytes()`).
    #[doc(alias = "into_tight_buf")]
    pub fn into_tight_rows(mut self) -> Result<Self, At<BufferError>> {
        if self.is_banded() {
            return self.as_view().to_tight_buf();
        }
        let rb = self.row_bytes();
        let h = self.height as usize;
        let align = self.format.layout().min_alignment();
        let (target_offset, already_tight) = {
            let BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } = &self.backing
            else {
                unreachable!()
            };
            let rem = (slab.as_bytes().as_ptr() as usize) % align;
            let tgt = if rem == 0 { 0 } else { align - rem };
            (tgt, *byte_offset == tgt && (h <= 1 || *stride_bytes == rb))
        };
        if already_tight {
            if let BufBacking::Single {
                slab, stride_bytes, ..
            } = &mut self.backing
            {
                *stride_bytes = rb;
                slab.truncate_bytes(target_offset + rb * h);
            }
            return Ok(self);
        }
        self.make_mut()?;
        if let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = &mut self.backing
        {
            let rem = (slab.as_bytes().as_ptr() as usize) % align;
            let tgt = if rem == 0 { 0 } else { align - rem };
            let bytes = slab.try_cow_bytes_mut().map_err(|e| err_at(e.into()))?;
            for y in 0..h {
                let src = *byte_offset + y * *stride_bytes;
                let dst = tgt + y * rb;
                if src != dst {
                    bytes.copy_within(src..src + rb, dst);
                }
            }
            *byte_offset = tgt;
            *stride_bytes = rb;
            slab.truncate_bytes(tgt + rb * h);
        }
        Ok(self)
    }

    /// Permute equal-width color channels in place (`Rgb ↔ Bgr`, `Rgba ↔ Bgra`, `Rgbx ↔ Bgrx`)
    /// across single-slab or banded buffers.
    #[deprecated(
        note = "moved to `zenpixels_convert::PixelSwizzleExt::swizzle_channels_in_place` for SIMD acceleration; will be removed in 0.7"
    )]
    pub fn swizzle_in_place(&mut self, target_order: ChannelOrder) -> Result<(), At<BufferError>> {
        let src_order = self.format.layout().order();
        if src_order == target_order {
            return Ok(());
        }
        if self.format.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let sz = self.format.layout().sample().byte_size();
        match (src_order, target_order) {
            (ChannelOrder::Rgb, ChannelOrder::Bgr)
            | (ChannelOrder::Bgr, ChannelOrder::Rgb)
            | (ChannelOrder::Rgba, ChannelOrder::Bgra)
            | (ChannelOrder::Bgra, ChannelOrder::Rgba)
            | (ChannelOrder::Rgbx, ChannelOrder::Bgrx)
            | (ChannelOrder::Bgrx, ChannelOrder::Rgbx) => {
                let new_layout = SampleLayout::new(self.format.layout().sample(), target_order)
                    .try_with_packing(self.format.layout().packing())
                    .map_err(|e| {
                        whereat::at!(BufferError::InvalidFormat(crate::ColorError::Layout(e)))
                    })?;
                let new_spec = PixelFormat::new(new_layout, self.format.color().clone())
                    .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
                let saved_claims = self.claims;
                self.make_mut()?;
                let bpp = new_layout.bytes_per_pixel();
                for row in self.rows_mut() {
                    if sz == 1 {
                        for px in row.chunks_exact_mut(bpp) {
                            px.swap(0, 2);
                        }
                    } else {
                        let c2 = 2 * sz;
                        for px in row.chunks_exact_mut(bpp) {
                            let (first, rest) = px.split_at_mut(c2);
                            first[..sz].swap_with_slice(&mut rest[..sz]);
                        }
                    }
                }
                self.format = new_spec;
                self.claims = saved_claims;
                Ok(())
            }
            _ => Err(err_at(BufferError::IncompatibleLayout)),
        }
    }

    /// Losslessly drop a redundant 4th lane (`Rgbx`/`Bgrx`/`Opaque Rgba`/`Opaque Bgra` → `Rgb`/`Bgr`)
    /// in place across single-slab or banded buffers.
    pub fn drop_unused_lane_in_place(
        &mut self,
        target_order: ChannelOrder,
    ) -> Result<(), At<BufferError>> {
        let src_order = self.format.layout().order();
        if self.format.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let sz = self.format.layout().sample().byte_size();
        match (src_order, target_order) {
            (
                ChannelOrder::Rgbx | ChannelOrder::Bgrx | ChannelOrder::Rgba | ChannelOrder::Bgra,
                ChannelOrder::Rgb | ChannelOrder::Bgr,
            ) => {
                let is_alpha_src = matches!(src_order, ChannelOrder::Rgba | ChannelOrder::Bgra);
                if is_alpha_src && self.format.color().alpha() != AlphaMode::Opaque {
                    return Err(err_at(BufferError::IncompatibleLayout));
                }
                let new_color = self.format.color().clone().with_alpha(AlphaMode::None);
                let new_layout = SampleLayout::new(self.format.layout().sample(), target_order)
                    .try_with_packing(self.format.layout().packing())
                    .map_err(|e| {
                        whereat::at!(BufferError::InvalidFormat(crate::ColorError::Layout(e)))
                    })?;
                let new_spec = PixelFormat::new(new_layout, new_color)
                    .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
                self.make_mut()?;
                let swap_rb = matches!(
                    (src_order, target_order),
                    (ChannelOrder::Rgbx | ChannelOrder::Rgba, ChannelOrder::Bgr)
                        | (ChannelOrder::Bgrx | ChannelOrder::Bgra, ChannelOrder::Rgb)
                );
                let src_bpp = 4 * sz;
                let dst_bpp = 3 * sz;
                let w = self.width as usize;
                let mut tmp = [0u8; 24];
                for row in self.rows_mut() {
                    for i in 0..w {
                        let s = i * src_bpp;
                        let d = i * dst_bpp;
                        if swap_rb {
                            tmp[..sz].copy_from_slice(&row[s + 2 * sz..s + 3 * sz]);
                            tmp[sz..2 * sz].copy_from_slice(&row[s + sz..s + 2 * sz]);
                            tmp[2 * sz..3 * sz].copy_from_slice(&row[s..s + sz]);
                            row[d..d + dst_bpp].copy_from_slice(&tmp[..dst_bpp]);
                        } else if s != d {
                            row.copy_within(s..s + dst_bpp, d);
                        }
                    }
                }
                self.format = new_spec;
                self.claims = SampleClaims::NONE;
                Ok(())
            }
            _ => Err(err_at(BufferError::IncompatibleLayout)),
        }
    }

    /// Move single-slab contiguous backing into `Vec<P>` strictly zero-copy.
    #[allow(clippy::result_large_err)]
    pub fn into_vec_zero_copy<P: bytemuck::Pod + Send + Sync + 'static>(
        self,
    ) -> Result<Vec<P>, Self> {
        let rb = self.row_bytes();
        let total = rb.saturating_mul(self.height as usize);
        let p_size = core::mem::size_of::<P>();
        let ok = match &self.backing {
            BufBacking::Single {
                slab,
                byte_offset: 0,
                stride_bytes,
            } => {
                p_size != 0
                    && total % p_size == 0
                    && (self.height <= 1 || *stride_bytes == rb)
                    && slab.byte_len() == total
                    && slab.can_cast_into_vec::<P>(total)
            }
            _ => false,
        };
        if !ok {
            return Err(self);
        }
        let Self {
            backing,
            width,
            height,
            format,
            claims,
            hdr,
            origin,
            orientation,
        } = self;
        match backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => slab.into_vec_zero_copy::<P>().map_err(|slab| Self {
                backing: BufBacking::Single {
                    slab,
                    byte_offset,
                    stride_bytes,
                },
                width,
                height,
                format,
                claims,
                hdr,
                origin,
                orientation,
            }),
            other => Err(Self {
                backing: other,
                width,
                height,
                format,
                claims,
                hdr,
                origin,
                orientation,
            }),
        }
    }

    /// Extract tightly packed pixels into `Vec<P>` (zero-copy when possible, fallible copy otherwise).
    pub fn into_vec<P: bytemuck::Pod + Send + Sync + 'static>(
        self,
    ) -> Result<Vec<P>, At<BufferError>> {
        let p_size = core::mem::size_of::<P>();
        let rb = self.row_bytes();
        let total = rb
            .checked_mul(self.height as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        if p_size == 0 || total % p_size != 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let this = match self.into_vec_zero_copy::<P>() {
            Ok(v) => return Ok(v),
            Err(s) => s,
        };
        let count = total / p_size;
        let mut out = bytemuck::allocation::try_zeroed_vec::<P>(count)
            .map_err(|()| err_at(BufferError::AllocationFailed))?;
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        let mut pos = 0usize;
        for row in this.rows() {
            dst[pos..pos + row.len()].copy_from_slice(row);
            pos += row.len();
        }
        Ok(out)
    }

    /// Consume single-slab [`PixelBuf`] into a typed color-free [`TypedGridBuf<P>`] zero-copy.
    #[allow(clippy::result_large_err)]
    pub fn into_typed_grid<P: PixelElement>(self) -> Result<TypedGridBuf<P>, At<BufferError>> {
        let layout = self.format.layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        if core::mem::size_of::<P>() != layout.bytes_per_pixel() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = self.backing
        else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let ptr = slab.as_bytes()[byte_offset..].as_ptr() as usize;
        let align = core::mem::align_of::<P>();
        if ptr % align != 0 || (self.height > 1 && stride_bytes % align != 0) {
            return Err(err_at(BufferError::AlignmentViolation));
        }
        Ok(TypedGridBuf::from_raw_parts(
            slab,
            byte_offset,
            stride_bytes,
            self.width,
            self.height,
        ))
    }

    /// Narrow single-slab buffer to a 32-byte `Copy` [`TypedGridView<'_, P>`].
    #[inline]
    pub fn try_typed_grid<P: PixelElement>(&self) -> Result<TypedGridView<'_, P>, At<BufferError>> {
        self.as_view().try_typed_grid()
    }

    /// Narrow single-slab buffer to a mutable [`TypedGridViewMut<'_, P>`] (clears claims).
    pub fn try_typed_grid_mut<P: PixelElement>(
        &mut self,
    ) -> Result<TypedGridViewMut<'_, P>, At<BufferError>> {
        let layout = self.format.layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        if core::mem::size_of::<P>() != layout.bytes_per_pixel() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let (w, h) = (self.width, self.height);
        let Some((data, stride)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        TypedGridViewMut::from_checked_bytes_mut(data, w, h, stride)
    }

    /// Decompose single-slab buffer into [`PixelBufParts`] (panics if banded; use [`Self::try_into_parts`] for fallible check).
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> PixelBufParts {
        self.try_into_parts()
            .expect("into_parts requires single-slab PixelBuf (call into_tight_rows first)")
    }

    /// Fallibly decompose single-slab buffer into [`PixelBufParts`], returning `Err(self)` if banded.
    #[allow(clippy::result_large_err)]
    pub fn try_into_parts(self) -> Result<PixelBufParts, Self> {
        match self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => Ok(PixelBufParts {
                storage: slab,
                byte_offset,
                width: self.width,
                height: self.height,
                stride_bytes,
                format: self.format,
                hdr: self.hdr.as_deref().cloned().unwrap_or_default(),
                origin: self
                    .origin
                    .map(Arc::unwrap_or_clone)
                    .unwrap_or_else(ColorOrigin::assumed),
                orientation: self.orientation,
            }),
            other => Err(Self {
                backing: other,
                ..self
            }),
        }
    }

    /// Access underlying single-slab [`PixelStorage`] (`None` when banded).
    #[inline]
    #[must_use]
    pub fn storage(&self) -> Option<&PixelStorage> {
        match &self.backing {
            BufBacking::Single { slab, .. } => Some(slab),
            BufBacking::Banded { .. } => None,
        }
    }
}

fn apply_fill_to_slab(
    bytes: &mut [u8],
    width: u32,
    height: u32,
    stride: usize,
    spec: &PixelFormat,
    fill: BufFill,
) -> SampleClaims {
    match fill {
        BufFill::Black => {
            if spec.color().alpha() == AlphaMode::Opaque {
                fill_opaque_alpha(bytes, width, height, stride, spec);
            }
            SampleClaims::for_black_format(spec)
        }
        BufFill::SignalWhite => {
            fill_white_pixels(bytes, width, height, stride, spec);
            SampleClaims::for_signal_white_format(spec)
        }
    }
}

impl BufferPool {
    /// Check out a 64B-aligned single-slab [`PixelBuf`] directly from this pool.
    #[inline]
    pub fn checkout_pixel_buf(
        &self,
        width: u32,
        height: u32,
        align: RowAlign,
        format: impl Into<PixelFormat>,
    ) -> Result<PixelBuf, At<BufferError>> {
        PixelBuf::new_pooled(self, width, height, align, format)
    }

    /// Check out a horizontally banded [`PixelBuf`] backed by slabs from this pool.
    #[inline]
    pub fn checkout_banded(
        &self,
        width: u32,
        height: u32,
        align: RowAlign,
        format: impl Into<PixelFormat>,
        sizing: BandSizing,
    ) -> Result<PixelBuf, At<BufferError>> {
        PixelBuf::new_pooled_banded(self, width, height, align, format, sizing)
    }
}
