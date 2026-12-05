//! Plane convenience entry points on the physical Grid algebra.
use crate::grid::*;
use crate::pixel_ops::*;
use crate::{
    At, BufferError, ByteStorage, ByteStorageMut, CodePlane, CodePlaneError, CodePlaneMut,
    PixelRect, PixelStorage, PlaneFormat, SampleEncoding, SampleStride, StorageSample,
};
use alloc::vec::Vec;
use core::num::NonZeroU32;
pub type PlaneView<'a, L = PlaneFormat> = Grid<Slice<'a>, L>;
pub type PlaneViewMut<'a, L = PlaneFormat> = Grid<SliceMut<'a>, L>;
pub type PlaneBuf<L = PlaneFormat> = Grid<Owned, L>;
pub type BandedPlaneView<'a, L = PlaneFormat> = Grid<Banded<'a>, L>;
pub type BandedPlaneBuf<L = PlaneFormat> = Grid<BandedOwned, L>;
fn raw_owned_plane(
    storage: PixelStorage,
    offset: usize,
    width: NonZeroU32,
    height: NonZeroU32,
    stride: usize,
    spec: PlaneFormat,
) -> PlaneBuf {
    Grid {
        backing: Owned {
            slab: storage,
            byte_offset: offset,
            stride_bytes: stride,
        },
        width: width.get() as usize,
        height: height.get(),
        layout: spec,
    }
}

fn raw_plane_mut(
    data: &mut [u8],
    width: NonZeroU32,
    _height: NonZeroU32,
    stride: usize,
    spec: PlaneFormat,
) -> PlaneViewMut<'_> {
    Grid {
        backing: SliceMut {
            data,
            stride_bytes: stride,
        },
        width: width.get() as usize,
        height: (),
        layout: spec,
    }
}
impl Grid<Owned, PlaneFormat> {
    pub fn from_storage(
        storage: PixelStorage,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::from_storage_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }
    pub fn from_storage_with_byte_offset(
        storage: PixelStorage,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let slice = storage
            .as_bytes()
            .get(byte_offset..)
            .ok_or_else(|| err_at(BufferError::InsufficientData))?;
        let (w, h, _rb, _req) = validate_strided_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            format.bytes_per_element(),
            format.sample().min_alignment(),
        )?;
        Ok(raw_owned_plane(
            storage,
            byte_offset,
            w,
            h,
            stride_bytes,
            format,
        ))
    }
    #[inline]
    pub fn from_external<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }
    #[inline]
    pub fn from_external_with_byte_offset<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        let check = raw_external_plane_geometry(
            storage.as_bytes(),
            byte_offset,
            width,
            height,
            stride_bytes,
            format,
        );
        let (w, h) = match check {
            Ok(dims) => dims,
            Err(e) => return Err((e, storage)),
        };
        Ok(raw_owned_plane(
            PixelStorage::from_external(storage),
            byte_offset,
            w,
            h,
            stride_bytes,
            format,
        ))
    }
    #[inline]
    pub fn from_external_mut<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_mut_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }
    #[inline]
    pub fn from_external_mut_with_byte_offset<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        let check = raw_external_plane_geometry(
            storage.as_bytes(),
            byte_offset,
            width,
            height,
            stride_bytes,
            format,
        );
        let (w, h) = match check {
            Ok(dims) => dims,
            Err(e) => return Err((e, storage)),
        };
        Ok(raw_owned_plane(
            PixelStorage::from_external_mut(storage),
            byte_offset,
            w,
            h,
            stride_bytes,
            format,
        ))
    }
    pub fn byte_offset(&self) -> usize {
        self.backing.byte_offset
    }
    pub fn into_storage(self) -> PixelStorage {
        self.backing.slab
    }
    #[inline]
    pub fn into_external<S: 'static>(mut self) -> Result<S, Self> {
        match self.backing.slab.into_external::<S>() {
            Ok(owner) => Ok(owner),
            Err(storage) => {
                self.backing.slab = storage;
                Err(self)
            }
        }
    }
    #[inline]
    pub fn into_external_mut<S: 'static>(mut self) -> Result<S, Self> {
        match self.backing.slab.into_external_mut::<S>() {
            Ok(owner) => Ok(owner),
            Err(storage) => {
                self.backing.slab = storage;
                Err(self)
            }
        }
    }
    pub fn make_mut(&mut self) -> Result<(), At<BufferError>> {
        let size = self.size();
        let bpe = self.bytes_per_element();
        crate::grid::raw_make_owned_mut(&mut self.backing, size, bpe)
    }
    pub fn try_cow_view_mut(&mut self) -> Result<PlaneViewMut<'_>, At<BufferError>> {
        self.make_mut()?;
        let rb = self.row_bytes();
        let end = self.backing.byte_offset
            + required_bytes(self.height, self.backing.stride_bytes, rb).unwrap_or(0);
        let bytes = self.backing.slab.as_bytes_mut();
        Ok(raw_plane_mut(
            &mut bytes[self.backing.byte_offset..end],
            NonZeroU32::new(self.width as u32).expect("validated width"),
            NonZeroU32::new(self.height).expect("validated height"),
            self.backing.stride_bytes,
            self.layout,
        ))
    }
    pub fn format(&self) -> PlaneFormat {
        self.layout
    }
    pub fn stride_bytes(&self) -> usize {
        self.backing.stride_bytes
    }
    pub fn storage(&self) -> &PixelStorage {
        &self.backing.slab
    }
    pub fn as_view_mut(&mut self) -> PlaneViewMut<'_> {
        self.try_cow_view_mut()
            .expect("copy-on-write promotion of external PlaneBuf failed")
    }
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        let h = self.height;
        assert!(y < h, "plane row {y} out of bounds ({h})");
        self.make_mut()
            .expect("copy-on-write promotion of external PlaneBuf failed");
        let rb = self.row_bytes();
        let start = self.backing.byte_offset + (y as usize) * self.backing.stride_bytes;
        &mut self.backing.slab.as_bytes_mut()[start..start + rb]
    }
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: Vec<S>,
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let tight_samples = (width as usize)
            .checked_mul(usize::from(format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_samples_strided(samples, width, height, SampleStride(tight_samples), format)
    }
    #[inline]
    pub fn from_samples_strided<S: StorageSample>(
        samples: Vec<S>,
        width: u32,
        height: u32,
        stride: SampleStride,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .samples()
            .checked_mul(core::mem::size_of::<S>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let storage = PixelStorage::adopt_vec(samples, format.sample().min_alignment())
            .map_err(|_| err_at(BufferError::IncompatibleLayout))?;
        Self::from_storage(storage, width, height, stride_bytes, format)
    }
    pub fn crop_view(&self, rect: PixelRect) -> Result<PlaneView<'_>, At<BufferError>> {
        self.as_view().crop(rect)
    }
    pub fn crop_view_mut(&mut self, rect: PixelRect) -> Result<PlaneViewMut<'_>, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        if rect
            .x
            .checked_add(rect.width)
            .is_none_or(|e| e > self.width as u32)
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|e| e > self.height)
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        self.try_cow_view_mut()?.into_crop(rect)
    }
    #[inline]
    pub fn row_as_mut<S: StorageSample>(&mut self, y: u32) -> Result<&mut [S], At<BufferError>> {
        if y >= self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        if self.layout.sample() != S::SAMPLE_TYPE || self.layout.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        bytemuck::try_cast_slice_mut(self.row_mut(y)).map_err(|e| match e {
            bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned => {
                err_at(BufferError::AlignmentViolation)
            }
            _ => err_at(BufferError::IncompatibleLayout),
        })
    }
    pub fn code_u32(&self, x: u32, y: u32, component: usize) -> Option<u32> {
        self.as_view().code_u32(x, y, component)
    }
}
impl<'a> Grid<Slice<'a>, PlaneFormat> {
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: &'a [S],
        width: u32,
        height: u32,
        stride_samples: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::from_samples_strided(samples, width, height, SampleStride(stride_samples), format)
    }
    #[inline]
    pub fn from_samples_strided<S: StorageSample>(
        samples: &'a [S],
        width: u32,
        height: u32,
        stride: SampleStride,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .samples()
            .checked_mul(core::mem::size_of::<S>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(
            bytemuck::cast_slice(samples),
            width,
            height,
            stride_bytes,
            format,
        )
    }
    pub fn format(&self) -> PlaneFormat {
        self.layout
    }
    pub fn stride_bytes(&self) -> usize {
        self.backing.stride_bytes
    }
    pub fn data(&self) -> &'a [u8] {
        self.backing.data
    }
    pub fn code_u32(&self, x: u32, y: u32, component: usize) -> Option<u32> {
        if x >= self.width as u32
            || y >= self.height()
            || component >= self.layout.components() as usize
        {
            return None;
        }
        let row = self.row(y);
        let elem = self.layout.bytes_per_element();
        let base = (x as usize) * elem;
        let word = if self.layout.packing().is_packed_word() {
            read_sample_u32(self.layout.sample(), &row[base..])
        } else {
            let sz = self.layout.sample().byte_size();
            read_sample_u32(self.layout.sample(), &row[base + component * sz..])
        };
        Some(
            self.layout
                .packing()
                .extract_code(self.layout.sample(), component, word),
        )
    }
    pub fn as_code_plane(self, component: usize) -> Result<CodePlane<'a>, CodePlaneError> {
        let enc = self
            .layout
            .sample_encoding()
            .ok_or(CodePlaneError::StorageMismatch)?;
        CodePlane::from_plane_view(self, component, enc)
    }
    pub fn as_code_plane_with(
        self,
        component: usize,
        encoding: SampleEncoding,
    ) -> Result<CodePlane<'a>, CodePlaneError> {
        CodePlane::from_plane_view(self, component, encoding)
    }
}
impl<'a> Grid<SliceMut<'a>, PlaneFormat> {
    /// Borrow typed storage words with an explicit stride measured in samples.
    #[inline]
    pub fn from_samples_mut<S: StorageSample>(
        samples: &'a mut [S],
        width: u32,
        height: u32,
        stride_samples: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::from_samples_strided(samples, width, height, SampleStride(stride_samples), format)
    }
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: &'a mut [S],
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let tight_samples = (width as usize)
            .checked_mul(usize::from(format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_samples_strided(samples, width, height, SampleStride(tight_samples), format)
    }
    #[inline]
    pub fn from_samples_strided<S: StorageSample>(
        samples: &'a mut [S],
        width: u32,
        height: u32,
        stride: SampleStride,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .samples()
            .checked_mul(core::mem::size_of::<S>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(
            bytemuck::cast_slice_mut(samples),
            width,
            height,
            stride_bytes,
            format,
        )
    }
    pub fn format(&self) -> PlaneFormat {
        self.layout
    }
    pub fn stride_bytes(&self) -> usize {
        self.backing.stride_bytes
    }
    pub fn data(&self) -> &[u8] {
        self.backing.data
    }
    pub fn data_mut(&mut self) -> &mut [u8] {
        self.backing.data
    }
    pub fn into_data_mut(self) -> &'a mut [u8] {
        self.backing.data
    }
    #[inline]
    pub fn row_as_mut<S: StorageSample>(&mut self, y: u32) -> Result<&mut [S], At<BufferError>> {
        if y >= self.height() {
            return Err(err_at(BufferError::OutOfBounds));
        }
        if self.layout.sample() != S::SAMPLE_TYPE || self.layout.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        bytemuck::try_cast_slice_mut(self.row_mut(y)).map_err(|e| match e {
            bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned => {
                err_at(BufferError::AlignmentViolation)
            }
            _ => err_at(BufferError::IncompatibleLayout),
        })
    }
    pub fn into_code_plane_mut(self, component: usize) -> Result<CodePlaneMut<'a>, CodePlaneError> {
        let enc = self
            .layout
            .sample_encoding()
            .ok_or(CodePlaneError::StorageMismatch)?;
        CodePlaneMut::from_plane_view_mut(self, component, enc)
    }
    pub fn into_code_plane_mut_with(
        self,
        component: usize,
        encoding: SampleEncoding,
    ) -> Result<CodePlaneMut<'a>, CodePlaneError> {
        CodePlaneMut::from_plane_view_mut(self, component, encoding)
    }
}

#[inline(never)]
fn raw_external_plane_geometry(
    data: &[u8],
    offset: usize,
    w: u32,
    h: u32,
    stride: usize,
    f: PlaneFormat,
) -> Result<(NonZeroU32, NonZeroU32), At<BufferError>> {
    let data = data
        .get(offset..)
        .ok_or_else(|| err_at(BufferError::InsufficientData))?;
    let (w, h, _, _) = validate_strided_geometry(
        data.len(),
        data.as_ptr(),
        w,
        h,
        stride,
        f.bytes_per_element(),
        f.sample().min_alignment(),
    )?;
    Ok((w, h))
}
