//! Zero-copy ecosystem interchange (`rgb-08`/`rgb`, `imgref-1`/`imgref`, and `image-025`).
//!
//! Every ownership move checks exact `bytemuck` allocation/deallocation
//! alignment and capacity rules so zero-copy handoffs are guaranteed sound under
//! `#![forbid(unsafe_code)]`.
//!
//! # Versioned Feature Stability
//!
//! - The unversioned `rgb` and `imgref` feature aliases and concrete-returning `as_imgref`,
//!   `try_as_imgref`, `into_imgvec`, and `into_imgref_mut` methods are **permanently** bound to
//!   `rgb 0.8` (`rgb-08`) and `imgref 1.x` (`imgref-1`) across the 0.6.x series so Cargo feature
//!   unification never silently shifts return types.
//! - Future major releases (`image-026`, `rgb-1`, `imgref-2`) will be added behind versioned
//!   feature flags and versioned helpers/modules. (Note: if `rgb 0.8.x` later adopts the semver
//!   trick to re-export `rgb 1.0` types, `rgb-1` must guard against duplicate trait impls.)

#[cfg(any(feature = "imgref-1", feature = "image-025"))]
use alloc::vec::Vec;
#[cfg(any(feature = "imgref-1", feature = "image-025"))]
use whereat::At;

#[cfg(feature = "image-025")]
use crate::cicp::Cicp;
#[cfg(feature = "imgref-1")]
use crate::color::PixelFormat as ImgrefImageSpec;
#[cfg(feature = "image-025")]
use crate::color::{AlphaMode, ColorSpace, PixelFormat, Primaries, SignalRange, Transfer};
#[cfg(feature = "image-025")]
use crate::layout::{ChannelOrder, InteropTarget, SampleLayout, SampleType};
#[cfg(feature = "image-025")]
use crate::orientation::Orientation;
#[cfg(any(feature = "imgref-1", feature = "image-025"))]
use crate::pixel_ops::err_at;
#[cfg(any(feature = "imgref-1", feature = "image-025"))]
use crate::storage::StorageSample;
#[cfg(any(feature = "imgref-1", feature = "image-025"))]
use crate::{BufferError, PixelBuf, PixelView, PixelViewMut};

#[cfg(any(feature = "imgref-1", feature = "image-025"))]
mod sealed {
    pub trait Sealed {}
}

/// Sealed trait for zero-copy `imgref::ImgRef<'a, T>` inputs across enabled `imgref-*` versions.
#[cfg(feature = "imgref-1")]
pub trait ImgRefInput<'a>: sealed::Sealed {
    /// Element type stored in the 2D slice.
    type Elem: bytemuck::Pod;

    #[doc(hidden)]
    fn into_parts(self) -> (&'a [Self::Elem], usize, usize, usize);
}

/// Sealed trait for zero-copy mutable `imgref::ImgRefMut<'a, T>` inputs across enabled `imgref-*` versions.
#[cfg(feature = "imgref-1")]
pub trait ImgRefMutInput<'a>: sealed::Sealed {
    /// Element type stored in the 2D mutable slice.
    type Elem: bytemuck::Pod;

    #[doc(hidden)]
    fn into_parts_mut(self) -> (&'a mut [Self::Elem], usize, usize, usize);
}

/// Sealed trait for zero-copy owned `imgref::ImgVec<T>` inputs across enabled `imgref-*` versions.
#[cfg(feature = "imgref-1")]
pub trait ImgVecInput: sealed::Sealed {
    /// Element type stored in the owned 2D buffer.
    type Elem: bytemuck::Pod;

    #[doc(hidden)]
    fn into_contiguous_parts(self) -> (Vec<Self::Elem>, usize, usize, usize);
}

#[cfg(feature = "imgref-1")]
macro_rules! impl_imgref_crate_interop {
    ($imgref:ident) => {
        const _: () = {
            impl<T: bytemuck::Pod> sealed::Sealed for $imgref::ImgRef<'_, T> {}
            impl<'a, T: bytemuck::Pod> ImgRefInput<'a> for $imgref::ImgRef<'a, T> {
                type Elem = T;

                #[inline]
                fn into_parts(self) -> (&'a [T], usize, usize, usize) {
                    (self.buf(), self.width(), self.height(), self.stride())
                }
            }

            impl<T: bytemuck::Pod> sealed::Sealed for $imgref::ImgRefMut<'_, T> {}
            impl<'a, T: bytemuck::Pod> ImgRefMutInput<'a> for $imgref::ImgRefMut<'a, T> {
                type Elem = T;

                #[inline]
                fn into_parts_mut(self) -> (&'a mut [T], usize, usize, usize) {
                    let w = self.width();
                    let h = self.height();
                    let stride = self.stride();
                    (self.into_buf(), w, h, stride)
                }
            }

            impl<T: bytemuck::Pod> sealed::Sealed for $imgref::ImgVec<T> {}
            impl<T: bytemuck::Pod> ImgVecInput for $imgref::ImgVec<T> {
                type Elem = T;

                #[inline]
                fn into_contiguous_parts(self) -> (Vec<T>, usize, usize, usize) {
                    let w = self.width();
                    let h = self.height();
                    let stride = self.stride();
                    let (buf, _, _) = self.into_contiguous_buf();
                    (buf, w, h, stride)
                }
            }

            impl<'a, T: bytemuck::Pod> TryFrom<$imgref::ImgRef<'a, T>>
                for crate::TypedGridView<'a, T>
            {
                type Error = At<BufferError>;

                #[inline]
                fn try_from(img: $imgref::ImgRef<'a, T>) -> Result<Self, At<BufferError>> {
                    Self::from_imgref(img)
                }
            }

            impl<'a, T: bytemuck::Pod> TryFrom<$imgref::ImgRefMut<'a, T>>
                for crate::TypedGridViewMut<'a, T>
            {
                type Error = At<BufferError>;

                #[inline]
                fn try_from(img: $imgref::ImgRefMut<'a, T>) -> Result<Self, At<BufferError>> {
                    Self::from_imgref_mut(img)
                }
            }
        };
    };
}

#[cfg(feature = "imgref-1")]
impl_imgref_crate_interop!(imgref_1);

#[cfg(feature = "imgref-1")]
impl<'a> PixelView<'a> {
    /// Borrow a typed `imgref::ImgRef<'a, P>` **zero-copy** with true `'a` lifetime.
    ///
    /// Uses a zero-allocation `&'static PixelFormat` for all standard built-in presets, and
    /// allocates an `Arc<PixelFormat>` only for custom/ICC color spaces.
    #[inline]
    pub fn from_imgref<I>(img: I, color: crate::ColorSpace) -> Result<Self, At<BufferError>>
    where
        I: ImgRefInput<'a>,
        I::Elem: crate::PixelElement,
    {
        let (buf, width, height, stride) = img.into_parts();
        let (w, h, stride, format) = raw_imgref_input(
            width,
            height,
            stride,
            core::mem::size_of::<I::Elem>(),
            <I::Elem as crate::PixelElement>::LAYOUT,
            color,
        )?;
        Self::new(bytemuck::cast_slice(buf), w, h, stride, format)
    }

    /// Borrow as a zero-copy `imgref::ImgRef<'a, P>` when single-slab, layout, alignment, and pixel-whole stride match.
    #[inline]
    pub fn as_imgref<P: crate::PixelElement>(
        &self,
    ) -> Result<imgref_1::ImgRef<'a, P>, At<BufferError>> {
        let Some((bytes, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let g = raw_imgref_geometry(
            self.width(),
            self.height(),
            stride,
            self.format().layout(),
            P::LAYOUT,
            core::mem::size_of::<P>(),
            false,
        )?;
        raw_borrow_imgref(bytes, g)
    }

    /// Borrow as a sample-strided zero-copy `imgref::ImgRef<'a, S>` where
    /// `img.width() == self.width() * channels` and `img.stride() == stride_bytes / size_of::<S>()`.
    #[inline]
    pub fn as_sample_imgref<S: StorageSample>(
        &self,
    ) -> Result<imgref_1::ImgRef<'a, S>, At<BufferError>> {
        let Some((bytes, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let g = raw_imgref_geometry(
            self.width(),
            self.height(),
            stride,
            self.format().layout(),
            crate::SampleLayout::new(S::SAMPLE_TYPE, self.format().layout().order()),
            core::mem::size_of::<S>(),
            true,
        )?;
        raw_borrow_imgref(bytes, g)
    }
}

#[cfg(feature = "imgref-1")]
impl<'a> PixelViewMut<'a> {
    /// Borrow a mutable typed `imgref::ImgRefMut<'a, P>` **zero-copy** with true `'a` lifetime.
    ///
    /// Uses a zero-allocation `&'static PixelFormat` for all standard built-in presets, and
    /// allocates an `Arc<PixelFormat>` only for custom/ICC color spaces.
    #[inline]
    pub fn from_imgref_mut<I>(img: I, color: crate::ColorSpace) -> Result<Self, At<BufferError>>
    where
        I: ImgRefMutInput<'a>,
        I::Elem: crate::PixelElement,
    {
        let (buf, width, height, stride) = img.into_parts_mut();
        let (w, h, stride, format) = raw_imgref_input(
            width,
            height,
            stride,
            core::mem::size_of::<I::Elem>(),
            <I::Elem as crate::PixelElement>::LAYOUT,
            color,
        )?;
        Self::new(bytemuck::cast_slice_mut(buf), w, h, stride, format)
    }

    /// Borrow as a mutable zero-copy `imgref::ImgRefMut<'_, P>`.
    #[inline]
    pub fn as_imgref_mut<P: crate::PixelElement>(
        &mut self,
    ) -> Result<imgref_1::ImgRefMut<'_, P>, At<BufferError>> {
        let width = self.width();
        let height = self.height();
        let layout = self.format().layout();
        let Some((bytes, stride)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let g = raw_imgref_geometry(
            width,
            height,
            stride,
            layout,
            P::LAYOUT,
            core::mem::size_of::<P>(),
            false,
        )?;
        raw_borrow_imgref_mut(bytes, g)
    }

    /// Consume this mutable view and convert into a zero-copy `imgref::ImgRefMut<'a, P>` retaining `'a`.
    #[inline]
    pub fn into_imgref_mut<P: crate::PixelElement>(
        self,
    ) -> Result<imgref_1::ImgRefMut<'a, P>, At<BufferError>> {
        let width = self.width();
        let height = self.height();
        let layout = self.format().layout();
        let Some((bytes, stride)) = self.into_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let g = raw_imgref_geometry(
            width,
            height,
            stride,
            layout,
            P::LAYOUT,
            core::mem::size_of::<P>(),
            false,
        )?;
        raw_borrow_imgref_mut(bytes, g)
    }

    /// Borrow as a mutable sample-strided zero-copy `imgref::ImgRefMut<'_, S>`.
    #[inline]
    pub fn as_sample_imgref_mut<S: StorageSample>(
        &mut self,
    ) -> Result<imgref_1::ImgRefMut<'_, S>, At<BufferError>> {
        let width = self.width();
        let height = self.height();
        let layout = self.format().layout();
        let Some((bytes, stride)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let g = raw_imgref_geometry(
            width,
            height,
            stride,
            layout,
            crate::SampleLayout::new(S::SAMPLE_TYPE, layout.order()),
            core::mem::size_of::<S>(),
            true,
        )?;
        raw_borrow_imgref_mut(bytes, g)
    }
}

#[cfg(feature = "imgref-1")]
impl PixelBuf {
    /// Adopt an `imgref::ImgVec<P>` **zero-copy** when tightly packed and alignment-compatible.
    #[inline]
    pub fn from_imgvec<I>(img: I, color: crate::ColorSpace) -> Result<Self, At<BufferError>>
    where
        I: ImgVecInput,
        I::Elem: crate::PixelElement,
    {
        let (buf, width, height, stride) = img.into_contiguous_parts();
        let (w, h, _, format) = raw_imgref_input(
            width,
            height,
            stride,
            core::mem::size_of::<I::Elem>(),
            <I::Elem as crate::PixelElement>::LAYOUT,
            color,
        )?;
        Self::from_pod_bytes(buf, w, h, format)
    }

    /// Move into an `imgref::ImgVec<P>` **strictly zero-copy** without copying or allocating.
    ///
    /// Returns `Err(self)` completely untouched if layout, contiguity, alignment, or allocation
    /// capacity prevent a zero-copy `Vec<P>` cast.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn into_imgvec_zero_copy<P: crate::PixelElement>(
        self,
    ) -> Result<imgref_1::ImgVec<P>, Self> {
        let bpp = core::mem::size_of::<P>();
        if bpp == 0 || bpp != P::LAYOUT.bytes_per_pixel() || self.format().layout() != P::LAYOUT {
            return Err(self);
        }
        let w = self.width() as usize;
        let h = self.height() as usize;
        match self.into_vec_zero_copy::<P>() {
            Ok(vec) => Ok(imgref_1::ImgVec::new(vec, w, h)),
            Err(buf) => Err(buf),
        }
    }

    /// Move into an `imgref::ImgVec<P>`, zero-copy when allocation alignment & capacity match.
    #[inline]
    pub fn into_imgvec<P: crate::PixelElement>(
        self,
    ) -> Result<imgref_1::ImgVec<P>, At<BufferError>> {
        let bpp = core::mem::size_of::<P>();
        if bpp == 0 || bpp != P::LAYOUT.bytes_per_pixel() || self.format().layout() != P::LAYOUT {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let w = self.width() as usize;
        let h = self.height() as usize;
        let vec: Vec<P> = self.into_vec()?;
        Ok(imgref_1::ImgVec::new(vec, w, h))
    }
}

/// Sealed trait for zero-copy [`image_025::DynamicImage`] (and future `image-*` versions)
/// interoperability with [`PixelView`], [`PixelViewMut`], and [`PixelBuf`].
#[cfg(feature = "image-025")]
pub trait DynamicImageInterop: sealed::Sealed + Sized {
    #[doc(hidden)]
    fn borrow_pixel_view(&self) -> Result<PixelView<'_>, At<BufferError>>;

    #[doc(hidden)]
    fn borrow_pixel_view_mut(&mut self) -> Result<PixelViewMut<'_>, At<BufferError>>;

    #[doc(hidden)]
    fn into_pixel_buf(self, color: Option<ColorSpace>) -> Result<PixelBuf, At<BufferError>>;

    #[doc(hidden)]
    fn from_pixel_buf(buf: PixelBuf) -> Result<Self, At<BufferError>>;
}

/// Sealed trait for `image::Pixel` types supported by [`PixelBuf::into_image_buffer`] across
/// enabled `image-*` crate versions.
#[cfg(feature = "image-025")]
pub trait ImageBufferPixel: sealed::Sealed + Sized + 'static {
    /// Sample scalar type (`u8`, `u16`, or `f32`).
    type Subpixel: StorageSample;
    /// Owned `ImageBuffer<Self, Vec<Self::Subpixel>>` for this pixel's `image` crate version.
    type OwnedBuffer;

    #[doc(hidden)]
    fn into_owned_image_buffer(buf: PixelBuf) -> Result<Self::OwnedBuffer, At<BufferError>>;
}

/// Sealed trait for read-only borrowing of `image::ImageBuffer<P, C>` via
/// [`PixelView::from_image_buffer`].
#[cfg(feature = "image-025")]
pub trait ImageBufferRef: sealed::Sealed {
    #[doc(hidden)]
    fn borrow_pixel_view(&self) -> Result<PixelView<'_>, At<BufferError>>;
}

/// Sealed trait for mutable borrowing of `image::ImageBuffer<P, C>` via
/// [`PixelViewMut::from_image_buffer_mut`].
#[cfg(feature = "image-025")]
pub trait ImageBufferMut: ImageBufferRef {
    #[doc(hidden)]
    fn borrow_pixel_view_mut(&mut self) -> Result<PixelViewMut<'_>, At<BufferError>>;
}

/// Sealed trait for zero-copy ownership transfer from `image::ImageBuffer<P, Vec<P::Subpixel>>`
/// via [`PixelBuf::from_image_buffer`] and [`PixelBuf::from_image_buffer_with_color`].
#[cfg(feature = "image-025")]
pub trait ImageBufferOwned: sealed::Sealed + Sized {
    #[doc(hidden)]
    fn into_pixel_buf(self, color: Option<ColorSpace>) -> Result<PixelBuf, At<BufferError>>;
}

/// Sealed marker trait for `image::RgbImage` (`ImageBuffer<Rgb<u8>, Vec<u8>>`) accepted by
/// [`PixelBuf::from_rgb8_image`] and [`PixelBuf::from_rgb8_image_with_color`].
#[cfg(feature = "image-025")]
pub trait Rgb8ImageOwned: ImageBufferOwned {}

/// Sealed marker trait for `image::RgbaImage` (`ImageBuffer<Rgba<u8>, Vec<u8>>`) accepted by
/// [`PixelBuf::from_rgba8_image`] and [`PixelBuf::from_rgba8_image_with_color`].
#[cfg(feature = "image-025")]
pub trait Rgba8ImageOwned: ImageBufferOwned {}

#[cfg(feature = "image-025")]
impl<'a> PixelView<'a> {
    /// Borrow any `image::ImageBuffer<P, C>` **zero-copy** for all 10 standard formats
    /// (`Luma`, `LumaA`, `Rgb`, `Rgba` × `u8`/`u16`/`f32`), reading its declared CICP color space.
    ///
    /// Uses a zero-allocation `&'static PixelFormat` for all standard sRGB / linear formats, and
    /// allocates an `Arc<PixelFormat>` only for non-preset CICP color spaces.
    #[inline]
    pub fn from_image_buffer<B: ImageBufferRef>(img: &'a B) -> Result<Self, At<BufferError>> {
        B::borrow_pixel_view(img)
    }

    /// Borrow an `image::DynamicImage` **zero-copy** for all 10 standard variants.
    #[inline]
    pub fn from_dynamic_image<D: DynamicImageInterop>(img: &'a D) -> Result<Self, At<BufferError>> {
        D::borrow_pixel_view(img)
    }
}

#[cfg(feature = "image-025")]
impl<'a> PixelViewMut<'a> {
    /// Mutably borrow any `image::ImageBuffer<P, C>` **zero-copy** for all 10 standard formats.
    ///
    /// Uses a zero-allocation `&'static PixelFormat` for all standard sRGB / linear formats, and
    /// allocates an `Arc<PixelFormat>` only for non-preset CICP color spaces.
    #[inline]
    pub fn from_image_buffer_mut<B: ImageBufferMut>(
        img: &'a mut B,
    ) -> Result<Self, At<BufferError>> {
        B::borrow_pixel_view_mut(img)
    }

    /// Mutably borrow an `image::DynamicImage` **zero-copy** for all 10 standard variants.
    #[inline]
    pub fn from_dynamic_image_mut<D: DynamicImageInterop>(
        img: &'a mut D,
    ) -> Result<Self, At<BufferError>> {
        D::borrow_pixel_view_mut(img)
    }
}

#[cfg(feature = "image-025")]
impl PixelBuf {
    /// Move into an `image::ImageBuffer<P, Vec<P::Subpixel>>` zero-copy when layout and color match,
    /// propagating CICP color-space metadata onto the resulting `ImageBuffer`.
    ///
    /// When `self.format().color.alpha() == AlphaMode::Opaque` and attached claims do not already assert
    /// `all_opaque`, canonicalizes the stored alpha channel to full opacity so `image`'s straight-alpha
    /// `Rgba`/`LumaA` buffer never receives non-opaque alpha samples.
    #[inline]
    pub fn into_image_buffer<P: ImageBufferPixel>(self) -> Result<P::OwnedBuffer, At<BufferError>> {
        P::into_owned_image_buffer(self)
    }

    /// Adopt any `image::ImageBuffer<P, Vec<P::Subpixel>>` **zero-copy** across all 10 standard
    /// formats (`Luma`, `LumaA`, `Rgb`, `Rgba` × `u8`/`u16`/`f32`), preserving its declared
    /// `image::metadata::Cicp` color space.
    #[inline]
    pub fn from_image_buffer<B: ImageBufferOwned>(img: B) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(None)
    }

    /// Adopt any `image::ImageBuffer<P, Vec<P::Subpixel>>` **zero-copy** with an explicit
    /// `color`, rejecting contradictory non-default CICP declarations.
    #[inline]
    pub fn from_image_buffer_with_color<B: ImageBufferOwned>(
        img: B,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(Some(color))
    }

    /// Adopt an `image::DynamicImage` **zero-copy** across all 10 standard variants, reading
    /// its declared `image::metadata::Cicp` color space.
    ///
    /// Note: `image` 0.25 defaults `DynamicImage::color_space()` to `Cicp::SRGB` even for
    /// `ImageRgb32F`/`ImageRgba32F`. Use [`from_dynamic_image_with_color`](Self::from_dynamic_image_with_color)
    /// when adopting untagged linear float `DynamicImage` buffers whose CICP was left default.
    #[inline]
    pub fn from_dynamic_image<D: DynamicImageInterop>(img: D) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(None)
    }

    /// Adopt an `image::DynamicImage` **zero-copy** across all 10 standard variants with an
    /// explicit `color` (e.g. `ColorSpace::LINEAR_SRGB` for `ImageRgb32F`), rejecting
    /// contradictory non-default CICP declarations.
    #[inline]
    pub fn from_dynamic_image_with_color<D: DynamicImageInterop>(
        img: D,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(Some(color))
    }

    /// Adopt an `image::RgbImage` zero-copy, reading its declared `image::metadata::Cicp` color space.
    #[inline]
    pub fn from_rgb8_image<B: Rgb8ImageOwned>(img: B) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(None)
    }

    /// Adopt an `image::RgbaImage` zero-copy, reading its declared `image::metadata::Cicp` color space.
    #[inline]
    pub fn from_rgba8_image<B: Rgba8ImageOwned>(img: B) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(None)
    }

    /// Adopt an `image::ImageBuffer<image::Rgb<u8>, Vec<u8>>` zero-copy with explicit `color`.
    ///
    /// Rejects contradictory color spaces when `img` declares a non-default CICP space
    /// that disagrees with `color` (use [`from_rgb8_image`](Self::from_rgb8_image) to
    /// preserve `img`'s own declared CICP automatically).
    #[inline]
    pub fn from_rgb8_image_with_color<B: Rgb8ImageOwned>(
        img: B,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(Some(color))
    }

    /// Adopt an `image::ImageBuffer<image::Rgba<u8>, Vec<u8>>` zero-copy with explicit `color`.
    ///
    /// Rejects contradictory color spaces when `img` declares a non-default CICP space
    /// that disagrees with `color` (use [`from_rgba8_image`](Self::from_rgba8_image) to
    /// preserve `img`'s own declared CICP automatically).
    #[inline]
    pub fn from_rgba8_image_with_color<B: Rgba8ImageOwned>(
        img: B,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        img.into_pixel_buf(Some(color))
    }

    /// Move into an `image::DynamicImage` zero-copy when [`InteropTarget::DynamicImage`] is satisfied.
    ///
    /// Generic over [`DynamicImageInterop`] so multiple `image-*` crate versions can coexist under
    /// Cargo feature unification; annotate the target type (or use `DynamicImage::try_from(buf)`)
    /// when the return type is otherwise unconstrained.
    #[inline]
    pub fn into_dynamic_image<D: DynamicImageInterop>(self) -> Result<D, At<BufferError>> {
        D::from_pixel_buf(self)
    }

    /// Helper: construct an sRGB [`ColorSpace`] matching `image` 0.25's default `Cicp::SRGB`
    /// convention for standard grayscale and RGB/BGR channel orders.
    ///
    /// Returns `Some(...)` for `Gray`, `GrayAlpha`, `Rgb`, `Bgr`, `Rgba`, `Bgra`, `Rgbx`, and
    /// `Bgrx` (mapping `Rgb`/`Bgr` to `AlphaMode::None`, `Rgbx`/`Bgrx` to `AlphaMode::Undefined`,
    /// and `Rgba`/`Bgra`/`GrayAlpha` to `AlphaMode::Straight`), and `None` for non-sRGB orders
    /// (`Cmyk`, `Generic`).
    ///
    /// Note: [`from_image_buffer`](Self::from_image_buffer) and [`from_dynamic_image`](Self::from_dynamic_image)
    /// read each buffer's declared `image::metadata::Cicp` rather than calling this helper.
    /// When adopting `DynamicImage::ImageRgb32F` / `ImageRgba32F` that carries `image`'s default
    /// `Cicp::SRGB` rather than an explicit linear CICP tag, call
    /// [`from_dynamic_image_with_color`](Self::from_dynamic_image_with_color) with
    /// [`ColorSpace::LINEAR_SRGB`] (or [`ColorSpace::LINEAR_SRGB_ALPHA`]) so linear float data is
    /// not mislabeled as sRGB-encoded.
    #[must_use]
    #[doc(alias = "image_srgb_default_color")]
    pub const fn try_image_srgb_default_color(order: ChannelOrder) -> Option<ColorSpace> {
        match order {
            ChannelOrder::Gray => Some(ColorSpace::GRAY_SRGB),
            ChannelOrder::GrayAlpha => Some(ColorSpace::Gray {
                transfer: Transfer::Srgb,
                range: SignalRange::Full,
                alpha: AlphaMode::Straight,
                diffuse_white: None,
            }),
            ChannelOrder::Rgb | ChannelOrder::Bgr => Some(ColorSpace::Rgb {
                primaries: Primaries::Bt709,
                transfer: Transfer::Srgb,
                range: SignalRange::Full,
                alpha: AlphaMode::None,
                diffuse_white: None,
            }),
            ChannelOrder::Rgba | ChannelOrder::Bgra => Some(ColorSpace::SRGB_ALPHA),
            ChannelOrder::Rgbx | ChannelOrder::Bgrx => Some(ColorSpace::Rgb {
                primaries: Primaries::Bt709,
                transfer: Transfer::Srgb,
                range: SignalRange::Full,
                alpha: AlphaMode::Undefined,
                diffuse_white: None,
            }),
            ChannelOrder::Cmyk | ChannelOrder::Generic(_) => None,
            _ => None,
        }
    }
}

#[cfg(feature = "image-025")]
macro_rules! impl_image_crate_interop {
    ($img:ident) => {
        const _: () = {
            impl From<$img::metadata::Orientation> for Orientation {
                fn from(o: $img::metadata::Orientation) -> Self {
                    use $img::metadata::Orientation as ImgO;
                    match o {
                        ImgO::NoTransforms => Self::Identity,
                        ImgO::FlipHorizontal => Self::FlipH,
                        ImgO::Rotate180 => Self::Rotate180,
                        ImgO::FlipVertical => Self::FlipV,
                        ImgO::Rotate90FlipH => Self::Transpose,
                        ImgO::Rotate90 => Self::Rotate90,
                        ImgO::Rotate270FlipH => Self::Transverse,
                        ImgO::Rotate270 => Self::Rotate270,
                    }
                }
            }

            impl From<Orientation> for $img::metadata::Orientation {
                fn from(o: Orientation) -> Self {
                    match o {
                        Orientation::Identity => Self::NoTransforms,
                        Orientation::FlipH => Self::FlipHorizontal,
                        Orientation::Rotate180 => Self::Rotate180,
                        Orientation::FlipV => Self::FlipVertical,
                        Orientation::Transpose => Self::Rotate90FlipH,
                        Orientation::Rotate90 => Self::Rotate90,
                        Orientation::Transverse => Self::Rotate270FlipH,
                        Orientation::Rotate270 => Self::Rotate270,
                    }
                }
            }

            impl From<$img::metadata::Cicp> for Cicp {
                fn from(c: $img::metadata::Cicp) -> Self {
                    use $img::metadata::{
                        CicpColorPrimaries as ImgP, CicpMatrixCoefficients as ImgM,
                        CicpTransferCharacteristics as ImgT, CicpVideoFullRangeFlag as ImgR,
                    };
                    let primaries = match c.primaries {
                        ImgP::SRgb => 1,
                        ImgP::Unspecified => 2,
                        ImgP::RgbM => 4,
                        ImgP::RgbB => 5,
                        ImgP::Bt601 => 6,
                        ImgP::Rgb240m => 7,
                        ImgP::GenericFilm => 8,
                        ImgP::Rgb2020 => 9,
                        ImgP::Xyz => 10,
                        ImgP::SmpteRp431 => 11,
                        ImgP::SmpteRp432 => 12,
                        ImgP::Industry22 => 22,
                        _ => 2,
                    };
                    let transfer = match c.transfer {
                        ImgT::Bt709 => 1,
                        ImgT::Unspecified => 2,
                        ImgT::Bt470M => 4,
                        ImgT::Bt470BG => 5,
                        ImgT::Bt601 => 6,
                        ImgT::Smpte240m => 7,
                        ImgT::Linear => 8,
                        ImgT::Log100 => 9,
                        ImgT::LogSqrt => 10,
                        ImgT::Iec61966_2_4 => 11,
                        ImgT::Bt1361 => 12,
                        ImgT::SRgb => 13,
                        ImgT::Bt2020_10bit => 14,
                        ImgT::Bt2020_12bit => 15,
                        ImgT::Smpte2084 => 16,
                        ImgT::Smpte428 => 17,
                        ImgT::Bt2100Hlg => 18,
                        _ => 2,
                    };
                    let matrix = match c.matrix {
                        ImgM::Identity => 0,
                        ImgM::Bt709 => 1,
                        ImgM::Unspecified => 2,
                        ImgM::UsFCC => 4,
                        ImgM::Bt470BG => 5,
                        ImgM::Smpte170m => 6,
                        ImgM::Smpte240m => 7,
                        ImgM::YCgCo => 8,
                        ImgM::Bt2020NonConstant => 9,
                        ImgM::Bt2020Constant => 10,
                        ImgM::Smpte2085 => 11,
                        ImgM::ChromaticityDerivedNonConstant => 12,
                        ImgM::ChromaticityDerivedConstant => 13,
                        ImgM::Bt2100 => 14,
                        ImgM::IptPqC2 => 15,
                        ImgM::YCgCoRe => 16,
                        ImgM::YCgCoRo => 17,
                        _ => 2,
                    };
                    Self::new(
                        primaries,
                        transfer,
                        matrix,
                        matches!(c.full_range, ImgR::FullRange),
                    )
                }
            }

            impl TryFrom<Cicp> for $img::metadata::Cicp {
                type Error = BufferError;

                fn try_from(c: Cicp) -> Result<Self, BufferError> {
                    use $img::metadata::{
                        CicpColorPrimaries as ImgP, CicpMatrixCoefficients as ImgM,
                        CicpTransferCharacteristics as ImgT, CicpVideoFullRangeFlag as ImgR,
                    };
                    let primaries = match c.color_primaries {
                        1 => ImgP::SRgb,
                        2 => ImgP::Unspecified,
                        4 => ImgP::RgbM,
                        5 => ImgP::RgbB,
                        6 => ImgP::Bt601,
                        7 => ImgP::Rgb240m,
                        8 => ImgP::GenericFilm,
                        9 => ImgP::Rgb2020,
                        10 => ImgP::Xyz,
                        11 => ImgP::SmpteRp431,
                        12 => ImgP::SmpteRp432,
                        22 => ImgP::Industry22,
                        _ => return Err(BufferError::InteropUnsupported),
                    };
                    let transfer = match c.transfer_characteristics {
                        1 => ImgT::Bt709,
                        2 => ImgT::Unspecified,
                        4 => ImgT::Bt470M,
                        5 => ImgT::Bt470BG,
                        6 => ImgT::Bt601,
                        7 => ImgT::Smpte240m,
                        8 => ImgT::Linear,
                        9 => ImgT::Log100,
                        10 => ImgT::LogSqrt,
                        11 => ImgT::Iec61966_2_4,
                        12 => ImgT::Bt1361,
                        13 => ImgT::SRgb,
                        14 => ImgT::Bt2020_10bit,
                        15 => ImgT::Bt2020_12bit,
                        16 => ImgT::Smpte2084,
                        17 => ImgT::Smpte428,
                        18 => ImgT::Bt2100Hlg,
                        _ => return Err(BufferError::InteropUnsupported),
                    };
                    let matrix = match c.matrix_coefficients {
                        0 => ImgM::Identity,
                        1 => ImgM::Bt709,
                        2 => ImgM::Unspecified,
                        4 => ImgM::UsFCC,
                        5 => ImgM::Bt470BG,
                        6 => ImgM::Smpte170m,
                        7 => ImgM::Smpte240m,
                        8 => ImgM::YCgCo,
                        9 => ImgM::Bt2020NonConstant,
                        10 => ImgM::Bt2020Constant,
                        11 => ImgM::Smpte2085,
                        12 => ImgM::ChromaticityDerivedNonConstant,
                        13 => ImgM::ChromaticityDerivedConstant,
                        14 => ImgM::Bt2100,
                        15 => ImgM::IptPqC2,
                        16 => ImgM::YCgCoRe,
                        17 => ImgM::YCgCoRo,
                        _ => return Err(BufferError::InteropUnsupported),
                    };
                    let full_range = if c.full_range {
                        ImgR::FullRange
                    } else {
                        ImgR::NarrowRange
                    };
                    Ok(Self {
                        primaries,
                        transfer,
                        matrix,
                        full_range,
                    })
                }
            }

            fn image_color_type_layout(
                ct: $img::ExtendedColorType,
            ) -> Option<(ChannelOrder, AlphaMode, bool)> {
                match ct {
                    $img::ExtendedColorType::L8 | $img::ExtendedColorType::L16 => {
                        Some((ChannelOrder::Gray, AlphaMode::None, true))
                    }
                    $img::ExtendedColorType::La8 | $img::ExtendedColorType::La16 => {
                        Some((ChannelOrder::GrayAlpha, AlphaMode::Straight, true))
                    }
                    $img::ExtendedColorType::Rgb8
                    | $img::ExtendedColorType::Rgb16
                    | $img::ExtendedColorType::Rgb32F => {
                        Some((ChannelOrder::Rgb, AlphaMode::None, false))
                    }
                    $img::ExtendedColorType::Rgba8
                    | $img::ExtendedColorType::Rgba16
                    | $img::ExtendedColorType::Rgba32F => {
                        Some((ChannelOrder::Rgba, AlphaMode::Straight, false))
                    }
                    _ => None,
                }
            }

            fn color_space_to_image_cicp(cs: &ColorSpace) -> Option<$img::metadata::Cicp> {
                use $img::metadata::{
                    Cicp as ImgCicp, CicpColorPrimaries as ImgP, CicpMatrixCoefficients as ImgM,
                    CicpTransferCharacteristics as ImgT, CicpVideoFullRangeFlag as ImgR,
                };
                let map_primaries = |p: Primaries| match p {
                    Primaries::Bt709 => Some(ImgP::SRgb),
                    Primaries::DciP3 => Some(ImgP::SmpteRp431),
                    Primaries::DisplayP3 => Some(ImgP::SmpteRp432),
                    Primaries::Bt2020 => Some(ImgP::Rgb2020),
                    _ => None,
                };
                let map_transfer = |t: Transfer| match t {
                    Transfer::Srgb => Some(ImgT::SRgb),
                    Transfer::Linear => Some(ImgT::Linear),
                    Transfer::Bt709 => Some(ImgT::Bt709),
                    Transfer::Gamma22 => Some(ImgT::Bt470M),
                    Transfer::Pq => Some(ImgT::Smpte2084),
                    Transfer::DciCinema => Some(ImgT::Smpte428),
                    Transfer::Hlg(crate::HlgMode::Scene) => Some(ImgT::Bt2100Hlg),
                    _ => None,
                };
                match cs {
                    ColorSpace::Rgb {
                        primaries,
                        transfer,
                        range: SignalRange::Full,
                        diffuse_white: None,
                        ..
                    } => Some(ImgCicp {
                        primaries: map_primaries(*primaries)?,
                        transfer: map_transfer(*transfer)?,
                        matrix: ImgM::Identity,
                        full_range: ImgR::FullRange,
                    }),
                    ColorSpace::Gray {
                        transfer,
                        range: SignalRange::Full,
                        diffuse_white: None,
                        ..
                    } => Some(ImgCicp {
                        primaries: ImgP::SRgb,
                        transfer: map_transfer(*transfer)?,
                        matrix: ImgM::Identity,
                        full_range: ImgR::FullRange,
                    }),
                    _ => None,
                }
            }

            fn image_cicp_to_color_space(
                cicp: $img::metadata::Cicp,
                alpha: AlphaMode,
                is_gray: bool,
            ) -> Option<ColorSpace> {
                use $img::metadata::{
                    CicpColorPrimaries as ImgP, CicpMatrixCoefficients as ImgM,
                    CicpTransferCharacteristics as ImgT, CicpVideoFullRangeFlag as ImgR,
                };
                if cicp.matrix != ImgM::Identity || cicp.full_range != ImgR::FullRange {
                    return None;
                }
                let transfer = match cicp.transfer {
                    ImgT::SRgb => Transfer::Srgb,
                    ImgT::Linear => Transfer::Linear,
                    ImgT::Bt709 | ImgT::Bt601 | ImgT::Bt2020_10bit | ImgT::Bt2020_12bit => {
                        Transfer::Bt709
                    }
                    ImgT::Bt470M => Transfer::Gamma22,
                    ImgT::Smpte2084 => Transfer::Pq,
                    ImgT::Smpte428 => Transfer::DciCinema,
                    ImgT::Bt2100Hlg => Transfer::Hlg(crate::HlgMode::Scene),
                    _ => return None,
                };
                if is_gray {
                    return Some(ColorSpace::Gray {
                        transfer,
                        range: SignalRange::Full,
                        alpha,
                        diffuse_white: None,
                    });
                }
                let primaries = match cicp.primaries {
                    ImgP::SRgb => Primaries::Bt709,
                    ImgP::SmpteRp431 => Primaries::DciP3,
                    ImgP::SmpteRp432 => Primaries::DisplayP3,
                    ImgP::Rgb2020 => Primaries::Bt2020,
                    _ => return None,
                };
                Some(ColorSpace::Rgb {
                    primaries,
                    transfer,
                    range: SignalRange::Full,
                    alpha,
                    diffuse_white: None,
                })
            }

            #[inline(never)]
            fn raw_image_input(
                kind: $img::ExtendedColorType,
                sample: SampleType,
                declared: $img::metadata::Cicp,
                color: Option<ColorSpace>,
            ) -> Result<PixelFormat, At<BufferError>> {
                let (order, alpha, gray) = image_color_type_layout(kind)
                    .ok_or_else(|| err_at(BufferError::IncompatibleLayout))?;
                let color = match color {
                    Some(c) => {
                        if declared != $img::metadata::Cicp::SRGB
                            && color_space_to_image_cicp(&c) != Some(declared)
                        {
                            return Err(err_at(BufferError::InteropUnsupported));
                        }
                        c
                    }
                    None => image_cicp_to_color_space(declared, alpha, gray)
                        .ok_or_else(|| err_at(BufferError::InteropUnsupported))?,
                };
                PixelFormat::new(SampleLayout::new(sample, order), color)
                    .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))
            }

            struct RawImageOutput {
                width: u32,
                height: u32,
                format: PixelFormat,
                cicp: $img::metadata::Cicp,
                fill_opaque: bool,
            }

            #[inline(never)]
            fn raw_image_output(
                p: &PixelBuf,
                kind: $img::ExtendedColorType,
                sample: SampleType,
            ) -> Result<RawImageOutput, At<BufferError>> {
                if !p.format().supports_interop(InteropTarget::ImageBuffer) {
                    return Err(err_at(BufferError::InteropUnsupported));
                }
                let cicp = color_space_to_image_cicp(p.format().color())
                    .ok_or_else(|| err_at(BufferError::InteropUnsupported))?;
                let order = image_color_type_layout(kind)
                    .map(|v| v.0)
                    .ok_or_else(|| err_at(BufferError::IncompatibleLayout))?;
                if p.format().layout().order() != order || p.format().layout().sample() != sample {
                    return Err(err_at(BufferError::IncompatibleLayout));
                }
                Ok(RawImageOutput {
                    width: p.width(),
                    height: p.height(),
                    format: p.format().clone(),
                    cicp,
                    fill_opaque: p.format().color().alpha() == AlphaMode::Opaque
                        && !p.attached_claims().all_opaque,
                })
            }

            #[inline]
            fn raw_into_image_buffer<P>(
                buf: PixelBuf,
            ) -> Result<$img::ImageBuffer<P, Vec<P::Subpixel>>, At<BufferError>>
            where
                P: $img::Pixel + $img::PixelWithColorType + 'static,
                P::Subpixel: StorageSample,
            {
                let info = raw_image_output(&buf, P::COLOR_TYPE, P::Subpixel::SAMPLE_TYPE)?;
                let mut samples = buf.into_vec::<P::Subpixel>()?;
                raw_image_fill(
                    bytemuck::cast_slice_mut(&mut samples),
                    info.width,
                    info.height,
                    &info.format,
                    info.fill_opaque,
                );
                let mut image = $img::ImageBuffer::from_raw(info.width, info.height, samples)
                    .ok_or_else(|| err_at(BufferError::InsufficientData))?;
                image
                    .set_color_space(info.cicp)
                    .map_err(|_| err_at(BufferError::InteropUnsupported))?;
                Ok(image)
            }

            impl<P: $img::Pixel, C> sealed::Sealed for $img::ImageBuffer<P, C> {}

            impl<P, C> ImageBufferRef for $img::ImageBuffer<P, C>
            where
                P: $img::Pixel + $img::PixelWithColorType + 'static,
                P::Subpixel: StorageSample,
                C: core::ops::Deref<Target = [P::Subpixel]>,
            {
                #[inline]
                fn borrow_pixel_view(&self) -> Result<PixelView<'_>, At<BufferError>> {
                    let (w, h) = self.dimensions();
                    let format = raw_image_input(
                        P::COLOR_TYPE,
                        P::Subpixel::SAMPLE_TYPE,
                        self.color_space(),
                        None,
                    )?;
                    let stride = raw_row_bytes(w, format.layout().bytes_per_pixel())?;
                    PixelView::new(
                        bytemuck::cast_slice(self.as_raw().deref()),
                        w,
                        h,
                        stride,
                        format,
                    )
                }
            }

            impl<P, C> ImageBufferMut for $img::ImageBuffer<P, C>
            where
                P: $img::Pixel + $img::PixelWithColorType + 'static,
                P::Subpixel: StorageSample,
                C: core::ops::Deref<Target = [P::Subpixel]> + core::ops::DerefMut,
            {
                #[inline]
                fn borrow_pixel_view_mut(&mut self) -> Result<PixelViewMut<'_>, At<BufferError>> {
                    let (w, h) = self.dimensions();
                    let format = raw_image_input(
                        P::COLOR_TYPE,
                        P::Subpixel::SAMPLE_TYPE,
                        self.color_space(),
                        None,
                    )?;
                    let stride = raw_row_bytes(w, format.layout().bytes_per_pixel())?;
                    let samples: &mut [P::Subpixel] = self;
                    PixelViewMut::new(bytemuck::cast_slice_mut(samples), w, h, stride, format)
                }
            }

            impl<P> ImageBufferOwned for $img::ImageBuffer<P, Vec<P::Subpixel>>
            where
                P: $img::Pixel + $img::PixelWithColorType + 'static,
                P::Subpixel: StorageSample,
            {
                #[inline]
                fn into_pixel_buf(
                    self,
                    color: Option<ColorSpace>,
                ) -> Result<PixelBuf, At<BufferError>> {
                    let (w, h) = self.dimensions();
                    let format = raw_image_input(
                        P::COLOR_TYPE,
                        P::Subpixel::SAMPLE_TYPE,
                        self.color_space(),
                        color,
                    )?;
                    PixelBuf::from_samples(self.into_raw(), w, h, format)
                }
            }

            impl Rgb8ImageOwned for $img::RgbImage {}
            impl Rgba8ImageOwned for $img::RgbaImage {}

            macro_rules! impl_image_pixel_type {
                ($pix:ident) => {
                    impl<S> sealed::Sealed for $img::$pix<S>
                    where
                        S: StorageSample,
                        $img::$pix<S>:
                            $img::Pixel<Subpixel = S> + $img::PixelWithColorType + 'static,
                    {
                    }

                    impl<S> ImageBufferPixel for $img::$pix<S>
                    where
                        S: StorageSample,
                        $img::$pix<S>:
                            $img::Pixel<Subpixel = S> + $img::PixelWithColorType + 'static,
                    {
                        type Subpixel = S;
                        type OwnedBuffer = $img::ImageBuffer<$img::$pix<S>, Vec<S>>;

                        #[inline]
                        fn into_owned_image_buffer(
                            buf: PixelBuf,
                        ) -> Result<Self::OwnedBuffer, At<BufferError>> {
                            raw_into_image_buffer::<$img::$pix<S>>(buf)
                        }
                    }
                };
            }

            impl_image_pixel_type!(Luma);
            impl_image_pixel_type!(LumaA);
            impl_image_pixel_type!(Rgb);
            impl_image_pixel_type!(Rgba);

            impl sealed::Sealed for $img::DynamicImage {}

            impl DynamicImageInterop for $img::DynamicImage {
                fn borrow_pixel_view(&self) -> Result<PixelView<'_>, At<BufferError>> {
                    match self {
                        $img::DynamicImage::ImageLuma8(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageLumaA8(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageRgb8(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageRgba8(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageLuma16(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageLumaA16(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageRgb16(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageRgba16(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageRgb32F(b) => PixelView::from_image_buffer(b),
                        $img::DynamicImage::ImageRgba32F(b) => PixelView::from_image_buffer(b),
                        _ => Err(err_at(BufferError::InteropUnsupported)),
                    }
                }

                fn borrow_pixel_view_mut(&mut self) -> Result<PixelViewMut<'_>, At<BufferError>> {
                    match self {
                        $img::DynamicImage::ImageLuma8(b) => PixelViewMut::from_image_buffer_mut(b),
                        $img::DynamicImage::ImageLumaA8(b) => {
                            PixelViewMut::from_image_buffer_mut(b)
                        }
                        $img::DynamicImage::ImageRgb8(b) => PixelViewMut::from_image_buffer_mut(b),
                        $img::DynamicImage::ImageRgba8(b) => PixelViewMut::from_image_buffer_mut(b),
                        $img::DynamicImage::ImageLuma16(b) => {
                            PixelViewMut::from_image_buffer_mut(b)
                        }
                        $img::DynamicImage::ImageLumaA16(b) => {
                            PixelViewMut::from_image_buffer_mut(b)
                        }
                        $img::DynamicImage::ImageRgb16(b) => PixelViewMut::from_image_buffer_mut(b),
                        $img::DynamicImage::ImageRgba16(b) => {
                            PixelViewMut::from_image_buffer_mut(b)
                        }
                        $img::DynamicImage::ImageRgb32F(b) => {
                            PixelViewMut::from_image_buffer_mut(b)
                        }
                        $img::DynamicImage::ImageRgba32F(b) => {
                            PixelViewMut::from_image_buffer_mut(b)
                        }
                        _ => Err(err_at(BufferError::InteropUnsupported)),
                    }
                }

                fn into_pixel_buf(
                    self,
                    color: Option<ColorSpace>,
                ) -> Result<PixelBuf, At<BufferError>> {
                    match self {
                        $img::DynamicImage::ImageLuma8(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageLumaA8(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageRgb8(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageRgba8(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageLuma16(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageLumaA16(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageRgb16(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageRgba16(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageRgb32F(b) => b.into_pixel_buf(color),
                        $img::DynamicImage::ImageRgba32F(b) => b.into_pixel_buf(color),
                        _ => Err(err_at(BufferError::InteropUnsupported)),
                    }
                }

                fn from_pixel_buf(buf: PixelBuf) -> Result<Self, At<BufferError>> {
                    if !buf.format().supports_interop(InteropTarget::DynamicImage) {
                        return Err(err_at(BufferError::InteropUnsupported));
                    }
                    match (
                        buf.format().layout().sample(),
                        buf.format().layout().order(),
                    ) {
                        (SampleType::U8, ChannelOrder::Gray) => {
                            Ok($img::DynamicImage::ImageLuma8(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::U8, ChannelOrder::GrayAlpha) => {
                            Ok($img::DynamicImage::ImageLumaA8(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::U8, ChannelOrder::Rgb) => {
                            Ok($img::DynamicImage::ImageRgb8(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::U8, ChannelOrder::Rgba) => {
                            Ok($img::DynamicImage::ImageRgba8(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::U16, ChannelOrder::Gray) => {
                            Ok($img::DynamicImage::ImageLuma16(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::U16, ChannelOrder::GrayAlpha) => Ok(
                            $img::DynamicImage::ImageLumaA16(raw_into_image_buffer(buf)?),
                        ),
                        (SampleType::U16, ChannelOrder::Rgb) => {
                            Ok($img::DynamicImage::ImageRgb16(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::U16, ChannelOrder::Rgba) => {
                            Ok($img::DynamicImage::ImageRgba16(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::F32, ChannelOrder::Rgb) => {
                            Ok($img::DynamicImage::ImageRgb32F(raw_into_image_buffer(buf)?))
                        }
                        (SampleType::F32, ChannelOrder::Rgba) => Ok(
                            $img::DynamicImage::ImageRgba32F(raw_into_image_buffer(buf)?),
                        ),
                        _ => Err(err_at(BufferError::InteropUnsupported)),
                    }
                }
            }

            impl TryFrom<$img::DynamicImage> for PixelBuf {
                type Error = At<BufferError>;

                #[inline]
                fn try_from(img: $img::DynamicImage) -> Result<Self, At<BufferError>> {
                    Self::from_dynamic_image(img)
                }
            }

            impl TryFrom<PixelBuf> for $img::DynamicImage {
                type Error = At<BufferError>;

                #[inline]
                fn try_from(buf: PixelBuf) -> Result<Self, At<BufferError>> {
                    buf.into_dynamic_image()
                }
            }
        };
    };
}

#[cfg(feature = "image-025")]
impl_image_crate_interop!(image_025);

#[cfg(any(feature = "imgref-1", feature = "image-025"))]
#[inline]
fn raw_row_bytes(width: u32, bpp: usize) -> Result<usize, At<BufferError>> {
    (width as usize)
        .checked_mul(bpp)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))
}

#[cfg(feature = "imgref-1")]
struct RawImgrefGeometry {
    width: usize,
    height: usize,
    stride: usize,
    bytes: usize,
}
#[cfg(feature = "imgref-1")]
#[inline(never)]
fn raw_imgref_input(
    w: usize,
    h: usize,
    stride: usize,
    element: usize,
    layout: crate::SampleLayout,
    color: crate::ColorSpace,
) -> Result<(u32, u32, usize, ImgrefImageSpec), At<BufferError>> {
    if element == 0 || element != layout.bytes_per_pixel() {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let w = u32::try_from(w).map_err(|_| err_at(BufferError::InvalidDimensions))?;
    let h = u32::try_from(h).map_err(|_| err_at(BufferError::InvalidDimensions))?;
    let stride = stride
        .checked_mul(element)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let format = ImgrefImageSpec::new(layout, color)
        .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
    Ok((w, h, stride, format))
}
#[cfg(feature = "imgref-1")]
#[inline(never)]
fn raw_imgref_geometry(
    w: u32,
    h: u32,
    stride: usize,
    actual: crate::SampleLayout,
    expected: crate::SampleLayout,
    element: usize,
    samples: bool,
) -> Result<RawImgrefGeometry, At<BufferError>> {
    if element == 0
        || if samples {
            actual.packing().is_packed_word() || actual.sample() != expected.sample()
        } else {
            actual != expected || element != expected.bytes_per_pixel()
        }
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    if stride % element != 0 {
        return Err(err_at(if samples {
            BufferError::AlignmentViolation
        } else {
            BufferError::StrideNotPixelAligned
        }));
    }
    let width = if samples {
        (w as usize)
            .checked_mul(actual.order().channels())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?
    } else {
        w as usize
    };
    let bytes =
        crate::pixel_ops::required_bytes(h, stride, raw_row_bytes(w, actual.bytes_per_pixel())?)
            .map_err(err_at)?;
    Ok(RawImgrefGeometry {
        width,
        height: h as usize,
        stride: stride / element,
        bytes,
    })
}
#[cfg(feature = "imgref-1")]
#[cold]
#[inline(never)]
fn raw_interop_cast_error(e: bytemuck::PodCastError) -> At<BufferError> {
    err_at(match e {
        bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned => {
            BufferError::AlignmentViolation
        }
        _ => BufferError::IncompatibleLayout,
    })
}
#[cfg(feature = "imgref-1")]
#[inline]
fn raw_borrow_imgref<P: bytemuck::Pod>(
    data: &[u8],
    g: RawImgrefGeometry,
) -> Result<imgref_1::ImgRef<'_, P>, At<BufferError>> {
    let data = data
        .get(..g.bytes)
        .ok_or_else(|| err_at(BufferError::InsufficientData))?;
    let pixels = bytemuck::try_cast_slice(data).map_err(raw_interop_cast_error)?;
    Ok(imgref_1::ImgRef::new_stride(
        pixels, g.width, g.height, g.stride,
    ))
}
#[cfg(feature = "imgref-1")]
#[inline]
fn raw_borrow_imgref_mut<P: bytemuck::Pod>(
    data: &mut [u8],
    g: RawImgrefGeometry,
) -> Result<imgref_1::ImgRefMut<'_, P>, At<BufferError>> {
    let data = data
        .get_mut(..g.bytes)
        .ok_or_else(|| err_at(BufferError::InsufficientData))?;
    let pixels = bytemuck::try_cast_slice_mut(data).map_err(raw_interop_cast_error)?;
    Ok(imgref_1::ImgRefMut::new_stride(
        pixels, g.width, g.height, g.stride,
    ))
}
#[cfg(feature = "image-025")]
#[inline(never)]
fn raw_image_fill(
    bytes: &mut [u8],
    width: u32,
    height: u32,
    format: &PixelFormat,
    fill_opaque: bool,
) {
    if fill_opaque {
        crate::pixel_ops::fill_opaque_alpha(
            bytes,
            width,
            height,
            (width as usize) * format.layout().bytes_per_pixel(),
            format,
        );
    }
}
