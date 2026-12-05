//! # zenpixels 0.6 — Pixel & Color Interchange Types
//!
//! Pure, `#![forbid(unsafe_code)]` interchange foundation for Rust image codecs
//! and pipelines. Supports `no_std + alloc` (disable default `std` feature).
//!
//! [`Slab`] owns alignment-exact bytes. [`Grid<B, L>`] describes physical storage and
//! checked row elements; [`Raster<B, S, G>`] adds one current signal interpretation,
//! shared metadata, and optional registered auxiliary [`Groups`].
//!
//! Borrowed primary planar descriptors stay inline for one through five planes.
//! Owned planar descriptors use a compact heap-backed list. Crops and strip windows
//! preserve absolute chroma phase. [`Windowed`] accepts one-pass sources, clips real
//! image edges, and refuses contradictory shared boundary chroma or invalid EOF.
//!
//! ## Which Type & Entry Point Should I Use?
//!
//! | Caller task | Carrier and entry point |
//! |---|---|
//! | Ordinary packed color pixels | `PixelBuf` / `PixelView` → `ImagePlan` / `PixelConvertExt` in zenpixels-convert |
//! | Typed numerical kernel, without color metadata | `TypedGridView<P>`; `try_typed_grid` once at the boundary, then `as_imgref` / `row(y)` |
//! | Mixed packed-or-planar primary carrier | `RasterBuf` / `RasterView`; narrow with `into_pixel_view`, or `lazy_reconstruct` before packed conversion |
//! | Subsampled YCbCr or planar RGB | `PlanarView` → `reconstruct_planar_*` / `PlanarConvertExt`, or `.strips(n).lazy_reconstruct(...)` |
//! | GainMap, Depth, Matte or Data groups | `ImageBuf` / `ImageView`; `view.lazy_hdr(...)` / `apply_gain_map_with` for gain maps, `view.groups()` + `try_typed_grid` for raw Depth/Data |
//!
//! `ImagePlan` accepts packed `PixelSource`, not a multi-group `ImageBuf` or an
//! arbitrary planar `RasterBuf`. Selecting `primary()` does not apply a gain map.
//! Borrow `ImageBuf` once outside loops: `as_view()` may allocate group descriptors;
//! `try_as_view()` reports descriptor allocation failure. Both borrow the pixels.
//!
//!
//! ## Start Here (The 4 Core Types)
//!
//! - [`PixelFormat`]: pairs a physical [`SampleLayout`] with an algebraic [`ColorSpace`]
//!   (`Rgb`, `Gray`, `Oklab`, `Xyz`, `Perceptual`, `Cmyk`, `Icc`, `Untagged`). Use
//!   owned presets like [`PixelFormat::RGB8_SRGB`] for buffers and `&'static` statics like
//!   [`&formats::RGB8_SRGB`](formats::RGB8_SRGB) for zero-allocation borrowed views.
//! - [`PixelBuf`]: owned, stride-preserving, alignment-exact 2D buffer (supporting
//!   zero-copy external storage via [`ByteStorage`]/[`ByteStorageMut`]) carrying
//!   [`Orientation`], [`HdrMetadata`], [`ColorOrigin`], and [`SampleClaims`].
//! - [`PixelView<'a>`] / [`PixelViewMut<'a>`]: zero-copy borrowed strided views and
//!   rectangular crops (`width()`, `height()`, `stride_bytes()`, `row(y)`).
//!
//! ## Quick Example
//!
//! ```rust
//! use zenpixels::{PixelFormat, PixelBuf, PixelRect, PixelView, formats};
//!
//! let buf = PixelBuf::from_typed(vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB)?;
//! let right = buf.crop_view(PixelRect::new(1, 0, 1, 1))?;
//! assert_eq!(right.row(0), &[0, 255, 0]);
//!
//! let raw = [10u8, 20, 30];
//! let view = PixelView::from_bytes(&raw, 1, 1, &formats::RGB8_SRGB)?;
//! assert_eq!(view.row(0), &[10, 20, 30]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Additional Carriers
//!
//! - [`PlanarBuf`] / [`PlanarView<'a>`] / [`PlaneBuf`] / [`PlaneView<'a>`]: multi-plane
//!   YCbCr and planar RGB with tight typed `from_samples(samples, width, height, format)`,
//!   explicit [`SampleStride`] `from_samples_strided`, typed [`MatrixCoefficients`],
//!   and bit-packed [`CodePlane`] access.
//! - [`BandedBuf`]: bounded row-band storage for gigapixel images.
//! - [`ImageBuf`] / [`ImageView<'a>`]: primary rasters with registered gain-map, depth, spot-color, and raw-data groups.
//! - **Error contract:** carrier/pipeline operations return [`At<E>`] (`*err.error()` /
//!   `err.decompose()`); const-capable layout, storage, code-plane, and CICP-projection
//!   primitives return bare `E`.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

whereat::define_at_crate_info!(path = "zenpixels/");

mod banded;
pub mod cicp;
pub mod claims;
pub mod color;
mod dynamic;
pub mod grid;
pub mod groups;
#[cfg(feature = "hash")]
pub mod hashing;
pub mod hdr;
#[cfg(feature = "icc")]
pub mod icc;
pub mod interop;
pub mod layout;
pub mod orientation;
mod pixel;
mod pixel_ops;
pub mod pixel_types;
mod planar;
mod plane;
pub mod raster;
pub mod sample;
pub mod storage;
pub mod stream;

// Clean, flat re-exports of the core interchange surface.
pub use banded::{BandMut, BandViews};
pub use cicp::{
    Cicp, CicpError, CicpProjectionError, CicpTag, MatrixCoefficients, color_primaries_name,
    matrix_coefficients_name, transfer_characteristics_name,
};
pub use claims::{ExactDepth, FloatClaims, SampleClaims};
pub use color::{
    AlphaMode, Chromaticity, Color, ColorError, ColorOrigin, ColorSpace, CustomPrimaries,
    FormatCow, GainMapChannels, GainMapColorSpace, GainMapComponent, GainMapDirection,
    GainMapMetadata, Gamma, HdrMetadata, HlgMode, IccColorSpace, IccValidationError, OriginKind,
    PerceptualSpace, PixelFormat, Primaries, RenderingIntent, SignalRange, SignedFraction,
    Transfer, UnsignedFraction, WhitePoint, formats, validate_icc_structure,
};
pub use grid::*;
pub use groups::*;
#[cfg(feature = "hash")]
pub use hashing::HashInclusions;
pub use hdr::{
    ClliCodes, ContentLightLevel, DiffuseWhite, HlgRendering, HlgRenderingParams, MasteringDisplay,
    Nits, PeakSource, St2086Codes,
};
#[cfg(feature = "icc")]
pub use icc::{IccFingerprint, IccMatchTolerance};
#[cfg(feature = "rgb")]
pub use interop::PixelType;
pub use layout::{
    BitPacking, ChannelOrder, InteropTarget, LayoutError, PixelRect, PlanarLayout, PlaneComponents,
    PlaneFormat, PlaneRole, RowAlign, SampleLayout, SampleStride, SampleType,
};
pub use orientation::Orientation;
pub use pixel::{
    InPlaceTransformDecision, InPlaceTransformInput, InPlaceTransformOutput, PixelBufParts,
    PixelSink, PixelSource,
};
pub use pixel_ops::{
    Bgrx, BitPackingAccess, BitPackingRead, BitPackingTransform, BufFill, BufferError, Rgbx,
    TypedElement,
};
pub use pixel_types::{F16Sample, GrayAlpha8, GrayAlpha16, GrayAlphaF16, GrayAlphaF32};
pub use plane::{BandedPlaneBuf, BandedPlaneView, PlaneBuf, PlaneView, PlaneViewMut};
pub use raster::*;
pub use sample::{
    ChromaSiting, ChromaSubsampling, CodePlane, CodePlaneError, CodePlaneMut, ExactDepthError,
    InterleavedCodeLayout, SampleEncoding, SampleEncodingError, full_range_grid_nests,
    narrow_range_grid_nests,
};
pub use storage::{
    AlignedSamples, ByteStorage, ByteStorageMut, ExternalMutStorage, ExternalStorage, PixelStorage,
    Slab, StorageError, StorageSample, Word8, WordVec,
};
pub use stream::*;
pub use whereat::At;
