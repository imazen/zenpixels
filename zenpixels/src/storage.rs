//! Alignment-exact, `#![forbid(unsafe_code)]` owned pixel storage.
//!
//! # Allocation / deallocation alignment rules (`bytemuck` & `GlobalAlloc`)
//!
//! Rust's [`core::alloc::GlobalAlloc::dealloc`] requires every allocation to be
//! freed with the **exact same `Layout` (byte capacity and alignment)** that
//! allocated it. Therefore:
//!
//! - A `Vec<u8>` (`align = 1`) can **never** become a `Vec<u16>` (`align = 2`)
//!   or `Vec<Rgb<u16>>` (`align = 2`) without copying, even if glibc happens to
//!   return an even pointer.
//! - Conversely, `Vec<Rgb<u16>>` (`align = 2, size = 6`) **can** move zero-copy
//!   to and from `Vec<u16>` (`align = 2, size = 2`) via
//!   [`bytemuck::allocation::try_cast_vec`] whenever both length and capacity in
//!   bytes are multiples of `size_of::<Rgb<u16>>()` (`6`).
//! - [`AlignedSamples`] allocates `Vec<Chunk>` with `#[repr(C, align(64))]`, so
//!   its base address is always 64-byte aligned (divisible by `1, 2, 4, 8, 16,
//!   32, 64` for zero-copy slice borrowing via `bytemuck::cast_slice`), and it
//!   always deallocates with `align = 64` (never UB-cast to `Vec<u8>`).
//! - [`Word8`] has exact eight-byte size and alignment on every target. Native
//!   u64/f64 vectors with four-byte alignment route through four-byte words.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::fmt;

use crate::layout::SampleType;
use crate::pixel_types::F16Sample;

/// 64-byte aligned allocation unit for [`AlignedSamples`].
///
/// Using `Vec<Chunk>` guarantees 64-byte base alignment and matching 64-byte
/// deallocation layout under `#![forbid(unsafe_code)]`.
#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(64))]
struct Chunk([u8; 64]);

/// Owned byte storage whose first byte is guaranteed 64-byte aligned on every allocator.
///
/// Zero-copy slice borrowing works for every sample and pixel type (`&[u8]`,
/// `&[u16]`, `&[f32]`, `&[f64]`, `&[Rgb<u16>]`, `&[Rgba<f32>]`, …) because 64
/// is a multiple of every natural alignment. Cannot convert to `Vec<T>` without
/// copying because its deallocation alignment is 64.
#[derive(Clone)]
pub struct AlignedSamples {
    chunks: Vec<Chunk>,
    byte_len: usize,
}

impl AlignedSamples {
    /// Fallibly allocate `byte_len` zeroed bytes on a 64-byte boundary.
    pub fn zeroed_bytes(byte_len: usize) -> Result<Self, StorageError> {
        if byte_len > isize::MAX as usize {
            return Err(StorageError::AllocationFailed);
        }
        let count = byte_len.div_ceil(core::mem::size_of::<Chunk>());
        core::alloc::Layout::array::<Chunk>(count).map_err(|_| StorageError::AllocationFailed)?;
        let chunks = bytemuck::allocation::try_zeroed_vec(count)
            .map_err(|()| StorageError::AllocationFailed)?;
        Ok(Self { chunks, byte_len })
    }

    /// Immutable byte view (guaranteed 64-byte aligned base pointer).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice(&self.chunks)[..self.byte_len]
    }

    /// Mutable byte view (guaranteed 64-byte aligned base pointer).
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut bytemuck::cast_slice_mut(&mut self.chunks)[..self.byte_len]
    }

    /// Active byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Whether the buffer is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Fallibly clone the 64-byte aligned backing storage without aborting on OOM.
    pub fn try_clone(&self) -> Result<Self, StorageError> {
        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(self.chunks.len())
            .map_err(|_| StorageError::AllocationFailed)?;
        chunks.extend_from_slice(&self.chunks);
        Ok(Self {
            chunks,
            byte_len: self.byte_len,
        })
    }

    /// Truncate active byte length without reallocating.
    #[inline]
    pub fn truncate(&mut self, byte_len: usize) {
        if byte_len < self.byte_len {
            self.byte_len = byte_len;
        }
    }
}

impl fmt::Debug for AlignedSamples {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AlignedSamples({} bytes, align=64)", self.byte_len)
    }
}

/// Low-level storage allocation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StorageError {
    /// Allocator refused or byte length exceeded `isize::MAX`.
    AllocationFailed,
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationFailed => f.write_str("pixel storage allocation failed"),
        }
    }
}

impl core::error::Error for StorageError {}

/// Read access to native-endian pixel bytes without copying.
pub trait ByteStorage {
    /// Underlying bytes in native endianness.
    fn as_bytes(&self) -> &[u8];
}

/// Mutable access to native-endian pixel bytes without copying.
pub trait ByteStorageMut: ByteStorage {
    /// Mutable underlying bytes in native endianness.
    fn as_bytes_mut(&mut self) -> &mut [u8];
}

impl ByteStorage for AlignedSamples {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl ByteStorageMut for AlignedSamples {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.as_bytes_mut()
    }
}

impl<T: bytemuck::Pod> ByteStorage for Vec<T> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl<T: bytemuck::Pod> ByteStorageMut for Vec<T> {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(self)
    }
}

impl<T: bytemuck::Pod> ByteStorage for Box<[T]> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl<T: bytemuck::Pod> ByteStorageMut for Box<[T]> {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(self)
    }
}

impl<T: bytemuck::Pod> ByteStorage for Arc<[T]> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl<T: bytemuck::Pod> ByteStorage for Arc<Vec<T>> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl<T: bytemuck::Pod> ByteStorage for &[T] {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl<T: bytemuck::Pod> ByteStorage for &mut [T] {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl<T: bytemuck::Pod> ByteStorageMut for &mut [T] {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(self)
    }
}

trait ExternalReadObj: ByteStorage + Any + Send + Sync {
    fn as_any(&self) -> &(dyn Any + Send + Sync);
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

impl<S: ByteStorage + Send + Sync + 'static> ExternalReadObj for S {
    #[inline]
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    #[inline]
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }
}

trait ExternalMutObj: ByteStorageMut + Any + Send + Sync {
    fn as_any(&self) -> &(dyn Any + Send + Sync);
    fn as_any_mut(&mut self) -> &mut (dyn Any + Send + Sync);
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

impl<S: ByteStorageMut + Send + Sync + 'static> ExternalMutObj for S {
    #[inline]
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    #[inline]
    fn as_any_mut(&mut self) -> &mut (dyn Any + Send + Sync) {
        self
    }

    #[inline]
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }
}

/// Type-erased immutable external owned backing storage (`Arc<[T]>`, `&'static [T]`,
/// memory-mapped files, shared buffer pools, FFI read-only buffers).
///
/// Read access is strictly zero-copy. Requesting mutable access through [`PixelStorage`]
/// or [`PixelBuf`](crate::PixelBuf) performs copy-on-write promotion into 64-byte aligned
/// owned storage; calling [`into_inner`](Self::into_inner) recovers the original
/// owner `S` zero-copy without touching its backing allocation.
pub struct ExternalStorage {
    inner: Box<dyn ExternalReadObj>,
    byte_len: usize,
}

impl ExternalStorage {
    /// Wrap any `S: ByteStorage + Send + Sync + 'static` zero-copy.
    #[inline]
    #[must_use]
    pub fn new<S: ByteStorage + Send + Sync + 'static>(owner: S) -> Self {
        let byte_len = owner.as_bytes().len();
        Self {
            inner: Box::new(owner),
            byte_len,
        }
    }

    /// Active immutable byte view (bounded by any prior [`truncate`](Self::truncate)).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let raw = self.inner.as_bytes();
        &raw[..self.byte_len.min(raw.len())]
    }

    /// Active byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Whether the active byte view is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Narrow active byte length without touching or copying the external owner.
    #[inline]
    pub fn truncate(&mut self, byte_len: usize) {
        if byte_len < self.byte_len {
            self.byte_len = byte_len;
        }
    }

    /// Borrow the original external owner if its concrete type is `S`.
    #[inline]
    #[must_use]
    pub fn downcast_ref<S: 'static>(&self) -> Option<&S> {
        self.inner.as_any().downcast_ref::<S>()
    }

    /// Recover the original external owner `S` zero-copy; returns `Err(self)` untouched if
    /// the stored type is not `S`.
    pub fn into_inner<S: 'static>(self) -> Result<S, Self> {
        if self.inner.as_any().is::<S>() {
            match self.inner.into_any().downcast::<S>() {
                Ok(boxed) => Ok(*boxed),
                Err(_) => unreachable!("checked TypeId match before downcast"),
            }
        } else {
            Err(self)
        }
    }
}

impl ByteStorage for ExternalStorage {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl fmt::Debug for ExternalStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ExternalStorage({} bytes, read-only)", self.byte_len)
    }
}

/// Type-erased mutable external owned backing storage (`Box<[T]>`, custom-allocator
/// wrappers, mutable pool leases, FFI writable buffers).
///
/// Both read and in-place write access are strictly zero-copy; calling
/// [`into_inner`](Self::into_inner) recovers the original owner `S` zero-copy.
pub struct ExternalMutStorage {
    inner: Box<dyn ExternalMutObj>,
    byte_len: usize,
}

impl ExternalMutStorage {
    /// Wrap any `S: ByteStorageMut + Send + Sync + 'static` zero-copy.
    #[inline]
    #[must_use]
    pub fn new<S: ByteStorageMut + Send + Sync + 'static>(owner: S) -> Self {
        let byte_len = owner.as_bytes().len();
        Self {
            inner: Box::new(owner),
            byte_len,
        }
    }

    /// Active immutable byte view.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let raw = self.inner.as_bytes();
        &raw[..self.byte_len.min(raw.len())]
    }

    /// Active mutable byte view (zero-copy in place).
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let raw = self.inner.as_bytes_mut();
        let cap = self.byte_len.min(raw.len());
        &mut raw[..cap]
    }

    /// Active byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Whether the active byte view is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Narrow active byte length without touching or copying the external owner.
    #[inline]
    pub fn truncate(&mut self, byte_len: usize) {
        if byte_len < self.byte_len {
            self.byte_len = byte_len;
        }
    }

    /// Borrow the original external owner if its concrete type is `S`.
    #[inline]
    #[must_use]
    pub fn downcast_ref<S: 'static>(&self) -> Option<&S> {
        self.inner.as_any().downcast_ref::<S>()
    }

    /// Mutably borrow the original external owner if its concrete type is `S`.
    #[inline]
    #[must_use]
    pub fn downcast_mut<S: 'static>(&mut self) -> Option<&mut S> {
        self.inner.as_any_mut().downcast_mut::<S>()
    }

    /// Recover the original external owner `S` zero-copy; returns `Err(self)` untouched if
    /// the stored type is not `S`.
    pub fn into_inner<S: 'static>(self) -> Result<S, Self> {
        if self.inner.as_any().is::<S>() {
            match self.inner.into_any().downcast::<S>() {
                Ok(boxed) => Ok(*boxed),
                Err(_) => unreachable!("checked TypeId match before downcast"),
            }
        } else {
            Err(self)
        }
    }
}

impl ByteStorage for ExternalMutStorage {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl ByteStorageMut for ExternalMutStorage {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.as_bytes_mut()
    }
}

impl fmt::Debug for ExternalMutStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ExternalMutStorage({} bytes, mutable)", self.byte_len)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Native-endian scalar storage sample.
pub trait StorageSample:
    sealed::Sealed + bytemuck::Pod + Default + PartialEq + fmt::Debug + Send + Sync + 'static
{
    /// Sample representation.
    const SAMPLE_TYPE: SampleType;
}
macro_rules! samples { ($($ty:ty => $sample:ident),* $(,)?) => {$(
    impl sealed::Sealed for $ty {}
    impl StorageSample for $ty { const SAMPLE_TYPE: SampleType = SampleType::$sample; }
    impl From<Vec<$ty>> for Slab {
        #[inline] fn from(v: Vec<$ty>) -> Self { Slab::adopt_vec(v, 1).expect("native sample layout") }
    }
)*}; }
samples! { u8=>U8,i8=>I8,u16=>U16,i16=>I16,F16Sample=>F16,u32=>U32,i32=>I32,f32=>F32,u64=>U64,i64=>I64,f64=>F64 }

/// Eight-byte allocation word with target-independent size and alignment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(8))]
pub struct Word8(pub [u8; 8]);

/// Word allocation with an exact logical byte prefix. The Vec retains its
/// original capacity and deallocation alignment even when the prefix is partial.
#[derive(Debug)]
pub struct WordVec<T> {
    words: Vec<T>,
    byte_len: usize,
}
impl<T: bytemuck::Pod> From<Vec<T>> for WordVec<T> {
    fn from(words: Vec<T>) -> Self {
        let byte_len = core::mem::size_of_val(words.as_slice());
        Self { words, byte_len }
    }
}
impl<T: bytemuck::Pod> WordVec<T> {
    fn as_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice(&self.words)[..self.byte_len]
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut bytemuck::cast_slice_mut(&mut self.words)[..self.byte_len]
    }
    fn truncate(&mut self, bytes: usize) {
        self.byte_len = self.byte_len.min(bytes);
        self.words
            .truncate(self.byte_len.div_ceil(core::mem::size_of::<T>()));
    }
    fn is_whole(&self) -> bool {
        self.byte_len == core::mem::size_of_val(self.words.as_slice())
    }
    fn cast<P: bytemuck::Pod>(self) -> Result<Vec<P>, Self> {
        if !self.is_whole() {
            return Err(self);
        }
        let byte_len = self.byte_len;
        bytemuck::allocation::try_cast_vec(self.words)
            .map_err(|(_, words)| Self { words, byte_len })
    }
}

/// Owned bytes classified by their exact allocation word size and alignment.
/// Vec casts preserve both byte capacity and deallocation alignment. External
/// owners retain their original drop glue; immutable owners promote on mutation.
#[non_exhaustive]
pub enum Slab {
    /// One-byte allocation words.
    W1(Vec<u8>),
    /// Two-byte allocation words.
    W2(WordVec<u16>),
    /// Four-byte allocation words.
    W4(WordVec<u32>),
    /// Exactly eight-byte allocation words.
    W8(WordVec<Word8>),
    /// Explicitly 64-byte aligned allocation.
    Align64(AlignedSamples),
    /// Immutable external owner.
    External(ExternalStorage),
    /// Mutable external owner, including over-aligned vectors.
    ExternalMut(ExternalMutStorage),
}
/// Alignment-exact owned pixel storage.
pub type PixelStorage = Slab;

#[cold]
#[inline(never)]
fn allocation_failed() -> StorageError {
    StorageError::AllocationFailed
}
fn zeroed<T: bytemuck::Pod>(bytes: usize) -> Result<Vec<T>, StorageError> {
    if bytes > isize::MAX as usize {
        return Err(allocation_failed());
    }
    let count = bytes.div_ceil(core::mem::size_of::<T>());
    core::alloc::Layout::array::<T>(count).map_err(|_| allocation_failed())?;
    bytemuck::allocation::try_zeroed_vec(count).map_err(|()| allocation_failed())
}
impl Slab {
    /// Adopt a vector without copying. A failed alignment check returns it unchanged.
    /// Over-aligned or otherwise non-castable vectors retain their exact owner.
    #[inline]
    pub fn adopt_vec<P: bytemuck::Pod + Send + Sync + 'static>(
        v: Vec<P>,
        min_align: usize,
    ) -> Result<Self, Vec<P>> {
        if min_align == 0 || (v.as_ptr() as usize) % min_align != 0 {
            return Err(v);
        }
        macro_rules! cast {
            ($t:ty, $variant:ident) => {
                bytemuck::allocation::try_cast_vec::<P, $t>(v)
                    .map(|words| Self::$variant(words.into()))
                    .or_else(|(_, v)| Ok(Self::from_external_mut(v)))
            };
        }
        match core::mem::align_of::<P>() {
            1 => cast!(u8, W1),
            2 => cast!(u16, W2),
            4 => cast!(u32, W4),
            8 => cast!(Word8, W8),
            _ => Ok(Self::from_external_mut(v)),
        }
    }
    /// Recover the exact vector allocation, refusing indivisible slack capacity.
    #[inline]
    pub fn into_vec_zero_copy<P: bytemuck::Pod + 'static>(self) -> Result<Vec<P>, Self> {
        macro_rules! cast {
            ($v:expr,$variant:ident) => {
                bytemuck::allocation::try_cast_vec($v).map_err(|(_, v)| Self::$variant(v))
            };
        }
        match self {
            Self::W1(v) => cast!(v, W1),
            Self::W2(v) => v.cast().map_err(Self::W2),
            Self::W4(v) => v.cast().map_err(Self::W4),
            Self::W8(v) => v.cast().map_err(Self::W8),
            Self::ExternalMut(e) => e.into_inner::<Vec<P>>().map_err(Self::ExternalMut),
            other => Err(other),
        }
    }
    /// Allocate zeroed words meeting `min_align`, or return an allocation error.
    pub fn zeroed_aligned(min_align: usize, byte_len: usize) -> Result<Self, StorageError> {
        Ok(match min_align {
            1 => Self::W1(zeroed(byte_len)?),
            2 => Self::W2(WordVec {
                words: zeroed(byte_len)?,
                byte_len,
            }),
            4 => Self::W4(WordVec {
                words: zeroed(byte_len)?,
                byte_len,
            }),
            8 => Self::W8(WordVec {
                words: zeroed(byte_len)?,
                byte_len,
            }),
            16 | 32 | 64 => Self::Align64(AlignedSamples::zeroed_bytes(byte_len)?),
            _ => return Err(allocation_failed()),
        })
    }
    /// Gather active rows into aligned storage. The loop is type-erased once.
    #[inline]
    pub fn from_rows<'a>(
        min_align: usize,
        total_bytes: usize,
        mut rows: impl Iterator<Item = &'a [u8]>,
    ) -> Result<Self, StorageError> {
        gather_rows(min_align, total_bytes, &mut rows)
    }
    /// Allocate zeroed scalar storage.
    #[inline]
    pub fn zeroed_bytes(sample: SampleType, byte_len: usize) -> Result<Self, StorageError> {
        Self::zeroed_aligned(sample.min_alignment(), byte_len)
    }
    /// Allocate explicitly 64-byte-aligned storage.
    #[inline]
    pub fn zeroed_aligned64_bytes(byte_len: usize) -> Result<Self, StorageError> {
        Self::zeroed_aligned(64, byte_len)
    }
    /// Wrap an immutable external owner.
    #[inline]
    pub fn from_external<S: ByteStorage + Send + Sync + 'static>(owner: S) -> Self {
        Self::External(ExternalStorage::new(owner))
    }
    /// Wrap a mutable external owner, preserving its exact destructor.
    #[inline]
    pub fn from_external_mut<S: ByteStorageMut + Send + Sync + 'static>(owner: S) -> Self {
        Self::ExternalMut(ExternalMutStorage::new(owner))
    }
    /// Immutable active bytes.
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::W1(v) => v,
            Self::W2(v) => v.as_bytes(),
            Self::W4(v) => v.as_bytes(),
            Self::W8(v) => v.as_bytes(),
            Self::Align64(v) => v.as_bytes(),
            Self::External(v) => v.as_bytes(),
            Self::ExternalMut(v) => v.as_bytes(),
        }
    }
    /// Fallibly promote immutable external bytes; a failed promotion leaves them intact.
    pub fn try_cow_bytes_mut(&mut self) -> Result<&mut [u8], StorageError> {
        if let Self::External(e) = self {
            let mut a = AlignedSamples::zeroed_bytes(e.len())?;
            a.as_bytes_mut().copy_from_slice(e.as_bytes());
            *self = Self::Align64(a);
        }
        Ok(match self {
            Self::W1(v) => v,
            Self::W2(v) => v.as_bytes_mut(),
            Self::W4(v) => v.as_bytes_mut(),
            Self::W8(v) => v.as_bytes_mut(),
            Self::Align64(v) => v.as_bytes_mut(),
            Self::ExternalMut(v) => v.as_bytes_mut(),
            Self::External(_) => unreachable!("promoted above"),
        })
    }
    /// Fallibly clone into an allocation with sufficient alignment.
    #[inline(never)]
    pub fn try_clone(&self) -> Result<Self, StorageError> {
        Self::from_rows(
            if self.is_external() {
                64
            } else {
                self.allocation_alignment()
            },
            self.byte_len(),
            core::iter::once(self.as_bytes()),
        )
    }
    /// Whether an external owner is retained.
    pub const fn is_external(&self) -> bool {
        matches!(self, Self::External(_) | Self::ExternalMut(_))
    }
    /// Whether mutation can borrow in place.
    pub const fn is_mutable_in_place(&self) -> bool {
        !matches!(self, Self::External(_))
    }
    /// Borrow an external owner with its exact concrete type.
    pub fn external_ref<S: 'static>(&self) -> Option<&S> {
        match self {
            Self::External(e) => e.downcast_ref(),
            Self::ExternalMut(e) => e.downcast_ref(),
            _ => None,
        }
    }
    /// Borrow a mutable external owner with its exact concrete type.
    pub fn external_mut<S: 'static>(&mut self) -> Option<&mut S> {
        match self {
            Self::ExternalMut(e) => e.downcast_mut(),
            _ => None,
        }
    }
    /// Recover an immutable external owner without copying.
    pub fn into_external<S: 'static>(self) -> Result<S, Self> {
        match self {
            Self::External(e) => e.into_inner().map_err(Self::External),
            other => Err(other),
        }
    }
    /// Recover a mutable external owner without copying.
    pub fn into_external_mut<S: 'static>(self) -> Result<S, Self> {
        match self {
            Self::ExternalMut(e) => e.into_inner().map_err(Self::ExternalMut),
            other => Err(other),
        }
    }
    /// Exact allocation alignment when known; external owners report their conservative byte alignment.
    pub const fn allocation_alignment(&self) -> usize {
        match self {
            Self::W1(_) => 1,
            Self::W2(_) => 2,
            Self::W4(_) => 4,
            Self::W8(_) => 8,
            Self::Align64(_) => 64,
            _ => 1,
        }
    }
    /// Byte capacity used to validate strict Vec recovery.
    pub fn byte_capacity(&self) -> usize {
        match self {
            Self::W1(v) => v.capacity(),
            Self::W2(v) => v.words.capacity() * 2,
            Self::W4(v) => v.words.capacity() * 4,
            Self::W8(v) => v.words.capacity() * 8,
            Self::Align64(v) => v.len(),
            Self::External(v) => v.len(),
            Self::ExternalMut(v) => v.len(),
        }
    }
    /// Active stored byte length.
    pub fn byte_len(&self) -> usize {
        self.as_bytes().len()
    }
    /// Whether a word-vector cast after truncation preserves exact capacity and alignment.
    #[inline]
    pub fn can_cast_into_vec<P: bytemuck::Pod + 'static>(&self, bytes: usize) -> bool {
        self.can_cast_vec_layout(bytes, core::mem::size_of::<P>(), core::mem::align_of::<P>())
    }
    #[inline(never)]
    pub(crate) fn can_cast_vec_layout(&self, bytes: usize, n: usize, align: usize) -> bool {
        n != 0
            && !self.is_external()
            && !matches!(self, Self::Align64(_))
            && self.allocation_alignment() == align
            && match self {
                Self::W2(v) => v.is_whole(),
                Self::W4(v) => v.is_whole(),
                Self::W8(v) => v.is_whole(),
                _ => true,
            }
            && bytes <= self.byte_len()
            && bytes % n == 0
            && self.byte_capacity() % n == 0
            && bytes % self.word_size() == 0
    }
    fn word_size(&self) -> usize {
        match self {
            Self::W1(_) => 1,
            Self::W2(_) => 2,
            Self::W4(_) => 4,
            Self::W8(_) => 8,
            _ => 1,
        }
    }
    /// Truncate the exact active byte prefix, retaining original word allocation capacity.
    pub fn truncate_bytes(&mut self, bytes: usize) {
        match self {
            Self::W1(v) => v.truncate(bytes),
            Self::W2(v) => v.truncate(bytes),
            Self::W4(v) => v.truncate(bytes),
            Self::W8(v) => v.truncate(bytes),
            Self::Align64(v) => v.truncate(bytes),
            Self::External(v) => v.truncate(bytes),
            Self::ExternalMut(v) => v.truncate(bytes),
        }
    }
    /// Strict zero-copy vector recovery.
    #[inline]
    pub fn cast_into_vec<P: bytemuck::Pod + 'static>(self) -> Result<Vec<P>, Self> {
        self.into_vec_zero_copy()
    }
    /// Recover a native scalar vector without copying.
    #[inline]
    pub fn into_sample_vec<S: StorageSample>(self) -> Result<Vec<S>, Self> {
        self.into_vec_zero_copy()
    }
}
#[inline(never)]
fn gather_rows(
    min_align: usize,
    total: usize,
    rows: &mut dyn Iterator<Item = &[u8]>,
) -> Result<Slab, StorageError> {
    let mut slab = Slab::zeroed_aligned(min_align, total)?;
    let dst = slab.try_cow_bytes_mut()?;
    let mut pos = 0usize;
    for row in rows {
        let end = pos.checked_add(row.len()).ok_or_else(allocation_failed)?;
        if end > total {
            return Err(allocation_failed());
        }
        dst[pos..end].copy_from_slice(row);
        pos = end;
    }
    if pos != total {
        return Err(allocation_failed());
    }
    Ok(slab)
}
impl Clone for Slab {
    #[inline(never)]
    fn clone(&self) -> Self {
        self.try_clone().expect("Slab clone allocation failed")
    }
}
impl ByteStorage for Slab {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}
impl ByteStorageMut for Slab {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.try_cow_bytes_mut()
            .expect("Slab CoW allocation failed")
    }
}
impl fmt::Debug for Slab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Slab")
            .field("bytes", &self.byte_len())
            .field("align", &self.allocation_alignment())
            .finish()
    }
}
