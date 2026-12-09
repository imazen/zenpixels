//! Alignment-exact, `#![forbid(unsafe_code)]` owned pixel storage and 64-byte aligned buffer pools.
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
//! - [`BufferPool`] recycles [`AlignedSamples`] directly inside [`PixelStorage`]
//!   with zero `Box<dyn ...>` allocation per checkout, and [`SharedAlignedSlab`]
//!   lets multi-plane video frames share one 64B-aligned allocation across Y+U+V
//!   that returns to the pool when the last plane drops.

use alloc::boxed::Box;
use alloc::sync::{Arc, Weak};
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
pub(crate) struct Chunk([u8; 64]);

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

    /// Allocated byte capacity (always a multiple of 64).
    #[inline]
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.chunks
            .capacity()
            .saturating_mul(core::mem::size_of::<Chunk>())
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

    /// Resize active byte length in place within existing capacity and optionally zero active bytes.
    /// Returns `false` if `byte_len > self.capacity_bytes()`.
    #[inline]
    pub(crate) fn try_resize_in_place(&mut self, byte_len: usize, zero: bool) -> bool {
        let needed = byte_len.div_ceil(core::mem::size_of::<Chunk>());
        if needed > self.chunks.capacity() {
            return false;
        }
        if needed > self.chunks.len() {
            self.chunks.resize(needed, Chunk([0u8; 64]));
        } else {
            self.chunks.truncate(needed);
        }
        self.byte_len = byte_len;
        if zero {
            self.as_bytes_mut().fill(0);
        }
        true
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

// ---------------------------------------------------------------------------
// Built-in 64-byte aligned BufferPool & SharedAlignedSlab (zero Box::new)
// ---------------------------------------------------------------------------

#[cfg(feature = "std")]
const NUM_POOL_BUCKETS: usize = 20;

/// Map a 64-byte-multiple capacity to a power-of-two size-class bucket `0..NUM_POOL_BUCKETS`.
/// Bucket `b` holds slabs with capacity in `[64 << b, 64 << (b + 1))`
/// (with the top bucket holding all slabs `>= 32 MiB`).
#[cfg(feature = "std")]
#[inline]
fn pool_bucket_for_cap(cap_bytes: usize) -> usize {
    let chunks = (cap_bytes / 64).max(1);
    (chunks.ilog2() as usize).min(NUM_POOL_BUCKETS - 1)
}

#[cfg(feature = "std")]
struct PoolState {
    buckets: [Vec<AlignedSamples>; NUM_POOL_BUCKETS],
    pooled_bytes: usize,
}

struct PoolInner {
    max_pooled_bytes: usize,
    #[cfg(feature = "std")]
    state: std::sync::Mutex<PoolState>,
}

impl PoolInner {
    #[cfg(feature = "std")]
    fn lock_state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[cfg(feature = "std")]
    fn return_slab(&self, slab: AlignedSamples) {
        let cap = slab.capacity_bytes();
        if cap == 0 || cap > self.max_pooled_bytes {
            return;
        }
        let bucket = pool_bucket_for_cap(cap);
        let mut st = self.lock_state();
        if st.pooled_bytes.saturating_add(cap) <= self.max_pooled_bytes {
            st.pooled_bytes += cap;
            st.buckets[bucket].push(slab);
        }
    }

    #[cfg(not(feature = "std"))]
    fn return_slab(&self, _slab: AlignedSamples) {}
}

/// Exclusive 64-byte aligned slab leased from a [`BufferPool`].
///
/// Stored inline inside [`PixelStorage`] with **zero** `Box<dyn ...>` allocation per
/// checkout. Dropping returns the underlying [`AlignedSamples`] capacity back to its
/// originating [`BufferPool`] if the pool still exists and has budget remaining.
pub(crate) struct PooledSamples {
    samples: Option<AlignedSamples>,
    pool: Weak<PoolInner>,
}

impl PooledSamples {
    #[inline]
    pub(crate) fn from_aligned(samples: AlignedSamples) -> Self {
        Self {
            samples: Some(samples),
            pool: Weak::new(),
        }
    }

    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        self.samples.as_ref().map_or(&[], AlignedSamples::as_bytes)
    }

    #[inline]
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.samples
            .as_mut()
            .map_or(&mut [], AlignedSamples::as_bytes_mut)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.samples.as_ref().map_or(0, AlignedSamples::len)
    }

    #[inline]
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.samples
            .as_ref()
            .map_or(0, AlignedSamples::capacity_bytes)
    }

    #[inline]
    pub(crate) fn truncate(&mut self, bytes: usize) {
        if let Some(s) = self.samples.as_mut() {
            s.truncate(bytes);
        }
    }

    #[inline]
    pub(crate) fn try_resize_in_place(&mut self, bytes: usize, zero: bool) -> bool {
        self.samples
            .as_mut()
            .is_some_and(|s| s.try_resize_in_place(bytes, zero))
    }
}

impl Drop for PooledSamples {
    fn drop(&mut self) {
        if let Some(samples) = self.samples.take() {
            if let Some(pool) = self.pool.upgrade() {
                pool.return_slab(samples);
            }
        }
    }
}

impl fmt::Debug for PooledSamples {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PooledSamples({} bytes, align=64)", self.len())
    }
}

/// Reference-counted 64-byte aligned byte slab suitable for sharing one allocation across
/// multiple planes (e.g. Y + Cb + Cr + motion-compensation borders in video decoders).
///
/// Cloning is O(1). When the last clone drops, the underlying allocation returns
/// automatically to its originating [`BufferPool`] (if pooled).
#[derive(Clone)]
pub struct SharedAlignedSlab {
    inner: Arc<PooledSamples>,
}

impl SharedAlignedSlab {
    /// Wrap a standalone [`AlignedSamples`] into a shared reference-counted slab.
    #[inline]
    #[must_use]
    pub fn from_aligned(samples: AlignedSamples) -> Self {
        Self {
            inner: Arc::new(PooledSamples::from_aligned(samples)),
        }
    }

    /// Immutable byte view (guaranteed 64-byte aligned base pointer).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    /// Active byte length.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the slab is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of active strong references sharing this slab.
    #[inline]
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    #[inline]
    pub(crate) fn from_pooled(pooled: PooledSamples) -> Self {
        Self {
            inner: Arc::new(pooled),
        }
    }
}

impl ByteStorage for SharedAlignedSlab {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl fmt::Debug for SharedAlignedSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SharedAlignedSlab({} bytes, refs={}, align=64)",
            self.len(),
            self.strong_count()
        )
    }
}

/// Thread-safe bounded pool of 64-byte aligned [`AlignedSamples`] slabs for streaming strips,
/// video frames, and bounded-band buffers.
///
/// Under `std` (default), checked-out slabs return to the pool's free-list on drop with
/// zero `Box<dyn ...>` allocation per checkout and non-poisoning lock recovery. Under
/// `no_std` (without `std`), `BufferPool` provides the identical API backed by direct
/// [`AlignedSamples::zeroed_bytes`] allocation.
#[derive(Clone)]
pub struct BufferPool {
    inner: Arc<PoolInner>,
}

impl BufferPool {
    /// Create a pool retaining up to `max_pooled_bytes` of idle 64-byte aligned slabs.
    #[must_use]
    pub fn new(max_pooled_bytes: usize) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                max_pooled_bytes,
                #[cfg(feature = "std")]
                state: std::sync::Mutex::new(PoolState {
                    buckets: [const { Vec::new() }; NUM_POOL_BUCKETS],
                    pooled_bytes: 0,
                }),
            }),
        }
    }

    /// Configured maximum retained byte budget for idle slabs.
    #[inline]
    #[must_use]
    pub fn max_pooled_bytes(&self) -> usize {
        self.inner.max_pooled_bytes
    }

    /// Total idle bytes currently retained inside the pool.
    #[must_use]
    pub fn pooled_bytes(&self) -> usize {
        #[cfg(feature = "std")]
        {
            self.inner.lock_state().pooled_bytes
        }
        #[cfg(not(feature = "std"))]
        {
            0
        }
    }

    /// Number of idle slabs currently retained inside the pool.
    #[must_use]
    pub fn pooled_slab_count(&self) -> usize {
        #[cfg(feature = "std")]
        {
            self.inner.lock_state().buckets.iter().map(Vec::len).sum()
        }
        #[cfg(not(feature = "std"))]
        {
            0
        }
    }

    /// Release all idle slabs currently held in the pool.
    pub fn clear(&self) {
        #[cfg(feature = "std")]
        {
            let mut st = self.inner.lock_state();
            for bucket in &mut st.buckets {
                bucket.clear();
            }
            st.pooled_bytes = 0;
        }
    }

    /// Check out an exclusive zeroed 64-byte aligned pooled slab.
    ///
    /// Performs **zero heap allocations** when a suitably sized slab is cached in the pool.
    pub(crate) fn checkout_pooled(&self, byte_len: usize) -> Result<PooledSamples, StorageError> {
        #[cfg(feature = "std")]
        if byte_len > 0 {
            let needed_cap = byte_len
                .checked_next_multiple_of(64)
                .ok_or(StorageError::AllocationFailed)?;
            let max_acceptable = byte_len.saturating_mul(2).max(4096);
            let start_b = pool_bucket_for_cap(needed_cap);
            let end_b = pool_bucket_for_cap(max_acceptable);
            let mut st = self.inner.lock_state();
            let mut found: Option<(usize, usize)> = None;
            'search: for (b, bucket) in st.buckets.iter().enumerate().take(end_b + 1).skip(start_b)
            {
                for (idx, slab) in bucket.iter().enumerate().rev() {
                    let cap = slab.capacity_bytes();
                    if cap >= byte_len && cap <= max_acceptable {
                        found = Some((b, idx));
                        break 'search;
                    }
                }
            }
            if let Some((b, idx)) = found {
                let mut slab = st.buckets[b].swap_remove(idx);
                st.pooled_bytes = st.pooled_bytes.saturating_sub(slab.capacity_bytes());
                drop(st);
                let ok = slab.try_resize_in_place(byte_len, true);
                debug_assert!(ok);
                return Ok(PooledSamples {
                    samples: Some(slab),
                    pool: Arc::downgrade(&self.inner),
                });
            }
        }
        let samples = AlignedSamples::zeroed_bytes(byte_len)?;
        Ok(PooledSamples {
            samples: Some(samples),
            pool: Arc::downgrade(&self.inner),
        })
    }

    /// Check out a zeroed 64-byte aligned [`PixelStorage`] backed directly by this pool
    /// (zero `Box::new` overhead).
    #[inline]
    pub(crate) fn checkout_storage(&self, byte_len: usize) -> Result<PixelStorage, StorageError> {
        Ok(PixelStorage::from_pooled(self.checkout_pooled(byte_len)?))
    }

    /// Check out a pooled 64-byte aligned slab, initialize it mutably via `init`, and freeze
    /// it into a cloneable [`SharedAlignedSlab`] that returns to this pool when its last
    /// reference drops.
    #[allow(dead_code)]
    pub(crate) fn checkout_shared_slab_with<T, E>(
        &self,
        byte_len: usize,
        init: impl FnOnce(&mut [u8]) -> Result<T, E>,
    ) -> Result<(SharedAlignedSlab, T), Result<StorageError, E>> {
        let mut pooled = self.checkout_pooled(byte_len).map_err(Ok)?;
        let out = init(pooled.as_bytes_mut()).map_err(Err)?;
        Ok((SharedAlignedSlab::from_pooled(pooled), out))
    }
}

impl fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferPool")
            .field("pooled_bytes", &self.pooled_bytes())
            .field("max_pooled_bytes", &self.max_pooled_bytes())
            .field("slabs", &self.pooled_slab_count())
            .finish()
    }
}

/// Read access to native-endian pixel bytes without copying.
pub trait ByteStorage {
    /// Underlying bytes in native endianness.
    fn as_bytes(&self) -> &[u8];
}

/// Exclusive mutable access to native-endian pixel bytes without copying.
pub trait ByteStorageMut: ByteStorage {
    /// Mutable native-endian bytes.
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

#[cfg(not(feature = "allocator-api"))]
impl<T: bytemuck::Pod> ByteStorage for Vec<T> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

#[cfg(not(feature = "allocator-api"))]
impl<T: bytemuck::Pod> ByteStorageMut for Vec<T> {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(self)
    }
}

#[cfg(not(feature = "allocator-api"))]
impl<T: bytemuck::Pod> ByteStorage for Box<[T]> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

#[cfg(not(feature = "allocator-api"))]
impl<T: bytemuck::Pod> ByteStorageMut for Box<[T]> {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(self)
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorage for Vec<T, A> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorageMut for Vec<T, A> {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(self)
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorage for Box<[T], A> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorageMut for Box<[T], A> {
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

#[cfg(not(feature = "allocator-api"))]
impl<T: bytemuck::Pod> ByteStorage for Arc<Vec<T>> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorage for Arc<Vec<T, A>> {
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
pub(crate) struct ExternalStorage {
    inner: Box<dyn ExternalReadObj>,
    byte_len: usize,
}

impl ExternalStorage {
    /// Wrap any `S: ByteStorage + Send + Sync + 'static` zero-copy.
    #[inline]
    #[must_use]
    pub(crate) fn new<S: ByteStorage + Send + Sync + 'static>(owner: S) -> Self {
        let byte_len = owner.as_bytes().len();
        Self {
            inner: Box::new(owner),
            byte_len,
        }
    }

    /// Active immutable byte view (bounded by any prior [`truncate`](Self::truncate)).
    #[inline]
    #[must_use]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        let raw = self.inner.as_bytes();
        &raw[..self.byte_len.min(raw.len())]
    }

    /// Active byte length.
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.byte_len
    }

    /// Whether the active byte view is empty.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Truncate the active byte view without modifying or reallocating the underlying owner.
    #[inline]
    pub(crate) fn truncate(&mut self, byte_len: usize) {
        if byte_len < self.byte_len {
            self.byte_len = byte_len;
        }
    }

    /// Borrow the underlying concrete owner `S` if types match.
    #[inline]
    #[must_use]
    pub(crate) fn downcast_ref<S: 'static>(&self) -> Option<&S> {
        self.inner.as_any().downcast_ref::<S>()
    }

    /// Recover the original external owner `S` zero-copy; returns `Err(self)` untouched if
    /// the stored type is not `S`.
    pub(crate) fn into_inner<S: 'static>(self) -> Result<S, Self> {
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

/// Type-erased mutable external owned backing storage (custom allocators, FFI mutable buffers).
pub(crate) struct ExternalMutStorage {
    inner: Box<dyn ExternalMutObj>,
    byte_len: usize,
}

impl ExternalMutStorage {
    /// Wrap any `S: ByteStorageMut + Send + Sync + 'static` zero-copy.
    #[inline]
    #[must_use]
    pub(crate) fn new<S: ByteStorageMut + Send + Sync + 'static>(owner: S) -> Self {
        let byte_len = owner.as_bytes().len();
        Self {
            inner: Box::new(owner),
            byte_len,
        }
    }

    /// Active immutable byte view.
    #[inline]
    #[must_use]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        let raw = self.inner.as_bytes();
        &raw[..self.byte_len.min(raw.len())]
    }

    /// Active mutable byte view (zero-copy in place).
    #[inline]
    #[must_use]
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8] {
        let raw = self.inner.as_bytes_mut();
        let len = self.byte_len.min(raw.len());
        &mut raw[..len]
    }

    /// Active byte length.
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.byte_len
    }

    /// Whether the active byte view is empty.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Truncate the active byte view without reallocating the underlying owner.
    #[inline]
    pub(crate) fn truncate(&mut self, byte_len: usize) {
        if byte_len < self.byte_len {
            self.byte_len = byte_len;
        }
    }

    /// Borrow the underlying concrete owner `S` if types match.
    #[inline]
    #[must_use]
    pub(crate) fn downcast_ref<S: 'static>(&self) -> Option<&S> {
        self.inner.as_any().downcast_ref::<S>()
    }

    /// Borrow the underlying concrete owner `S` mutably if types match.
    #[inline]
    #[must_use]
    pub(crate) fn downcast_mut<S: 'static>(&mut self) -> Option<&mut S> {
        self.inner.as_any_mut().downcast_mut::<S>()
    }

    /// Recover the original external owner `S` zero-copy; returns `Err(self)` untouched if
    /// the stored type is not `S`.
    pub(crate) fn into_inner<S: 'static>(self) -> Result<S, Self> {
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
    impl From<Vec<$ty>> for PixelStorage {
        #[inline]
        fn from(v: Vec<$ty>) -> Self {
            PixelStorage::adopt_vec(v, 1).expect("native sample layout")
        }
    }
)*}; }
samples! { u8=>U8,i8=>I8,u16=>U16,i16=>I16,F16Sample=>F16,u32=>U32,i32=>I32,f32=>F32,u64=>U64,i64=>I64,f64=>F64 }

impl From<AlignedSamples> for PixelStorage {
    #[inline]
    fn from(v: AlignedSamples) -> Self {
        Self::from_aligned(v)
    }
}

impl From<SharedAlignedSlab> for PixelStorage {
    #[inline]
    fn from(v: SharedAlignedSlab) -> Self {
        Self::from_shared_slab(v)
    }
}

/// Private eight-byte allocation word with target-independent size and alignment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(8))]
pub(crate) struct Word8(pub [u8; 8]);

/// Private word allocation with an exact logical byte prefix.
#[derive(Debug)]
pub(crate) struct WordVec<T> {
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
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice(&self.words)[..self.byte_len]
    }
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut bytemuck::cast_slice_mut(&mut self.words)[..self.byte_len]
    }
    #[inline]
    fn truncate(&mut self, bytes: usize) {
        self.byte_len = self.byte_len.min(bytes);
        self.words
            .truncate(self.byte_len.div_ceil(core::mem::size_of::<T>()));
    }
    #[inline]
    fn is_whole(&self) -> bool {
        self.byte_len == core::mem::size_of_val(self.words.as_slice())
    }
    #[inline]
    fn cast<P: bytemuck::Pod>(self) -> Result<Vec<P>, Self> {
        if !self.is_whole() {
            return Err(self);
        }
        let byte_len = self.byte_len;
        bytemuck::allocation::try_cast_vec(self.words)
            .map_err(|(_, words)| Self { words, byte_len })
    }
    #[inline]
    fn try_resize_in_place(&mut self, bytes: usize, zero: bool) -> bool {
        let needed = bytes.div_ceil(core::mem::size_of::<T>());
        if needed > self.words.capacity() {
            return false;
        }
        if needed > self.words.len() {
            self.words.resize(needed, T::zeroed());
        } else {
            self.words.truncate(needed);
        }
        self.byte_len = bytes;
        if zero {
            self.as_bytes_mut().fill(0);
        }
        true
    }
}

#[cfg(feature = "allocator-api")]
pub(crate) struct WordVecIn<T, A: core::alloc::Allocator> {
    words: Vec<T, A>,
    byte_len: usize,
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorage for WordVecIn<T, A> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &bytemuck::cast_slice(&self.words)[..self.byte_len]
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorageMut for WordVecIn<T, A> {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut bytemuck::cast_slice_mut(&mut self.words)[..self.byte_len]
    }
}

#[cfg(feature = "allocator-api")]
impl<T: bytemuck::Pod, A: core::alloc::Allocator> ByteStorage for Arc<WordVecIn<T, A>> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        (**self).as_bytes()
    }
}

#[cfg(feature = "allocator-api")]
#[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
pub(crate) fn zeroed_vec_in<T: bytemuck::Pod, A: core::alloc::Allocator>(
    bytes: usize,
    alloc: A,
) -> Result<Vec<T, A>, StorageError> {
    if bytes > isize::MAX as usize {
        return Err(allocation_failed());
    }
    let count = bytes.div_ceil(core::mem::size_of::<T>());
    core::alloc::Layout::array::<T>(count).map_err(|_| allocation_failed())?;
    let mut words = Vec::new_in(alloc);
    words
        .try_reserve_exact(count)
        .map_err(|_| allocation_failed())?;
    words.resize(count, T::zeroed());
    Ok(words)
}

#[cfg(feature = "allocator-api")]
#[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
pub(crate) fn alloc_aligned64_in<A: core::alloc::Allocator>(
    byte_len: usize,
    alloc: A,
) -> Result<WordVecIn<Chunk, A>, StorageError> {
    Ok(WordVecIn {
        words: zeroed_vec_in::<Chunk, A>(byte_len, alloc)?,
        byte_len,
    })
}

#[cfg(feature = "allocator-api")]
#[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
pub(crate) fn leak_zeroed_bytes_in<'a, A: core::alloc::Allocator>(
    byte_len: usize,
    req_align: usize,
    arena: &'a A,
) -> Result<&'a mut [u8], StorageError> {
    match req_align {
        0 | 1 => {
            let v = zeroed_vec_in::<u8, &'a A>(byte_len, arena)?;
            Ok(&mut Vec::leak(v)[..byte_len])
        }
        2 => {
            let v = zeroed_vec_in::<u16, &'a A>(byte_len, arena)?;
            Ok(&mut bytemuck::cast_slice_mut(Vec::leak(v))[..byte_len])
        }
        3..=4 => {
            let v = zeroed_vec_in::<u32, &'a A>(byte_len, arena)?;
            Ok(&mut bytemuck::cast_slice_mut(Vec::leak(v))[..byte_len])
        }
        5..=8 => {
            let v = zeroed_vec_in::<Word8, &'a A>(byte_len, arena)?;
            Ok(&mut bytemuck::cast_slice_mut(Vec::leak(v))[..byte_len])
        }
        9..=64 => {
            let v = zeroed_vec_in::<Chunk, &'a A>(byte_len, arena)?;
            Ok(&mut bytemuck::cast_slice_mut(Vec::leak(v))[..byte_len])
        }
        _ => Err(allocation_failed()),
    }
}

/// Private alignment-exact storage backing enum.
enum Slab {
    W1(Vec<u8>),
    W2(WordVec<u16>),
    W4(WordVec<u32>),
    W8(WordVec<Word8>),
    Align64(AlignedSamples),
    Pooled(PooledSamples),
    SharedAligned {
        slab: SharedAlignedSlab,
        byte_len: usize,
    },
    External(ExternalStorage),
    ExternalMut(ExternalMutStorage),
}

/// Opaque alignment-exact owned pixel storage backing [`crate::PixelBuf`],
/// [`crate::PlaneBuf`], and [`crate::TypedGridBuf`].
///
/// Internally classifies owned allocations by exact deallocation word alignment
/// (`1/2/4/8/64` B), zero-`Box` [`BufferPool`] leases, reference-counted
/// [`SharedAlignedSlab`]s, and type-erased external owners.
pub struct PixelStorage {
    inner: Slab,
}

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

impl PixelStorage {
    /// Wrap a 64-byte aligned [`AlignedSamples`] allocation zero-copy.
    #[inline]
    #[must_use]
    pub const fn from_aligned(samples: AlignedSamples) -> Self {
        Self {
            inner: Slab::Align64(samples),
        }
    }

    /// Wrap a pooled 64-byte aligned lease zero-copy (zero `Box::new`).
    #[inline]
    #[must_use]
    pub(crate) const fn from_pooled(samples: PooledSamples) -> Self {
        Self {
            inner: Slab::Pooled(samples),
        }
    }

    /// Wrap a reference-counted 64-byte aligned [`SharedAlignedSlab`] zero-copy.
    #[inline]
    #[must_use]
    pub fn from_shared_slab(slab: SharedAlignedSlab) -> Self {
        let byte_len = slab.len();
        Self {
            inner: Slab::SharedAligned { slab, byte_len },
        }
    }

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
                    .map(|words| Self {
                        inner: Slab::$variant(words.into()),
                    })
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
                bytemuck::allocation::try_cast_vec($v).map_err(|(_, v)| Self {
                    inner: Slab::$variant(v),
                })
            };
        }
        match self.inner {
            Slab::W1(v) => cast!(v, W1),
            Slab::W2(v) => v.cast().map_err(|v| Self { inner: Slab::W2(v) }),
            Slab::W4(v) => v.cast().map_err(|v| Self { inner: Slab::W4(v) }),
            Slab::W8(v) => v.cast().map_err(|v| Self { inner: Slab::W8(v) }),
            Slab::ExternalMut(e) => e.into_inner::<Vec<P>>().map_err(|e| Self {
                inner: Slab::ExternalMut(e),
            }),
            other => Err(Self { inner: other }),
        }
    }

    /// Allocate zeroed words meeting `min_align`, or return an allocation error.
    pub fn zeroed_aligned(min_align: usize, byte_len: usize) -> Result<Self, StorageError> {
        let inner = match min_align {
            1 => Slab::W1(zeroed(byte_len)?),
            2 => Slab::W2(WordVec {
                words: zeroed(byte_len)?,
                byte_len,
            }),
            4 => Slab::W4(WordVec {
                words: zeroed(byte_len)?,
                byte_len,
            }),
            8 => Slab::W8(WordVec {
                words: zeroed(byte_len)?,
                byte_len,
            }),
            16 | 32 | 64 => Slab::Align64(AlignedSamples::zeroed_bytes(byte_len)?),
            _ => return Err(allocation_failed()),
        };
        Ok(Self { inner })
    }

    /// Allocate zeroed storage meeting `min_align` using a Rust 1.100+ [`core::alloc::Allocator`].
    ///
    /// Stored inside the opaque [`PixelStorage`] wrapper with no allocator generic on carriers.
    #[cfg(feature = "allocator-api")]
    pub fn zeroed_aligned_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        min_align: usize,
        byte_len: usize,
        alloc: A,
    ) -> Result<Self, StorageError> {
        match min_align {
            1 => Ok(Self::from_external_mut(WordVecIn {
                words: zeroed_vec_in::<u8, A>(byte_len, alloc)?,
                byte_len,
            })),
            2 => Ok(Self::from_external_mut(WordVecIn {
                words: zeroed_vec_in::<u16, A>(byte_len, alloc)?,
                byte_len,
            })),
            4 => Ok(Self::from_external_mut(WordVecIn {
                words: zeroed_vec_in::<u32, A>(byte_len, alloc)?,
                byte_len,
            })),
            8 => Ok(Self::from_external_mut(WordVecIn {
                words: zeroed_vec_in::<Word8, A>(byte_len, alloc)?,
                byte_len,
            })),
            16 | 32 | 64 => Ok(Self::from_external_mut(WordVecIn {
                words: zeroed_vec_in::<Chunk, A>(byte_len, alloc)?,
                byte_len,
            })),
            _ => Err(allocation_failed()),
        }
    }

    /// Adopt a `Vec<P, A>` backed by a custom [`core::alloc::Allocator`] zero-copy.
    ///
    /// Preserves the exact `Vec<P, A>` owner so [`Self::into_vec_in_zero_copy`] (or
    /// `into_external_mut::<Vec<P, A>>()`) recovers it untouched.
    #[cfg(feature = "allocator-api")]
    #[inline]
    pub fn adopt_vec_in<
        P: bytemuck::Pod + Send + Sync + 'static,
        A: core::alloc::Allocator + Send + Sync + 'static,
    >(
        v: Vec<P, A>,
        min_align: usize,
    ) -> Result<Self, Vec<P, A>> {
        if min_align == 0 || (v.as_ptr() as usize) % min_align != 0 {
            return Err(v);
        }
        Ok(Self::from_external_mut(v))
    }

    /// Recover a `Vec<P, A>` previously adopted via [`Self::adopt_vec_in`] or
    /// [`Self::from_external_mut`] zero-copy.
    #[cfg(feature = "allocator-api")]
    #[inline]
    pub fn into_vec_in_zero_copy<
        P: bytemuck::Pod + 'static,
        A: core::alloc::Allocator + 'static,
    >(
        self,
    ) -> Result<Vec<P, A>, Self> {
        match self.inner {
            Slab::ExternalMut(e) => e.into_inner::<Vec<P, A>>().map_err(|e| Self {
                inner: Slab::ExternalMut(e),
            }),
            other => Err(Self { inner: other }),
        }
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
    pub(crate) fn zeroed_aligned64_bytes(byte_len: usize) -> Result<Self, StorageError> {
        Self::zeroed_aligned(64, byte_len)
    }

    /// Wrap an immutable external owner.
    #[inline]
    pub fn from_external<S: ByteStorage + Send + Sync + 'static>(owner: S) -> Self {
        Self {
            inner: Slab::External(ExternalStorage::new(owner)),
        }
    }

    /// Wrap a mutable external owner, preserving its exact destructor.
    #[inline]
    pub fn from_external_mut<S: ByteStorageMut + Send + Sync + 'static>(owner: S) -> Self {
        Self {
            inner: Slab::ExternalMut(ExternalMutStorage::new(owner)),
        }
    }

    /// Immutable active bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.inner {
            Slab::W1(v) => v,
            Slab::W2(v) => v.as_bytes(),
            Slab::W4(v) => v.as_bytes(),
            Slab::W8(v) => v.as_bytes(),
            Slab::Align64(v) => v.as_bytes(),
            Slab::Pooled(v) => v.as_bytes(),
            Slab::SharedAligned { slab, byte_len } => {
                let raw = slab.as_bytes();
                &raw[..(*byte_len).min(raw.len())]
            }
            Slab::External(v) => v.as_bytes(),
            Slab::ExternalMut(v) => v.as_bytes(),
        }
    }

    /// Fallibly promote immutable external or shared bytes for only the active extent
    /// `[byte_offset..byte_offset + active_len]`, resetting `byte_offset = 0` on promotion so
    /// sub-slices of huge external slabs never clone the entire backing allocation.
    pub(crate) fn try_cow_active_extent_mut(
        &mut self,
        byte_offset: &mut usize,
        active_len: usize,
    ) -> Result<&mut [u8], StorageError> {
        let needs_promote = match &mut self.inner {
            Slab::External(_) => true,
            Slab::SharedAligned { slab, .. } => Arc::strong_count(&slab.inner) > 1,
            _ => false,
        };
        if needs_promote {
            let src = &self.as_bytes()[*byte_offset..*byte_offset + active_len];
            let mut a = AlignedSamples::zeroed_bytes(active_len)?;
            a.as_bytes_mut().copy_from_slice(src);
            self.inner = Slab::Align64(a);
            *byte_offset = 0;
        }
        self.try_cow_bytes_mut()
    }

    /// Fallibly promote immutable external or shared bytes; a failed promotion leaves them intact.
    pub fn try_cow_bytes_mut(&mut self) -> Result<&mut [u8], StorageError> {
        let needs_promote = match &mut self.inner {
            Slab::External(_) => true,
            Slab::SharedAligned { slab, .. } => Arc::strong_count(&slab.inner) > 1,
            _ => false,
        };
        if needs_promote {
            let src = self.as_bytes();
            let mut a = AlignedSamples::zeroed_bytes(src.len())?;
            a.as_bytes_mut().copy_from_slice(src);
            self.inner = Slab::Align64(a);
        }
        Ok(match &mut self.inner {
            Slab::W1(v) => v,
            Slab::W2(v) => v.as_bytes_mut(),
            Slab::W4(v) => v.as_bytes_mut(),
            Slab::W8(v) => v.as_bytes_mut(),
            Slab::Align64(v) => v.as_bytes_mut(),
            Slab::Pooled(v) => v.as_bytes_mut(),
            Slab::SharedAligned { slab, byte_len } => {
                let p = Arc::get_mut(&mut slab.inner).expect("unique checked above");
                let raw = p.as_bytes_mut();
                let len = (*byte_len).min(raw.len());
                &mut raw[..len]
            }
            Slab::ExternalMut(v) => v.as_bytes_mut(),
            Slab::External(_) => unreachable!("promoted above"),
        })
    }

    /// Fallibly clone into an allocation with sufficient alignment.
    ///
    /// Cloning a [`SharedAlignedSlab`] bumps its reference count in O(1) with zero byte copy.
    #[inline(never)]
    pub fn try_clone(&self) -> Result<Self, StorageError> {
        if let Slab::SharedAligned { slab, byte_len } = &self.inner {
            return Ok(Self {
                inner: Slab::SharedAligned {
                    slab: slab.clone(),
                    byte_len: *byte_len,
                },
            });
        }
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

    /// Try to resize active byte length in place within existing capacity (without reallocating).
    /// Returns `true` iff this storage is uniquely mutable in place, satisfies `min_align`,
    /// and has sufficient byte capacity.
    pub(crate) fn try_reuse_capacity(
        &mut self,
        byte_len: usize,
        min_align: usize,
        zero: bool,
    ) -> bool {
        if min_align == 0 || self.allocation_alignment() < min_align {
            return false;
        }
        match &mut self.inner {
            Slab::W1(v) => {
                if byte_len > v.capacity() {
                    return false;
                }
                v.resize(byte_len, 0);
                if zero {
                    v.fill(0);
                }
                true
            }
            Slab::W2(v) => v.try_resize_in_place(byte_len, zero),
            Slab::W4(v) => v.try_resize_in_place(byte_len, zero),
            Slab::W8(v) => v.try_resize_in_place(byte_len, zero),
            Slab::Align64(v) => v.try_resize_in_place(byte_len, zero),
            Slab::Pooled(v) => v.try_resize_in_place(byte_len, zero),
            Slab::SharedAligned { slab, byte_len: bl } => {
                if let Some(p) = Arc::get_mut(&mut slab.inner) {
                    if p.try_resize_in_place(byte_len, zero) {
                        *bl = byte_len;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            Slab::External(_) | Slab::ExternalMut(_) => false,
        }
    }

    /// Whether an external owner is retained.
    #[inline]
    pub const fn is_external(&self) -> bool {
        matches!(self.inner, Slab::External(_) | Slab::ExternalMut(_))
    }

    /// Whether this storage is backed by a [`BufferPool`] lease (exclusive or shared).
    #[inline]
    pub const fn is_pooled(&self) -> bool {
        matches!(self.inner, Slab::Pooled(_) | Slab::SharedAligned { .. })
    }

    /// Whether mutation can borrow in place without copy-on-write promotion.
    #[inline]
    pub fn is_mutable_in_place(&self) -> bool {
        match &self.inner {
            Slab::External(_) => false,
            Slab::SharedAligned { slab, .. } => slab.strong_count() == 1,
            _ => true,
        }
    }

    /// Borrow an external owner with its exact concrete type.
    pub fn external_ref<S: 'static>(&self) -> Option<&S> {
        match &self.inner {
            Slab::External(e) => e.downcast_ref(),
            Slab::ExternalMut(e) => e.downcast_ref(),
            _ => None,
        }
    }

    /// Borrow a mutable external owner with its exact concrete type.
    pub fn external_mut<S: 'static>(&mut self) -> Option<&mut S> {
        match &mut self.inner {
            Slab::ExternalMut(e) => e.downcast_mut(),
            _ => None,
        }
    }

    /// Recover an immutable external owner without copying.
    pub fn into_external<S: 'static>(self) -> Result<S, Self> {
        match self.inner {
            Slab::External(e) => e.into_inner().map_err(|e| Self {
                inner: Slab::External(e),
            }),
            other => Err(Self { inner: other }),
        }
    }

    /// Recover a mutable external owner without copying.
    pub fn into_external_mut<S: 'static>(self) -> Result<S, Self> {
        match self.inner {
            Slab::ExternalMut(e) => e.into_inner().map_err(|e| Self {
                inner: Slab::ExternalMut(e),
            }),
            other => Err(Self { inner: other }),
        }
    }

    /// Exact allocation alignment when known; external owners report conservative byte alignment (`1`).
    #[inline]
    pub const fn allocation_alignment(&self) -> usize {
        match self.inner {
            Slab::W1(_) => 1,
            Slab::W2(_) => 2,
            Slab::W4(_) => 4,
            Slab::W8(_) => 8,
            Slab::Align64(_) | Slab::Pooled(_) | Slab::SharedAligned { .. } => 64,
            Slab::External(_) | Slab::ExternalMut(_) => 1,
        }
    }

    /// Byte capacity used to validate strict Vec recovery and in-place reuse.
    #[inline]
    pub fn byte_capacity(&self) -> usize {
        match &self.inner {
            Slab::W1(v) => v.capacity(),
            Slab::W2(v) => v.words.capacity() * 2,
            Slab::W4(v) => v.words.capacity() * 4,
            Slab::W8(v) => v.words.capacity() * 8,
            Slab::Align64(v) => v.capacity_bytes(),
            Slab::Pooled(v) => v.capacity_bytes(),
            Slab::SharedAligned { slab, .. } => slab.len(),
            Slab::External(v) => v.len(),
            Slab::ExternalMut(v) => v.len(),
        }
    }

    /// Active stored byte length.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.as_bytes().len()
    }

    /// Whether a word-vector cast after truncation preserves exact capacity and alignment.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn can_cast_into_vec<P: bytemuck::Pod + 'static>(&self, bytes: usize) -> bool {
        self.can_cast_vec_layout(bytes, core::mem::size_of::<P>(), core::mem::align_of::<P>())
    }

    #[inline(never)]
    pub(crate) fn can_cast_vec_layout(&self, bytes: usize, n: usize, align: usize) -> bool {
        n != 0
            && !self.is_external()
            && !matches!(
                self.inner,
                Slab::Align64(_) | Slab::Pooled(_) | Slab::SharedAligned { .. }
            )
            && self.allocation_alignment() == align
            && match &self.inner {
                Slab::W2(v) => v.is_whole(),
                Slab::W4(v) => v.is_whole(),
                Slab::W8(v) => v.is_whole(),
                _ => true,
            }
            && bytes <= self.byte_len()
            && bytes % n == 0
            && self.byte_capacity() % n == 0
            && bytes % self.word_size() == 0
    }

    fn word_size(&self) -> usize {
        match self.inner {
            Slab::W1(_) => 1,
            Slab::W2(_) => 2,
            Slab::W4(_) => 4,
            Slab::W8(_) => 8,
            _ => 1,
        }
    }

    /// Truncate the exact active byte prefix, retaining original word allocation capacity.
    pub fn truncate_bytes(&mut self, bytes: usize) {
        match &mut self.inner {
            Slab::W1(v) => v.truncate(bytes),
            Slab::W2(v) => v.truncate(bytes),
            Slab::W4(v) => v.truncate(bytes),
            Slab::W8(v) => v.truncate(bytes),
            Slab::Align64(v) => v.truncate(bytes),
            Slab::Pooled(v) => v.truncate(bytes),
            Slab::SharedAligned { byte_len, .. } => *byte_len = (*byte_len).min(bytes),
            Slab::External(v) => v.truncate(bytes),
            Slab::ExternalMut(v) => v.truncate(bytes),
        }
    }

    /// Strict zero-copy vector recovery.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn cast_into_vec<P: bytemuck::Pod + 'static>(self) -> Result<Vec<P>, Self> {
        self.into_vec_zero_copy()
    }

    /// Recover a native scalar vector without copying.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn into_sample_vec<S: StorageSample>(self) -> Result<Vec<S>, Self> {
        self.into_vec_zero_copy()
    }
}

#[inline(never)]
fn gather_rows(
    min_align: usize,
    total: usize,
    rows: &mut dyn Iterator<Item = &[u8]>,
) -> Result<PixelStorage, StorageError> {
    let mut slab = PixelStorage::zeroed_aligned(min_align, total)?;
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

impl Clone for PixelStorage {
    #[inline(never)]
    fn clone(&self) -> Self {
        self.try_clone()
            .expect("PixelStorage clone allocation failed")
    }
}

impl ByteStorage for PixelStorage {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl ByteStorageMut for PixelStorage {
    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.try_cow_bytes_mut()
            .expect("PixelStorage CoW allocation failed")
    }
}

impl fmt::Debug for PixelStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PixelStorage")
            .field("bytes", &self.byte_len())
            .field("align", &self.allocation_alignment())
            .finish()
    }
}

#[cfg(test)]
mod word8_internal_tests {
    use super::{PixelStorage, Slab, Word8};
    use alloc::{vec, vec::Vec};

    #[test]
    fn word8_layout_and_native_slack_capacity_roundtrips() {
        assert_eq!(core::mem::size_of::<Word8>(), 8);
        assert_eq!(core::mem::align_of::<Word8>(), 8);
        for cap in 1..33 {
            for len in 0..=cap {
                let mut v = Vec::<f64>::with_capacity(cap);
                v.resize(len, -1.25);
                let ptr = v.as_ptr();
                let capacity = v.capacity();
                let slab = PixelStorage::adopt_vec(v, 1).unwrap();
                assert_eq!(slab.allocation_alignment(), core::mem::align_of::<f64>());
                let v = slab.into_vec_zero_copy::<f64>().unwrap();
                assert_eq!(v.as_ptr(), ptr);
                assert_eq!(v.capacity(), capacity);
                assert_eq!(v.len(), len);
                assert!(v.iter().all(|v| *v == -1.25));
            }
            let mut v = Vec::<u64>::with_capacity(cap);
            v.resize(cap / 2, u64::MAX - 7);
            let ptr = v.as_ptr();
            let capacity = v.capacity();
            let slab = PixelStorage::adopt_vec(v, 1).unwrap();
            assert_eq!(slab.allocation_alignment(), core::mem::align_of::<u64>());
            let v = slab.into_vec_zero_copy::<u64>().unwrap();
            assert_eq!(v.as_ptr(), ptr);
            assert_eq!(v.capacity(), capacity);
            assert!(v.iter().all(|v| *v == u64::MAX - 7));
        }
        assert!(matches!(
            PixelStorage::zeroed_aligned(8, 9).unwrap().inner,
            Slab::W8(_)
        ));
    }

    #[test]
    fn word_slabs_keep_exact_logical_lengths_and_refuse_partial_vec_casts() {
        for (align, bytes) in [(2, 3), (4, 6), (8, 9), (64, 9)] {
            let mut slab = PixelStorage::zeroed_aligned(align, bytes).unwrap();
            assert_eq!(slab.byte_len(), bytes);
            assert_eq!(slab.as_bytes(), vec![0; bytes]);
            assert_eq!(slab.try_cow_bytes_mut().unwrap().len(), bytes);
            slab.try_cow_bytes_mut().unwrap()[bytes - 1] = 17;
            assert_eq!(slab.try_clone().unwrap().as_bytes(), slab.as_bytes());
            let capacity = slab.byte_capacity();
            slab.truncate_bytes(5);
            assert_eq!(slab.byte_len(), bytes.min(5));
            assert_eq!(slab.as_bytes().len(), bytes.min(5));
            slab.truncate_bytes(usize::MAX); // truncation cannot grow a logical prefix
            assert_eq!(slab.byte_len(), bytes.min(5));
            slab.truncate_bytes(1);
            assert_eq!(slab.byte_len(), 1);
            assert_eq!(slab.try_cow_bytes_mut().unwrap().len(), 1);
            if align != 64 {
                assert_eq!(slab.byte_capacity(), capacity);
            }
        }
        let a = PixelStorage::zeroed_aligned(2, 3).unwrap();
        assert!(!a.can_cast_into_vec::<u16>(2));
        let a = a.into_vec_zero_copy::<u16>().unwrap_err();
        assert_eq!(a.byte_len(), 3);
        let b = PixelStorage::zeroed_aligned(4, 6)
            .unwrap()
            .into_vec_zero_copy::<u32>()
            .unwrap_err();
        assert_eq!(b.byte_len(), 6);
        let c = PixelStorage::zeroed_aligned(8, 9)
            .unwrap()
            .into_vec_zero_copy::<Word8>()
            .unwrap_err();
        assert_eq!(c.byte_len(), 9);
        let mut full = PixelStorage::zeroed_aligned(8, 17).unwrap();
        full.truncate_bytes(16);
        assert!(full.can_cast_into_vec::<Word8>(16));
        assert_eq!(full.into_vec_zero_copy::<Word8>().unwrap().len(), 2);
        assert_eq!(
            PixelStorage::zeroed_aligned(2, 4)
                .unwrap()
                .into_vec_zero_copy::<u16>()
                .unwrap(),
            [0; 2]
        );
        assert_eq!(
            PixelStorage::zeroed_aligned(4, 8)
                .unwrap()
                .into_vec_zero_copy::<u32>()
                .unwrap(),
            [0; 2]
        );
    }
}
