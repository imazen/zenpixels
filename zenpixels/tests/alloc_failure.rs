//! Integration test with a thread-local failing `GlobalAlloc`.
//!
//! Proves that every allocating constructor and fallback copy path in `zenpixels 0.5`
//! returns `Err(BufferError::AllocationFailed)` cleanly on OOM without panicking.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use zenpixels::{
    BandSizing, BandedBuf, BufferError, PixelBuf, PixelFormat, PixelRect, PixelSink, PlanarBuf,
    PlaneBuf, PlaneFormat, PlaneRole, RowAlign, SampleClaims, SampleType, StripSource,
};

struct FailingAlloc;

thread_local! {
    static FAIL_THRESHOLD: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[global_allocator]
static ALLOC: FailingAlloc = FailingAlloc;

unsafe impl GlobalAlloc for FailingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= FAIL_THRESHOLD.with(Cell::get) {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= FAIL_THRESHOLD.with(Cell::get) {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size >= FAIL_THRESHOLD.with(Cell::get) {
            return core::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn with_oom_above<T>(threshold: usize, f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FAIL_THRESHOLD.with(|c| c.set(usize::MAX));
        }
    }
    FAIL_THRESHOLD.with(|c| c.set(threshold));
    let _guard = Reset;
    f()
}

#[test]
fn constructors_and_copies_return_allocation_failed_on_oom() {
    // PixelBuf::new (tight)
    let err = with_oom_above(4096, || PixelBuf::new(64, 64, PixelFormat::RGBA8_SRGB)).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // PixelBuf::new_aligned (Cache64 / AlignedSamples)
    let err = with_oom_above(4096, || {
        PixelBuf::new_aligned(64, 64, PixelFormat::RGBF32_LINEAR, RowAlign::Cache64)
    })
    .unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // BandedBuf::new
    let err = with_oom_above(4096, || {
        BandedBuf::new(
            64,
            64,
            PixelFormat::RGBA8_SRGB,
            BandSizing::MaxBandBytes(8192),
        )
    })
    .unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // PlanarBuf::new
    let specs = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ];
    let err = with_oom_above(4096, || PlanarBuf::new(128, 128, &specs)).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // View fallback copy paths: try_to_tight_buf, try_contiguous_bytes
    let padded = PixelBuf::new_aligned(33, 64, PixelFormat::RGB8_SRGB, RowAlign::Cache64).unwrap();
    let err = with_oom_above(2048, || padded.as_view().to_tight_buf()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    let err = with_oom_above(2048, || padded.as_view().to_contiguous_bytes()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // try_into_vec fallback copy path (Aligned64 cannot zero-copy to Vec<u8>)
    let err = with_oom_above(2048, || padded.into_vec::<u8>()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // External immutable storage CoW promotion (`try_make_mut`) on OOM leaves buffer intact!
    let ext_backing = vec![0x5Au8; 64 * 64 * 4];
    let mut ext_buf = PixelBuf::from_external(
        std::sync::Arc::<[u8]>::from(ext_backing.into_boxed_slice()),
        64,
        64,
        64 * 4,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    let err = with_oom_above(4096, || ext_buf.make_mut()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    assert!(ext_buf.is_external());
    assert_eq!(ext_buf.as_view().row(0)[0], 0x5A);

    // Fallible CoW promotion on `sub_rows_mut` / `crop_view_mut` returns `AllocationFailed`
    // without panicking, and out-of-bounds fails BEFORE attempting CoW allocation.
    let err = with_oom_above(4096, || ext_buf.sub_rows_mut(0, 4)).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    let err =
        with_oom_above(4096, || ext_buf.crop_view_mut(PixelRect::new(0, 0, 4, 4))).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    let err =
        with_oom_above(4096, || ext_buf.crop_view_mut(PixelRect::new(100, 0, 4, 4))).unwrap_err();
    assert_eq!(*err.error(), BufferError::OutOfBounds);
    assert!(ext_buf.is_external());

    // Padded external immutable storage `into_tight_rows` returns `AllocationFailed` cleanly on OOM!
    let padded_ext = PixelBuf::from_external(
        std::sync::Arc::<[u8]>::from(vec![0x42u8; 64 * 260].into_boxed_slice()),
        64,
        64,
        260,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    let err = with_oom_above(4096, || padded_ext.into_tight_rows()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // PlaneBuf::from_external CoW promotion (`try_cow_view_mut`) on OOM leaves plane intact!
    let mut ext_plane = PlaneBuf::from_external(
        std::sync::Arc::<[u8]>::from(vec![0x33u8; 128 * 64].into_boxed_slice()),
        128,
        64,
        128,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let err = with_oom_above(4096, || ext_plane.try_cow_view_mut()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    let err =
        with_oom_above(4096, || ext_plane.crop_view_mut(PixelRect::new(0, 0, 4, 4))).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    assert_eq!(ext_plane.as_view().row(0)[0], 0x33);

    // BandedBuf::from_view and multi-band into_buf OOM paths
    let src_big = PixelBuf::new(64, 64, PixelFormat::RGBA8_SRGB).unwrap();
    let err = with_oom_above(4096, || {
        BandedBuf::from_view(&src_big.as_view(), BandSizing::MaxBandBytes(8192))
    })
    .unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    let banded = BandedBuf::from_view(&src_big.as_view(), BandSizing::MaxBandBytes(4096)).unwrap();
    assert!(banded.band_count() > 1);
    let err = with_oom_above(8192, || banded.into_buf()).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);

    // PixelSink::sink_row_mut on immutable external PixelBuf returns AllocationFailed without
    // panicking or clearing prior attached claims/storage.
    let mut ext_sink = PixelBuf::from_external(
        std::sync::Arc::<[u8]>::from(vec![0x77u8; 64 * 64 * 4].into_boxed_slice()),
        64,
        64,
        64 * 4,
        PixelFormat::RGBA8_SRGB,
    )
    .unwrap();
    ext_sink.assume_claims(SampleClaims::NONE.with_all_opaque(true));
    let err = with_oom_above(4096, || ext_sink.sink_row_mut(0)).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    assert!(ext_sink.is_external());
    assert!(ext_sink.attached_claims().all_opaque);
    assert_eq!(ext_sink.as_view().row(0)[0], 0x77);

    // PixelSink::sink_row_mut on single-band external BandedBuf returns AllocationFailed cleanly.
    let mut ext_banded = BandedBuf::from_buf(ext_sink, BandSizing::RowsPerBand(64)).unwrap();
    assert_eq!(ext_banded.band_count(), 1);
    assert!(ext_banded.attached_claims().all_opaque);
    let err = with_oom_above(4096, || ext_banded.sink_row_mut(0)).unwrap_err();
    assert_eq!(*err.error(), BufferError::AllocationFailed);
    assert!(ext_banded.attached_claims().all_opaque);
    assert_eq!(ext_banded.row(0)[0], 0x77);
}

#[test]
fn five_primary_plane_borrows_crops_strips_and_windows_allocate_nothing() {
    let formats = [
        PlaneRole::Cyan,
        PlaneRole::Magenta,
        PlaneRole::Yellow,
        PlaneRole::Key,
        PlaneRole::Alpha,
    ]
    .map(|r| PlaneFormat::new(r, SampleType::U16));
    let mut owned = PlanarBuf::new(9, 11, &formats).unwrap();
    let borrowed = with_oom_above(1, || {
        let view = owned.as_view();
        let crop = view.crop(PixelRect::new(1, 1, 7, 9)).unwrap();
        let rows = crop.sub_rows(1, 5).unwrap();
        let mut windows = rows
            .windows(zenpixels::WindowedConfig::new(2, 3).unwrap())
            .unwrap();
        let window = windows.next_window().unwrap().unwrap();
        (
            rows.planes().len(),
            window.window.as_view().planes().unwrap().len(),
            core::ptr::eq(
                rows.planes()[0].row(0).as_ptr(),
                owned.planes()[0].row(2)[2..].as_ptr(),
            ),
        )
    });
    assert_eq!(borrowed, (5, 5, true));
    let mut view = owned.as_view_mut();
    let widths = with_oom_above(1, || {
        let mut crop = view.crop_mut(PixelRect::new(1, 1, 7, 9)).unwrap();
        let rows = crop.sub_rows_mut(1, 5).unwrap();
        (rows.width(), rows.planes().len())
    });
    assert_eq!(widths, (7, 5));
}

#[test]
fn resident_seam_stitching_returns_allocation_failure() {
    let bands = BandedBuf::new(11, 19, PixelFormat::RGB8_SRGB, BandSizing::RowsPerBand(5)).unwrap();
    let mut windows = bands
        .windows(zenpixels::WindowedConfig::new(4, 3).unwrap())
        .unwrap();
    let error = with_oom_above(128, || windows.next_window()).unwrap_err();
    assert_eq!(*error.error(), BufferError::AllocationFailed);
    assert_eq!(windows.next_window().unwrap().unwrap().core_start_y, 0);
}

#[test]
fn complete_raster_info_and_resident_strip_borrow_allocate_nothing() {
    let packed = PixelBuf::new(7, 9, PixelFormat::RGB8_SRGB).unwrap();
    let values = with_oom_above(1, || {
        let raster: zenpixels::RasterView<'_> = packed.as_view().into();
        let info = raster.info();
        let mut strips = raster.strips(3).unwrap();
        let entry = strips.next_strip().unwrap().unwrap();
        (info.width, info.height, entry.strip.height())
    });
    assert_eq!(values, (7, 9, 3));
}

#[test]
fn strict_vector_refusal_never_allocates_even_for_zero_sized_output() {
    let mut bytes = Vec::with_capacity(10);
    bytes.extend_from_slice(&[1u8, 2, 3, 4, 5, 6]);
    let b = PixelBuf::from_bytes(bytes, 2, 1, PixelFormat::RGB8_SRGB).unwrap();
    let ptr = b.row(0).as_ptr();
    let b = with_oom_above(1, || b.into_vec_zero_copy::<[u8; 3]>().unwrap_err());
    assert_eq!(b.row(0).as_ptr(), ptr);
    assert_eq!(b.storage().byte_capacity(), 10);
    let b = with_oom_above(1, || b.into_vec_zero_copy::<[u8; 0]>().unwrap_err());
    assert_eq!(b.row(0), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(b.row(0).as_ptr(), ptr);
}
