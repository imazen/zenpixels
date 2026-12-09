//! Greenfield 0.6 locked contract suite for `zenpixels`:
//! 1. Compile-time covariance (`'long: 'short`) across all 13 borrowed views.
//! 2. Zero-allocation (`allocation_counter::measure`) proofs across `BufferPool`, `as_view()`,
//!    `ImageBuf::as_view()` with groups, `GainMapImage::as_view()`, `with_format`, `crop`,
//!    `.rows()`, `.bands()`, and `try_reconfigure()`.
//! 3. 32-byte `Copy` `TypedGridView<'a, T>` accepting 100% of `RowAlign::Cache64` 3-channel RGB
//!    widths (`align_of::<T>()` check) with `try_as_imgref()` divisible-stride check.
//! 4. Unpadded tight-tail final row safety + `ExactSizeIterator` / `DoubleEndedIterator` parity
//!    on `.rows()` and `.rows_mut()` across 1-band and multi-band `PixelBuf` and `PlaneBuf`.

#[cfg(feature = "rgb-08")]
use rgb_08 as rgb;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use zenpixels::*;

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn count_allocs(f: impl FnOnce()) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    f();
    ALLOC_COUNT.with(Cell::get)
}

#[test]
fn all_borrowed_views_are_covariant_in_lifetime() {
    fn c_pixel<'long: 'short, 'short>(v: PixelView<'long>) -> PixelView<'short> {
        v
    }
    fn c_planar<'long: 'short, 'short>(v: PlanarView<'long>) -> PlanarView<'short> {
        v
    }
    fn c_plane<'long: 'short, 'short>(v: PlaneView<'long>) -> PlaneView<'short> {
        v
    }
    fn c_typed<'long: 'short, 'short>(
        v: TypedGridView<'long, [u8; 3]>,
    ) -> TypedGridView<'short, [u8; 3]> {
        v
    }
    fn c_band<'long: 'short, 'short>(v: BandView<'long>) -> BandView<'short> {
        v
    }
    fn c_plane_band<'long: 'short, 'short>(v: PlaneBandView<'long>) -> PlaneBandView<'short> {
        v
    }
    fn c_planar_band<'long: 'short, 'short>(v: PlanarBandView<'long>) -> PlanarBandView<'short> {
        v
    }
    fn c_signal<'long: 'short, 'short>(v: ImageSignalView<'long>) -> ImageSignalView<'short> {
        v
    }
    fn c_image<'long: 'short, 'short>(v: ImageView<'long>) -> ImageView<'short> {
        v
    }
    fn c_group<'long: 'short, 'short>(v: PlaneGroupView<'long>) -> PlaneGroupView<'short> {
        v
    }
    fn c_gainmap<'long: 'short, 'short>(v: GainMapView<'long>) -> GainMapView<'short> {
        v
    }
    fn c_cow<'long: 'short, 'short>(v: PixelCow<'long>) -> PixelCow<'short> {
        v
    }
    fn c_strip<'long: 'short, 'short>(v: Strip<'long>) -> Strip<'short> {
        v
    }

    let px = PixelBuf::new(4, 4, PixelFormat::RGB8_SRGB).unwrap();
    let pl = PlanarBuf::new_zeroed(
        4,
        4,
        &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
        RowAlign::Tight,
    )
    .unwrap();
    let gm_buf = PixelBuf::new(
        4,
        4,
        PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .unwrap(),
    )
    .unwrap();
    let img = ImageBuf::with_gain_map(
        px.clone(),
        gm_buf.clone(),
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
    )
    .unwrap();
    let gmi = GainMapImage::new(
        px.clone(),
        gm_buf,
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
    )
    .unwrap();

    let pv = c_pixel(px.as_view());
    let _ = c_typed(pv.try_typed_grid::<[u8; 3]>().unwrap());
    let b = c_band(pv.bands().next().unwrap());
    let _ = c_strip(Strip::Packed(b));
    let _ = c_cow(PixelCow::Borrowed(pv));
    let plv = c_planar(pl.as_view());
    let plane_v = c_plane(plv.planes()[0]);
    let _ = c_plane_band(plane_v.bands().next().unwrap());
    let _ = c_planar_band(plv.bands().next().unwrap());
    let _ = c_signal(ImageSignalView::Planar(plv));
    let iv = c_image(img.as_view());
    let _ = c_group(iv.group(0).unwrap());
    let _ = c_gainmap(gmi.as_view());
}

#[test]
fn zero_alloc_contracts_for_views_groups_gainmap_crop_reconfigure_and_warm_pool() {
    #[cfg(feature = "std")]
    {
        let pool = BufferPool::new(4 * 1024 * 1024);

        // 1. Warm BufferPool single-slab pixel checkout returns slab on drop -> 0 allocs on reuse.
        let first = pool
            .checkout_pixel_buf(64, 32, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
            .unwrap();
        drop(first);
        assert_eq!(pool.pooled_slab_count(), 1);
        let m_pixel = count_allocs(|| {
            let reused = pool
                .checkout_pixel_buf(64, 32, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
                .unwrap();
            assert_eq!(reused.width(), 64);
            assert_eq!(reused.height(), 32);
        });
        assert_eq!(
            m_pixel, 0,
            "warm BufferPool::checkout_pixel_buf allocated {m_pixel} times"
        );
        assert_eq!(pool.pooled_slab_count(), 1);

        // 2. Single-slab pooled planar video frame: checkout_planar_with shares 1 slab across Y+Cb+Cr
        // and returns that single slab to the pool when PlanarBuf drops!
        let yuv_pool = [
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
        ];
        let frame = pool
            .checkout_planar_with::<()>(64, 32, RowAlign::Cache64, &yuv_pool, |planes| {
                assert_eq!(planes.len(), 3);
                planes[0].row_mut(0)[0] = 200;
                planes[1].row_mut(0)[0] = 128;
                planes[2].row_mut(0)[0] = 130;
                Ok(())
            })
            .unwrap();
        assert_eq!(frame.planes()[0].row(0)[0], 200);
        assert_eq!(frame.planes()[1].row(0)[0], 128);
        assert_eq!(frame.planes()[2].row(0)[0], 130);
        let slabs_before_drop = pool.pooled_slab_count();
        drop(frame);
        assert_eq!(
            pool.pooled_slab_count(),
            slabs_before_drop + 1,
            "dropping shared-slab PlanarBuf must return its single slab to BufferPool"
        );
    }

    let yuv = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];

    // 3. Zero-alloc borrowing: single & banded PixelBuf, PlanarBuf, ImageBuf (with groups!),
    // GainMapImage, with_format, crop, rows, bands, try_reconfigure!
    let mut single = PixelBuf::new(16, 16, PixelFormat::RGB8_SRGB).unwrap();
    let banded =
        PixelBuf::new_banded(16, 16, PixelFormat::RGB8_SRGB, BandSizing::RowsPerBand(5)).unwrap();
    let planar = PlanarBuf::new_zeroed(16, 16, &yuv, RowAlign::Tight).unwrap();
    let gm_buf = PixelBuf::new(
        8,
        8,
        PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .unwrap(),
    )
    .unwrap();
    let img = ImageBuf::with_gain_map(
        single.clone(),
        gm_buf.clone(),
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
    )
    .unwrap();
    let gmi = GainMapImage::new(
        single.clone(),
        gm_buf,
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
    )
    .unwrap();

    let m_views = count_allocs(|| {
        let sv = single.as_view();
        let sv_p3 = sv.clone().with_format(&formats::RGB8_DISPLAY_P3).unwrap();
        let sv_crop = sv_p3.crop(PixelRect::new(2, 2, 8, 8)).unwrap();
        assert_eq!(sv_crop.rows().count(), 8);
        assert_eq!(sv_crop.bands().count(), 1);

        let bv = banded.as_view();
        let bv_crop = bv.crop(PixelRect::new(1, 3, 10, 10)).unwrap();
        assert_eq!(bv_crop.rows().count(), 10);
        assert!(bv_crop.bands().count() >= 2);

        let plv = planar.as_view();
        assert_eq!(plv.planes().len(), 3);

        // O(1) infallible zero-alloc ImageBuf::as_view() WITH groups!
        let iv = img.as_view();
        assert_eq!(iv.group_count(), 1);
        assert!(iv.gain_map().is_some());

        // Static zero-Vec GainMapImage::as_view()!
        let gmv = gmi.as_view();
        assert_eq!(gmv.base().size(), (16, 16));
        assert_eq!(gmv.gain_map().size(), (8, 8));

        // Tail-strip reuse without reallocating!
        assert!(
            single
                .try_reconfigure(16, 8, RowAlign::Tight, PixelFormat::RGB8_DISPLAY_P3)
                .is_ok()
        );
        assert_eq!(single.height(), 8);
    });
    assert_eq!(
        m_views, 0,
        "borrowed views/groups/gainmap/reconfigure allocated {m_views} times"
    );
}

#[test]
fn typed_grid_cache64_3ch_rgb_and_imgref_contract() {
    assert_eq!(
        core::mem::size_of::<TypedGridView<'_, [u8; 3]>>(),
        3 * core::mem::size_of::<usize>() + 2 * core::mem::size_of::<u32>()
    );

    // width = 5 RGB8 -> row_bytes = 15, Cache64 stride = 64 (64 % 3 != 0!).
    let mut rgb8 = PixelBuf::new_aligned(5, 4, PixelFormat::RGB8_SRGB, RowAlign::Cache64).unwrap();
    assert_eq!(rgb8.as_view().as_strided().unwrap().1, 64);
    for (y, row) in rgb8.rows_mut().enumerate() {
        for x in 0..5 {
            row[x * 3] = y as u8;
            row[x * 3 + 1] = x as u8;
            row[x * 3 + 2] = 77;
        }
    }
    let g8 = rgb8.as_view().try_typed_grid::<[u8; 3]>().unwrap();
    assert_eq!(g8.stride_bytes(), 64);
    assert_eq!(g8.row(3)[4], [3, 4, 77]);
    #[cfg(feature = "imgref-1")]
    assert!(
        g8.try_as_imgref().is_none(),
        "stride=64 is not divisible by size_of::<[u8; 3]>()=3"
    );

    // Divisible stride (PixelCache64) succeeds in try_as_imgref!
    let rgb8_px =
        PixelBuf::new_aligned(5, 4, PixelFormat::RGB8_SRGB, RowAlign::PixelCache64).unwrap();
    let g8_px = rgb8_px.as_view().try_typed_grid::<[u8; 3]>().unwrap();
    assert_eq!(g8_px.row(0).len(), 5);
    #[cfg(feature = "imgref-1")]
    assert!(g8_px.try_as_imgref().is_some());

    #[cfg(feature = "rgb-08")]
    {
        // width = 5 RGB16 -> row_bytes = 30, Cache64 stride = 64 (64 % 6 != 0, 64 % 2 == 0!).
        let rgb16 =
            PixelBuf::new_aligned(5, 3, PixelFormat::RGB16_SRGB, RowAlign::Cache64).unwrap();
        assert_eq!(rgb16.as_view().as_strided().unwrap().1, 64);
        let g16 = rgb16.as_view().try_typed_grid::<rgb::Rgb<u16>>().unwrap();
        assert_eq!(g16.row(2).len(), 5);
        #[cfg(feature = "imgref-1")]
        assert!(g16.try_as_imgref().is_none());
    }
}

#[test]
fn rows_and_rows_mut_exact_size_double_ended_and_tight_tail_safety() {
    // Tight-tail unpadded final row: 3 rows of width=2 RGB8 (6B), stride=10B -> total len = 2*10 + 6 = 26B!
    let mut raw = vec![0u8; 26];
    raw[0..6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    raw[10..16].copy_from_slice(&[11, 12, 13, 14, 15, 16]);
    raw[20..26].copy_from_slice(&[21, 22, 23, 24, 25, 26]);
    {
        let v = PixelView::new(&raw, 2, 3, 10, &formats::RGB8_SRGB).unwrap();
        let mut it = v.rows();
        assert_eq!(it.len(), 3);
        assert_eq!(it.next_back().unwrap(), &[21, 22, 23, 24, 25, 26]);
        assert_eq!(it.len(), 2);
        assert_eq!(it.next().unwrap(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(it.next_back().unwrap(), &[11, 12, 13, 14, 15, 16]);
        assert_eq!(it.len(), 0);
        assert!(it.next().is_none());
    }
    {
        let mut vm = PixelViewMut::new(&mut raw, 2, 3, 10, &formats::RGB8_SRGB).unwrap();
        let mut it = vm.rows_mut();
        assert_eq!(it.len(), 3);
        it.next_back().unwrap()[0] = 99;
        it.next().unwrap()[5] = 88;
        assert_eq!(it.len(), 1);
    }
    assert_eq!(raw[5], 88);
    assert_eq!(raw[20], 99);

    // Multi-band PixelBuf and PlaneBuf ExactSize + DoubleEnded parity.
    let mut banded =
        PixelBuf::new_banded(4, 11, PixelFormat::RGB8_SRGB, BandSizing::RowsPerBand(3)).unwrap();
    for (y, row) in banded.rows_mut().enumerate() {
        row.fill(y as u8);
    }
    let fwd: Vec<u8> = banded.rows().map(|r| r[0]).collect();
    let rev: Vec<u8> = banded.rows().rev().map(|r| r[0]).collect();
    assert_eq!(fwd, (0..11u8).collect::<Vec<_>>());
    assert_eq!(rev, (0..11u8).rev().collect::<Vec<_>>());

    let mut p_banded = PlaneBuf::new_banded(
        4,
        11,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        BandSizing::RowsPerBand(4),
    )
    .unwrap();
    for (y, row) in p_banded.rows_mut().enumerate() {
        row.fill((y + 10) as u8);
    }
    let pfwd: Vec<u8> = p_banded.rows().map(|r| r[0]).collect();
    let prev: Vec<u8> = p_banded.rows().rev().map(|r| r[0]).collect();
    assert_eq!(pfwd, (10..21u8).collect::<Vec<_>>());
    assert_eq!(prev, (10..21u8).rev().collect::<Vec<_>>());
}

#[test]
fn bump_carve_from_bytes_zero_alloc_across_all_four_mutable_views() {
    let mut backing = vec![0xAAu8; 32 * 1024];
    let yuv_fmts = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];

    let allocs = count_allocs(|| {
        // Deliberately start at a misaligned byte offset (+1) to prove forward alignment.
        let tail0 = &mut backing[1..];
        let (mut px, tail1) =
            PixelViewMut::carve_from_bytes(tail0, 5, 3, RowAlign::Cache64, &formats::RGB8_SRGB)
                .unwrap();
        assert_eq!((px.as_strided().unwrap().0.as_ptr() as usize) % 64, 0);
        assert_eq!(px.as_strided().unwrap().1, 64);
        px.row_mut(2)[0..3].copy_from_slice(&[11, 22, 33]);

        let (mut pl, tail2) = PlaneViewMut::carve_from_bytes(
            tail1,
            7,
            3,
            RowAlign::Cache64,
            PlaneFormat::new(PlaneRole::Y, SampleType::U16),
        )
        .unwrap();
        assert_eq!((pl.as_strided().unwrap().0.as_ptr() as usize) % 64, 0);
        pl.row_as_mut::<u16>(1).unwrap()[6] = 4321;

        let (mut planar, tail3) = PlanarViewMut::carve_from_bytes_with_origin(
            tail2,
            7,
            5,
            (1, 1),
            &yuv_fmts,
            RowAlign::Cache64,
        )
        .unwrap();
        assert_eq!(planar.crop_origin(), (1, 1));
        assert_eq!(planar.planes()[0].size(), (7, 5));
        assert_eq!(planar.planes()[1].size(), (4, 3));
        assert_eq!(planar.planes()[2].size(), (4, 3));
        for p in planar.planes() {
            assert_eq!((p.as_strided().unwrap().0.as_ptr() as usize) % 64, 0);
        }
        planar.plane_mut(0).unwrap().row_mut(0)[0] = 0x55;
        planar.plane_mut(1).unwrap().row_mut(2)[3] = 0x66;
        planar.plane_mut(2).unwrap().row_mut(2)[3] = 0x77;

        let (mut grid, _tail4) =
            TypedGridViewMut::<[f32; 3]>::carve_from_bytes(tail3, 5, 2, RowAlign::Cache64).unwrap();
        assert_eq!((grid.row(0).as_ptr() as usize) % 64, 0);
        grid.row_mut(1)[4] = [1.0, 2.0, 3.0];

        // Verify all 4 carved views remain disjoint and intact simultaneously.
        assert_eq!(&px.as_view().row(2)[0..3], &[11, 22, 33]);
        assert_eq!(pl.as_view().row_as::<u16>(1).unwrap()[6], 4321);
        assert_eq!(planar.as_view().planes()[0].row(0)[0], 0x55);
        assert_eq!(planar.as_view().planes()[1].row(2)[3], 0x66);
        assert_eq!(planar.as_view().planes()[2].row(2)[3], 0x77);
        assert_eq!(grid.row(1)[4], [1.0, 2.0, 3.0]);
    });
    assert_eq!(
        allocs, 0,
        "carve_from_bytes must perform 0 heap allocations"
    );

    // Undersized scratch fails cleanly with InsufficientData.
    let mut tiny = [0u8; 16];
    assert!(matches!(
        PixelViewMut::carve_from_bytes(&mut tiny, 8, 8, RowAlign::Cache64, &formats::RGB8_SRGB)
            .unwrap_err()
            .error(),
        BufferError::InsufficientData
    ));
}

#[test]
fn planar_four_inline_planes_and_spill_generic_roles_contract() {
    // InlinePlanes::Heap(Box<[T]>) must NOT grow PlanarView beyond the 4-inline-plane enum size.
    assert!(
        core::mem::size_of::<PlanarView<'_>>() <= 4 * core::mem::size_of::<PlaneView<'_>>() + 160
    );

    // 1..=3 planes (3-plane YCbCr) allocate 0 times on as_view() and crop().
    let ycbcr_fmts = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
    ];
    let ycbcr = PlanarBuf::new_zeroed(8, 6, &ycbcr_fmts, RowAlign::Tight).unwrap();
    let m3 = count_allocs(|| {
        let v = ycbcr.as_view();
        let cropped = v.crop(PixelRect::new(1, 1, 4, 3)).unwrap();
        assert_eq!(cropped.planes().len(), 3);
    });
    assert_eq!(
        m3, 0,
        "3-plane YCbCr as_view/crop must stay stack-inline (0 allocs)"
    );

    // 4-plane YCbCrA (and CMYK) stay stack-inline (0 allocs on as_view() and crop()).
    let ycbcra_fmts = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
    ];
    let ycbcra = PlanarBuf::new_zeroed(8, 6, &ycbcra_fmts, RowAlign::Tight).unwrap();
    let m4 = count_allocs(|| {
        let v = ycbcra.as_view();
        let cropped = v.crop(PixelRect::new(1, 1, 4, 3)).unwrap();
        assert_eq!(cropped.planes().len(), 4);
    });
    assert_eq!(
        m4, 0,
        "4-plane YCbCrA as_view/crop must stay stack-inline (0 allocs)"
    );

    // 5-plane CMYKA spills cleanly to Heap(Box<[T]>) while PlanarLayout stays Copy up to 5 planes.

    let cmyka_fmts = [
        PlaneFormat::new(PlaneRole::Cyan, SampleType::U8),
        PlaneFormat::new(PlaneRole::Magenta, SampleType::U8),
        PlaneFormat::new(PlaneRole::Yellow, SampleType::U8),
        PlaneFormat::new(PlaneRole::Key, SampleType::U8),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
    ];
    let cmyka_layout = PlanarLayout::new(
        &cmyka_fmts,
        ChromaSubsampling::Yuv444,
        ChromaSiting::Unknown,
    )
    .unwrap();
    assert_eq!(cmyka_layout.plane_count(), 5);
    assert!(cmyka_layout.has_alpha());
    let cmyka = PlanarBuf::new_zeroed(8, 6, &cmyka_fmts, RowAlign::Tight).unwrap();
    let cropped5 = cmyka.as_view().crop(PixelRect::new(1, 1, 4, 3)).unwrap();
    assert_eq!(cropped5.planes().len(), 5);

    // 6-plane Hexachrome: CMYK + 2 spot inks (Generic(0), Generic(1)).
    let hexachrome_fmts = [
        PlaneFormat::new(PlaneRole::Cyan, SampleType::U8),
        PlaneFormat::new(PlaneRole::Magenta, SampleType::U8),
        PlaneFormat::new(PlaneRole::Yellow, SampleType::U8),
        PlaneFormat::new(PlaneRole::Key, SampleType::U8),
        PlaneFormat::new(PlaneRole::Generic(0), SampleType::U8),
        PlaneFormat::new(PlaneRole::Generic(1), SampleType::U8),
    ];
    let mut hex = PlanarBuf::new_zeroed(6, 4, &hexachrome_fmts, RowAlign::Tight).unwrap();
    assert_eq!(hex.planes().len(), 6);
    {
        let mut vm = hex.try_as_view_mut().unwrap();
        for (i, pl) in vm.planes_mut().iter_mut().enumerate() {
            pl.row_mut(0).fill((i + 10) as u8);
        }
        let mut cropped_mut = vm.crop_mut(PixelRect::new(1, 0, 3, 2)).unwrap();
        assert_eq!(cropped_mut.planes().len(), 6);
        cropped_mut.plane_mut(5).unwrap().row_mut(1)[2] = 0xEE;
    }
    assert_eq!(
        hex.plane_by_role(PlaneRole::Generic(1)).unwrap().row(1)[3],
        0xEE
    );

    // 6-plane pooled single-slab checkout + co-banded allocation.
    let pool = BufferPool::new(4 * 1024 * 1024);
    let pooled_hex = pool
        .checkout_planar_with(8, 4, RowAlign::Cache64, &hexachrome_fmts, |views| {
            assert_eq!(views.len(), 6);
            for (i, v) in views.iter_mut().enumerate() {
                v.row_mut(0).fill((i + 1) as u8);
            }
            Ok::<(), ()>(())
        })
        .unwrap();
    assert_eq!(
        pooled_hex
            .plane_by_role(PlaneRole::Generic(0))
            .unwrap()
            .row(0)[0],
        5
    );
    assert_eq!(
        pooled_hex
            .plane_by_role(PlaneRole::Generic(1))
            .unwrap()
            .row(0)[0],
        6
    );
    drop(pooled_hex);
    #[cfg(feature = "std")]
    assert_eq!(pool.pooled_slab_count(), 1);

    let banded_hex =
        PlanarBuf::new_banded(8, 10, &hexachrome_fmts, BandSizing::RowsPerBand(4)).unwrap();
    assert_eq!(banded_hex.planes().len(), 6);
    let bands: Vec<_> = banded_hex.bands().collect();
    assert_eq!(bands.len(), 3);
    assert_eq!(bands[2].view.planes().len(), 6);

    // 8-plane multispectral + ResidentStrips streaming (must NOT truncate at 5!).
    let spectral_fmts: Vec<PlaneFormat> = (0..8u16)
        .map(|i| PlaneFormat::new(PlaneRole::Generic(i), SampleType::U16))
        .collect();
    let mut spectral = PlanarBuf::new_zeroed(4, 6, &spectral_fmts, RowAlign::Tight).unwrap();
    for (i, p) in spectral.planes_mut().iter_mut().enumerate() {
        p.as_view_mut().row_as_mut::<u16>(5).unwrap()[3] = (i as u16) + 100;
    }
    let mut strips = spectral.into_strip_source(2).unwrap();
    match strips.info().signal {
        SignalInfo::Planar(pi) => assert_eq!(pi.planes.len(), 8),
        _ => panic!("expected planar signal"),
    }
    let mut seen_rows = 0u32;
    while let Some(entry) = strips.next_strip().unwrap() {
        let pv = entry.strip.as_planar().unwrap();
        assert_eq!(pv.planes().len(), 8);
        if entry.start_y + pv.height() == 6 {
            assert_eq!(
                pv.plane_by_role(PlaneRole::Generic(7))
                    .unwrap()
                    .row_as::<u16>(pv.height() - 1)
                    .unwrap()[3],
                107
            );
        }
        seen_rows += pv.height();
    }
    assert_eq!(seen_rows, 6);

    // Duplicate Generic(idx) is rejected cleanly (and checkout_planar_with fails before init).
    let dup_fmts = [
        PlaneFormat::new(PlaneRole::Generic(2), SampleType::U8),
        PlaneFormat::new(PlaneRole::Generic(2), SampleType::U8),
    ];
    assert!(matches!(
        PlanarBuf::new_zeroed(4, 4, &dup_fmts, RowAlign::Tight)
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    ));
    let mut init_called = false;
    let bad_pool = pool.checkout_planar_with(4, 4, RowAlign::Tight, &dup_fmts, |_| {
        init_called = true;
        Ok::<(), ()>(())
    });
    assert!(bad_pool.is_err());
    assert!(
        !init_called,
        "checkout_planar_with must reject invalid roles before invoking init"
    );

    // PlanarLayout generic + mixed-family validation.
    let gen3 = PlanarLayout::new(
        &spectral_fmts[..3],
        ChromaSubsampling::Yuv444,
        ChromaSiting::Unknown,
    )
    .unwrap();
    assert_eq!(gen3.plane_count(), 3);
    assert_eq!(
        PlanarLayout::new(
            &[
                PlaneFormat::new(PlaneRole::Cyan, SampleType::U8),
                PlaneFormat::new(PlaneRole::R, SampleType::U8),
            ],
            ChromaSubsampling::Yuv444,
            ChromaSiting::Unknown,
        ),
        Err(LayoutError::MixedColorFamilies)
    );
}

#[test]
fn buffer_pool_size_class_buckets_and_plane_buf_recovery() {
    let pool = BufferPool::new(8 * 1024 * 1024);
    // Warm 4 distinct size classes.
    let b1 = pool
        .checkout_pixel_buf(32, 8, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
        .unwrap();
    let b2 = pool
        .checkout_pixel_buf(128, 32, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
        .unwrap();
    let b3 = pool
        .checkout_pixel_buf(256, 128, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
        .unwrap();
    let b4 = pool
        .checkout_pixel_buf(512, 256, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
        .unwrap();
    drop((b1, b2, b3, b4));
    #[cfg(feature = "std")]
    {
        assert_eq!(pool.pooled_slab_count(), 4);
        assert!(pool.pooled_bytes() > 0);

        // Every size class hits in O(1) with 0 heap allocations.
        let hits = count_allocs(|| {
            let h1 = pool
                .checkout_pixel_buf(32, 8, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
                .unwrap();
            let h3 = pool
                .checkout_pixel_buf(256, 128, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
                .unwrap();
            let h2 = pool
                .checkout_pixel_buf(128, 32, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
                .unwrap();
            let h4 = pool
                .checkout_pixel_buf(512, 256, RowAlign::Cache64, PixelFormat::RGBA8_SRGB)
                .unwrap();
            drop((h1, h2, h3, h4));
        });
        assert_eq!(hits, 0, "bucketed BufferPool hits allocated {hits} times");
        assert_eq!(pool.pooled_slab_count(), 4);
        pool.clear();
        assert_eq!(pool.pooled_slab_count(), 0);
        assert_eq!(pool.pooled_bytes(), 0);
    }

    // PlaneBuf zero-copy Vec<u16> recovery + fallback on strided/cropped PlaneBuf.
    let y16 = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let src: Vec<u16> = (0..16u16).collect();
    let orig_ptr = src.as_ptr() as usize;
    let plane = PlaneBuf::from_samples(src, 4, 4, y16).unwrap();
    let recovered = plane.into_vec_zero_copy::<u16>().ok().unwrap();
    assert_eq!(recovered.as_ptr() as usize, orig_ptr);
    assert_eq!(recovered.len(), 16);

    let mut padded = PlaneBuf::new_aligned(5, 3, y16, RowAlign::Cache64).unwrap();
    padded.as_view_mut().row_as_mut::<u16>(2).unwrap()[4] = 9876;
    let copied = padded.into_vec::<u16>().unwrap();
    assert_eq!(copied.len(), 15);
    assert_eq!(copied[14], 9876);

    // Unified PixelElement works unconditionally for `[u8; 3]` across PixelBuf/View/ViewMut.
    let mut pixels = vec![[1u8, 2, 3], [4, 5, 6]];
    {
        let mut vm =
            PixelViewMut::from_pixels_with_color(&mut pixels, 2, 1, ColorSpace::SRGB).unwrap();
        vm.row_mut(0)[3] = 40;
        let v = PixelView::from_pixels_with_color(&[[7u8, 8, 9]], 1, 1, ColorSpace::SRGB).unwrap();
        assert_eq!(v.row(0), &[7, 8, 9]);
    }
    let pb = PixelBuf::from_pixels_with_color(pixels, 2, 1, ColorSpace::SRGB).unwrap();
    assert_eq!(pb.row(0), &[1, 2, 3, 40, 5, 6]);
}

#[test]
fn explicit_assumed_origin_survives_as_view() {
    let buf = PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB)
        .unwrap()
        .with_origin(ColorOrigin::assumed());
    assert_eq!(buf.as_view().origin(), Some(&ColorOrigin::assumed()));
    assert_eq!(buf.as_view().origin().unwrap().kind(), OriginKind::Assumed);
}
