#![cfg(all(feature = "allocator-api", feature = "std"))]
#![forbid(unsafe_code)]
#![allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+

use std::alloc::System;
use std::sync::Arc;

use zenpixels::{
    PixelBuf, PixelFormat, PixelViewMut, PlanarBuf, PlanarViewMut, PlaneBuf, PlaneFormat,
    PlaneRole, PlaneViewMut, RowAlign, SampleType, TypedGridBuf, TypedGridViewMut, formats,
};

#[test]
fn custom_allocator_vec_box_arc_external_storage_roundtrip() {
    // 1. Vec<u16, System> directly into PixelBuf::from_external_mut + zero-copy recovery
    let mut vec_sys: Vec<u16, System> = Vec::new_in(System);
    vec_sys.extend_from_slice(&[100u16, 200, 300, 400, 500, 600]);
    let orig_ptr = vec_sys.as_ptr() as usize;

    let mut buf = PixelBuf::from_external_mut(vec_sys, 2, 1, 12, PixelFormat::RGB16_SRGB).unwrap();
    assert_eq!(
        buf.row_samples::<u16>(0).unwrap().as_ptr() as usize,
        orig_ptr
    );
    assert_eq!(
        buf.row_samples::<u16>(0).unwrap(),
        &[100, 200, 300, 400, 500, 600]
    );
    buf.as_view_mut().row_mut(0)[0..2].copy_from_slice(&999u16.to_ne_bytes());

    let recovered: Vec<u16, System> = buf.into_external_mut().ok().unwrap();
    assert_eq!(recovered.as_ptr() as usize, orig_ptr);
    assert_eq!(recovered[0], 999);

    // 2. Box<[u16], System> directly into PlaneBuf::from_external_mut
    let box_sys: Box<[u16], System> = recovered.into_boxed_slice();
    let box_ptr = box_sys.as_ptr() as usize;
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let plane = PlaneBuf::from_external_mut(box_sys, 3, 2, 6, y_fmt).unwrap();
    assert_eq!(plane.row_as::<u16>(0).unwrap().as_ptr() as usize, box_ptr);
    let recovered_box: Box<[u16], System> = plane.into_external_mut().ok().unwrap();
    assert_eq!(recovered_box.as_ptr() as usize, box_ptr);

    // 3. Arc<Vec<u16, System>> shared immutable external storage
    let mut shared_vec: Vec<u16, System> = Vec::new_in(System);
    shared_vec.extend_from_slice(&[10u16, 20, 30, 40]);
    let shared_ptr = shared_vec.as_ptr() as usize;
    let arc_vec = Arc::new(shared_vec);
    let shared_plane = PlaneBuf::from_external(Arc::clone(&arc_vec), 2, 2, 4, y_fmt).unwrap();
    assert_eq!(
        shared_plane.row_as::<u16>(0).unwrap().as_ptr() as usize,
        shared_ptr
    );
    let recovered_arc: Arc<Vec<u16, System>> = shared_plane.into_external().ok().unwrap();
    assert!(Arc::ptr_eq(&recovered_arc, &arc_vec));
}

#[test]
fn pixel_plane_and_grid_in_constructors_and_recovery() {
    // PixelBuf::new_in + new_aligned_in (64B Cache64 alignment verified) + &'static System ref
    static SYS_REF: &System = &System;
    let buf_tight = PixelBuf::new_in(4, 3, PixelFormat::RGBA16_SRGB, SYS_REF).unwrap();
    assert_eq!(buf_tight.size(), (4, 3));
    assert_eq!(buf_tight.row_samples::<u16>(0).unwrap().len(), 16);

    let buf_64 =
        PixelBuf::new_aligned_in(5, 4, PixelFormat::RGBF32_LINEAR, RowAlign::Cache64, System)
            .unwrap();
    assert_eq!((buf_64.row(0).as_ptr() as usize) % 64, 0);
    assert_eq!(buf_64.size(), (5, 4));

    // PixelBuf::from_samples_in + from_typed_in
    let mut s_vec: Vec<u16, System> = Vec::new_in(System);
    s_vec.extend_from_slice(&[1u16, 2, 3, 4, 5, 6]);
    let s_ptr = s_vec.as_ptr() as usize;
    let s_buf = PixelBuf::from_samples_in(s_vec, 2, 1, PixelFormat::RGB16_SRGB).unwrap();
    assert_eq!(
        s_buf.row_samples::<u16>(0).unwrap().as_ptr() as usize,
        s_ptr
    );
    let s_back: Vec<u16, System> = s_buf.into_external_mut().ok().unwrap();
    assert_eq!(s_back.as_ptr() as usize, s_ptr);

    let mut t_vec: Vec<[u16; 3], System> = Vec::new_in(System);
    t_vec.extend_from_slice(&[[7, 8, 9], [10, 11, 12]]);
    let t_ptr = t_vec.as_ptr() as usize;
    let t_buf = PixelBuf::from_typed_in(t_vec, 2, 1, PixelFormat::RGB16_SRGB).unwrap();
    let t_back: Vec<[u16; 3], System> = t_buf.into_external_mut().ok().unwrap();
    assert_eq!(t_back.as_ptr() as usize, t_ptr);

    // PlaneBuf::new_in + new_aligned_in + from_samples_in
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let p_in = PlaneBuf::new_in(8, 4, y_fmt, System).unwrap();
    assert_eq!(p_in.size(), (8, 4));
    let p_64 = PlaneBuf::new_aligned_in(7, 3, y_fmt, RowAlign::Cache64, System).unwrap();
    assert_eq!((p_64.row(0).as_ptr() as usize) % 64, 0);

    let mut py: Vec<u16, System> = Vec::new_in(System);
    py.extend_from_slice(&[11, 22, 33, 44]);
    let py_ptr = py.as_ptr() as usize;
    let p_adopted = PlaneBuf::from_samples_in(py, 2, 2, y_fmt).unwrap();
    assert_eq!(
        p_adopted.row_as::<u16>(0).unwrap().as_ptr() as usize,
        py_ptr
    );
    let py_back: Vec<u16, System> = p_adopted.into_external_mut().ok().unwrap();
    assert_eq!(py_back.as_ptr() as usize, py_ptr);

    // TypedGridBuf::new_in + new_aligned_in + from_vec_in + into_vec_in_zero_copy
    let g_64 = TypedGridBuf::<[f32; 4]>::new_aligned_in(3, 2, RowAlign::Cache64, System).unwrap();
    assert_eq!((g_64.row(0).as_ptr() as usize) % 64, 0);

    let mut gv: Vec<u16, System> = Vec::new_in(System);
    gv.extend_from_slice(&[101, 202, 303, 404]);
    let gv_ptr = gv.as_ptr() as usize;
    let g_buf = TypedGridBuf::<u16>::from_vec_in(gv, 2, 2).unwrap();
    assert_eq!(g_buf.row(0).as_ptr() as usize, gv_ptr);
    let gv_back: Vec<u16, System> = g_buf.into_vec_in_zero_copy().ok().unwrap();
    assert_eq!(gv_back.as_ptr() as usize, gv_ptr);
    assert_eq!(gv_back.as_slice(), &[101, 202, 303, 404]);

    // PlaneBuf::into_vec_in_zero_copy preserves exact pointer.
    let mut pv: Vec<u16, System> = Vec::new_in(System);
    pv.extend_from_slice(&[5, 6, 7, 8]);
    let pv_ptr = pv.as_ptr() as usize;
    let pb_in = PlaneBuf::from_samples_in(pv, 2, 2, y_fmt).unwrap();
    let pv_back: Vec<u16, System> = pb_in.into_vec_in_zero_copy().ok().unwrap();
    assert_eq!(pv_back.as_ptr() as usize, pv_ptr);
}

#[test]
fn new_leaked_in_and_planar_custom_allocator_constructors() {
    // Non-'static local allocator reference proves new_leaked_in ties only to `'a`.
    let local_alloc = System;
    let arena: &System = &local_alloc;

    let mut px =
        PixelViewMut::new_leaked_in(5, 3, RowAlign::Cache64, &formats::RGB8_SRGB, arena).unwrap();
    assert_eq!((px.as_strided().unwrap().0.as_ptr() as usize) % 64, 0);
    assert!(px.as_view().row(0).iter().all(|&b| b == 0));
    px.row_mut(2)[0] = 77;
    assert_eq!(px.as_view().row(2)[0], 77);

    let y16 = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let mut pl = PlaneViewMut::new_leaked_in(7, 3, RowAlign::Cache64, y16, arena).unwrap();
    assert_eq!((pl.as_strided().unwrap().0.as_ptr() as usize) % 64, 0);
    pl.row_as_mut::<u16>(1).unwrap()[6] = 1234;
    assert_eq!(pl.as_view().row_as::<u16>(1).unwrap()[6], 1234);

    let mut grid =
        TypedGridViewMut::<[f32; 3]>::new_leaked_in(5, 2, RowAlign::Cache64, arena).unwrap();
    assert_eq!((grid.row(0).as_ptr() as usize) % 64, 0);
    grid.row_mut(1)[4] = [3.0, 4.0, 5.0];
    assert_eq!(grid.row(1)[4], [3.0, 4.0, 5.0]);

    // PlanarViewMut::new_leaked_in for 3-plane 4:2:0 and 7-plane multispectral (1 single bump).
    let yuv_fmts = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];
    let mut pvm3 = PlanarViewMut::new_leaked_in(8, 4, &yuv_fmts, RowAlign::Cache64, arena).unwrap();
    for p in pvm3.planes() {
        assert_eq!((p.as_strided().unwrap().0.as_ptr() as usize) % 64, 0);
    }
    pvm3.plane_mut(2).unwrap().row_mut(1)[3] = 0xAB;
    assert_eq!(pvm3.as_view().planes()[2].row(1)[3], 0xAB);

    let gen7: Vec<PlaneFormat> = (0..7u16)
        .map(|i| PlaneFormat::new(PlaneRole::Generic(i), SampleType::U8))
        .collect();
    let mut pvm7 = PlanarViewMut::new_leaked_in(4, 2, &gen7, RowAlign::Cache64, arena).unwrap();
    assert_eq!(pvm7.planes().len(), 7);
    pvm7.plane_mut(6).unwrap().row_mut(1)[3] = 0xCD;
    assert_eq!(pvm7.as_view().planes()[6].row(1)[3], 0xCD);

    // PlanarBuf::new_zeroed_in returns a mutably writable PlanarBuf (try_as_view_mut succeeds!).
    let mut pb_mut = PlanarBuf::new_zeroed_in(8, 4, &yuv_fmts, RowAlign::Cache64, System).unwrap();
    {
        let mut vm = pb_mut.try_as_view_mut().unwrap();
        vm.plane_mut(0).unwrap().row_mut(0)[0] = 99;
        vm.plane_mut(1).unwrap().row_mut(1)[1] = 88;
    }
    assert_eq!(pb_mut.plane_by_role(PlaneRole::Y).unwrap().row(0)[0], 99);
    assert_eq!(pb_mut.plane_by_role(PlaneRole::Cb).unwrap().row(1)[1], 88);

    // PlanarBuf::new_shared_slab_with_in allocates ONE 64B slab across all 6 planes!
    let gen6 = &gen7[..6];
    let shared =
        PlanarBuf::new_shared_slab_with_in(8, 2, RowAlign::Cache64, gen6, System, |views| {
            assert_eq!(views.len(), 6);
            for (i, v) in views.iter_mut().enumerate() {
                v.row_mut(0).fill((i + 1) as u8);
            }
            Ok::<(), ()>(())
        })
        .unwrap();
    let base_ptr = shared.planes()[0].as_strided().unwrap().0.as_ptr() as usize;
    assert_eq!(base_ptr % 64, 0);
    for (i, p) in shared.planes().iter().enumerate() {
        let ptr = p.as_strided().unwrap().0.as_ptr() as usize;
        assert_eq!(ptr % 64, 0);
        assert!(ptr >= base_ptr);
        assert_eq!(p.row(0)[0], (i + 1) as u8);
    }
}
