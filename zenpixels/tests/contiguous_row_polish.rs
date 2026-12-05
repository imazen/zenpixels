//! Exact contiguous row bounds, including 32-bit checked offset arithmetic.
#[cfg(not(target_arch = "wasm32"))]
use std::panic::{AssertUnwindSafe, catch_unwind};
use zenpixels::*;

#[cfg(not(target_arch = "wasm32"))]
fn row_oob(f: impl FnOnce()) {
    let error = catch_unwind(AssertUnwindSafe(f)).expect_err("invalid row was accepted");
    let message = error
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| error.downcast_ref::<String>().map(String::as_str));
    assert_eq!(message, Some("grid row out of bounds"));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn contiguous_row_oob_is_shared_and_does_not_wrap() {
    for (w, h) in [(1, 1), (2, 3)] {
        let stride = 12;
        let data = vec![19; (h as usize - 1) * stride + w as usize * 3];
        let view = PixelView::new(&data, w, h, stride, &formats::RGB8_SRGB).unwrap();
        let typed = view.try_typed_grid::<[u8; 3]>().unwrap();
        let grid = GridView::new(&data, w, h, stride, SampleLayout::RGB8).unwrap();
        let any = grid.as_any_view();
        let plane_format = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
        let plane = PlaneView::new(&data, w * 3, h, stride, plane_format).unwrap();
        let mut bytes = data.clone();
        let mut mutable = PixelViewMut::new(&mut bytes, w, h, stride, &formats::RGB8_SRGB).unwrap();
        for y in [h, u32::MAX] {
            row_oob(|| {
                let _ = view.row(y);
            });
            row_oob(|| {
                let _ = typed.row(y);
            });
            row_oob(|| {
                let _ = grid.row(y);
            });
            row_oob(|| {
                let _ = grid.row_bytes_slice(y);
            });
            row_oob(|| {
                let _ = any.row(y);
            });
            row_oob(|| {
                let _ = any.row_bytes_slice(y);
            });
            row_oob(|| {
                let _ = plane.row(y);
            });
            row_oob(|| {
                let _ = mutable.row_mut(y);
            });
            let mut plane_data = data.clone();
            let mut plane_mut =
                PlaneViewMut::new(&mut plane_data, w * 3, h, stride, plane_format).unwrap();
            row_oob(|| {
                let _ = plane_mut.row(y);
            });
            row_oob(|| {
                let _ = plane_mut.row_mut(y);
            });
            // Owned storage deliberately includes trailing whole rows beyond the crop.
            let mut owned =
                GridBuf::from_slab(Slab::W1(vec![0; 128]), 7, w, h, stride, SampleLayout::RGB8)
                    .unwrap();
            row_oob(|| {
                let _ = owned.row(y);
            });
            assert_eq!(
                *owned.try_row_mut(y).unwrap_err().error(),
                BufferError::OutOfBounds
            );
            let mut pixel = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
            row_oob(|| {
                let _ = pixel.row(y);
            });
            row_oob(|| {
                let _ = pixel.row_mut(y);
            });
            let mut plane = PlaneBuf::new_zeroed(w, h, plane_format).unwrap();
            row_oob(|| {
                let _ = plane.row(y);
            });
            row_oob(|| {
                let _ = plane.row_mut(y);
            });
        }
    }
}

#[test]
fn contiguous_rows_keep_exact_pixels_pointers_and_four_word_typed_proof() {
    assert_eq!(
        core::mem::size_of::<TypedGridView<'_, [f32; 4]>>(),
        4 * core::mem::size_of::<usize>()
    );
    for (w, h) in [(1, 1), (2, 3)] {
        let mut data = vec![19; (h as usize - 1) * 12 + w as usize * 3];
        let view = PixelView::new(&data, w, h, 12, &formats::RGB8_SRGB).unwrap();
        let typed = view.try_typed_grid::<[u8; 3]>().unwrap();
        for y in 0..h {
            assert_eq!(view.row(y), vec![19; w as usize * 3]);
            assert!(core::ptr::eq(
                view.row(y).as_ptr(),
                typed.row(y).as_ptr().cast::<u8>()
            ));
        }
        let mut mutable = GridViewMut::new(&mut data, w, h, 12, SampleLayout::RGB8).unwrap();
        mutable.row_mut(h - 1)[0] = 77;
        assert_eq!(mutable.row(h - 1)[0], 77);
    }
}
