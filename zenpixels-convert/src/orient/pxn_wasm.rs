use archmage::intrinsics::wasm32::{
    i16x8_shuffle, i32x4_shuffle, i64x2_shuffle, v128, v128_load, v128_store,
};
use archmage::{Wasm128Token, attune};

use super::{Orientation, PixelSlice, PixelSliceMut, transpose_edges};

pub(super) fn transpose2_wasm(
    token: Wasm128Token,
    src: &PixelSlice<'_>,
    dst: &mut PixelSliceMut<'_>,
    orientation: Orientation,
    w: u32,
    h: u32,
) {
    match orientation {
        Orientation::Transpose => transpose2_blocks::<false, false>(token, src, dst, w, h),
        Orientation::Rotate90 => transpose2_blocks::<false, true>(token, src, dst, w, h),
        Orientation::Rotate270 => transpose2_blocks::<true, false>(token, src, dst, w, h),
        Orientation::Transverse => transpose2_blocks::<true, true>(token, src, dst, w, h),
        _ => unreachable!("only axis-swapping orientations reach the SIMD transpose"),
    }
    transpose_edges::<2>(src, dst, orientation, w, h, w & !7, h & !7);
}

/// Hold an 8×8 block in registers. Reversed row loads place clockwise
/// output in its final order without a separate vector reversal.
#[attune(wasm128)]
fn transpose2_blocks<const FLIP_ROWS: bool, const FLIP_COLS: bool>(
    _token: Wasm128Token,
    src: &PixelSlice<'_>,
    dst: &mut PixelSliceMut<'_>,
    w: u32,
    h: u32,
) {
    let (width, height) = (w as usize, h as usize);
    let src_stride = src.stride_bytes();
    let dst_stride = dst.stride_bytes();
    let src = src.as_bytes();
    let dst = dst.as_bytes_mut();

    for y in (0..height & !7).step_by(8) {
        let out_x = if FLIP_COLS { height - y - 8 } else { y };
        for x in (0..width & !7).step_by(8) {
            let rows = core::array::from_fn(|i| {
                let row = if FLIP_COLS { y + 7 - i } else { y + i };
                let offset = row * src_stride + x * 2;
                v128_load::<[u8; 16]>(src[offset..].first_chunk().unwrap())
            });
            for (i, column) in transpose_8x8(rows).into_iter().enumerate() {
                let out_y = if FLIP_ROWS { width - 1 - x - i } else { x + i };
                let offset = out_y * dst_stride + out_x * 2;
                v128_store::<[u8; 16]>(dst[offset..].first_chunk_mut().unwrap(), column);
            }
        }
    }
}

#[inline(always)]
fn transpose_8x8(rows: [v128; 8]) -> [v128; 8] {
    // Interleave pairs of 16-bit samples, then pairs and quads of rows.
    let [a, b, c, d, e, f, g, h] = rows;
    let ab_lo = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b);
    let ab_hi = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b);
    let cd_lo = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(c, d);
    let cd_hi = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(c, d);
    let ef_lo = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(e, f);
    let ef_hi = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(e, f);
    let gh_lo = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(g, h);
    let gh_hi = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(g, h);

    let top01 = i32x4_shuffle::<0, 4, 1, 5>(ab_lo, cd_lo);
    let top23 = i32x4_shuffle::<2, 6, 3, 7>(ab_lo, cd_lo);
    let top45 = i32x4_shuffle::<0, 4, 1, 5>(ab_hi, cd_hi);
    let top67 = i32x4_shuffle::<2, 6, 3, 7>(ab_hi, cd_hi);
    let bottom01 = i32x4_shuffle::<0, 4, 1, 5>(ef_lo, gh_lo);
    let bottom23 = i32x4_shuffle::<2, 6, 3, 7>(ef_lo, gh_lo);
    let bottom45 = i32x4_shuffle::<0, 4, 1, 5>(ef_hi, gh_hi);
    let bottom67 = i32x4_shuffle::<2, 6, 3, 7>(ef_hi, gh_hi);
    [
        i64x2_shuffle::<0, 2>(top01, bottom01),
        i64x2_shuffle::<1, 3>(top01, bottom01),
        i64x2_shuffle::<0, 2>(top23, bottom23),
        i64x2_shuffle::<1, 3>(top23, bottom23),
        i64x2_shuffle::<0, 2>(top45, bottom45),
        i64x2_shuffle::<1, 3>(top45, bottom45),
        i64x2_shuffle::<0, 2>(top67, bottom67),
        i64x2_shuffle::<1, 3>(top67, bottom67),
    ]
}

pub(super) fn transpose4_wasm(
    token: Wasm128Token,
    src: &PixelSlice<'_>,
    dst: &mut PixelSliceMut<'_>,
    orientation: Orientation,
    w: u32,
    h: u32,
) {
    match orientation {
        Orientation::Transpose => transpose4_blocks::<false, false>(token, src, dst, w, h),
        Orientation::Rotate90 => transpose4_blocks::<false, true>(token, src, dst, w, h),
        Orientation::Rotate270 => transpose4_blocks::<true, false>(token, src, dst, w, h),
        Orientation::Transverse => transpose4_blocks::<true, true>(token, src, dst, w, h),
        _ => unreachable!("only axis-swapping orientations reach the SIMD transpose"),
    }
    transpose_edges::<4>(src, dst, orientation, w, h, w & !3, h & !3);
}

/// Transpose four pixels per vector. Fold column reversal into the final
/// shuffle so complete blocks go straight from vector loads to vector stores.
#[attune(wasm128)]
fn transpose4_blocks<const FLIP_ROWS: bool, const FLIP_COLS: bool>(
    _token: Wasm128Token,
    src: &PixelSlice<'_>,
    dst: &mut PixelSliceMut<'_>,
    w: u32,
    h: u32,
) {
    let (width, height) = (w as usize, h as usize);
    let src_stride = src.stride_bytes();
    let dst_stride = dst.stride_bytes();
    let src = src.as_bytes();
    let dst = dst.as_bytes_mut();

    for y in (0..height & !3).step_by(4) {
        let out_x = if FLIP_COLS { height - y - 4 } else { y };
        for x in (0..width & !3).step_by(4) {
            let [a, b, c, d]: [v128; 4] = core::array::from_fn(|row| {
                let offset = (y + row) * src_stride + x * 4;
                v128_load::<[u8; 16]>(src[offset..].first_chunk().unwrap())
            });
            let ab_lo = i32x4_shuffle::<0, 4, 1, 5>(a, b);
            let ab_hi = i32x4_shuffle::<2, 6, 3, 7>(a, b);
            let cd_lo = i32x4_shuffle::<0, 4, 1, 5>(c, d);
            let cd_hi = i32x4_shuffle::<2, 6, 3, 7>(c, d);
            let rows = if FLIP_COLS {
                [
                    i32x4_shuffle::<5, 4, 1, 0>(ab_lo, cd_lo),
                    i32x4_shuffle::<7, 6, 3, 2>(ab_lo, cd_lo),
                    i32x4_shuffle::<5, 4, 1, 0>(ab_hi, cd_hi),
                    i32x4_shuffle::<7, 6, 3, 2>(ab_hi, cd_hi),
                ]
            } else {
                [
                    i32x4_shuffle::<0, 1, 4, 5>(ab_lo, cd_lo),
                    i32x4_shuffle::<2, 3, 6, 7>(ab_lo, cd_lo),
                    i32x4_shuffle::<0, 1, 4, 5>(ab_hi, cd_hi),
                    i32x4_shuffle::<2, 3, 6, 7>(ab_hi, cd_hi),
                ]
            };
            for (lane, row) in rows.into_iter().enumerate() {
                let out_y = if FLIP_ROWS {
                    width - 1 - x - lane
                } else {
                    x + lane
                };
                let offset = out_y * dst_stride + out_x * 4;
                v128_store::<[u8; 16]>(dst[offset..].first_chunk_mut().unwrap(), row);
            }
        }
    }
}
