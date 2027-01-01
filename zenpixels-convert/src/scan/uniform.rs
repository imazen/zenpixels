//! Early-exit active-pixel uniformity scan across layouts, bit packings, strides, and bands.
//!
//! Uses two compact, zero-allocation hot paths:
//! 1. Full active bytes (all `BitPacking::Full` non-padding formats plus full-word
//!    bitfields like `RGB565`/`RGB10A2`): overlapping `memcmp` on active bytes.
//! 2. Masked repeating bytes (all `Rgbx`/`Bgrx` widths `U8..F64`, partial bitfields,
//!    and power-of-two `Lsb`/`Msb`/`Shifted` layouts): one unified `(v & mask) == target`
//!    SIMD kernel (`v3`, `neon`, `wasm128`) plus a compact `u64` scalar fallback.

use archmage::prelude::*;
use zenpixels::{PixelView, SampleLayout, SampleType};

pub(super) fn is_uniform(view: &PixelView<'_>) -> bool {
    let w = view.width() as usize;
    let h = view.height() as usize;
    if w == 0 || h == 0 || (w == 1 && h == 1) {
        return true;
    }

    let layout = view.format().layout();
    let bpp = layout.bytes_per_pixel();
    if layout.packing().is_full() && !layout.order().has_padding_slot() {
        return is_uniform_full_bytes(view, bpp);
    }

    is_uniform_masked(view, layout, bpp)
}

/// Overlapping `memcmp`: `bytes[bpp..] == bytes[..len - bpp]` holds iff every `bpp`-byte
/// pixel equals pixel 0 (provable by induction on pixel index).
#[inline(never)]
fn is_uniform_full_bytes(view: &PixelView<'_>, bpp: usize) -> bool {
    if let Some(bytes) = view.as_contiguous_bytes() {
        return bytes_repeating(bytes, bpp);
    }
    let first_row = view.row(0);
    if !bytes_repeating(first_row, bpp) {
        return false;
    }
    for y in 1..view.height() {
        if view.row(y) != first_row {
            return false;
        }
    }
    true
}

#[inline]
fn bytes_repeating(bytes: &[u8], bpp: usize) -> bool {
    let Some((_, tail)) = bytes.split_at_checked(bpp) else {
        return true;
    };
    bytes.get(..tail.len()).is_none_or(|prefix| tail == prefix)
}

#[inline(never)]
fn is_uniform_masked(view: &PixelView<'_>, layout: SampleLayout, bpp: usize) -> bool {
    let mut mask_buf = [0u8; 64];
    let Some(mask_len) = build_pixel_mask(layout, &mut mask_buf) else {
        return is_uniform_full_bytes(view, bpp);
    };
    let mask_px = &mask_buf[..mask_len];

    // Full-word bitfields (RGB565, RGB10A2) and non-canonical full Lsb/Msb have every bit active.
    if !layout.packing().is_full() && mask_px.iter().all(|&m| m == 0xFF) {
        return is_uniform_full_bytes(view, bpp);
    }

    let contiguous = view.as_contiguous_bytes();
    let first_row = contiguous.unwrap_or_else(|| view.row(0));
    let Some(first_px) = first_row.get(..mask_len) else {
        return true;
    };

    // Power-of-two pixel stride <= 32 (1, 2, 4, 8, 16, 32): covers every Rgbx/Bgrx
    // sample type (U8..F64), every Bitfields layout (U16, U32), and every 1/2/4/8-ch
    // Lsb/Msb/Shifted layout via one shared SIMD kernel.
    if mask_len <= 32 && mask_len.is_power_of_two() {
        let mut target32 = [0u8; 32];
        let mut mask32 = [0u8; 32];
        tile_masked_32(first_px, mask_px, &mut target32, &mut mask32);
        if let Some(bytes) = contiguous {
            return is_uniform_masked_32(bytes, &target32, &mask32);
        }
        for y in 0..view.height() {
            if !is_uniform_masked_32(view.row(y), &target32, &mask32) {
                return false;
            }
        }
        return true;
    }

    is_uniform_masked_general(view, contiguous, first_px, mask_px)
}

/// Fill `buf[..bpp]` with the native-endian active bitmask for one pixel using
/// `BitPacking::pack_code`, covering all current and future `BitPacking` variants.
fn build_pixel_mask(layout: SampleLayout, buf: &mut [u8; 64]) -> Option<usize> {
    let sample = layout.sample();
    let active_ch = layout
        .channels()
        .saturating_sub(usize::from(layout.order().has_padding_slot()));
    let bpp = layout.bytes_per_pixel();
    if bpp == 0 || bpp > buf.len() {
        return None;
    }

    let packing = layout.packing();
    if packing.is_full() {
        let active_bytes = active_ch * sample.byte_size();
        if active_bytes > bpp {
            return None;
        }
        for b in buf.iter_mut().take(active_bytes) {
            *b = 0xFF;
        }
        return Some(bpp);
    }

    let (word_mask, repeat_ch) = if packing.is_packed_word() {
        let mut m = 0u32;
        for c in 0..active_ch {
            m |= packing.pack_code(sample, c, u32::MAX);
        }
        (m, 1usize)
    } else {
        (packing.pack_code(sample, 0, u32::MAX), active_ch)
    };

    let (mb, elem_bytes) = match sample {
        SampleType::U8 => ([word_mask as u8, 0, 0, 0], 1usize),
        SampleType::U16 => {
            let b = (word_mask as u16).to_ne_bytes();
            ([b[0], b[1], 0, 0], 2)
        }
        SampleType::U32 => (word_mask.to_ne_bytes(), 4),
        _ => return None,
    };

    let mut dst = 0usize;
    for _ in 0..repeat_ch {
        for &byte in mb.iter().take(elem_bytes) {
            *buf.get_mut(dst)? = byte;
            dst += 1;
        }
    }
    Some(bpp)
}

/// Tile `first_px & mask_px` and `mask_px` (power-of-two length `1..=32`) to 32 bytes.
#[inline(never)]
fn tile_masked_32(first_px: &[u8], mask_px: &[u8], target32: &mut [u8; 32], mask32: &mut [u8; 32]) {
    let bpp = mask_px.len();
    if bpp == 0 || first_px.len() < bpp {
        return;
    }
    let step_mask = bpp - 1;
    for (i, (t_out, m_out)) in target32.iter_mut().zip(mask32.iter_mut()).enumerate() {
        let src = i & step_mask;
        let m = mask_px.get(src).copied().unwrap_or(0);
        let f = first_px.get(src).copied().unwrap_or(0);
        *m_out = m;
        *t_out = f & m;
    }
}

#[inline(never)]
fn is_uniform_masked_32(bytes: &[u8], target: &[u8; 32], mask: &[u8; 32]) -> bool {
    attuned!(
        is_uniform_masked_32_impl(bytes, target, mask),
        [_v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_v3_t, _neon_t, _wasm128_t, define(u8x32))]
fn is_uniform_masked_32_impl(
    token: Token,
    bytes: &[u8],
    target: &[u8; 32],
    mask: &[u8; 32],
) -> bool {
    let target_v = u8x32::load_t(token, target);
    let mask_v = u8x32::load_t(token, mask);
    let (chunks, tail) = bytes.as_chunks::<32>();
    for chunk in chunks {
        if !(u8x32::load_t(token, chunk) & mask_v)
            .simd_eq(target_v)
            .all_true()
        {
            return false;
        }
    }
    if !tail.is_empty() {
        // Because pixel stride divides 32 and `bytes.len()` is a multiple of pixel stride,
        // `bytes.len() - 32` is also pixel-aligned when `bytes.len() >= 32`.
        if let Some(last) = bytes.last_chunk::<32>() {
            if !(u8x32::load_t(token, last) & mask_v)
                .simd_eq(target_v)
                .all_true()
            {
                return false;
            }
        } else {
            for (&b, (&t, &m)) in tail.iter().zip(target.iter().zip(mask.iter())) {
                if (b & m) != t {
                    return false;
                }
            }
        }
    }
    true
}

/// Compact `u64`-wide scalar tier (avoids 32-lane byte unrolling on scalar targets).
fn is_uniform_masked_32_impl_scalar_t(
    _token: ScalarToken,
    bytes: &[u8],
    target: &[u8; 32],
    mask: &[u8; 32],
) -> bool {
    let (t_chunks, _) = target.as_chunks::<8>();
    let (m_chunks, _) = mask.as_chunks::<8>();
    let t = [
        u64::from_ne_bytes(t_chunks[0]),
        u64::from_ne_bytes(t_chunks[1]),
        u64::from_ne_bytes(t_chunks[2]),
        u64::from_ne_bytes(t_chunks[3]),
    ];
    let m = [
        u64::from_ne_bytes(m_chunks[0]),
        u64::from_ne_bytes(m_chunks[1]),
        u64::from_ne_bytes(m_chunks[2]),
        u64::from_ne_bytes(m_chunks[3]),
    ];
    let (chunks, tail) = bytes.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let lane = idx & 3;
        if (u64::from_ne_bytes(*chunk) & m[lane]) != t[lane] {
            return false;
        }
    }
    let rem_offset = (chunks.len() & 3) * 8;
    for (i, &b) in tail.iter().enumerate() {
        let pos = (rem_offset + i) & 31;
        if (b & mask[pos]) != target[pos] {
            return false;
        }
    }
    true
}

/// Non-power-of-two masked pixel stride (e.g. 3-channel RGB `P010` or `U8 Lsb(6)`).
#[cold]
#[inline(never)]
fn is_uniform_masked_general(
    view: &PixelView<'_>,
    contiguous: Option<&[u8]>,
    first_px: &[u8],
    mask_px: &[u8],
) -> bool {
    let check = |slice: &[u8]| {
        for px in slice.chunks_exact(mask_px.len()) {
            for (&b, (&f, &m)) in px.iter().zip(first_px.iter().zip(mask_px.iter())) {
                if ((b ^ f) & m) != 0 {
                    return false;
                }
            }
        }
        true
    };
    if let Some(bytes) = contiguous {
        return check(bytes);
    }
    for y in 0..view.height() {
        if !check(view.row(y)) {
            return false;
        }
    }
    true
}
