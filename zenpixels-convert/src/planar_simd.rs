//! Native-width SIMD planar reconstruction kernels (`f32x8` on x86-64 V3,
//! `f32x4` on AArch64 NEON / WebAssembly SIMD128).
//!
//! Zero heap allocation (64-pixel stack tiles), `#![forbid(unsafe_code)]`,
//! zero nested `fn` inside x86-64 `#[target_feature]` bodies, and **0-bit
//! identical** to the scalar reference in `planar.rs` (exact IEEE division for
//! narrow/full scaling, horizontal-then-vertical bilinear interpolation with
//! separate multiply/add — no FMA — and `IntConvert::trunc().non_negative_finite()`
//! after `+ 0.5`).

use archmage::ScalarToken;
use magetypes::numerics::IntConvert;
use zenpixels::{BitPacking, ChannelOrder, PlaneFormat, SampleType};

use crate::planar::{
    DstWriter, read_alpha, read_plane_code, read_plane_f32, sample_chroma_bilinear,
};

const TRUNC_NONNEG: u32 = IntConvert::new().trunc().non_negative_finite().bits();
const TILE: usize = 64;

/// Decoded per-plane SIMD load format for unpacked `U8` / `U16` / `F32` planes.
#[derive(Clone, Copy)]
pub(crate) enum SimdPlaneKind {
    U8Full,
    U16Full,
    U16ShiftMask { shift: u8, mask: u16 },
    F32Full,
}

impl SimdPlaneKind {
    pub(crate) fn from_spec(spec: PlaneFormat) -> Option<Self> {
        if spec.packing().is_packed_word() {
            return None;
        }
        match (spec.sample(), spec.packing()) {
            (SampleType::U8, BitPacking::Full) => Some(Self::U8Full),
            (SampleType::U16, BitPacking::Full) => Some(Self::U16Full),
            (SampleType::U16, BitPacking::Lsb { bits }) => {
                let b = bits.get();
                let mask = if b >= 16 { u16::MAX } else { (1u16 << b) - 1 };
                Some(Self::U16ShiftMask { shift: 0, mask })
            }
            (SampleType::U16, BitPacking::Msb { bits }) => {
                let b = bits.get();
                let shift = 16u8.saturating_sub(b);
                let mask = if b >= 16 { u16::MAX } else { (1u16 << b) - 1 };
                Some(Self::U16ShiftMask { shift, mask })
            }
            (SampleType::U16, BitPacking::Shifted { bits, shift }) => {
                let s = shift.get();
                if s >= 16 {
                    return None;
                }
                let b = bits.get();
                let mask = if b >= 16 { u16::MAX } else { (1u16 << b) - 1 };
                Some(Self::U16ShiftMask { shift: s, mask })
            }
            (SampleType::F32, BitPacking::Full) => Some(Self::F32Full),
            _ => None,
        }
    }
}

/// Parameters for one row of SIMD `Ncl` YCbCr reconstruction.
pub(crate) struct YcbcrNclRowParams<'a> {
    pub w: u32,
    pub ox: u32,
    pub y_spec: PlaneFormat,
    pub y_kind: SimdPlaneKind,
    pub y_row: &'a [u8],
    pub y_off: f32,
    pub y_span: f32,
    pub cb_spec: PlaneFormat,
    pub cb_kind: SimdPlaneKind,
    pub cb_row0: &'a [u8],
    pub cb_row1: &'a [u8],
    pub cb_ty: f32,
    pub cb_hx: u8,
    pub cb_dx: f32,
    pub cb_ox0: u32,
    pub cb_w_max: u32,
    pub cb_comp: usize,
    pub cb_mid: f32,
    pub cb_span: f32,
    pub cr_spec: PlaneFormat,
    pub cr_kind: SimdPlaneKind,
    pub cr_row0: &'a [u8],
    pub cr_row1: &'a [u8],
    pub cr_ty: f32,
    pub cr_hx: u8,
    pub cr_dx: f32,
    pub cr_ox0: u32,
    pub cr_w_max: u32,
    pub cr_comp: usize,
    pub cr_mid: f32,
    pub cr_span: f32,
    pub semi: bool,
    pub bilinear: bool,
    pub cr_to_r: f32,
    pub cb_to_b: f32,
    pub cr_to_g: f32,
    pub cb_to_g: f32,
    pub alpha_row: Option<(PlaneFormat, SimdPlaneKind, &'a [u8])>,
    pub alpha_max: Option<f32>,
    pub writer: DstWriter,
}

/// Parameters for one row of SIMD monochrome reconstruction.
pub(crate) struct MonoRowParams<'a> {
    pub w: u32,
    pub y_spec: PlaneFormat,
    pub y_kind: SimdPlaneKind,
    pub y_row: &'a [u8],
    pub y_off: f32,
    pub y_span: f32,
    pub alpha_row: Option<(PlaneFormat, SimdPlaneKind, &'a [u8])>,
    pub alpha_max: Option<f32>,
    pub writer: DstWriter,
}

/// Parameters for one row of SIMD planar RGB reconstruction.
pub(crate) struct PlanarRgbRowParams<'a> {
    pub w: u32,
    pub r_spec: PlaneFormat,
    pub r_kind: SimdPlaneKind,
    pub r_row: &'a [u8],
    pub r_off: f32,
    pub r_span: f32,
    pub g_spec: PlaneFormat,
    pub g_kind: SimdPlaneKind,
    pub g_row: &'a [u8],
    pub g_off: f32,
    pub g_span: f32,
    pub b_spec: PlaneFormat,
    pub b_kind: SimdPlaneKind,
    pub b_row: &'a [u8],
    pub b_off: f32,
    pub b_span: f32,
    pub alpha_row: Option<(PlaneFormat, SimdPlaneKind, &'a [u8])>,
    pub alpha_max: Option<f32>,
    pub writer: DstWriter,
}

// ---------------------------------------------------------------------------
// Internal SIMD macro helpers (zero nested `fn` inside #[target_feature])
// ---------------------------------------------------------------------------

/// Linearly zip `(even, odd)` into `(lo, hi)` such that:
/// `lo = [e0, o0, e1, o1, ...]` and `hi = [e_{L/2}, o_{L/2}, ...]`.
macro_rules! zip_linear {
    (8, $vec:ident, $token:ident, $even:expr, $odd:expr) => {{
        let ea = $even.to_array();
        let oa = $odd.to_array();
        (
            $vec::load_t(
                $token,
                &[ea[0], oa[0], ea[1], oa[1], ea[2], oa[2], ea[3], oa[3]],
            ),
            $vec::load_t(
                $token,
                &[ea[4], oa[4], ea[5], oa[5], ea[6], oa[6], ea[7], oa[7]],
            ),
        )
    }};
    (4, $vec:ident, $token:ident, $even:expr, $odd:expr) => {{ $even.interleave($odd) }};
}

/// Load `$lanes` samples starting at element index `$idx` from a planar or semi-planar row.
macro_rules! load_plane_vec {
    ($vec:ident, $lanes:tt, $token:ident, $kind:expr, $row:expr, $row_u16:expr, $idx:expr, $semi:expr, $comp:expr) => {{
        match $kind {
            SimdPlaneKind::U8Full => {
                if $semi {
                    let mut tmp = [0u8; $lanes];
                    let base = $idx * 2 + $comp;
                    let mut j = 0usize;
                    while j < $lanes {
                        tmp[j] = $row[base + j * 2];
                        j += 1;
                    }
                    $vec::from_u8_t($token, &tmp)
                } else {
                    let chunk: &[u8; $lanes] = (&$row[$idx..$idx + $lanes]).try_into().unwrap();
                    $vec::from_u8_t($token, chunk)
                }
            }
            SimdPlaneKind::U16Full => {
                if $semi {
                    let mut tmp = [0u16; $lanes];
                    if let Some(u16s) = $row_u16 {
                        let base = $idx * 2 + $comp;
                        let mut j = 0usize;
                        while j < $lanes {
                            tmp[j] = u16s[base + j * 2];
                            j += 1;
                        }
                    } else {
                        let base = $idx * 4 + $comp * 2;
                        let mut j = 0usize;
                        while j < $lanes {
                            let o = base + j * 4;
                            tmp[j] = u16::from_ne_bytes([$row[o], $row[o + 1]]);
                            j += 1;
                        }
                    }
                    $vec::from_u16_t($token, &tmp)
                } else if let Some(u16s) = $row_u16 {
                    let chunk: &[u16; $lanes] = (&u16s[$idx..$idx + $lanes]).try_into().unwrap();
                    $vec::from_u16_t($token, chunk)
                } else {
                    let mut tmp = [0u16; $lanes];
                    bytemuck::bytes_of_mut(&mut tmp)
                        .copy_from_slice(&$row[$idx * 2..($idx + $lanes) * 2]);
                    $vec::from_u16_t($token, &tmp)
                }
            }
            SimdPlaneKind::U16ShiftMask { shift, mask } => {
                let mut tmp = [0u16; $lanes];
                if $semi {
                    if let Some(u16s) = $row_u16 {
                        let base = $idx * 2 + $comp;
                        let mut j = 0usize;
                        while j < $lanes {
                            tmp[j] = (u16s[base + j * 2] >> shift) & mask;
                            j += 1;
                        }
                    } else {
                        let base = $idx * 4 + $comp * 2;
                        let mut j = 0usize;
                        while j < $lanes {
                            let o = base + j * 4;
                            tmp[j] = (u16::from_ne_bytes([$row[o], $row[o + 1]]) >> shift) & mask;
                            j += 1;
                        }
                    }
                } else {
                    if let Some(u16s) = $row_u16 {
                        tmp.copy_from_slice(&u16s[$idx..$idx + $lanes]);
                    } else {
                        bytemuck::bytes_of_mut(&mut tmp)
                            .copy_from_slice(&$row[$idx * 2..($idx + $lanes) * 2]);
                    }
                    let mut j = 0usize;
                    while j < $lanes {
                        tmp[j] = (tmp[j] >> shift) & mask;
                        j += 1;
                    }
                }
                $vec::from_u16_t($token, &tmp)
            }
            SimdPlaneKind::F32Full => {
                let mut tmp = [0.0f32; $lanes];
                if $semi {
                    let base = $idx * 8 + $comp * 4;
                    let mut j = 0usize;
                    while j < $lanes {
                        let o = base + j * 8;
                        tmp[j] =
                            f32::from_ne_bytes([$row[o], $row[o + 1], $row[o + 2], $row[o + 3]]);
                        j += 1;
                    }
                } else {
                    bytemuck::bytes_of_mut(&mut tmp)
                        .copy_from_slice(&$row[$idx * 4..($idx + $lanes) * 4]);
                }
                $vec::load_t($token, &tmp)
            }
        }
    }};
}

/// Fill `buf[0..len]` with single-component full-res plane values starting at `x_tile`.
macro_rules! fill_fullres_tile {
    ($vec:ident, $lanes:tt, $token:ident, $spec:expr, $kind:expr, $row:expr, $row_u16:expr, $x_tile:expr, $len:expr, $buf:expr) => {{
        let mut i = 0usize;
        while i + $lanes <= $len {
            let v = load_plane_vec!(
                $vec,
                $lanes,
                $token,
                $kind,
                $row,
                $row_u16,
                $x_tile + i,
                false,
                0
            );
            v.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
            i += $lanes;
        }
        while i < $len {
            $buf[i] = read_plane_f32($spec, $row, $x_tile + i, 0);
            i += 1;
        }
    }};
}

/// Fill `buf[0..len]` with upsampled chroma codes for luma positions `x_tile .. x_tile + len`.
macro_rules! fill_chroma_tile {
    (
        $vec:ident, $lanes:tt, $token:ident,
        $spec:expr, $kind:expr, $row0:expr, $row1:expr, $r0_u16:expr, $r1_u16:expr,
        $ty:expr, $hx:expr, $dx:expr, $ox:expr, $ox0:expr, $w_max:expr, $semi:expr, $comp:expr,
        $bilinear:expr, $x_tile:expr, $len:expr, $buf:expr
    ) => {{
        let two_lanes = $lanes * 2;
        if $hx == 1 {
            let mut i = 0usize;
            if !$bilinear || $ty == 0.0 {
                while i + $lanes <= $len {
                    let v = load_plane_vec!(
                        $vec,
                        $lanes,
                        $token,
                        $kind,
                        $row0,
                        $r0_u16,
                        $x_tile + i,
                        $semi,
                        $comp
                    );
                    v.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                    i += $lanes;
                }
            } else {
                let ty_v = $vec::splat_t($token, $ty);
                while i + $lanes <= $len {
                    let s0 = load_plane_vec!(
                        $vec,
                        $lanes,
                        $token,
                        $kind,
                        $row0,
                        $r0_u16,
                        $x_tile + i,
                        $semi,
                        $comp
                    );
                    let s1 = load_plane_vec!(
                        $vec,
                        $lanes,
                        $token,
                        $kind,
                        $row1,
                        $r1_u16,
                        $x_tile + i,
                        $semi,
                        $comp
                    );
                    let v = s0 + (s1 - s0) * ty_v;
                    v.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                    i += $lanes;
                }
            }
            while i < $len {
                let gx = $ox + ($x_tile + i) as u32;
                $buf[i] = if $bilinear {
                    sample_chroma_bilinear(
                        $spec, $row0, $row1, $ty, gx, $hx, $dx, $ox0, $w_max, $comp,
                    )
                } else {
                    let cx = ((gx - $ox0).min($w_max)) as usize;
                    read_plane_code($spec, $row0, cx, $comp) as f32
                };
                i += 1;
            }
        } else if !$bilinear {
            // hx == 2 Nearest
            let mut i = 0usize;
            if i < $len && (($ox + ($x_tile + i) as u32) & 1) != 0 {
                let gx = $ox + ($x_tile + i) as u32;
                let cx = ((gx / 2 - $ox0).min($w_max)) as usize;
                $buf[i] = read_plane_code($spec, $row0, cx, $comp) as f32;
                i += 1;
            }
            if i < $len {
                let mut k = ((($ox + ($x_tile + i) as u32) / 2) - $ox0) as usize;
                let plane_w = ($w_max as usize) + 1;
                while i + two_lanes <= $len && k + $lanes <= plane_w {
                    let c = load_plane_vec!(
                        $vec, $lanes, $token, $kind, $row0, $r0_u16, k, $semi, $comp
                    );
                    let (lo, hi) = zip_linear!($lanes, $vec, $token, c, c);
                    lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                    hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                    i += two_lanes;
                    k += $lanes;
                }
            }
            while i < $len {
                let gx = $ox + ($x_tile + i) as u32;
                let cx = ((gx / 2 - $ox0).min($w_max)) as usize;
                $buf[i] = read_plane_code($spec, $row0, cx, $comp) as f32;
                i += 1;
            }
        } else if $dx == 0.0 {
            // hx == 2 Bilinear Left / TopLeft / BottomLeft (even: tx=0.0, odd: tx=0.5)
            let mut i = 0usize;
            if i < $len && (($ox + ($x_tile + i) as u32) & 1) != 0 {
                let gx = $ox + ($x_tile + i) as u32;
                $buf[i] = sample_chroma_bilinear(
                    $spec, $row0, $row1, $ty, gx, $hx, $dx, $ox0, $w_max, $comp,
                );
                i += 1;
            }
            if i < $len {
                let mut k = ((($ox + ($x_tile + i) as u32) / 2) - $ox0) as usize;
                let w_max_u = $w_max as usize;
                let half_v = $vec::splat_t($token, 0.5);
                if $ty == 0.0 {
                    while i + two_lanes <= $len && k + $lanes <= w_max_u {
                        let s00 = load_plane_vec!(
                            $vec, $lanes, $token, $kind, $row0, $r0_u16, k, $semi, $comp
                        );
                        let s01 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row0,
                            $r0_u16,
                            k + 1,
                            $semi,
                            $comp
                        );
                        let odd = s00 + (s01 - s00) * half_v;
                        let (lo, hi) = zip_linear!($lanes, $vec, $token, s00, odd);
                        lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                        hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                        i += two_lanes;
                        k += $lanes;
                    }
                } else {
                    let ty_v = $vec::splat_t($token, $ty);
                    while i + two_lanes <= $len && k + $lanes <= w_max_u {
                        let s00 = load_plane_vec!(
                            $vec, $lanes, $token, $kind, $row0, $r0_u16, k, $semi, $comp
                        );
                        let s01 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row0,
                            $r0_u16,
                            k + 1,
                            $semi,
                            $comp
                        );
                        let top_o = s00 + (s01 - s00) * half_v;
                        let s10 = load_plane_vec!(
                            $vec, $lanes, $token, $kind, $row1, $r1_u16, k, $semi, $comp
                        );
                        let s11 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row1,
                            $r1_u16,
                            k + 1,
                            $semi,
                            $comp
                        );
                        let bot_o = s10 + (s11 - s10) * half_v;
                        let even = s00 + (s10 - s00) * ty_v;
                        let odd = top_o + (bot_o - top_o) * ty_v;
                        let (lo, hi) = zip_linear!($lanes, $vec, $token, even, odd);
                        lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                        hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                        i += two_lanes;
                        k += $lanes;
                    }
                }
            }
            while i < $len {
                let gx = $ox + ($x_tile + i) as u32;
                $buf[i] = sample_chroma_bilinear(
                    $spec, $row0, $row1, $ty, gx, $hx, $dx, $ox0, $w_max, $comp,
                );
                i += 1;
            }
        } else {
            // hx == 2 Bilinear Center / Top / Bottom (dx == 0.5: even tx=0.75, odd tx=0.25)
            let mut i = 0usize;
            while i < $len {
                let gx = $ox + ($x_tile + i) as u32;
                if (gx & 1) == 0 && (gx / 2) > $ox0 {
                    break;
                }
                $buf[i] = sample_chroma_bilinear(
                    $spec, $row0, $row1, $ty, gx, $hx, $dx, $ox0, $w_max, $comp,
                );
                i += 1;
            }
            if i < $len {
                let mut k = ((($ox + ($x_tile + i) as u32) / 2) - $ox0) as usize;
                let w_max_u = $w_max as usize;
                let w75 = $vec::splat_t($token, 0.75);
                let w25 = $vec::splat_t($token, 0.25);
                if $ty == 0.0 {
                    while i + two_lanes <= $len && k + $lanes <= w_max_u {
                        let prev0 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row0,
                            $r0_u16,
                            k - 1,
                            $semi,
                            $comp
                        );
                        let cur0 = load_plane_vec!(
                            $vec, $lanes, $token, $kind, $row0, $r0_u16, k, $semi, $comp
                        );
                        let next0 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row0,
                            $r0_u16,
                            k + 1,
                            $semi,
                            $comp
                        );
                        let even = prev0 + (cur0 - prev0) * w75;
                        let odd = cur0 + (next0 - cur0) * w25;
                        let (lo, hi) = zip_linear!($lanes, $vec, $token, even, odd);
                        lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                        hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                        i += two_lanes;
                        k += $lanes;
                    }
                } else {
                    let ty_v = $vec::splat_t($token, $ty);
                    while i + two_lanes <= $len && k + $lanes <= w_max_u {
                        let prev0 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row0,
                            $r0_u16,
                            k - 1,
                            $semi,
                            $comp
                        );
                        let cur0 = load_plane_vec!(
                            $vec, $lanes, $token, $kind, $row0, $r0_u16, k, $semi, $comp
                        );
                        let next0 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row0,
                            $r0_u16,
                            k + 1,
                            $semi,
                            $comp
                        );
                        let top_e = prev0 + (cur0 - prev0) * w75;
                        let top_o = cur0 + (next0 - cur0) * w25;
                        let prev1 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row1,
                            $r1_u16,
                            k - 1,
                            $semi,
                            $comp
                        );
                        let cur1 = load_plane_vec!(
                            $vec, $lanes, $token, $kind, $row1, $r1_u16, k, $semi, $comp
                        );
                        let next1 = load_plane_vec!(
                            $vec,
                            $lanes,
                            $token,
                            $kind,
                            $row1,
                            $r1_u16,
                            k + 1,
                            $semi,
                            $comp
                        );
                        let bot_e = prev1 + (cur1 - prev1) * w75;
                        let bot_o = cur1 + (next1 - cur1) * w25;
                        let even = top_e + (bot_e - top_e) * ty_v;
                        let odd = top_o + (bot_o - top_o) * ty_v;
                        let (lo, hi) = zip_linear!($lanes, $vec, $token, even, odd);
                        lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                        hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                        i += two_lanes;
                        k += $lanes;
                    }
                }
            }
            while i < $len {
                let gx = $ox + ($x_tile + i) as u32;
                $buf[i] = sample_chroma_bilinear(
                    $spec, $row0, $row1, $ty, gx, $hx, $dx, $ox0, $w_max, $comp,
                );
                i += 1;
            }
        }
    }};
}

/// Store a SIMD chunk of `(r, g, b, a)` vectors into `dst_row` at pixel offset `px_base`.
macro_rules! store_rgb_chunk {
    (
        $vec:ident, $lanes:tt, $n3:literal, $n4:literal, $token:ident,
        $writer:expr, $dst_row:expr, $px_base:expr, $valid:expr,
        $r:expr, $g:expr, $b:expr, $a:expr, $zero:expr, $one:expr, $half:expr
    ) => {{
        let is_bgr = matches!(
            $writer.order,
            ChannelOrder::Bgr | ChannelOrder::Bgra | ChannelOrder::Bgrx
        );
        let (c0, c2) = if is_bgr { ($b, $r) } else { ($r, $b) };
        match ($writer.sample, $writer.order) {
            (SampleType::U8, ChannelOrder::Rgb | ChannelOrder::Bgr) => {
                let scale = $vec::splat_t($token, 255.0);
                let q0 = $vec::blend(c0.simd_gt($zero), c0.min_fast($one), $zero) * scale + $half;
                let q1 = $vec::blend($g.simd_gt($zero), $g.min_fast($one), $zero) * scale + $half;
                let q2 = $vec::blend(c2.simd_gt($zero), c2.min_fast($one), $zero) * scale + $half;
                let [v0, v1, v2] = $vec::interleave_3ch([q0, q1, q2]);
                let a0 = v0.to_u8_with::<TRUNC_NONNEG>();
                let a1 = v1.to_u8_with::<TRUNC_NONNEG>();
                let a2 = v2.to_u8_with::<TRUNC_NONNEG>();
                let o = $px_base * 3;
                if $valid == $lanes {
                    let chunk = &mut $dst_row[o..o + $n3];
                    chunk[..$lanes].copy_from_slice(&a0);
                    chunk[$lanes..2 * $lanes].copy_from_slice(&a1);
                    chunk[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                } else {
                    let mut pad = [0u8; $n3];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                    let rb = $valid * 3;
                    $dst_row[o..o + rb].copy_from_slice(&pad[..rb]);
                }
            }
            (
                SampleType::U8,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Rgbx | ChannelOrder::Bgrx,
            ) => {
                let scale = $vec::splat_t($token, 255.0);
                let u0 = ($vec::blend(c0.simd_gt($zero), c0.min_fast($one), $zero) * scale + $half)
                    .to_u8_with::<TRUNC_NONNEG>();
                let u1 = ($vec::blend($g.simd_gt($zero), $g.min_fast($one), $zero) * scale + $half)
                    .to_u8_with::<TRUNC_NONNEG>();
                let u2 = ($vec::blend(c2.simd_gt($zero), c2.min_fast($one), $zero) * scale + $half)
                    .to_u8_with::<TRUNC_NONNEG>();
                let u3 = ($vec::blend($a.simd_gt($zero), $a.min_fast($one), $zero) * scale + $half)
                    .to_u8_with::<TRUNC_NONNEG>();
                let mut packed = [0u8; $n4];
                let mut k = 0usize;
                while k < $lanes {
                    packed[k * 4] = u0[k];
                    packed[k * 4 + 1] = u1[k];
                    packed[k * 4 + 2] = u2[k];
                    packed[k * 4 + 3] = u3[k];
                    k += 1;
                }
                let o = $px_base * 4;
                if $valid == $lanes {
                    $dst_row[o..o + $n4].copy_from_slice(&packed);
                } else {
                    let rb = $valid * 4;
                    $dst_row[o..o + rb].copy_from_slice(&packed[..rb]);
                }
            }
            (SampleType::U8, ChannelOrder::Gray) => {
                let scale = $vec::splat_t($token, 255.0);
                let q0 = $vec::blend($r.simd_gt($zero), $r.min_fast($one), $zero) * scale + $half;
                let a0 = q0.to_u8_with::<TRUNC_NONNEG>();
                $dst_row[$px_base..$px_base + $valid].copy_from_slice(&a0[..$valid]);
            }
            (SampleType::U8, ChannelOrder::GrayAlpha) => {
                let scale = $vec::splat_t($token, 255.0);
                let q0 = $vec::blend($r.simd_gt($zero), $r.min_fast($one), $zero) * scale + $half;
                let q1 = $vec::blend($a.simd_gt($zero), $a.min_fast($one), $zero) * scale + $half;
                let (v0, v1) = zip_linear!($lanes, $vec, $token, q0, q1);
                let a0 = v0.to_u8_with::<TRUNC_NONNEG>();
                let a1 = v1.to_u8_with::<TRUNC_NONNEG>();
                let o = $px_base * 2;
                if $valid == $lanes {
                    $dst_row[o..o + $lanes].copy_from_slice(&a0);
                    $dst_row[o + $lanes..o + 2 * $lanes].copy_from_slice(&a1);
                } else {
                    let mut pad = [0u8; $lanes * 2];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    let rb = $valid * 2;
                    $dst_row[o..o + rb].copy_from_slice(&pad[..rb]);
                }
            }
            (SampleType::U16, ChannelOrder::Rgb | ChannelOrder::Bgr) => {
                let scale = $vec::splat_t($token, 65535.0);
                let q0 = $vec::blend(c0.simd_gt($zero), c0.min_fast($one), $zero) * scale + $half;
                let q1 = $vec::blend($g.simd_gt($zero), $g.min_fast($one), $zero) * scale + $half;
                let q2 = $vec::blend(c2.simd_gt($zero), c2.min_fast($one), $zero) * scale + $half;
                let [v0, v1, v2] = $vec::interleave_3ch([q0, q1, q2]);
                let a0 = v0.to_u16_with::<TRUNC_NONNEG>();
                let a1 = v1.to_u16_with::<TRUNC_NONNEG>();
                let a2 = v2.to_u16_with::<TRUNC_NONNEG>();
                let o = $px_base * 6;
                if $valid == $lanes {
                    let chunk = &mut $dst_row[o..o + $n3 * 2];
                    chunk[..$lanes * 2].copy_from_slice(bytemuck::bytes_of(&a0));
                    chunk[$lanes * 2..$lanes * 4].copy_from_slice(bytemuck::bytes_of(&a1));
                    chunk[$lanes * 4..$lanes * 6].copy_from_slice(bytemuck::bytes_of(&a2));
                } else {
                    let mut pad = [0u16; $n3];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                    let rb = $valid * 6;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                }
            }
            (
                SampleType::U16,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Rgbx | ChannelOrder::Bgrx,
            ) => {
                let scale = $vec::splat_t($token, 65535.0);
                let u0 = ($vec::blend(c0.simd_gt($zero), c0.min_fast($one), $zero) * scale + $half)
                    .to_u16_with::<TRUNC_NONNEG>();
                let u1 = ($vec::blend($g.simd_gt($zero), $g.min_fast($one), $zero) * scale + $half)
                    .to_u16_with::<TRUNC_NONNEG>();
                let u2 = ($vec::blend(c2.simd_gt($zero), c2.min_fast($one), $zero) * scale + $half)
                    .to_u16_with::<TRUNC_NONNEG>();
                let u3 = ($vec::blend($a.simd_gt($zero), $a.min_fast($one), $zero) * scale + $half)
                    .to_u16_with::<TRUNC_NONNEG>();
                let mut packed = [0u16; $n4];
                let mut k = 0usize;
                while k < $lanes {
                    packed[k * 4] = u0[k];
                    packed[k * 4 + 1] = u1[k];
                    packed[k * 4 + 2] = u2[k];
                    packed[k * 4 + 3] = u3[k];
                    k += 1;
                }
                let o = $px_base * 8;
                let bytes = bytemuck::bytes_of(&packed);
                if $valid == $lanes {
                    $dst_row[o..o + $n4 * 2].copy_from_slice(bytes);
                } else {
                    let rb = $valid * 8;
                    $dst_row[o..o + rb].copy_from_slice(&bytes[..rb]);
                }
            }
            (SampleType::U16, ChannelOrder::Gray) => {
                let scale = $vec::splat_t($token, 65535.0);
                let q0 = $vec::blend($r.simd_gt($zero), $r.min_fast($one), $zero) * scale + $half;
                let a0 = q0.to_u16_with::<TRUNC_NONNEG>();
                let o = $px_base * 2;
                let rb = $valid * 2;
                $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&a0)[..rb]);
            }
            (SampleType::U16, ChannelOrder::GrayAlpha) => {
                let scale = $vec::splat_t($token, 65535.0);
                let q0 = $vec::blend($r.simd_gt($zero), $r.min_fast($one), $zero) * scale + $half;
                let q1 = $vec::blend($a.simd_gt($zero), $a.min_fast($one), $zero) * scale + $half;
                let (v0, v1) = zip_linear!($lanes, $vec, $token, q0, q1);
                let a0 = v0.to_u16_with::<TRUNC_NONNEG>();
                let a1 = v1.to_u16_with::<TRUNC_NONNEG>();
                let o = $px_base * 4;
                if $valid == $lanes {
                    $dst_row[o..o + $lanes * 2].copy_from_slice(bytemuck::bytes_of(&a0));
                    $dst_row[o + $lanes * 2..o + $lanes * 4]
                        .copy_from_slice(bytemuck::bytes_of(&a1));
                } else {
                    let mut pad = [0u16; $lanes * 2];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    let rb = $valid * 4;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                }
            }
            (SampleType::F32, ChannelOrder::Rgb | ChannelOrder::Bgr) => {
                let [v0, v1, v2] = $vec::interleave_3ch([c0, $g, c2]);
                let a0 = v0.to_array();
                let a1 = v1.to_array();
                let a2 = v2.to_array();
                let o = $px_base * 12;
                if $valid == $lanes {
                    let chunk = &mut $dst_row[o..o + $n3 * 4];
                    chunk[..$lanes * 4].copy_from_slice(bytemuck::bytes_of(&a0));
                    chunk[$lanes * 4..$lanes * 8].copy_from_slice(bytemuck::bytes_of(&a1));
                    chunk[$lanes * 8..$lanes * 12].copy_from_slice(bytemuck::bytes_of(&a2));
                } else {
                    let mut pad = [0.0f32; $n3];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                    let rb = $valid * 12;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                }
            }
            (
                SampleType::F32,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Rgbx | ChannelOrder::Bgrx,
            ) => {
                let [v0, v1, v2, v3] = $vec::interleave_4ch([c0, $g, c2, $a]);
                let a0 = v0.to_array();
                let a1 = v1.to_array();
                let a2 = v2.to_array();
                let a3 = v3.to_array();
                let o = $px_base * 16;
                if $valid == $lanes {
                    let chunk = &mut $dst_row[o..o + $n4 * 4];
                    chunk[..$lanes * 4].copy_from_slice(bytemuck::bytes_of(&a0));
                    chunk[$lanes * 4..$lanes * 8].copy_from_slice(bytemuck::bytes_of(&a1));
                    chunk[$lanes * 8..$lanes * 12].copy_from_slice(bytemuck::bytes_of(&a2));
                    chunk[$lanes * 12..$lanes * 16].copy_from_slice(bytemuck::bytes_of(&a3));
                } else {
                    let mut pad = [0.0f32; $n4];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                    pad[3 * $lanes..4 * $lanes].copy_from_slice(&a3);
                    let rb = $valid * 16;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                }
            }
            (SampleType::F32, ChannelOrder::Gray) => {
                let a0 = $r.to_array();
                let o = $px_base * 4;
                let rb = $valid * 4;
                $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&a0)[..rb]);
            }
            (SampleType::F32, ChannelOrder::GrayAlpha) => {
                let (v0, v1) = zip_linear!($lanes, $vec, $token, $r, $a);
                let a0 = v0.to_array();
                let a1 = v1.to_array();
                let o = $px_base * 8;
                if $valid == $lanes {
                    $dst_row[o..o + $lanes * 4].copy_from_slice(bytemuck::bytes_of(&a0));
                    $dst_row[o + $lanes * 4..o + $lanes * 8]
                        .copy_from_slice(bytemuck::bytes_of(&a1));
                } else {
                    let mut pad = [0.0f32; $lanes * 2];
                    pad[..$lanes].copy_from_slice(&a0);
                    pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                    let rb = $valid * 8;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                }
            }
            _ => {}
        }
    }};
}

// ---------------------------------------------------------------------------
// 1. SIMD YCbCr Ncl Row Reconstruction
// ---------------------------------------------------------------------------

macro_rules! ycbcr_ncl_row_body {
    ($vec:ident, $lanes:tt, $n3:literal, $n4:literal, $token:ident, $p:ident, $dst_row:ident) => {{
        let w = $p.w as usize;
        if w == 0 {
            return true;
        }

        let y_u16 = bytemuck::try_cast_slice::<u8, u16>($p.y_row).ok();
        let cb0_u16 = bytemuck::try_cast_slice::<u8, u16>($p.cb_row0).ok();
        let cb1_u16 = bytemuck::try_cast_slice::<u8, u16>($p.cb_row1).ok();
        let cr0_u16 = bytemuck::try_cast_slice::<u8, u16>($p.cr_row0).ok();
        let cr1_u16 = bytemuck::try_cast_slice::<u8, u16>($p.cr_row1).ok();
        let a_u16 = $p
            .alpha_row
            .and_then(|(_, _, r)| bytemuck::try_cast_slice::<u8, u16>(r).ok());

        // Handle 0..2 scalar prefix pixels when hx == 2 so that every interior 64-px tile
        // starts aligned on an even global x with k >= 1 (zero intra-tile scalar tails!).
        let max_hx = $p.cb_hx.max($p.cr_hx);
        let need_k1 = $p.bilinear && max_hx == 2 && ($p.cb_dx != 0.0 || $p.cr_dx != 0.0);
        let x_start: usize = if max_hx == 2 {
            let mut xs = 0usize;
            while xs < w {
                let gx = $p.ox + xs as u32;
                let aligned_even = (gx & 1) == 0;
                let cb_ok = !need_k1 || $p.cb_hx == 1 || (gx / 2) > $p.cb_ox0;
                let cr_ok = !need_k1 || $p.cr_hx == 1 || (gx / 2) > $p.cr_ox0;
                if aligned_even && cb_ok && cr_ok {
                    break;
                }
                let y_code = read_plane_code($p.y_spec, $p.y_row, xs, 0) as f32;
                let yn = (y_code - $p.y_off) / $p.y_span;
                let (cb_code, cr_code) = if $p.bilinear {
                    (
                        sample_chroma_bilinear(
                            $p.cb_spec,
                            $p.cb_row0,
                            $p.cb_row1,
                            $p.cb_ty,
                            gx,
                            $p.cb_hx,
                            $p.cb_dx,
                            $p.cb_ox0,
                            $p.cb_w_max,
                            $p.cb_comp,
                        ),
                        sample_chroma_bilinear(
                            $p.cr_spec,
                            $p.cr_row0,
                            $p.cr_row1,
                            $p.cr_ty,
                            gx,
                            $p.cr_hx,
                            $p.cr_dx,
                            $p.cr_ox0,
                            $p.cr_w_max,
                            $p.cr_comp,
                        ),
                    )
                } else {
                    let cbx = ((gx / u32::from($p.cb_hx) - $p.cb_ox0).min($p.cb_w_max)) as usize;
                    let crx = if $p.semi {
                        cbx
                    } else {
                        ((gx / u32::from($p.cr_hx) - $p.cr_ox0).min($p.cr_w_max)) as usize
                    };
                    (
                        read_plane_code($p.cb_spec, $p.cb_row0, cbx, $p.cb_comp) as f32,
                        read_plane_code($p.cr_spec, $p.cr_row0, crx, $p.cr_comp) as f32,
                    )
                };
                let cb = (cb_code - $p.cb_mid) / $p.cb_span;
                let cr = (cr_code - $p.cr_mid) / $p.cr_span;
                let r = yn + $p.cr_to_r * cr;
                let g = (yn + $p.cr_to_g * cr) + $p.cb_to_g * cb;
                let b = yn + $p.cb_to_b * cb;
                let a_row_pair = $p.alpha_row.map(|(s, _, r)| (s, r));
                let a = read_alpha(a_row_pair, $p.alpha_max, xs);
                $p.writer.write_pixel($dst_row, xs, r, g, b, a);
                xs += 1;
            }
            xs
        } else {
            0
        };

        let y_off_v = $vec::splat_t($token, $p.y_off);
        let y_span_v = $vec::splat_t($token, $p.y_span);
        let cb_mid_v = $vec::splat_t($token, $p.cb_mid);
        let cb_span_v = $vec::splat_t($token, $p.cb_span);
        let cr_mid_v = $vec::splat_t($token, $p.cr_mid);
        let cr_span_v = $vec::splat_t($token, $p.cr_span);
        let cr_to_r_v = $vec::splat_t($token, $p.cr_to_r);
        let cb_to_b_v = $vec::splat_t($token, $p.cb_to_b);
        let cr_to_g_v = $vec::splat_t($token, $p.cr_to_g);
        let cb_to_g_v = $vec::splat_t($token, $p.cb_to_g);
        let zero = $vec::zero_t($token);
        let one = $vec::splat_t($token, 1.0);
        let half = $vec::splat_t($token, 0.5);

        let mut y_buf = [0.0f32; TILE];
        let mut cb_buf = [0.0f32; TILE];
        let mut cr_buf = [0.0f32; TILE];
        let mut a_buf = [1.0f32; TILE];

        let mut x_tile = x_start;
        while x_tile < w {
            let len = (w - x_tile).min(TILE);

            fill_fullres_tile!(
                $vec, $lanes, $token, $p.y_spec, $p.y_kind, $p.y_row, y_u16, x_tile, len, y_buf
            );
            fill_chroma_tile!(
                $vec,
                $lanes,
                $token,
                $p.cb_spec,
                $p.cb_kind,
                $p.cb_row0,
                $p.cb_row1,
                cb0_u16,
                cb1_u16,
                $p.cb_ty,
                $p.cb_hx,
                $p.cb_dx,
                $p.ox,
                $p.cb_ox0,
                $p.cb_w_max,
                $p.semi,
                $p.cb_comp,
                $p.bilinear,
                x_tile,
                len,
                cb_buf
            );
            fill_chroma_tile!(
                $vec,
                $lanes,
                $token,
                $p.cr_spec,
                $p.cr_kind,
                $p.cr_row0,
                $p.cr_row1,
                cr0_u16,
                cr1_u16,
                $p.cr_ty,
                $p.cr_hx,
                $p.cr_dx,
                $p.ox,
                $p.cr_ox0,
                $p.cr_w_max,
                $p.semi,
                $p.cr_comp,
                $p.bilinear,
                x_tile,
                len,
                cr_buf
            );
            if let Some((a_spec, a_kind, a_row)) = $p.alpha_row {
                fill_fullres_tile!(
                    $vec, $lanes, $token, a_spec, a_kind, a_row, a_u16, x_tile, len, a_buf
                );
            }

            let alpha_inv_div = $p.alpha_max.map(|m| $vec::splat_t($token, m));
            let mut i = 0usize;
            while i < len {
                let valid = (len - i).min($lanes);
                let yv = $vec::load_t($token, (&y_buf[i..i + $lanes]).try_into().unwrap());
                let cbv = $vec::load_t($token, (&cb_buf[i..i + $lanes]).try_into().unwrap());
                let crv = $vec::load_t($token, (&cr_buf[i..i + $lanes]).try_into().unwrap());
                let yn = (yv - y_off_v) / y_span_v;
                let cb = (cbv - cb_mid_v) / cb_span_v;
                let cr = (crv - cr_mid_v) / cr_span_v;
                let r = yn + cr_to_r_v * cr;
                let g = (yn + cr_to_g_v * cr) + cb_to_g_v * cb;
                let b = yn + cb_to_b_v * cb;
                let a = if let Some(a_max_v) = alpha_inv_div {
                    let av = $vec::load_t($token, (&a_buf[i..i + $lanes]).try_into().unwrap());
                    av / a_max_v
                } else {
                    one
                };
                store_rgb_chunk!(
                    $vec,
                    $lanes,
                    $n3,
                    $n4,
                    $token,
                    $p.writer,
                    $dst_row,
                    x_tile + i,
                    valid,
                    r,
                    g,
                    b,
                    a,
                    zero,
                    one,
                    half
                );
                i += $lanes;
            }

            x_tile += len;
        }
        true
    }};
}

#[archmage::attune]
fn ycbcr_ncl_row_v3_t(
    token: archmage::X64V3Token,
    p: &YcbcrNclRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V8 = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    ycbcr_ncl_row_body!(V8, 8, 24, 32, token, p, dst_row)
}

#[archmage::attune]
fn ycbcr_ncl_row_neon_t(
    token: archmage::NeonToken,
    p: &YcbcrNclRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    ycbcr_ncl_row_body!(V4, 4, 12, 16, token, p, dst_row)
}

#[archmage::attune]
fn ycbcr_ncl_row_wasm128_t(
    token: archmage::Wasm128Token,
    p: &YcbcrNclRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    ycbcr_ncl_row_body!(V4, 4, 12, 16, token, p, dst_row)
}

fn ycbcr_ncl_row_scalar_t(
    _token: ScalarToken,
    _p: &YcbcrNclRowParams<'_>,
    _dst_row: &mut [u8],
) -> bool {
    false
}

/// Dispatch one row of SIMD `Ncl` YCbCr reconstruction.
/// Returns `false` on scalar-only targets so `planar.rs` executes its scalar reference.
pub(crate) fn simd_reconstruct_ycbcr_ncl_row(
    p: &YcbcrNclRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    archmage::attuned!(ycbcr_ncl_row(p, dst_row), [_v3, _neon, _wasm128, _scalar])
}

// ---------------------------------------------------------------------------
// 2. SIMD Monochrome Row Reconstruction
// ---------------------------------------------------------------------------

macro_rules! mono_row_body {
    ($vec:ident, $lanes:tt, $n3:literal, $n4:literal, $token:ident, $p:ident, $dst_row:ident) => {{
        let w = $p.w as usize;
        if w == 0 {
            return true;
        }
        let y_u16 = bytemuck::try_cast_slice::<u8, u16>($p.y_row).ok();
        let a_u16 = $p
            .alpha_row
            .and_then(|(_, _, r)| bytemuck::try_cast_slice::<u8, u16>(r).ok());
        let y_off_v = $vec::splat_t($token, $p.y_off);
        let y_span_v = $vec::splat_t($token, $p.y_span);
        let zero = $vec::zero_t($token);
        let one = $vec::splat_t($token, 1.0);
        let half = $vec::splat_t($token, 0.5);
        let alpha_max_v = $p.alpha_max.map(|m| $vec::splat_t($token, m));

        let mut y_buf = [0.0f32; TILE];
        let mut a_buf = [1.0f32; TILE];

        let mut x_tile = 0usize;
        while x_tile < w {
            let len = (w - x_tile).min(TILE);
            fill_fullres_tile!(
                $vec, $lanes, $token, $p.y_spec, $p.y_kind, $p.y_row, y_u16, x_tile, len, y_buf
            );
            if let Some((a_spec, a_kind, a_row)) = $p.alpha_row {
                fill_fullres_tile!(
                    $vec, $lanes, $token, a_spec, a_kind, a_row, a_u16, x_tile, len, a_buf
                );
            }
            let mut i = 0usize;
            while i < len {
                let valid = (len - i).min($lanes);
                let yv = $vec::load_t($token, (&y_buf[i..i + $lanes]).try_into().unwrap());
                let yn = (yv - y_off_v) / y_span_v;
                let a = if let Some(a_max) = alpha_max_v {
                    let av = $vec::load_t($token, (&a_buf[i..i + $lanes]).try_into().unwrap());
                    av / a_max
                } else {
                    one
                };
                store_rgb_chunk!(
                    $vec,
                    $lanes,
                    $n3,
                    $n4,
                    $token,
                    $p.writer,
                    $dst_row,
                    x_tile + i,
                    valid,
                    yn,
                    yn,
                    yn,
                    a,
                    zero,
                    one,
                    half
                );
                i += $lanes;
            }
            x_tile += len;
        }
        true
    }};
}

#[archmage::attune]
fn mono_row_v3_t(token: archmage::X64V3Token, p: &MonoRowParams<'_>, dst_row: &mut [u8]) -> bool {
    type V8 = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    mono_row_body!(V8, 8, 24, 32, token, p, dst_row)
}

#[archmage::attune]
fn mono_row_neon_t(token: archmage::NeonToken, p: &MonoRowParams<'_>, dst_row: &mut [u8]) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    mono_row_body!(V4, 4, 12, 16, token, p, dst_row)
}

#[archmage::attune]
fn mono_row_wasm128_t(
    token: archmage::Wasm128Token,
    p: &MonoRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    mono_row_body!(V4, 4, 12, 16, token, p, dst_row)
}

fn mono_row_scalar_t(_token: ScalarToken, _p: &MonoRowParams<'_>, _dst_row: &mut [u8]) -> bool {
    false
}

pub(crate) fn simd_reconstruct_mono_row(p: &MonoRowParams<'_>, dst_row: &mut [u8]) -> bool {
    archmage::attuned!(mono_row(p, dst_row), [_v3, _neon, _wasm128, _scalar])
}

// ---------------------------------------------------------------------------
// 3. SIMD Planar RGB Row Reconstruction
// ---------------------------------------------------------------------------

macro_rules! planar_rgb_row_body {
    ($vec:ident, $lanes:tt, $n3:literal, $n4:literal, $token:ident, $p:ident, $dst_row:ident) => {{
        let w = $p.w as usize;
        if w == 0 {
            return true;
        }
        let r_u16 = bytemuck::try_cast_slice::<u8, u16>($p.r_row).ok();
        let g_u16 = bytemuck::try_cast_slice::<u8, u16>($p.g_row).ok();
        let b_u16 = bytemuck::try_cast_slice::<u8, u16>($p.b_row).ok();
        let a_u16 = $p
            .alpha_row
            .and_then(|(_, _, r)| bytemuck::try_cast_slice::<u8, u16>(r).ok());

        let r_off_v = $vec::splat_t($token, $p.r_off);
        let r_span_v = $vec::splat_t($token, $p.r_span);
        let g_off_v = $vec::splat_t($token, $p.g_off);
        let g_span_v = $vec::splat_t($token, $p.g_span);
        let b_off_v = $vec::splat_t($token, $p.b_off);
        let b_span_v = $vec::splat_t($token, $p.b_span);
        let zero = $vec::zero_t($token);
        let one = $vec::splat_t($token, 1.0);
        let half = $vec::splat_t($token, 0.5);
        let alpha_max_v = $p.alpha_max.map(|m| $vec::splat_t($token, m));

        let mut r_buf = [0.0f32; TILE];
        let mut g_buf = [0.0f32; TILE];
        let mut b_buf = [0.0f32; TILE];
        let mut a_buf = [1.0f32; TILE];

        let mut x_tile = 0usize;
        while x_tile < w {
            let len = (w - x_tile).min(TILE);
            fill_fullres_tile!(
                $vec, $lanes, $token, $p.r_spec, $p.r_kind, $p.r_row, r_u16, x_tile, len, r_buf
            );
            fill_fullres_tile!(
                $vec, $lanes, $token, $p.g_spec, $p.g_kind, $p.g_row, g_u16, x_tile, len, g_buf
            );
            fill_fullres_tile!(
                $vec, $lanes, $token, $p.b_spec, $p.b_kind, $p.b_row, b_u16, x_tile, len, b_buf
            );
            if let Some((a_spec, a_kind, a_row)) = $p.alpha_row {
                fill_fullres_tile!(
                    $vec, $lanes, $token, a_spec, a_kind, a_row, a_u16, x_tile, len, a_buf
                );
            }
            let mut i = 0usize;
            while i < len {
                let valid = (len - i).min($lanes);
                let rv = ($vec::load_t($token, (&r_buf[i..i + $lanes]).try_into().unwrap())
                    - r_off_v)
                    / r_span_v;
                let gv = ($vec::load_t($token, (&g_buf[i..i + $lanes]).try_into().unwrap())
                    - g_off_v)
                    / g_span_v;
                let bv = ($vec::load_t($token, (&b_buf[i..i + $lanes]).try_into().unwrap())
                    - b_off_v)
                    / b_span_v;
                let a = if let Some(a_max) = alpha_max_v {
                    let av = $vec::load_t($token, (&a_buf[i..i + $lanes]).try_into().unwrap());
                    av / a_max
                } else {
                    one
                };
                store_rgb_chunk!(
                    $vec,
                    $lanes,
                    $n3,
                    $n4,
                    $token,
                    $p.writer,
                    $dst_row,
                    x_tile + i,
                    valid,
                    rv,
                    gv,
                    bv,
                    a,
                    zero,
                    one,
                    half
                );
                i += $lanes;
            }
            x_tile += len;
        }
        true
    }};
}

#[archmage::attune]
fn planar_rgb_row_v3_t(
    token: archmage::X64V3Token,
    p: &PlanarRgbRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V8 = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    planar_rgb_row_body!(V8, 8, 24, 32, token, p, dst_row)
}

#[archmage::attune]
fn planar_rgb_row_neon_t(
    token: archmage::NeonToken,
    p: &PlanarRgbRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    planar_rgb_row_body!(V4, 4, 12, 16, token, p, dst_row)
}

#[archmage::attune]
fn planar_rgb_row_wasm128_t(
    token: archmage::Wasm128Token,
    p: &PlanarRgbRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    planar_rgb_row_body!(V4, 4, 12, 16, token, p, dst_row)
}

fn planar_rgb_row_scalar_t(
    _token: ScalarToken,
    _p: &PlanarRgbRowParams<'_>,
    _dst_row: &mut [u8],
) -> bool {
    false
}

pub(crate) fn simd_reconstruct_planar_rgb_row(
    p: &PlanarRgbRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    archmage::attuned!(planar_rgb_row(p, dst_row), [_v3, _neon, _wasm128, _scalar])
}
