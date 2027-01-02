//! Native-width SIMD planar reconstruction kernels (`f32x8` on x86-64 V3,
//! `f32x4` on AArch64 NEON / WebAssembly SIMD128).
//!
//! Zero heap allocation (64-pixel stack tiles), `#![forbid(unsafe_code)]`,
//! zero nested `fn` inside x86-64 `#[target_feature]` bodies, and **0-bit
//! identical** to the scalar reference in `planar.rs` (exact IEEE division for
//! narrow/full scaling, horizontal-then-vertical bilinear interpolation with
//! separate multiply/add — no FMA — and `IntConvert::trunc().non_negative_finite()`
//! after `+ 0.5`).
//!
//! Tile load, chroma upsampling, and destination pixel packing live in
//! outlined per-tier `#[archmage::attune(wrap, inline(never))]` helpers so
//! `ycbcr_ncl_row`, `mono_row`, and `planar_rgb_row` share one copy of each
//! format decoder and pixel writer instead of macro-expanding them per plane
//! and per entry point.

use archmage::ScalarToken;
use magetypes::numerics::IntConvert;
use zenpixels::{BitPacking, ChannelOrder, PlaneFormat, SampleType};

use crate::planar::{
    DstWriter, read_alpha, read_plane_code, read_plane_f32, sample_chroma_bilinear,
};

const TRUNC_NONNEG: u32 = IntConvert::new().trunc().non_negative_finite().bits();
const TILE: usize = 256;
const CHROMA_SCRATCH: usize = TILE / 2 + 2;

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

/// Compact descriptor for loading one plane slice into `f32` samples.
struct PlaneSlice<'a> {
    spec: PlaneFormat,
    kind: SimdPlaneKind,
    row: &'a [u8],
    row_u16: Option<&'a [u16]>,
    semi: bool,
    comp: usize,
}

/// Compact descriptor for upsampling one chroma plane into a 64-px tile.
struct ChromaPlane<'a> {
    spec: PlaneFormat,
    kind: SimdPlaneKind,
    row0: &'a [u8],
    row1: &'a [u8],
    r0_u16: Option<&'a [u16]>,
    r1_u16: Option<&'a [u16]>,
    ty: f32,
    hx: u8,
    dx: f32,
    ox: u32,
    ox0: u32,
    w_max: u32,
    semi: bool,
    comp: usize,
    bilinear: bool,
}

// ---------------------------------------------------------------------------
// Outlined cold scalar prefix for odd / center-sited 4:2:0 / 4:2:2 rows
// ---------------------------------------------------------------------------

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sample_chroma_bilinear_cold(
    spec: PlaneFormat,
    row0: &[u8],
    row1: &[u8],
    ty: f32,
    gx: u32,
    hx: u8,
    dx: f32,
    ox0: u32,
    w_max: u32,
    comp: usize,
) -> f32 {
    sample_chroma_bilinear(spec, row0, row1, ty, gx, hx, dx, ox0, w_max, comp)
}

#[cold]
#[inline(never)]
fn ycbcr_ncl_scalar_prefix(p: &YcbcrNclRowParams<'_>, dst_row: &mut [u8], need_k1: bool) -> usize {
    let w = p.w as usize;
    let mut xs = 0usize;
    while xs < w {
        let gx = p.ox + xs as u32;
        let aligned_even = (gx & 1) == 0;
        let cb_ok = !need_k1 || p.cb_hx == 1 || (gx / 2) > p.cb_ox0;
        let cr_ok = !need_k1 || p.cr_hx == 1 || (gx / 2) > p.cr_ox0;
        if aligned_even && cb_ok && cr_ok {
            break;
        }
        let y_code = read_plane_code(p.y_spec, p.y_row, xs, 0) as f32;
        let yn = (y_code - p.y_off) / p.y_span;
        let (cb_code, cr_code) = if p.bilinear {
            (
                sample_chroma_bilinear_cold(
                    p.cb_spec, p.cb_row0, p.cb_row1, p.cb_ty, gx, p.cb_hx, p.cb_dx, p.cb_ox0,
                    p.cb_w_max, p.cb_comp,
                ),
                sample_chroma_bilinear_cold(
                    p.cr_spec, p.cr_row0, p.cr_row1, p.cr_ty, gx, p.cr_hx, p.cr_dx, p.cr_ox0,
                    p.cr_w_max, p.cr_comp,
                ),
            )
        } else {
            let cbx = ((gx / u32::from(p.cb_hx) - p.cb_ox0).min(p.cb_w_max)) as usize;
            let crx = if p.semi {
                cbx
            } else {
                ((gx / u32::from(p.cr_hx) - p.cr_ox0).min(p.cr_w_max)) as usize
            };
            (
                read_plane_code(p.cb_spec, p.cb_row0, cbx, p.cb_comp) as f32,
                read_plane_code(p.cr_spec, p.cr_row0, crx, p.cr_comp) as f32,
            )
        };
        let cb = (cb_code - p.cb_mid) / p.cb_span;
        let cr = (cr_code - p.cr_mid) / p.cr_span;
        let r = yn + p.cr_to_r * cr;
        let g = (yn + p.cr_to_g * cr) + p.cb_to_g * cb;
        let b = yn + p.cb_to_b * cb;
        let a_row_pair = p.alpha_row.map(|(s, _, r)| (s, r));
        let a = read_alpha(a_row_pair, p.alpha_max, xs);
        p.writer.write_pixel(dst_row, xs, r, g, b, a);
        xs += 1;
    }
    xs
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

/// Body of the outlined per-tier plane-slice loader.
///
/// Matches `SimdPlaneKind` and `semi` once per tile rather than per SIMD
/// vector, converting `count` samples starting at `start` into `dst[..count]`.
macro_rules! load_plane_slice_body {
    ($vec:ident, $lanes:tt, $token:ident, $ps:ident, $start:ident, $count:ident, $dst:ident) => {{
        let row = $ps.row;
        let row_u16 = $ps.row_u16;
        let semi = $ps.semi;
        let comp = $ps.comp;
        let mut i = 0usize;

        match $ps.kind {
            SimdPlaneKind::U8Full => {
                if semi {
                    while i + $lanes <= $count {
                        let mut tmp = [0u8; $lanes];
                        let base = ($start + i) * 2 + comp;
                        let mut j = 0usize;
                        while j < $lanes {
                            tmp[j] = row[base + j * 2];
                            j += 1;
                        }
                        $vec::from_u8_t($token, &tmp)
                            .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                        i += $lanes;
                    }
                } else {
                    while i + $lanes <= $count {
                        let idx = $start + i;
                        let chunk: &[u8; $lanes] = (&row[idx..idx + $lanes]).try_into().unwrap();
                        $vec::from_u8_t($token, chunk)
                            .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                        i += $lanes;
                    }
                }
            }
            SimdPlaneKind::U16Full => {
                if semi {
                    if let Some(u16s) = row_u16 {
                        while i + $lanes <= $count {
                            let mut tmp = [0u16; $lanes];
                            let base = ($start + i) * 2 + comp;
                            let mut j = 0usize;
                            while j < $lanes {
                                tmp[j] = u16s[base + j * 2];
                                j += 1;
                            }
                            $vec::from_u16_t($token, &tmp)
                                .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                            i += $lanes;
                        }
                    } else {
                        while i + $lanes <= $count {
                            let mut tmp = [0u16; $lanes];
                            let base = ($start + i) * 4 + comp * 2;
                            let mut j = 0usize;
                            while j < $lanes {
                                let o = base + j * 4;
                                tmp[j] = u16::from_ne_bytes([row[o], row[o + 1]]);
                                j += 1;
                            }
                            $vec::from_u16_t($token, &tmp)
                                .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                            i += $lanes;
                        }
                    }
                } else if let Some(u16s) = row_u16 {
                    while i + $lanes <= $count {
                        let idx = $start + i;
                        let chunk: &[u16; $lanes] = (&u16s[idx..idx + $lanes]).try_into().unwrap();
                        $vec::from_u16_t($token, chunk)
                            .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                        i += $lanes;
                    }
                } else {
                    while i + $lanes <= $count {
                        let idx = $start + i;
                        let mut tmp = [0u16; $lanes];
                        bytemuck::bytes_of_mut(&mut tmp)
                            .copy_from_slice(&row[idx * 2..(idx + $lanes) * 2]);
                        $vec::from_u16_t($token, &tmp)
                            .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                        i += $lanes;
                    }
                }
            }
            SimdPlaneKind::U16ShiftMask { shift, mask } => {
                while i + $lanes <= $count {
                    let idx = $start + i;
                    let mut tmp = [0u16; $lanes];
                    if semi {
                        if let Some(u16s) = row_u16 {
                            let base = idx * 2 + comp;
                            let mut j = 0usize;
                            while j < $lanes {
                                tmp[j] = (u16s[base + j * 2] >> shift) & mask;
                                j += 1;
                            }
                        } else {
                            let base = idx * 4 + comp * 2;
                            let mut j = 0usize;
                            while j < $lanes {
                                let o = base + j * 4;
                                tmp[j] = (u16::from_ne_bytes([row[o], row[o + 1]]) >> shift) & mask;
                                j += 1;
                            }
                        }
                    } else {
                        if let Some(u16s) = row_u16 {
                            tmp.copy_from_slice(&u16s[idx..idx + $lanes]);
                        } else {
                            bytemuck::bytes_of_mut(&mut tmp)
                                .copy_from_slice(&row[idx * 2..(idx + $lanes) * 2]);
                        }
                        let mut j = 0usize;
                        while j < $lanes {
                            tmp[j] = (tmp[j] >> shift) & mask;
                            j += 1;
                        }
                    }
                    $vec::from_u16_t($token, &tmp)
                        .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                    i += $lanes;
                }
            }
            SimdPlaneKind::F32Full => {
                while i + $lanes <= $count {
                    let idx = $start + i;
                    let mut tmp = [0.0f32; $lanes];
                    if semi {
                        let base = idx * 8 + comp * 4;
                        let mut j = 0usize;
                        while j < $lanes {
                            let o = base + j * 8;
                            tmp[j] =
                                f32::from_ne_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
                            j += 1;
                        }
                    } else {
                        bytemuck::bytes_of_mut(&mut tmp)
                            .copy_from_slice(&row[idx * 4..(idx + $lanes) * 4]);
                    }
                    $vec::load_t($token, &tmp)
                        .store((&mut $dst[i..i + $lanes]).try_into().unwrap());
                    i += $lanes;
                }
            }
        }

        while i < $count {
            $dst[i] = read_plane_f32($ps.spec, row, $start + i, comp);
            i += 1;
        }
    }};
}

/// Body of the outlined per-tier chroma upsampler.
///
/// Decodes the contiguous source chroma samples for the tile once via
/// `$load_fn`, then runs pure `f32` vector upsampling with zero redundant
/// source loads and zero format-match branches inside the upsampling loops.
macro_rules! fill_chroma_tile_body {
    ($vec:ident, $lanes:tt, $load_fn:ident, $token:ident, $c:ident, $x_tile:ident, $len:ident, $buf:ident, $src0:ident, $src1:ident) => {{
        let two_lanes = $lanes * 2;
        let p0 = PlaneSlice {
            spec: $c.spec,
            kind: $c.kind,
            row: $c.row0,
            row_u16: $c.r0_u16,
            semi: $c.semi,
            comp: $c.comp,
        };
        let p1 = PlaneSlice {
            spec: $c.spec,
            kind: $c.kind,
            row: $c.row1,
            row_u16: $c.r1_u16,
            semi: $c.semi,
            comp: $c.comp,
        };

        if $c.hx == 1 {
            let simd_n = ($len / $lanes) * $lanes;
            if simd_n > 0 {
                $load_fn($token, &p0, $x_tile, simd_n, &mut $buf[..simd_n]);
                if $c.bilinear && $c.ty != 0.0 {
                    $load_fn($token, &p1, $x_tile, simd_n, &mut $src1[..simd_n]);
                    let ty_v = $vec::splat_t($token, $c.ty);
                    let mut i = 0usize;
                    while i < simd_n {
                        let s0 = $vec::load_t($token, (&$buf[i..i + $lanes]).try_into().unwrap());
                        let s1 = $vec::load_t($token, (&$src1[i..i + $lanes]).try_into().unwrap());
                        (s0 + (s1 - s0) * ty_v)
                            .store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                        i += $lanes;
                    }
                }
            }
            let mut i = simd_n;
            while i < $len {
                let gx = $c.ox + ($x_tile + i) as u32;
                $buf[i] = if $c.bilinear {
                    sample_chroma_bilinear_cold(
                        $c.spec, $c.row0, $c.row1, $c.ty, gx, $c.hx, $c.dx, $c.ox0, $c.w_max,
                        $c.comp,
                    )
                } else {
                    let cx = ((gx - $c.ox0).min($c.w_max)) as usize;
                    read_plane_code($c.spec, $c.row0, cx, $c.comp) as f32
                };
                i += 1;
            }
        } else if !$c.bilinear {
            // hx == 2 Nearest
            let mut i = 0usize;
            if i < $len && (($c.ox + ($x_tile + i) as u32) & 1) != 0 {
                let gx = $c.ox + ($x_tile + i) as u32;
                let cx = ((gx / 2 - $c.ox0).min($c.w_max)) as usize;
                $buf[i] = read_plane_code($c.spec, $c.row0, cx, $c.comp) as f32;
                i += 1;
            }
            if i < $len {
                let k_start = ((($c.ox + ($x_tile + i) as u32) / 2) - $c.ox0) as usize;
                let plane_w = ($c.w_max as usize) + 1;
                let iters = (($len - i) / two_lanes).min(plane_w.saturating_sub(k_start) / $lanes);
                if iters > 0 {
                    let n_src = iters * $lanes;
                    $load_fn($token, &p0, k_start, n_src, &mut $src0[..n_src]);
                    let mut j = 0usize;
                    while j < n_src {
                        let cv = $vec::load_t($token, (&$src0[j..j + $lanes]).try_into().unwrap());
                        let (lo, hi) = zip_linear!($lanes, $vec, $token, cv, cv);
                        lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                        hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                        i += two_lanes;
                        j += $lanes;
                    }
                }
            }
            while i < $len {
                let gx = $c.ox + ($x_tile + i) as u32;
                let cx = ((gx / 2 - $c.ox0).min($c.w_max)) as usize;
                $buf[i] = read_plane_code($c.spec, $c.row0, cx, $c.comp) as f32;
                i += 1;
            }
        } else if $c.dx == 0.0 {
            // hx == 2 Bilinear Left / TopLeft / BottomLeft (even: tx=0.0, odd: tx=0.5)
            let mut i = 0usize;
            if i < $len && (($c.ox + ($x_tile + i) as u32) & 1) != 0 {
                let gx = $c.ox + ($x_tile + i) as u32;
                $buf[i] = sample_chroma_bilinear_cold(
                    $c.spec, $c.row0, $c.row1, $c.ty, gx, $c.hx, $c.dx, $c.ox0, $c.w_max, $c.comp,
                );
                i += 1;
            }
            if i < $len {
                let k_start = ((($c.ox + ($x_tile + i) as u32) / 2) - $c.ox0) as usize;
                let plane_w = ($c.w_max as usize) + 1;
                let iters = (($len - i) / two_lanes).min(plane_w.saturating_sub(k_start) / $lanes);
                if iters > 0 {
                    let n_vec = iters * $lanes;
                    let n_avail = (n_vec + 1).min(plane_w - k_start);
                    $load_fn($token, &p0, k_start, n_avail, &mut $src0[..n_avail]);
                    if n_avail <= n_vec {
                        $src0[n_vec] = $src0[n_vec - 1];
                    }
                    let half_v = $vec::splat_t($token, 0.5);
                    if $c.ty == 0.0 {
                        let mut j = 0usize;
                        while j < n_vec {
                            let s00 =
                                $vec::load_t($token, (&$src0[j..j + $lanes]).try_into().unwrap());
                            let s01 = $vec::load_t(
                                $token,
                                (&$src0[j + 1..j + 1 + $lanes]).try_into().unwrap(),
                            );
                            let odd = s00 + (s01 - s00) * half_v;
                            let (lo, hi) = zip_linear!($lanes, $vec, $token, s00, odd);
                            lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                            hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                            i += two_lanes;
                            j += $lanes;
                        }
                    } else {
                        $load_fn($token, &p1, k_start, n_avail, &mut $src1[..n_avail]);
                        if n_avail <= n_vec {
                            $src1[n_vec] = $src1[n_vec - 1];
                        }
                        let ty_v = $vec::splat_t($token, $c.ty);
                        let mut j = 0usize;
                        while j < n_vec {
                            let s00 =
                                $vec::load_t($token, (&$src0[j..j + $lanes]).try_into().unwrap());
                            let s01 = $vec::load_t(
                                $token,
                                (&$src0[j + 1..j + 1 + $lanes]).try_into().unwrap(),
                            );
                            let top_o = s00 + (s01 - s00) * half_v;
                            let s10 =
                                $vec::load_t($token, (&$src1[j..j + $lanes]).try_into().unwrap());
                            let s11 = $vec::load_t(
                                $token,
                                (&$src1[j + 1..j + 1 + $lanes]).try_into().unwrap(),
                            );
                            let bot_o = s10 + (s11 - s10) * half_v;
                            let even = s00 + (s10 - s00) * ty_v;
                            let odd = top_o + (bot_o - top_o) * ty_v;
                            let (lo, hi) = zip_linear!($lanes, $vec, $token, even, odd);
                            lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                            hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                            i += two_lanes;
                            j += $lanes;
                        }
                    }
                }
            }
            while i < $len {
                let gx = $c.ox + ($x_tile + i) as u32;
                $buf[i] = sample_chroma_bilinear_cold(
                    $c.spec, $c.row0, $c.row1, $c.ty, gx, $c.hx, $c.dx, $c.ox0, $c.w_max, $c.comp,
                );
                i += 1;
            }
        } else {
            // hx == 2 Bilinear Center / Top / Bottom (dx == 0.5: even tx=0.75, odd tx=0.25)
            let mut i = 0usize;
            while i < $len {
                let gx = $c.ox + ($x_tile + i) as u32;
                if (gx & 1) == 0 && (gx / 2) > $c.ox0 {
                    break;
                }
                $buf[i] = sample_chroma_bilinear_cold(
                    $c.spec, $c.row0, $c.row1, $c.ty, gx, $c.hx, $c.dx, $c.ox0, $c.w_max, $c.comp,
                );
                i += 1;
            }
            if i < $len {
                let k_start = ((($c.ox + ($x_tile + i) as u32) / 2) - $c.ox0) as usize;
                let plane_w = ($c.w_max as usize) + 1;
                let iters = (($len - i) / two_lanes).min(plane_w.saturating_sub(k_start) / $lanes);
                if iters > 0 {
                    let n_vec = iters * $lanes;
                    let n_avail = (n_vec + 2).min(plane_w - (k_start - 1));
                    $load_fn($token, &p0, k_start - 1, n_avail, &mut $src0[..n_avail]);
                    if n_avail <= n_vec + 1 {
                        $src0[n_vec + 1] = $src0[n_vec];
                    }
                    let w75 = $vec::splat_t($token, 0.75);
                    let w25 = $vec::splat_t($token, 0.25);
                    if $c.ty == 0.0 {
                        let mut j = 0usize;
                        while j < n_vec {
                            let prev0 =
                                $vec::load_t($token, (&$src0[j..j + $lanes]).try_into().unwrap());
                            let cur0 = $vec::load_t(
                                $token,
                                (&$src0[j + 1..j + 1 + $lanes]).try_into().unwrap(),
                            );
                            let next0 = $vec::load_t(
                                $token,
                                (&$src0[j + 2..j + 2 + $lanes]).try_into().unwrap(),
                            );
                            let even = prev0 + (cur0 - prev0) * w75;
                            let odd = cur0 + (next0 - cur0) * w25;
                            let (lo, hi) = zip_linear!($lanes, $vec, $token, even, odd);
                            lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                            hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                            i += two_lanes;
                            j += $lanes;
                        }
                    } else {
                        $load_fn($token, &p1, k_start - 1, n_avail, &mut $src1[..n_avail]);
                        if n_avail <= n_vec + 1 {
                            $src1[n_vec + 1] = $src1[n_vec];
                        }
                        let ty_v = $vec::splat_t($token, $c.ty);
                        let mut j = 0usize;
                        while j < n_vec {
                            let prev0 =
                                $vec::load_t($token, (&$src0[j..j + $lanes]).try_into().unwrap());
                            let cur0 = $vec::load_t(
                                $token,
                                (&$src0[j + 1..j + 1 + $lanes]).try_into().unwrap(),
                            );
                            let next0 = $vec::load_t(
                                $token,
                                (&$src0[j + 2..j + 2 + $lanes]).try_into().unwrap(),
                            );
                            let top_e = prev0 + (cur0 - prev0) * w75;
                            let top_o = cur0 + (next0 - cur0) * w25;
                            let prev1 =
                                $vec::load_t($token, (&$src1[j..j + $lanes]).try_into().unwrap());
                            let cur1 = $vec::load_t(
                                $token,
                                (&$src1[j + 1..j + 1 + $lanes]).try_into().unwrap(),
                            );
                            let next1 = $vec::load_t(
                                $token,
                                (&$src1[j + 2..j + 2 + $lanes]).try_into().unwrap(),
                            );
                            let bot_e = prev1 + (cur1 - prev1) * w75;
                            let bot_o = cur1 + (next1 - cur1) * w25;
                            let even = top_e + (bot_e - top_e) * ty_v;
                            let odd = top_o + (bot_o - top_o) * ty_v;
                            let (lo, hi) = zip_linear!($lanes, $vec, $token, even, odd);
                            lo.store((&mut $buf[i..i + $lanes]).try_into().unwrap());
                            hi.store((&mut $buf[i + $lanes..i + two_lanes]).try_into().unwrap());
                            i += two_lanes;
                            j += $lanes;
                        }
                    }
                }
            }
            while i < $len {
                let gx = $c.ox + ($x_tile + i) as u32;
                $buf[i] = sample_chroma_bilinear_cold(
                    $c.spec, $c.row0, $c.row1, $c.ty, gx, $c.hx, $c.dx, $c.ox0, $c.w_max, $c.comp,
                );
                i += 1;
            }
        }
    }};
}

/// Body of the outlined per-tier tile writer.
///
/// Dispatches `(writer.sample, writer.order)` once per 64-px tile and is
/// shared across YCbCr, monochrome, and planar-RGB reconstruction.
macro_rules! store_rgb_tile_body {
    (
        $vec:ident, $lanes:tt, $n3:literal, $n4:literal, $token:ident,
        $writer:ident, $dst_row:ident, $x_tile:ident, $len:ident,
        $r_buf:ident, $g_buf:ident, $b_buf:ident, $a_buf:ident
    ) => {{
        let zero = $vec::zero_t($token);
        let one = $vec::splat_t($token, 1.0);
        let half = $vec::splat_t($token, 0.5);
        let is_bgr = matches!(
            $writer.order,
            ChannelOrder::Bgr | ChannelOrder::Bgra | ChannelOrder::Bgrx
        );
        let (c0_buf, c2_buf) = if is_bgr {
            ($b_buf, $r_buf)
        } else {
            ($r_buf, $b_buf)
        };

        match ($writer.sample, $writer.order) {
            (SampleType::U8, ChannelOrder::Rgb | ChannelOrder::Bgr) => {
                let scale = $vec::splat_t($token, 255.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let c0 = $vec::load_t($token, (&c0_buf[i..i + $lanes]).try_into().unwrap());
                    let g = $vec::load_t($token, (&$g_buf[i..i + $lanes]).try_into().unwrap());
                    let c2 = $vec::load_t($token, (&c2_buf[i..i + $lanes]).try_into().unwrap());
                    let q0 = $vec::blend(c0.simd_gt(zero), c0.min_fast(one), zero) * scale + half;
                    let q1 = $vec::blend(g.simd_gt(zero), g.min_fast(one), zero) * scale + half;
                    let q2 = $vec::blend(c2.simd_gt(zero), c2.min_fast(one), zero) * scale + half;
                    let [v0, v1, v2] = $vec::interleave_3ch([q0, q1, q2]);
                    let a0 = v0.to_u8_with::<TRUNC_NONNEG>();
                    let a1 = v1.to_u8_with::<TRUNC_NONNEG>();
                    let a2 = v2.to_u8_with::<TRUNC_NONNEG>();
                    let o = ($x_tile + i) * 3;
                    if valid == $lanes {
                        let chunk = &mut $dst_row[o..o + $n3];
                        chunk[..$lanes].copy_from_slice(&a0);
                        chunk[$lanes..2 * $lanes].copy_from_slice(&a1);
                        chunk[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                    } else {
                        let mut pad = [0u8; $n3];
                        pad[..$lanes].copy_from_slice(&a0);
                        pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                        pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                        let rb = valid * 3;
                        $dst_row[o..o + rb].copy_from_slice(&pad[..rb]);
                    }
                    i += $lanes;
                }
            }
            (
                SampleType::U8,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Rgbx | ChannelOrder::Bgrx,
            ) => {
                let scale = $vec::splat_t($token, 255.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let c0 = $vec::load_t($token, (&c0_buf[i..i + $lanes]).try_into().unwrap());
                    let g = $vec::load_t($token, (&$g_buf[i..i + $lanes]).try_into().unwrap());
                    let c2 = $vec::load_t($token, (&c2_buf[i..i + $lanes]).try_into().unwrap());
                    let a = match $a_buf {
                        Some(ab) => $vec::load_t($token, (&ab[i..i + $lanes]).try_into().unwrap()),
                        None => one,
                    };
                    let u0 = ($vec::blend(c0.simd_gt(zero), c0.min_fast(one), zero) * scale + half)
                        .to_u8_with::<TRUNC_NONNEG>();
                    let u1 = ($vec::blend(g.simd_gt(zero), g.min_fast(one), zero) * scale + half)
                        .to_u8_with::<TRUNC_NONNEG>();
                    let u2 = ($vec::blend(c2.simd_gt(zero), c2.min_fast(one), zero) * scale + half)
                        .to_u8_with::<TRUNC_NONNEG>();
                    let u3 = ($vec::blend(a.simd_gt(zero), a.min_fast(one), zero) * scale + half)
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
                    let o = ($x_tile + i) * 4;
                    if valid == $lanes {
                        $dst_row[o..o + $n4].copy_from_slice(&packed);
                    } else {
                        let rb = valid * 4;
                        $dst_row[o..o + rb].copy_from_slice(&packed[..rb]);
                    }
                    i += $lanes;
                }
            }
            (SampleType::U8, ChannelOrder::Gray) => {
                let scale = $vec::splat_t($token, 255.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let r = $vec::load_t($token, (&$r_buf[i..i + $lanes]).try_into().unwrap());
                    let q0 = $vec::blend(r.simd_gt(zero), r.min_fast(one), zero) * scale + half;
                    let a0 = q0.to_u8_with::<TRUNC_NONNEG>();
                    let o = $x_tile + i;
                    $dst_row[o..o + valid].copy_from_slice(&a0[..valid]);
                    i += $lanes;
                }
            }
            (SampleType::U8, ChannelOrder::GrayAlpha) => {
                let scale = $vec::splat_t($token, 255.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let r = $vec::load_t($token, (&$r_buf[i..i + $lanes]).try_into().unwrap());
                    let a = match $a_buf {
                        Some(ab) => $vec::load_t($token, (&ab[i..i + $lanes]).try_into().unwrap()),
                        None => one,
                    };
                    let q0 = $vec::blend(r.simd_gt(zero), r.min_fast(one), zero) * scale + half;
                    let q1 = $vec::blend(a.simd_gt(zero), a.min_fast(one), zero) * scale + half;
                    let (v0, v1) = zip_linear!($lanes, $vec, $token, q0, q1);
                    let a0 = v0.to_u8_with::<TRUNC_NONNEG>();
                    let a1 = v1.to_u8_with::<TRUNC_NONNEG>();
                    let o = ($x_tile + i) * 2;
                    if valid == $lanes {
                        $dst_row[o..o + $lanes].copy_from_slice(&a0);
                        $dst_row[o + $lanes..o + 2 * $lanes].copy_from_slice(&a1);
                    } else {
                        let mut pad = [0u8; $lanes * 2];
                        pad[..$lanes].copy_from_slice(&a0);
                        pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                        let rb = valid * 2;
                        $dst_row[o..o + rb].copy_from_slice(&pad[..rb]);
                    }
                    i += $lanes;
                }
            }
            (SampleType::U16, ChannelOrder::Rgb | ChannelOrder::Bgr) => {
                let scale = $vec::splat_t($token, 65535.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let c0 = $vec::load_t($token, (&c0_buf[i..i + $lanes]).try_into().unwrap());
                    let g = $vec::load_t($token, (&$g_buf[i..i + $lanes]).try_into().unwrap());
                    let c2 = $vec::load_t($token, (&c2_buf[i..i + $lanes]).try_into().unwrap());
                    let q0 = $vec::blend(c0.simd_gt(zero), c0.min_fast(one), zero) * scale + half;
                    let q1 = $vec::blend(g.simd_gt(zero), g.min_fast(one), zero) * scale + half;
                    let q2 = $vec::blend(c2.simd_gt(zero), c2.min_fast(one), zero) * scale + half;
                    let [v0, v1, v2] = $vec::interleave_3ch([q0, q1, q2]);
                    let a0 = v0.to_u16_with::<TRUNC_NONNEG>();
                    let a1 = v1.to_u16_with::<TRUNC_NONNEG>();
                    let a2 = v2.to_u16_with::<TRUNC_NONNEG>();
                    let o = ($x_tile + i) * 6;
                    if valid == $lanes {
                        let chunk = &mut $dst_row[o..o + $n3 * 2];
                        chunk[..$lanes * 2].copy_from_slice(bytemuck::bytes_of(&a0));
                        chunk[$lanes * 2..$lanes * 4].copy_from_slice(bytemuck::bytes_of(&a1));
                        chunk[$lanes * 4..$lanes * 6].copy_from_slice(bytemuck::bytes_of(&a2));
                    } else {
                        let mut pad = [0u16; $n3];
                        pad[..$lanes].copy_from_slice(&a0);
                        pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                        pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                        let rb = valid * 6;
                        $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                    }
                    i += $lanes;
                }
            }
            (
                SampleType::U16,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Rgbx | ChannelOrder::Bgrx,
            ) => {
                let scale = $vec::splat_t($token, 65535.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let c0 = $vec::load_t($token, (&c0_buf[i..i + $lanes]).try_into().unwrap());
                    let g = $vec::load_t($token, (&$g_buf[i..i + $lanes]).try_into().unwrap());
                    let c2 = $vec::load_t($token, (&c2_buf[i..i + $lanes]).try_into().unwrap());
                    let a = match $a_buf {
                        Some(ab) => $vec::load_t($token, (&ab[i..i + $lanes]).try_into().unwrap()),
                        None => one,
                    };
                    let u0 = ($vec::blend(c0.simd_gt(zero), c0.min_fast(one), zero) * scale + half)
                        .to_u16_with::<TRUNC_NONNEG>();
                    let u1 = ($vec::blend(g.simd_gt(zero), g.min_fast(one), zero) * scale + half)
                        .to_u16_with::<TRUNC_NONNEG>();
                    let u2 = ($vec::blend(c2.simd_gt(zero), c2.min_fast(one), zero) * scale + half)
                        .to_u16_with::<TRUNC_NONNEG>();
                    let u3 = ($vec::blend(a.simd_gt(zero), a.min_fast(one), zero) * scale + half)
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
                    let o = ($x_tile + i) * 8;
                    let bytes = bytemuck::bytes_of(&packed);
                    if valid == $lanes {
                        $dst_row[o..o + $n4 * 2].copy_from_slice(bytes);
                    } else {
                        let rb = valid * 8;
                        $dst_row[o..o + rb].copy_from_slice(&bytes[..rb]);
                    }
                    i += $lanes;
                }
            }
            (SampleType::U16, ChannelOrder::Gray) => {
                let scale = $vec::splat_t($token, 65535.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let r = $vec::load_t($token, (&$r_buf[i..i + $lanes]).try_into().unwrap());
                    let q0 = $vec::blend(r.simd_gt(zero), r.min_fast(one), zero) * scale + half;
                    let a0 = q0.to_u16_with::<TRUNC_NONNEG>();
                    let o = ($x_tile + i) * 2;
                    let rb = valid * 2;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&a0)[..rb]);
                    i += $lanes;
                }
            }
            (SampleType::U16, ChannelOrder::GrayAlpha) => {
                let scale = $vec::splat_t($token, 65535.0);
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let r = $vec::load_t($token, (&$r_buf[i..i + $lanes]).try_into().unwrap());
                    let a = match $a_buf {
                        Some(ab) => $vec::load_t($token, (&ab[i..i + $lanes]).try_into().unwrap()),
                        None => one,
                    };
                    let q0 = $vec::blend(r.simd_gt(zero), r.min_fast(one), zero) * scale + half;
                    let q1 = $vec::blend(a.simd_gt(zero), a.min_fast(one), zero) * scale + half;
                    let (v0, v1) = zip_linear!($lanes, $vec, $token, q0, q1);
                    let a0 = v0.to_u16_with::<TRUNC_NONNEG>();
                    let a1 = v1.to_u16_with::<TRUNC_NONNEG>();
                    let o = ($x_tile + i) * 4;
                    if valid == $lanes {
                        $dst_row[o..o + $lanes * 2].copy_from_slice(bytemuck::bytes_of(&a0));
                        $dst_row[o + $lanes * 2..o + $lanes * 4]
                            .copy_from_slice(bytemuck::bytes_of(&a1));
                    } else {
                        let mut pad = [0u16; $lanes * 2];
                        pad[..$lanes].copy_from_slice(&a0);
                        pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                        let rb = valid * 4;
                        $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                    }
                    i += $lanes;
                }
            }
            (SampleType::F32, ChannelOrder::Rgb | ChannelOrder::Bgr) => {
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let c0 = $vec::load_t($token, (&c0_buf[i..i + $lanes]).try_into().unwrap());
                    let g = $vec::load_t($token, (&$g_buf[i..i + $lanes]).try_into().unwrap());
                    let c2 = $vec::load_t($token, (&c2_buf[i..i + $lanes]).try_into().unwrap());
                    let [v0, v1, v2] = $vec::interleave_3ch([c0, g, c2]);
                    let a0 = v0.to_array();
                    let a1 = v1.to_array();
                    let a2 = v2.to_array();
                    let o = ($x_tile + i) * 12;
                    if valid == $lanes {
                        let chunk = &mut $dst_row[o..o + $n3 * 4];
                        chunk[..$lanes * 4].copy_from_slice(bytemuck::bytes_of(&a0));
                        chunk[$lanes * 4..$lanes * 8].copy_from_slice(bytemuck::bytes_of(&a1));
                        chunk[$lanes * 8..$lanes * 12].copy_from_slice(bytemuck::bytes_of(&a2));
                    } else {
                        let mut pad = [0.0f32; $n3];
                        pad[..$lanes].copy_from_slice(&a0);
                        pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                        pad[2 * $lanes..3 * $lanes].copy_from_slice(&a2);
                        let rb = valid * 12;
                        $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                    }
                    i += $lanes;
                }
            }
            (
                SampleType::F32,
                ChannelOrder::Rgba | ChannelOrder::Bgra | ChannelOrder::Rgbx | ChannelOrder::Bgrx,
            ) => {
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let c0 = $vec::load_t($token, (&c0_buf[i..i + $lanes]).try_into().unwrap());
                    let g = $vec::load_t($token, (&$g_buf[i..i + $lanes]).try_into().unwrap());
                    let c2 = $vec::load_t($token, (&c2_buf[i..i + $lanes]).try_into().unwrap());
                    let a = match $a_buf {
                        Some(ab) => $vec::load_t($token, (&ab[i..i + $lanes]).try_into().unwrap()),
                        None => one,
                    };
                    let [v0, v1, v2, v3] = $vec::interleave_4ch([c0, g, c2, a]);
                    let a0 = v0.to_array();
                    let a1 = v1.to_array();
                    let a2 = v2.to_array();
                    let a3 = v3.to_array();
                    let o = ($x_tile + i) * 16;
                    if valid == $lanes {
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
                        let rb = valid * 16;
                        $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                    }
                    i += $lanes;
                }
            }
            (SampleType::F32, ChannelOrder::Gray) => {
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let r = $vec::load_t($token, (&$r_buf[i..i + $lanes]).try_into().unwrap());
                    let a0 = r.to_array();
                    let o = ($x_tile + i) * 4;
                    let rb = valid * 4;
                    $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&a0)[..rb]);
                    i += $lanes;
                }
            }
            (SampleType::F32, ChannelOrder::GrayAlpha) => {
                let mut i = 0usize;
                while i < $len {
                    let valid = ($len - i).min($lanes);
                    let r = $vec::load_t($token, (&$r_buf[i..i + $lanes]).try_into().unwrap());
                    let a = match $a_buf {
                        Some(ab) => $vec::load_t($token, (&ab[i..i + $lanes]).try_into().unwrap()),
                        None => one,
                    };
                    let (v0, v1) = zip_linear!($lanes, $vec, $token, r, a);
                    let a0 = v0.to_array();
                    let a1 = v1.to_array();
                    let o = ($x_tile + i) * 8;
                    if valid == $lanes {
                        $dst_row[o..o + $lanes * 4].copy_from_slice(bytemuck::bytes_of(&a0));
                        $dst_row[o + $lanes * 4..o + $lanes * 8]
                            .copy_from_slice(bytemuck::bytes_of(&a1));
                    } else {
                        let mut pad = [0.0f32; $lanes * 2];
                        pad[..$lanes].copy_from_slice(&a0);
                        pad[$lanes..2 * $lanes].copy_from_slice(&a1);
                        let rb = valid * 8;
                        $dst_row[o..o + rb].copy_from_slice(&bytemuck::bytes_of(&pad)[..rb]);
                    }
                    i += $lanes;
                }
            }
            _ => {}
        }
    }};
}

// ---------------------------------------------------------------------------
// Outlined per-tier shared helpers (one copy per ISA, zero macro bloat)
// ---------------------------------------------------------------------------

#[archmage::attune(wrap, inline(never))]
fn load_plane_slice_v3_t(
    token: archmage::X64V3Token,
    ps: &PlaneSlice<'_>,
    start: usize,
    count: usize,
    dst: &mut [f32],
) {
    type V = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    load_plane_slice_body!(V, 8, token, ps, start, count, dst);
}

#[archmage::attune(wrap, inline(never))]
fn fill_chroma_tile_v3_t(
    token: archmage::X64V3Token,
    c: &ChromaPlane<'_>,
    x_tile: usize,
    len: usize,
    buf: &mut [f32; TILE],
    src0: &mut [f32; CHROMA_SCRATCH],
    src1: &mut [f32; TILE],
) {
    type V = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    fill_chroma_tile_body!(
        V,
        8,
        load_plane_slice_v3_t,
        token,
        c,
        x_tile,
        len,
        buf,
        src0,
        src1
    );
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(wrap, inline(never))]
fn store_rgb_tile_v3_t(
    token: archmage::X64V3Token,
    writer: DstWriter,
    dst_row: &mut [u8],
    x_tile: usize,
    len: usize,
    r_buf: &[f32; TILE],
    g_buf: &[f32; TILE],
    b_buf: &[f32; TILE],
    a_buf: Option<&[f32; TILE]>,
) {
    type V = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    store_rgb_tile_body!(
        V, 8, 24, 32, token, writer, dst_row, x_tile, len, r_buf, g_buf, b_buf, a_buf
    );
}

#[archmage::attune(wrap, inline(never))]
fn load_plane_slice_neon_t(
    token: archmage::NeonToken,
    ps: &PlaneSlice<'_>,
    start: usize,
    count: usize,
    dst: &mut [f32],
) {
    type V = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    load_plane_slice_body!(V, 4, token, ps, start, count, dst);
}

#[archmage::attune(wrap, inline(never))]
fn fill_chroma_tile_neon_t(
    token: archmage::NeonToken,
    c: &ChromaPlane<'_>,
    x_tile: usize,
    len: usize,
    buf: &mut [f32; TILE],
    src0: &mut [f32; CHROMA_SCRATCH],
    src1: &mut [f32; TILE],
) {
    type V = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    fill_chroma_tile_body!(
        V,
        4,
        load_plane_slice_neon_t,
        token,
        c,
        x_tile,
        len,
        buf,
        src0,
        src1
    );
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(wrap, inline(never))]
fn store_rgb_tile_neon_t(
    token: archmage::NeonToken,
    writer: DstWriter,
    dst_row: &mut [u8],
    x_tile: usize,
    len: usize,
    r_buf: &[f32; TILE],
    g_buf: &[f32; TILE],
    b_buf: &[f32; TILE],
    a_buf: Option<&[f32; TILE]>,
) {
    type V = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    store_rgb_tile_body!(
        V, 4, 12, 16, token, writer, dst_row, x_tile, len, r_buf, g_buf, b_buf, a_buf
    );
}

#[archmage::attune(wrap, inline(never))]
fn load_plane_slice_wasm128_t(
    token: archmage::Wasm128Token,
    ps: &PlaneSlice<'_>,
    start: usize,
    count: usize,
    dst: &mut [f32],
) {
    type V = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    load_plane_slice_body!(V, 4, token, ps, start, count, dst);
}

#[archmage::attune(wrap, inline(never))]
fn fill_chroma_tile_wasm128_t(
    token: archmage::Wasm128Token,
    c: &ChromaPlane<'_>,
    x_tile: usize,
    len: usize,
    buf: &mut [f32; TILE],
    src0: &mut [f32; CHROMA_SCRATCH],
    src1: &mut [f32; TILE],
) {
    type V = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    fill_chroma_tile_body!(
        V,
        4,
        load_plane_slice_wasm128_t,
        token,
        c,
        x_tile,
        len,
        buf,
        src0,
        src1
    );
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(wrap, inline(never))]
fn store_rgb_tile_wasm128_t(
    token: archmage::Wasm128Token,
    writer: DstWriter,
    dst_row: &mut [u8],
    x_tile: usize,
    len: usize,
    r_buf: &[f32; TILE],
    g_buf: &[f32; TILE],
    b_buf: &[f32; TILE],
    a_buf: Option<&[f32; TILE]>,
) {
    type V = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    store_rgb_tile_body!(
        V, 4, 12, 16, token, writer, dst_row, x_tile, len, r_buf, g_buf, b_buf, a_buf
    );
}

// ---------------------------------------------------------------------------
// 1. SIMD YCbCr Ncl Row Reconstruction
// ---------------------------------------------------------------------------

macro_rules! ycbcr_ncl_row_body {
    ($vec:ident, $lanes:tt, $load_fn:ident, $chroma_fn:ident, $store_fn:ident, $token:ident, $p:ident, $dst_row:ident) => {{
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
            let gx0 = $p.ox;
            let aligned_even = (gx0 & 1) == 0;
            let cb_ok = !need_k1 || $p.cb_hx == 1 || (gx0 / 2) > $p.cb_ox0;
            let cr_ok = !need_k1 || $p.cr_hx == 1 || (gx0 / 2) > $p.cr_ox0;
            if aligned_even && cb_ok && cr_ok {
                0
            } else {
                ycbcr_ncl_scalar_prefix($p, $dst_row, need_k1)
            }
        } else {
            0
        };

        let y_slice = PlaneSlice {
            spec: $p.y_spec,
            kind: $p.y_kind,
            row: $p.y_row,
            row_u16: y_u16,
            semi: false,
            comp: 0,
        };
        let cb_plane = ChromaPlane {
            spec: $p.cb_spec,
            kind: $p.cb_kind,
            row0: $p.cb_row0,
            row1: $p.cb_row1,
            r0_u16: cb0_u16,
            r1_u16: cb1_u16,
            ty: $p.cb_ty,
            hx: $p.cb_hx,
            dx: $p.cb_dx,
            ox: $p.ox,
            ox0: $p.cb_ox0,
            w_max: $p.cb_w_max,
            semi: $p.semi,
            comp: $p.cb_comp,
            bilinear: $p.bilinear,
        };
        let cr_plane = ChromaPlane {
            spec: $p.cr_spec,
            kind: $p.cr_kind,
            row0: $p.cr_row0,
            row1: $p.cr_row1,
            r0_u16: cr0_u16,
            r1_u16: cr1_u16,
            ty: $p.cr_ty,
            hx: $p.cr_hx,
            dx: $p.cr_dx,
            ox: $p.ox,
            ox0: $p.cr_ox0,
            w_max: $p.cr_w_max,
            semi: $p.semi,
            comp: $p.cr_comp,
            bilinear: $p.bilinear,
        };
        let a_slice = $p.alpha_row.map(|(spec, kind, row)| PlaneSlice {
            spec,
            kind,
            row,
            row_u16: a_u16,
            semi: false,
            comp: 0,
        });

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
        let alpha_max_v = $p.alpha_max.map(|m| $vec::splat_t($token, m));

        let mut y_buf = [0.0f32; TILE];
        let mut cb_buf = [0.0f32; TILE];
        let mut cr_buf = [0.0f32; TILE];
        let mut a_buf = [1.0f32; TILE];
        let mut chroma_src0 = [0.0f32; CHROMA_SCRATCH];
        let mut chroma_src1 = [0.0f32; TILE];

        let mut x_tile = x_start;
        while x_tile < w {
            let len = (w - x_tile).min(TILE);

            $load_fn($token, &y_slice, x_tile, len, &mut y_buf[..len]);
            $chroma_fn(
                $token,
                &cb_plane,
                x_tile,
                len,
                &mut cb_buf,
                &mut chroma_src0,
                &mut chroma_src1,
            );
            $chroma_fn(
                $token,
                &cr_plane,
                x_tile,
                len,
                &mut cr_buf,
                &mut chroma_src0,
                &mut chroma_src1,
            );
            if let Some(ref a_ps) = a_slice {
                $load_fn($token, a_ps, x_tile, len, &mut a_buf[..len]);
            }

            let mut i = 0usize;
            while i < len {
                let yv = $vec::load_t($token, (&y_buf[i..i + $lanes]).try_into().unwrap());
                let cbv = $vec::load_t($token, (&cb_buf[i..i + $lanes]).try_into().unwrap());
                let crv = $vec::load_t($token, (&cr_buf[i..i + $lanes]).try_into().unwrap());
                let yn = (yv - y_off_v) / y_span_v;
                let cb = (cbv - cb_mid_v) / cb_span_v;
                let cr = (crv - cr_mid_v) / cr_span_v;
                let r = yn + cr_to_r_v * cr;
                let g = (yn + cr_to_g_v * cr) + cb_to_g_v * cb;
                let b = yn + cb_to_b_v * cb;
                r.store((&mut y_buf[i..i + $lanes]).try_into().unwrap());
                g.store((&mut cb_buf[i..i + $lanes]).try_into().unwrap());
                b.store((&mut cr_buf[i..i + $lanes]).try_into().unwrap());
                if let Some(a_max_v) = alpha_max_v {
                    let av = $vec::load_t($token, (&a_buf[i..i + $lanes]).try_into().unwrap());
                    (av / a_max_v).store((&mut a_buf[i..i + $lanes]).try_into().unwrap());
                }
                i += $lanes;
            }

            $store_fn(
                $token,
                $p.writer,
                $dst_row,
                x_tile,
                len,
                &y_buf,
                &cb_buf,
                &cr_buf,
                if alpha_max_v.is_some() {
                    Some(&a_buf)
                } else {
                    None
                },
            );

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
    ycbcr_ncl_row_body!(
        V8,
        8,
        load_plane_slice_v3_t,
        fill_chroma_tile_v3_t,
        store_rgb_tile_v3_t,
        token,
        p,
        dst_row
    )
}

#[archmage::attune]
fn ycbcr_ncl_row_neon_t(
    token: archmage::NeonToken,
    p: &YcbcrNclRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    ycbcr_ncl_row_body!(
        V4,
        4,
        load_plane_slice_neon_t,
        fill_chroma_tile_neon_t,
        store_rgb_tile_neon_t,
        token,
        p,
        dst_row
    )
}

#[archmage::attune]
fn ycbcr_ncl_row_wasm128_t(
    token: archmage::Wasm128Token,
    p: &YcbcrNclRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    ycbcr_ncl_row_body!(
        V4,
        4,
        load_plane_slice_wasm128_t,
        fill_chroma_tile_wasm128_t,
        store_rgb_tile_wasm128_t,
        token,
        p,
        dst_row
    )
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
    ($vec:ident, $lanes:tt, $load_fn:ident, $store_fn:ident, $token:ident, $p:ident, $dst_row:ident) => {{
        let w = $p.w as usize;
        if w == 0 {
            return true;
        }
        let y_u16 = bytemuck::try_cast_slice::<u8, u16>($p.y_row).ok();
        let a_u16 = $p
            .alpha_row
            .and_then(|(_, _, r)| bytemuck::try_cast_slice::<u8, u16>(r).ok());
        let y_slice = PlaneSlice {
            spec: $p.y_spec,
            kind: $p.y_kind,
            row: $p.y_row,
            row_u16: y_u16,
            semi: false,
            comp: 0,
        };
        let a_slice = $p.alpha_row.map(|(spec, kind, row)| PlaneSlice {
            spec,
            kind,
            row,
            row_u16: a_u16,
            semi: false,
            comp: 0,
        });

        let y_off_v = $vec::splat_t($token, $p.y_off);
        let y_span_v = $vec::splat_t($token, $p.y_span);
        let alpha_max_v = $p.alpha_max.map(|m| $vec::splat_t($token, m));

        let mut y_buf = [0.0f32; TILE];
        let mut a_buf = [1.0f32; TILE];

        let mut x_tile = 0usize;
        while x_tile < w {
            let len = (w - x_tile).min(TILE);
            $load_fn($token, &y_slice, x_tile, len, &mut y_buf[..len]);
            if let Some(ref a_ps) = a_slice {
                $load_fn($token, a_ps, x_tile, len, &mut a_buf[..len]);
            }
            let mut i = 0usize;
            while i < len {
                let yv = $vec::load_t($token, (&y_buf[i..i + $lanes]).try_into().unwrap());
                ((yv - y_off_v) / y_span_v).store((&mut y_buf[i..i + $lanes]).try_into().unwrap());
                if let Some(a_max) = alpha_max_v {
                    let av = $vec::load_t($token, (&a_buf[i..i + $lanes]).try_into().unwrap());
                    (av / a_max).store((&mut a_buf[i..i + $lanes]).try_into().unwrap());
                }
                i += $lanes;
            }
            $store_fn(
                $token,
                $p.writer,
                $dst_row,
                x_tile,
                len,
                &y_buf,
                &y_buf,
                &y_buf,
                if alpha_max_v.is_some() {
                    Some(&a_buf)
                } else {
                    None
                },
            );
            x_tile += len;
        }
        true
    }};
}

#[archmage::attune]
fn mono_row_v3_t(token: archmage::X64V3Token, p: &MonoRowParams<'_>, dst_row: &mut [u8]) -> bool {
    type V8 = magetypes::simd::generic::f32x8<archmage::X64V3Token>;
    mono_row_body!(
        V8,
        8,
        load_plane_slice_v3_t,
        store_rgb_tile_v3_t,
        token,
        p,
        dst_row
    )
}

#[archmage::attune]
fn mono_row_neon_t(token: archmage::NeonToken, p: &MonoRowParams<'_>, dst_row: &mut [u8]) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    mono_row_body!(
        V4,
        4,
        load_plane_slice_neon_t,
        store_rgb_tile_neon_t,
        token,
        p,
        dst_row
    )
}

#[archmage::attune]
fn mono_row_wasm128_t(
    token: archmage::Wasm128Token,
    p: &MonoRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    mono_row_body!(
        V4,
        4,
        load_plane_slice_wasm128_t,
        store_rgb_tile_wasm128_t,
        token,
        p,
        dst_row
    )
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
    ($vec:ident, $lanes:tt, $load_fn:ident, $store_fn:ident, $token:ident, $p:ident, $dst_row:ident) => {{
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

        let r_slice = PlaneSlice {
            spec: $p.r_spec,
            kind: $p.r_kind,
            row: $p.r_row,
            row_u16: r_u16,
            semi: false,
            comp: 0,
        };
        let g_slice = PlaneSlice {
            spec: $p.g_spec,
            kind: $p.g_kind,
            row: $p.g_row,
            row_u16: g_u16,
            semi: false,
            comp: 0,
        };
        let b_slice = PlaneSlice {
            spec: $p.b_spec,
            kind: $p.b_kind,
            row: $p.b_row,
            row_u16: b_u16,
            semi: false,
            comp: 0,
        };
        let a_slice = $p.alpha_row.map(|(spec, kind, row)| PlaneSlice {
            spec,
            kind,
            row,
            row_u16: a_u16,
            semi: false,
            comp: 0,
        });

        let r_off_v = $vec::splat_t($token, $p.r_off);
        let r_span_v = $vec::splat_t($token, $p.r_span);
        let g_off_v = $vec::splat_t($token, $p.g_off);
        let g_span_v = $vec::splat_t($token, $p.g_span);
        let b_off_v = $vec::splat_t($token, $p.b_off);
        let b_span_v = $vec::splat_t($token, $p.b_span);
        let alpha_max_v = $p.alpha_max.map(|m| $vec::splat_t($token, m));

        let mut r_buf = [0.0f32; TILE];
        let mut g_buf = [0.0f32; TILE];
        let mut b_buf = [0.0f32; TILE];
        let mut a_buf = [1.0f32; TILE];

        let mut x_tile = 0usize;
        while x_tile < w {
            let len = (w - x_tile).min(TILE);
            $load_fn($token, &r_slice, x_tile, len, &mut r_buf[..len]);
            $load_fn($token, &g_slice, x_tile, len, &mut g_buf[..len]);
            $load_fn($token, &b_slice, x_tile, len, &mut b_buf[..len]);
            if let Some(ref a_ps) = a_slice {
                $load_fn($token, a_ps, x_tile, len, &mut a_buf[..len]);
            }
            let mut i = 0usize;
            while i < len {
                let rv = ($vec::load_t($token, (&r_buf[i..i + $lanes]).try_into().unwrap())
                    - r_off_v)
                    / r_span_v;
                let gv = ($vec::load_t($token, (&g_buf[i..i + $lanes]).try_into().unwrap())
                    - g_off_v)
                    / g_span_v;
                let bv = ($vec::load_t($token, (&b_buf[i..i + $lanes]).try_into().unwrap())
                    - b_off_v)
                    / b_span_v;
                rv.store((&mut r_buf[i..i + $lanes]).try_into().unwrap());
                gv.store((&mut g_buf[i..i + $lanes]).try_into().unwrap());
                bv.store((&mut b_buf[i..i + $lanes]).try_into().unwrap());
                if let Some(a_max) = alpha_max_v {
                    let av = $vec::load_t($token, (&a_buf[i..i + $lanes]).try_into().unwrap());
                    (av / a_max).store((&mut a_buf[i..i + $lanes]).try_into().unwrap());
                }
                i += $lanes;
            }
            $store_fn(
                $token,
                $p.writer,
                $dst_row,
                x_tile,
                len,
                &r_buf,
                &g_buf,
                &b_buf,
                if alpha_max_v.is_some() {
                    Some(&a_buf)
                } else {
                    None
                },
            );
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
    planar_rgb_row_body!(
        V8,
        8,
        load_plane_slice_v3_t,
        store_rgb_tile_v3_t,
        token,
        p,
        dst_row
    )
}

#[archmage::attune]
fn planar_rgb_row_neon_t(
    token: archmage::NeonToken,
    p: &PlanarRgbRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::NeonToken>;
    planar_rgb_row_body!(
        V4,
        4,
        load_plane_slice_neon_t,
        store_rgb_tile_neon_t,
        token,
        p,
        dst_row
    )
}

#[archmage::attune]
fn planar_rgb_row_wasm128_t(
    token: archmage::Wasm128Token,
    p: &PlanarRgbRowParams<'_>,
    dst_row: &mut [u8],
) -> bool {
    type V4 = magetypes::simd::generic::f32x4<archmage::Wasm128Token>;
    planar_rgb_row_body!(
        V4,
        4,
        load_plane_slice_wasm128_t,
        store_rgb_tile_wasm128_t,
        token,
        p,
        dst_row
    )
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
