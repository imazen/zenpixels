//! Algebraic color-space model, image specification, provenance, and gain-map metadata.
//!
//! [`ColorSpace`] is an algebraic enum so mutually exclusive states — such as
//! Oklab carrying BT.709 primaries, CMYK carrying a PQ transfer curve, or an
//! authoritative ICC profile paired with conflicting primaries — are
//! **unrepresentable by construction**.

use alloc::sync::Arc;
use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::num::NonZeroU32;
use whereat::At;

use crate::cicp::{Cicp, CicpProjectionError, CicpTag};
use crate::hdr::{ContentLightLevel, DiffuseWhite, HlgRendering, MasteringDisplay};
use crate::layout::{ChannelOrder, InteropTarget, LayoutError, SampleLayout, SampleType};

/// Validated CIE 1931 `(x, y)` chromaticity coordinate with bit-exact equality & hashing.
#[derive(Clone, Copy, Debug)]
pub struct Chromaticity {
    x: f32,
    y: f32,
}

impl Chromaticity {
    /// CIE 1931 D65 standard illuminant `(0.3127, 0.3290)`.
    pub const D65: Self = Self {
        x: 0.3127,
        y: 0.3290,
    };
    /// CIE 1931 D60 ACES illuminant `(0.32168, 0.33767)`.
    pub const D60: Self = Self {
        x: 0.32168,
        y: 0.33767,
    };
    /// CIE 1931 D50 ICC PCS illuminant `(0.3457, 0.3585)`.
    pub const D50: Self = Self {
        x: 0.3457,
        y: 0.3585,
    };
    /// SMPTE RP 431-2 DCI theater white point `(0.314, 0.351)`.
    pub const DCI: Self = Self { x: 0.314, y: 0.351 };
    /// CIE Standard Illuminant C `(0.310, 0.316)` — NTSC 1953 (BT.470M) & Generic Film.
    pub const C: Self = Self { x: 0.310, y: 0.316 };
    /// Equal-energy illuminant E `(1/3, 1/3)`.
    pub const E: Self = Self {
        x: 1.0 / 3.0,
        y: 1.0 / 3.0,
    };

    /// Validate and construct a physical CIE 1931 `(x, y)` chromaticity coordinate
    /// (`x > 0`, `y > 0`, `x + y < 1`, finite — guarantees strictly positive `X, Y, Z`).
    ///
    /// Use [`new_unbounded_primary`](Self::new_unbounded_primary) for boundary or
    /// virtual/imaginary RGB primaries such as CIE XYZ (`R = (1, 0), B = (0, 0)`) and
    /// ACES2065-1 AP0 (`G = (0, 1)`, `B = (0.0001, -0.0770)`).
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Option<Self> {
        if !x.is_finite() || !y.is_finite() || x <= 0.0 || y <= 0.0 || (x + y) >= 1.0 {
            return None;
        }
        Some(Self { x, y })
    }

    /// Validate and construct an unbounded RGB primary coordinate, permitting boundary
    /// (`y == 0`, such as CIE XYZ `R = (1, 0), B = (0, 0)`) and virtual/imaginary primaries
    /// outside the physical chromaticity triangle such as ACES2065-1 AP0
    /// (`G = (0.0, 1.0)`, `B = (0.0001, -0.0770)`) and ProPhoto RGB (`x + y = 1.0`).
    ///
    /// Requires finite coordinates with `|x|, |y| <= 4.0`. Non-singularity of the resulting
    /// projective RGB → XYZ matrix is verified by [`CustomPrimaries::new`].
    #[inline]
    #[must_use]
    #[doc(alias = "new_primary")]
    pub const fn new_unbounded_primary(x: f32, y: f32) -> Option<Self> {
        if !x.is_finite() || !y.is_finite() || x < -4.0 || x > 4.0 || y < -4.0 || y > 4.0 {
            return None;
        }
        // Normalize `-0.0` to `+0.0` so bitwise Eq/Hash stay canonical.
        let x = if x == 0.0 { 0.0 } else { x };
        let y = if y == 0.0 { 0.0 } else { y };
        Some(Self { x, y })
    }

    /// Validate and construct a physical CIE 1931 `(x, y)` chromaticity coordinate from
    /// ICC `s15Fixed16Number` fixed-point values (`value = raw / 65536.0`, ICC.1:2022 §4.6).
    ///
    /// Every representable coordinate in `[-4.0, 4.0]` converts to `f32` without rounding
    /// error (`|raw| <= 262_144 < 2^24`), so valid `s15Fixed16Number` values round-trip
    /// bit-exact through [`to_s15fixed16`](Self::to_s15fixed16).
    #[inline]
    #[must_use]
    pub const fn from_s15fixed16(x: i32, y: i32) -> Option<Self> {
        Self::new((x as f64 / 65536.0) as f32, (y as f64 / 65536.0) as f32)
    }

    /// Validate and construct an unbounded RGB primary coordinate from ICC `s15Fixed16Number`
    /// values, permitting negative or boundary chromaticities such as ACES AP0 `y_B = -0.0770`.
    #[inline]
    #[must_use]
    #[doc(alias = "from_s15fixed16_primary")]
    pub const fn from_s15fixed16_unbounded_primary(x: i32, y: i32) -> Option<Self> {
        Self::new_unbounded_primary((x as f64 / 65536.0) as f32, (y as f64 / 65536.0) as f32)
    }

    /// Encode this chromaticity as a pair of ICC `s15Fixed16Number` values (`round(v * 65536)`).
    #[inline]
    #[must_use]
    pub const fn to_s15fixed16(self) -> (i32, i32) {
        (round_s15fixed16(self.x), round_s15fixed16(self.y))
    }

    /// Chromaticity `x` coordinate.
    #[inline]
    #[must_use]
    pub const fn x(self) -> f32 {
        self.x
    }

    /// Chromaticity `y` coordinate.
    #[inline]
    #[must_use]
    pub const fn y(self) -> f32 {
        self.y
    }

    /// Tuple `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn xy(self) -> (f32, f32) {
        (self.x, self.y)
    }
}

#[inline]
const fn round_s15fixed16(v: f32) -> i32 {
    let scaled = (v as f64) * 65536.0;
    if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    }
}

impl PartialEq for Chromaticity {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.x.to_bits() == other.x.to_bits() && self.y.to_bits() == other.y.to_bits()
    }
}
impl Eq for Chromaticity {}
impl Hash for Chromaticity {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.x.to_bits().hash(state);
        self.y.to_bits().hash(state);
    }
}

/// Reference white point for XYZ, Gray, or custom-primary RGB spaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WhitePoint {
    /// CIE D65 `(0.3127, 0.3290)` — sRGB, Display P3, BT.709, BT.2020, Adobe RGB.
    #[default]
    D65,
    /// CIE D50 `(0.3457, 0.3585)` — ICC PCS / ProPhoto RGB.
    D50,
    /// SMPTE RP 431-2 DCI theater white `(0.314, 0.351)`.
    Dci,
    /// CIE Standard Illuminant C `(0.310, 0.316)` — NTSC 1953 (BT.470M) & Generic Film.
    C,
    /// CIE Illuminant E `(1/3, 1/3)` — JPEG XL / XYZ equal-energy.
    E,
    /// Explicit validated CIE 1931 `(x, y)` white point.
    Custom(Chromaticity),
}

impl WhitePoint {
    /// CIE 1931 `(x, y)` coordinates of this white point.
    #[inline]
    #[must_use]
    pub const fn xy(self) -> (f32, f32) {
        match self {
            Self::D65 => Chromaticity::D65.xy(),
            Self::D50 => Chromaticity::D50.xy(),
            Self::Dci => Chromaticity::DCI.xy(),
            Self::C => Chromaticity::C.xy(),
            Self::E => Chromaticity::E.xy(),
            Self::Custom(c) => c.xy(),
        }
    }
}

/// Validated custom tristimulus RGB primaries + white point (ICC `cicpType` amendment,
/// JXL, OpenEXR, PNG `cHRM`, HAGC Mode 3 / SMPTE ST 2094-50).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CustomPrimaries {
    r: Chromaticity,
    g: Chromaticity,
    b: Chromaticity,
    white: Chromaticity,
}

impl CustomPrimaries {
    /// ACES2065-1 (SMPTE ST 2065-1) AP0 primaries with D60 white point (negative `y_B = -0.0770`).
    pub const ACES_AP0: Self = match Self::new(
        (0.7347, 0.2653),
        (0.0, 1.0),
        (0.0001, -0.0770),
        (0.32168, 0.33767),
    ) {
        Some(cp) => cp,
        None => unreachable!(),
    };

    /// ACEScg (Academy S-2014-004) AP1 primaries with D60 white point.
    pub const ACES_CG: Self = match Self::new(
        (0.713, 0.293),
        (0.165, 0.830),
        (0.128, 0.044),
        (0.32168, 0.33767),
    ) {
        Some(cp) => cp,
        None => unreachable!(),
    };

    /// ProPhoto RGB / ROMM RGB (ISO 22028-2) primaries with D50 white point.
    pub const PROPHOTO_RGB: Self = match Self::new(
        (0.7347, 0.2653),
        (0.1596, 0.8404),
        (0.0366, 0.0001),
        (0.3457, 0.3585),
    ) {
        Some(cp) => cp,
        None => unreachable!(),
    };

    /// Construct validated custom primaries, verifying a physical white point
    /// (`x > 0, y > 0, x + y < 1`), valid primary coordinates (including imaginary
    /// primaries such as ACES2065-1 AP0), and a finite, non-singular RGB → XYZ matrix.
    #[must_use]
    pub const fn new(
        r: (f32, f32),
        g: (f32, f32),
        b: (f32, f32),
        white: (f32, f32),
    ) -> Option<Self> {
        let (Some(r), Some(g), Some(b), Some(white)) = (
            Chromaticity::new_unbounded_primary(r.0, r.1),
            Chromaticity::new_unbounded_primary(g.0, g.1),
            Chromaticity::new_unbounded_primary(b.0, b.1),
            Chromaticity::new(white.0, white.1),
        ) else {
            return None;
        };
        let cp = Self { r, g, b, white };
        let Some(m) = rgb_to_xyz_from_xy(cp.r.xy(), cp.g.xy(), cp.b.xy(), cp.white.xy()) else {
            return None;
        };
        if inv3_f64(m).is_none() {
            return None;
        }
        Some(cp)
    }

    /// Construct validated custom primaries from eight ICC `s15Fixed16Number` values
    /// in the canonical field order `[xR, yR, xG, yG, xB, yB, xw, yw]` (ICC.1:2022 §10.3
    /// `cicpType` amendment Table 32 / HAGC Mode 3 / SMPTE ST 2094-50).
    #[must_use]
    pub const fn from_s15fixed16(coords: [i32; 8]) -> Option<Self> {
        let (Some(r), Some(g), Some(b), Some(white)) = (
            Chromaticity::from_s15fixed16_unbounded_primary(coords[0], coords[1]),
            Chromaticity::from_s15fixed16_unbounded_primary(coords[2], coords[3]),
            Chromaticity::from_s15fixed16_unbounded_primary(coords[4], coords[5]),
            Chromaticity::from_s15fixed16(coords[6], coords[7]),
        ) else {
            return None;
        };
        let cp = Self { r, g, b, white };
        let Some(m) = rgb_to_xyz_from_xy(cp.r.xy(), cp.g.xy(), cp.b.xy(), cp.white.xy()) else {
            return None;
        };
        if inv3_f64(m).is_none() {
            return None;
        }
        Some(cp)
    }

    /// Encode as eight ICC `s15Fixed16Number` values `[xR, yR, xG, yG, xB, yB, xw, yw]`.
    #[inline]
    #[must_use]
    pub const fn to_s15fixed16(self) -> [i32; 8] {
        let (xr, yr) = self.r.to_s15fixed16();
        let (xg, yg) = self.g.to_s15fixed16();
        let (xb, yb) = self.b.to_s15fixed16();
        let (xw, yw) = self.white.to_s15fixed16();
        [xr, yr, xg, yg, xb, yb, xw, yw]
    }

    /// Decode the 32-byte big-endian `cicpType` custom-primaries extension (ICC.1 §10.3
    /// bytes `12..44`, eight `s15Fixed16Number` values `[xR, yR, xG, yG, xB, yB, xw, yw]`).
    #[must_use]
    pub const fn from_cicp_extension_bytes(bytes: [u8; 32]) -> Option<Self> {
        Self::from_s15fixed16([
            i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            i32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            i32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            i32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            i32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            i32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            i32::from_be_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            i32::from_be_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
        ])
    }

    /// Encode the 32-byte big-endian `cicpType` custom-primaries extension (ICC.1 §10.3
    /// bytes `12..44`).
    #[must_use]
    pub const fn to_cicp_extension_bytes(self) -> [u8; 32] {
        let v = self.to_s15fixed16();
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 8 {
            let b = v[i].to_be_bytes();
            out[i * 4] = b[0];
            out[i * 4 + 1] = b[1];
            out[i * 4 + 2] = b[2];
            out[i * 4 + 3] = b[3];
            i += 1;
        }
        out
    }

    /// Derive the ICC PCS D50-adapted 3×3 primary matrix (`M_D50 = M_adapt · M_native`) per
    /// ICC.1 `cicpType` Amendment Annex 1 (A1.1–A1.4) using Bradford chromatic adaptation to
    /// the ICC PCS adopted white `(0.9642, 1.0000, 0.8249)` (ICC.1:2022 §7.2.16).
    ///
    /// Columns `0`, `1`, `2` (`[m[0][c], m[1][c], m[2][c]]`) are the conforming
    /// `redMatrixColumnTag`, `greenMatrixColumnTag`, and `blueMatrixColumnTag` XYZ triples.
    /// Supports negative chromaticities such as ACES AP0 (`y_B = -0.0770`) without special cases.
    #[must_use]
    pub const fn to_icc_d50_matrix_f64(self) -> Option<[[f64; 3]; 3]> {
        let Some(m_native) =
            rgb_to_xyz_from_xy(self.r.xy(), self.g.xy(), self.b.xy(), self.white.xy())
        else {
            return None;
        };
        let Some(m_adapt) = bradford_adapt_to_icc_d50_f64(self.white.xy()) else {
            return None;
        };
        Some(mul3_mat_f64(m_adapt, m_native))
    }

    /// Red primary `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn red(self) -> Chromaticity {
        self.r
    }

    /// Green primary `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn green(self) -> Chromaticity {
        self.g
    }

    /// Blue primary `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn blue(self) -> Chromaticity {
        self.b
    }

    /// White point `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn white_point(self) -> Chromaticity {
        self.white
    }

    /// CIE 1931 `(x, y)` coordinates of `(R, G, B)` primaries.
    #[allow(clippy::type_complexity)]
    #[inline]
    #[must_use]
    pub const fn chromaticity(self) -> ((f32, f32), (f32, f32), (f32, f32)) {
        (self.r.xy(), self.g.xy(), self.b.xy())
    }

    /// Linear RGB → CIE XYZ (`Y_white = 1.0`, relative to `self.white_point()`) 3×3 matrix in `f64`.
    #[inline]
    #[must_use]
    pub const fn rgb_to_xyz_f64(self) -> Option<[[f64; 3]; 3]> {
        rgb_to_xyz_from_xy(self.r.xy(), self.g.xy(), self.b.xy(), self.white.xy())
    }

    /// Linear-light luminance weights `[Yr, Yg, Yb]` derived from the RGB→XYZ `Y` row.
    #[inline]
    #[must_use]
    pub const fn try_luma_weights(self) -> Option<[f32; 3]> {
        match self.rgb_to_xyz_f64() {
            Some(m) => Some([m[1][0] as f32, m[1][1] as f32, m[1][2] as f32]),
            None => None,
        }
    }

    /// Linear-light luminance weights `[Yr, Yg, Yb]` (BT.709 fallback only if degenerate).
    #[inline]
    #[must_use]
    pub const fn luma_weights(self) -> [f32; 3] {
        match self.try_luma_weights() {
            Some(w) => w,
            None => [0.2126, 0.7152, 0.0722],
        }
    }

    /// Whether `self` and `other` have bit-exact identical CIE 1931 primaries and white point.
    #[inline]
    #[must_use]
    pub const fn same_chromaticity(self, other: Self) -> bool {
        let (ar, ag, ab) = self.chromaticity();
        let (br, bg, bb) = other.chromaticity();
        let aw = self.white.xy();
        let bw = other.white.xy();
        ar.0.to_bits() == br.0.to_bits()
            && ar.1.to_bits() == br.1.to_bits()
            && ag.0.to_bits() == bg.0.to_bits()
            && ag.1.to_bits() == bg.1.to_bits()
            && ab.0.to_bits() == bb.0.to_bits()
            && ab.1.to_bits() == bb.1.to_bits()
            && aw.0.to_bits() == bw.0.to_bits()
            && aw.1.to_bits() == bw.1.to_bits()
    }

    /// Exact 3×3 linear-light gamut conversion matrix from `self` to `dst`, applying
    /// Bradford chromatic adaptation automatically when `self.white_point() != dst.white_point()`.
    #[must_use]
    pub const fn gamut_matrix_to(self, dst: Self) -> Option<[[f32; 3]; 3]> {
        if self.same_chromaticity(dst) {
            return Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        }
        let (Some(src_xyz), Some(dst_xyz)) = (self.rgb_to_xyz_f64(), dst.rgb_to_xyz_f64()) else {
            return None;
        };
        let Some(dst_inv) = inv3_f64(dst_xyz) else {
            return None;
        };
        let sw = self.white.xy();
        let dw = dst.white.xy();
        let adapted_src = if sw.0.to_bits() == dw.0.to_bits() && sw.1.to_bits() == dw.1.to_bits() {
            src_xyz
        } else {
            let Some(bradford) = bradford_adapt_f64(sw, dw) else {
                return None;
            };
            mul3_mat_f64(bradford, src_xyz)
        };
        let m = mul3_mat_f64(dst_inv, adapted_src);
        Some([
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ])
    }

    /// Bradford-adapted 3×3 matrix converting CIE XYZ (at `src_white`) → linear RGB in `self`.
    #[must_use]
    pub const fn xyz_to_rgb_f32(self, src_white: WhitePoint) -> Option<[[f32; 3]; 3]> {
        let Some(dst_xyz) = self.rgb_to_xyz_f64() else {
            return None;
        };
        let Some(dst_inv) = inv3_f64(dst_xyz) else {
            return None;
        };
        let sw = src_white.xy();
        let dw = self.white.xy();
        let m = if sw.0.to_bits() == dw.0.to_bits() && sw.1.to_bits() == dw.1.to_bits() {
            dst_inv
        } else {
            let Some(adapt) = bradford_adapt_f64(sw, dw) else {
                return None;
            };
            mul3_mat_f64(dst_inv, adapt)
        };
        Some([
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ])
    }

    /// Bradford-adapted 3×3 matrix converting linear RGB in `self` → CIE XYZ (at `dst_white`).
    #[must_use]
    pub const fn rgb_to_xyz_f32(self, dst_white: WhitePoint) -> Option<[[f32; 3]; 3]> {
        let Some(src_xyz) = self.rgb_to_xyz_f64() else {
            return None;
        };
        let sw = self.white.xy();
        let dw = dst_white.xy();
        let m = if sw.0.to_bits() == dw.0.to_bits() && sw.1.to_bits() == dw.1.to_bits() {
            src_xyz
        } else {
            let Some(adapt) = bradford_adapt_f64(sw, dw) else {
                return None;
            };
            mul3_mat_f64(adapt, src_xyz)
        };
        Some([
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ])
    }
}

/// Standardized 1-byte `Copy + const` chromaticity primaries (and reference white point) for
/// tristimulus RGB color spaces.
///
/// Covers all 11 standardized ITU-T H.273 Table 2 `ColourPrimaries` codes losslessly
/// (`Primaries::from_cicp(cp)?.to_cicp() == Some(cp)`), plus Adobe RGB (1998) and `Unknown`.
/// Arbitrary custom chromaticities (PNG `cHRM`, OpenEXR, JXL custom primaries, ACES AP0/AP1)
/// live in [`ColorSpace::RgbCustom`] via [`Arc<CustomPrimaries>`] so `Primaries` stays 1 byte,
/// `ParametricColor` stays 24 B, and `ColorSpace` stays 32 B.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Primaries {
    /// ITU-R BT.709 / sRGB primaries, D65 white (CICP 1).
    #[default]
    Bt709,
    /// ITU-R BT.470-6 System M (NTSC 1953) primaries, Illuminant C white `(0.310, 0.316)` (CICP 4).
    Bt470M,
    /// ITU-R BT.470-6 System B, G (PAL/SECAM) primaries, D65 white (CICP 5).
    Bt470Bg,
    /// ITU-R BT.601-7 525 / SMPTE 170M primaries, D65 white (CICP 6).
    Bt601,
    /// SMPTE 240M primaries, D65 white (CICP 7; identical chromaticities to [`Self::Bt601`], distinct code).
    Smpte240M,
    /// Generic film (colour filters using Illuminant C), Illuminant C white `(0.310, 0.316)` (CICP 8).
    GenericFilm,
    /// ITU-R BT.2020 / BT.2100 wide-gamut primaries, D65 white (CICP 9).
    Bt2020,
    /// SMPTE ST 428-1 CIE 1931 XYZ primaries (`R=(1,0), G=(0,1), B=(0,0)`), Equal-Energy E white (CICP 10).
    Xyz,
    /// SMPTE RP 431-2 DCI-P3 theater primaries, DCI white `(0.314, 0.351)` (CICP 11).
    DciP3,
    /// Apple Display P3 / SMPTE EG 432-1 primaries, D65 white (CICP 12).
    DisplayP3,
    /// EBU Tech. 3213-E / JEDEC P22 phosphors, D65 white (CICP 22).
    Ebu3213,
    /// Adobe RGB (1998) primaries, D65 white (no standard H.273 code).
    AdobeRgb,
    /// Unspecified / unknown primaries.
    Unknown,
}

impl Primaries {
    /// CIE 1931 D65 white point `(x, y)`.
    pub const WHITE_D65: (f32, f32) = (0.3127, 0.3290);
    /// SMPTE RP 431-2 DCI theater white point `(x, y)`.
    pub const WHITE_DCI: (f32, f32) = (0.314, 0.351);
    /// CIE Standard Illuminant C white point `(x, y)` (BT.470M / Generic Film).
    pub const WHITE_C: (f32, f32) = (0.310, 0.316);
    /// CIE Equal-Energy Illuminant E white point `(x, y)` (SMPTE ST 428-1 XYZ).
    pub const WHITE_E: (f32, f32) = (1.0 / 3.0, 1.0 / 3.0);

    /// CIE 1931 `(x, y)` coordinates of `(R, G, B)` primaries, or `None` for [`Self::Unknown`].
    #[allow(clippy::type_complexity)]
    #[inline]
    #[must_use]
    pub const fn chromaticity(self) -> Option<((f32, f32), (f32, f32), (f32, f32))> {
        match self {
            Self::Bt709 => Some(((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))),
            Self::Bt470M => Some(((0.67, 0.33), (0.21, 0.71), (0.14, 0.08))),
            Self::Bt470Bg => Some(((0.64, 0.33), (0.29, 0.60), (0.15, 0.06))),
            Self::Bt601 | Self::Smpte240M => Some(((0.630, 0.340), (0.310, 0.595), (0.155, 0.070))),
            Self::GenericFilm => Some(((0.681, 0.319), (0.243, 0.692), (0.145, 0.049))),
            Self::Bt2020 => Some(((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))),
            Self::Xyz => Some(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))),
            Self::DciP3 | Self::DisplayP3 => Some(((0.680, 0.320), (0.265, 0.690), (0.150, 0.060))),
            Self::Ebu3213 => Some(((0.630, 0.340), (0.295, 0.605), (0.155, 0.077))),
            Self::AdobeRgb => Some(((0.64, 0.33), (0.21, 0.71), (0.15, 0.06))),
            Self::Unknown => None,
        }
    }

    /// Reference white point `(x, y)` of these primaries, or `None` for [`Self::Unknown`].
    #[inline]
    #[must_use]
    pub const fn white_point(self) -> Option<(f32, f32)> {
        match self {
            Self::Bt709
            | Self::Bt470Bg
            | Self::Bt601
            | Self::Smpte240M
            | Self::Bt2020
            | Self::DisplayP3
            | Self::Ebu3213
            | Self::AdobeRgb => Some(Self::WHITE_D65),
            Self::Bt470M | Self::GenericFilm => Some(Self::WHITE_C),
            Self::Xyz => Some(Self::WHITE_E),
            Self::DciP3 => Some(Self::WHITE_DCI),
            Self::Unknown => None,
        }
    }

    /// Convert any known [`Primaries`] variant (including named presets such as
    /// [`Self::AdobeRgb`] and [`Self::Bt709`]) into explicit [`CustomPrimaries`],
    /// or `None` for [`Self::Unknown`].
    #[inline]
    #[must_use]
    pub const fn to_custom(self) -> Option<CustomPrimaries> {
        match self {
            Self::Unknown => None,
            other => {
                let (Some((r, g, b)), Some(w)) = (other.chromaticity(), other.white_point()) else {
                    return None;
                };
                CustomPrimaries::new(r, g, b, w)
            }
        }
    }

    /// Derive the ICC PCS D50-adapted 3×3 primary matrix (`M_D50 = M_adapt · M_native`) per
    /// ICC.1 `cicpType` Amendment Annex 1 using Bradford adaptation to PCS D50
    /// `(0.9642, 1.0000, 0.8249)` (ICC.1:2022 §7.2.16).
    ///
    /// Columns `0`, `1`, `2` are the `rXYZ`, `gXYZ`, `bXYZ` matrix column tags.
    #[must_use]
    pub const fn to_icc_d50_matrix_f64(self) -> Option<[[f64; 3]; 3]> {
        let (Some(m_native), Some(w)) = (self.rgb_to_xyz_f64(), self.white_point()) else {
            return None;
        };
        let Some(m_adapt) = bradford_adapt_to_icc_d50_f64(w) else {
            return None;
        };
        Some(mul3_mat_f64(m_adapt, m_native))
    }

    /// Whether `self` and `other` have identical CIE 1931 primaries and white point
    /// (for example [`Self::Bt601`] and [`Self::Smpte240M`]). Returns `false` if either side
    /// is [`Self::Unknown`] unless both are `Unknown`.
    #[inline]
    #[must_use]
    pub const fn same_chromaticity(self, other: Self) -> bool {
        same_primaries_const(self, other)
    }

    /// Map an ITU-T H.273 Table 2 `ColourPrimaries` code to [`Primaries`].
    ///
    /// Lossless across all 11 standardized codes (`1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22`).
    #[inline]
    #[must_use]
    pub const fn from_cicp(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Bt709),
            4 => Some(Self::Bt470M),
            5 => Some(Self::Bt470Bg),
            6 => Some(Self::Bt601),
            7 => Some(Self::Smpte240M),
            8 => Some(Self::GenericFilm),
            9 => Some(Self::Bt2020),
            10 => Some(Self::Xyz),
            11 => Some(Self::DciP3),
            12 => Some(Self::DisplayP3),
            22 => Some(Self::Ebu3213),
            _ => None,
        }
    }

    /// Map [`Primaries`] to an ITU-T H.273 Table 2 `ColourPrimaries` code, when standardized.
    #[inline]
    #[must_use]
    pub const fn to_cicp(self) -> Option<u8> {
        match self {
            Self::Bt709 => Some(1),
            Self::Bt470M => Some(4),
            Self::Bt470Bg => Some(5),
            Self::Bt601 => Some(6),
            Self::Smpte240M => Some(7),
            Self::GenericFilm => Some(8),
            Self::Bt2020 => Some(9),
            Self::Xyz => Some(10),
            Self::DciP3 => Some(11),
            Self::DisplayP3 => Some(12),
            Self::Ebu3213 => Some(22),
            Self::AdobeRgb | Self::Unknown => None,
        }
    }

    /// Linear-light luminance weights `[Yr, Yg, Yb]` derived from the primaries' RGB→XYZ `Y` row,
    /// or `None` for [`Self::Unknown`] (use [`Self::luma_weights`] only when a BT.709 fallback is intended).
    #[inline]
    #[must_use]
    pub const fn try_luma_weights(self) -> Option<[f32; 3]> {
        match self {
            Self::Bt709 => Some([0.2126, 0.7152, 0.0722]),
            Self::DisplayP3 => Some([0.228_974_56, 0.691_738_5, 0.079_286_91]),
            Self::Bt2020 => Some([0.2627, 0.6780, 0.0593]),
            Self::AdobeRgb => Some([0.297_344_98, 0.627_363_56, 0.075_291_46]),
            Self::Xyz => Some([0.0, 1.0, 0.0]),
            Self::Bt470M
            | Self::Bt470Bg
            | Self::Bt601
            | Self::Smpte240M
            | Self::GenericFilm
            | Self::DciP3
            | Self::Ebu3213 => match self.rgb_to_xyz_f64() {
                Some(m) => Some([m[1][0] as f32, m[1][1] as f32, m[1][2] as f32]),
                None => None,
            },
            Self::Unknown => None,
        }
    }

    /// Linear-light luminance weights `[Yr, Yg, Yb]` derived from the primaries' RGB→XYZ `Y` row
    /// (falls back to BT.709 for [`Self::Unknown`]; prefer [`try_luma_weights`](Self::try_luma_weights)
    /// when unknown primaries must be refused).
    #[inline]
    #[must_use]
    pub const fn luma_weights(self) -> [f32; 3] {
        match self.try_luma_weights() {
            Some(w) => w,
            None => [0.2126, 0.7152, 0.0722],
        }
    }

    /// Linear RGB → CIE XYZ (`Y_white = 1.0`, relative to `self.white_point()`) 3×3 matrix in `f64`.
    #[must_use]
    pub const fn rgb_to_xyz_f64(self) -> Option<[[f64; 3]; 3]> {
        if matches!(self, Self::Xyz) {
            return Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        }
        let (Some((r, g, b)), Some(w)) = (self.chromaticity(), self.white_point()) else {
            return None;
        };
        rgb_to_xyz_from_xy(r, g, b, w)
    }

    /// Exact 3×3 linear-light gamut conversion matrix from `self` to `dst`, applying
    /// Bradford chromatic adaptation automatically when `self.white_point() != dst.white_point()`.
    ///
    /// Returns the identity matrix when `self == dst` (for known primaries),
    /// and `None` if either side is [`Self::Unknown`].
    #[must_use]
    pub const fn gamut_matrix_to(self, dst: Self) -> Option<[[f32; 3]; 3]> {
        let (Some(src_xyz), Some(dst_xyz), Some(sw), Some(dw)) = (
            self.rgb_to_xyz_f64(),
            dst.rgb_to_xyz_f64(),
            self.white_point(),
            dst.white_point(),
        ) else {
            return None;
        };
        if same_primaries_const(self, dst) {
            return Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        }
        let Some(dst_inv) = inv3_f64(dst_xyz) else {
            return None;
        };
        let adapted_src = if sw.0.to_bits() == dw.0.to_bits() && sw.1.to_bits() == dw.1.to_bits() {
            src_xyz
        } else {
            let Some(bradford) = bradford_adapt_f64(sw, dw) else {
                return None;
            };
            mul3_mat_f64(bradford, src_xyz)
        };
        let m = mul3_mat_f64(dst_inv, adapted_src);
        Some([
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ])
    }

    /// Bradford-adapted 3×3 matrix converting CIE XYZ (at `src_white`) → linear RGB in `self`.
    #[must_use]
    pub const fn xyz_to_rgb_f32(self, src_white: WhitePoint) -> Option<[[f32; 3]; 3]> {
        let (Some(dst_xyz), Some(dw)) = (self.rgb_to_xyz_f64(), self.white_point()) else {
            return None;
        };
        let Some(dst_inv) = inv3_f64(dst_xyz) else {
            return None;
        };
        let sw = src_white.xy();
        let m = if sw.0.to_bits() == dw.0.to_bits() && sw.1.to_bits() == dw.1.to_bits() {
            dst_inv
        } else {
            let Some(adapt) = bradford_adapt_f64(sw, dw) else {
                return None;
            };
            mul3_mat_f64(dst_inv, adapt)
        };
        Some([
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ])
    }

    /// Bradford-adapted 3×3 matrix converting linear RGB in `self` → CIE XYZ (at `dst_white`).
    #[must_use]
    pub const fn rgb_to_xyz_f32(self, dst_white: WhitePoint) -> Option<[[f32; 3]; 3]> {
        let (Some(src_xyz), Some(sw)) = (self.rgb_to_xyz_f64(), self.white_point()) else {
            return None;
        };
        let dw = dst_white.xy();
        let m = if sw.0.to_bits() == dw.0.to_bits() && sw.1.to_bits() == dw.1.to_bits() {
            src_xyz
        } else {
            let Some(adapt) = bradford_adapt_f64(sw, dw) else {
                return None;
            };
            mul3_mat_f64(adapt, src_xyz)
        };
        Some([
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ])
    }
}

const fn same_primaries_const(a: Primaries, b: Primaries) -> bool {
    match (
        a.chromaticity(),
        b.chromaticity(),
        a.white_point(),
        b.white_point(),
    ) {
        (Some((ar, ag, ab)), Some((br, bg, bb)), Some(aw), Some(bw)) => {
            ar.0.to_bits() == br.0.to_bits()
                && ar.1.to_bits() == br.1.to_bits()
                && ag.0.to_bits() == bg.0.to_bits()
                && ag.1.to_bits() == bg.1.to_bits()
                && ab.0.to_bits() == bb.0.to_bits()
                && ab.1.to_bits() == bb.1.to_bits()
                && aw.0.to_bits() == bw.0.to_bits()
                && aw.1.to_bits() == bw.1.to_bits()
        }
        (None, None, None, None) => true,
        _ => false,
    }
}

/// Projective RGB → CIE XYZ matrix solver (`Q * t = W`, `M_ij = Q_ij * t_j`).
///
/// Uses `[x, y, 1 - x - y]` column vectors directly without dividing by primary `y`,
/// so boundary primaries with `y == 0` (such as CIE XYZ `R=(1,0), B=(0,0)`) solve cleanly
/// and yield exact finite matrices.
const fn rgb_to_xyz_from_xy(
    r: (f32, f32),
    g: (f32, f32),
    b: (f32, f32),
    white: (f32, f32),
) -> Option<[[f64; 3]; 3]> {
    let (rx, ry) = (r.0 as f64, r.1 as f64);
    let (gx, gy) = (g.0 as f64, g.1 as f64);
    let (bx, by) = (b.0 as f64, b.1 as f64);
    let (wx, wy) = (white.0 as f64, white.1 as f64);
    if wy <= 0.0 || wx <= 0.0 || (wx + wy) >= 1.0 {
        return None;
    }
    let q = [
        [rx, gx, bx],
        [ry, gy, by],
        [1.0 - rx - ry, 1.0 - gx - gy, 1.0 - bx - by],
    ];
    let Some(q_inv) = inv3_f64(q) else {
        return None;
    };
    let w = [wx / wy, 1.0, (1.0 - wx - wy) / wy];
    let t = mul3_vec_f64(q_inv, w);
    if !t[0].is_finite()
        || !t[1].is_finite()
        || !t[2].is_finite()
        || t[0].abs() < 1e-9
        || t[1].abs() < 1e-9
        || t[2].abs() < 1e-9
    {
        return None;
    }
    let m = [
        [q[0][0] * t[0], q[0][1] * t[1], q[0][2] * t[2]],
        [q[1][0] * t[0], q[1][1] * t[1], q[1][2] * t[2]],
        [q[2][0] * t[0], q[2][1] * t[1], q[2][2] * t[2]],
    ];
    let mut row = 0;
    while row < 3 {
        let mut col = 0;
        while col < 3 {
            if !m[row][col].is_finite() {
                return None;
            }
            col += 1;
        }
        row += 1;
    }
    Some(m)
}

/// Bradford chromatic adaptation matrix from `source_white` `(x, y)` to `destination_white` `(x, y)`.
pub const fn bradford_adapt_f64(
    source_white: (f32, f32),
    destination_white: (f32, f32),
) -> Option<[[f64; 3]; 3]> {
    const M_BFD: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let (swx, swy) = (source_white.0 as f64, source_white.1 as f64);
    let (dwx, dwy) = (destination_white.0 as f64, destination_white.1 as f64);
    if swy <= 0.0 || dwy <= 0.0 {
        return None;
    }
    let ws = [swx / swy, 1.0, (1.0 - swx - swy) / swy];
    let wd = [dwx / dwy, 1.0, (1.0 - dwx - dwy) / dwy];
    let cs = mul3_vec_f64(M_BFD, ws);
    let cd = mul3_vec_f64(M_BFD, wd);
    if cs[0] == 0.0 || cs[1] == 0.0 || cs[2] == 0.0 {
        return None;
    }
    let Some(m_inv) = inv3_f64(M_BFD) else {
        return None;
    };
    let scaled = [
        [
            M_BFD[0][0] * (cd[0] / cs[0]),
            M_BFD[0][1] * (cd[0] / cs[0]),
            M_BFD[0][2] * (cd[0] / cs[0]),
        ],
        [
            M_BFD[1][0] * (cd[1] / cs[1]),
            M_BFD[1][1] * (cd[1] / cs[1]),
            M_BFD[1][2] * (cd[1] / cs[1]),
        ],
        [
            M_BFD[2][0] * (cd[2] / cs[2]),
            M_BFD[2][1] * (cd[2] / cs[2]),
            M_BFD[2][2] * (cd[2] / cs[2]),
        ],
    ];
    Some(mul3_mat_f64(m_inv, scaled))
}

/// Bradford chromatic adaptation matrix from source white `(swx, swy)` to the ICC.1:2022 §7.2.16
/// PCS adopted white D50 `nCIEXYZ = (0.9642, 1.0000, 0.8249)` (ICC `cicpType` Amendment Annex 1 A1.3).
const fn bradford_adapt_to_icc_d50_f64(sw: (f32, f32)) -> Option<[[f64; 3]; 3]> {
    const M_BFD: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const ICC_PCS_D50_XYZ: [f64; 3] = [0.9642, 1.0, 0.8249];
    let (swx, swy) = (sw.0 as f64, sw.1 as f64);
    if swy <= 0.0 || swx <= 0.0 || (swx + swy) >= 1.0 {
        return None;
    }
    let ws = [swx / swy, 1.0, (1.0 - swx - swy) / swy];
    let cs = mul3_vec_f64(M_BFD, ws);
    let cd = mul3_vec_f64(M_BFD, ICC_PCS_D50_XYZ);
    if cs[0].abs() < 1e-12 || cs[1].abs() < 1e-12 || cs[2].abs() < 1e-12 {
        return None;
    }
    let Some(m_inv) = inv3_f64(M_BFD) else {
        return None;
    };
    let scaled = [
        [
            M_BFD[0][0] * (cd[0] / cs[0]),
            M_BFD[0][1] * (cd[0] / cs[0]),
            M_BFD[0][2] * (cd[0] / cs[0]),
        ],
        [
            M_BFD[1][0] * (cd[1] / cs[1]),
            M_BFD[1][1] * (cd[1] / cs[1]),
            M_BFD[1][2] * (cd[1] / cs[1]),
        ],
        [
            M_BFD[2][0] * (cd[2] / cs[2]),
            M_BFD[2][1] * (cd[2] / cs[2]),
            M_BFD[2][2] * (cd[2] / cs[2]),
        ],
    ];
    Some(mul3_mat_f64(m_inv, scaled))
}

const fn inv3_f64(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let b = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * a + m[0][1] * b + m[0][2] * c;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            a * inv,
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            b * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv,
        ],
        [
            c * inv,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

const fn mul3_vec_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

const fn mul3_mat_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            c += 1;
        }
        r += 1;
    }
    out
}

/// Interpretation of an HLG signal: bare scene-referred vs explicit BT.2100-3 display rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HlgMode {
    /// Raw scene-referred HLG signal (ARIB STD-B67 / BT.2100 OETF without display OOTF).
    #[default]
    Scene,
    /// Display-referred HLG rendered with explicit BT.2100-3 Table 5 display conditions.
    Display(HlgRendering),
}

/// Validated pure power decoding gamma (`L = v^gamma`, OETF `v^(1/gamma)`).
///
/// Unambiguously stores the **decoding** (EOTF) exponent (e.g. `2.2` for standard
/// gamma 2.2, `2.6` for DCI-P3 theater, `1.8` for legacy ProPhoto/Apple).
///
/// Stored internally as [`NonZeroU32`] IEEE 754 bit pattern so `Option<Gamma>` fits in 4 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gamma(NonZeroU32);

impl fmt::Debug for Gamma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Gamma").field(&self.exponent()).finish()
    }
}

impl Gamma {
    /// Pure power decoding gamma `2.6` (distinct from H.273 TC=17 [`Transfer::DciCinema`],
    /// which scales encoded cinema white by `48 / 52.37`).
    pub const DCI_2_6: Self = match Self::new(2.6) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Standard pure decoding gamma `2.2`.
    pub const GAMMA_2_2: Self = match Self::new(2.2) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// ITU-R BT.470-6 System B, G pure decoding gamma `2.8`.
    pub const GAMMA_2_8: Self = match Self::new(2.8) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Adobe RGB (1998) pure decoding gamma `563 / 256` (`2.19921875`).
    pub const ADOBE_RGB: Self = match Self::new(563.0 / 256.0) {
        Some(g) => g,
        None => unreachable!(),
    };
    /// Legacy decoding gamma `1.8`.
    pub const GAMMA_1_8: Self = match Self::new(1.8) {
        Some(g) => g,
        None => unreachable!(),
    };

    /// Construct a validated decoding gamma (`0.0 < exponent <= 100.0`, finite).
    #[inline]
    #[must_use]
    pub const fn new(exponent: f32) -> Option<Self> {
        if !exponent.is_finite() || exponent <= 0.0 || exponent > 100.0 {
            return None;
        }
        match NonZeroU32::new(exponent.to_bits()) {
            Some(bits) => Some(Self(bits)),
            None => None,
        }
    }

    /// Construct from an encoding gamma (e.g. JPEG XL `gamma` / PNG `gAMA`, `v = L^enc_gamma`),
    /// storing the reciprocal decoding exponent `1.0 / enc_gamma`.
    #[inline]
    #[must_use]
    pub const fn from_encoding_gamma(encoding_gamma: f32) -> Option<Self> {
        if !encoding_gamma.is_finite() || encoding_gamma <= 0.0 {
            return None;
        }
        Self::new(1.0 / encoding_gamma)
    }

    /// Decoding (EOTF) exponent `gamma` where `L = v^gamma`.
    #[inline]
    #[must_use]
    pub const fn exponent(self) -> f32 {
        f32::from_bits(self.0.get())
    }
}

/// Electro-optical transfer function (non-linear curve between stored values and light).
///
/// Covers all 16 standardized ITU-T H.273 Table 3 `TransferCharacteristics` codes losslessly
/// (`Transfer::from_cicp(tc)?.to_cicp() == Some(tc)`), plus Adobe RGB (`563/256`) and
/// arbitrary validated pure-power [`Gamma`].
///
/// Distinct variants that share an identical mathematical curve (e.g. [`Self::Bt709`],
/// [`Self::Bt601`], [`Self::Iec61966_2_4`], [`Self::Bt2020_10bit`], [`Self::Bt2020_12bit`])
/// preserve their exact H.273 code on round-trip while reporting `true` from
/// [`Transfer::same_curve`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Transfer {
    /// Linear light (`L = v`, CICP 8).
    Linear,
    /// IEC 61966-2-1 sRGB curve (CICP 13).
    #[default]
    Srgb,
    /// ITU-R BT.709-6 camera curve (CICP 1).
    Bt709,
    /// Pure power curve `v^2.2` (ITU-R BT.470-6 System M, CICP 4).
    ///
    /// Distinct from [`Self::AdobeRgb`] (`v^(563/256)` = `2.19921875`).
    Gamma22,
    /// Pure power curve `v^2.8` (ITU-R BT.470-6 System B, G, CICP 5).
    Gamma28,
    /// ITU-R BT.601-7 / SMPTE 170M curve (CICP 6; identical curve to [`Self::Bt709`], distinct code).
    Bt601,
    /// SMPTE 240M curve (`α = 1.1115`, slope `4.0`, CICP 7).
    Smpte240M,
    /// Logarithmic transfer (`100:1` dynamic range, CICP 9).
    Log100,
    /// Logarithmic transfer (`100 * sqrt(10):1` dynamic range, CICP 10).
    Log100Sqrt10,
    /// IEC 61966-2-4 extended xvYCC curve (CICP 11; odd-symmetric BT.709).
    Iec61966_2_4,
    /// ITU-R BT.1361-0 extended colour gamut system (CICP 12).
    Bt1361,
    /// ITU-R BT.2020-2 10-bit curve (CICP 14; identical curve to [`Self::Bt709`], distinct code).
    Bt2020_10bit,
    /// ITU-R BT.2020-2 12-bit curve (CICP 15; identical curve to [`Self::Bt709`], distinct code).
    Bt2020_12bit,
    /// Adobe RGB (1998) pure power curve `v^(563/256)` (`2.19921875`, no exact H.273 code).
    AdobeRgb,
    /// SMPTE ST 428-1 digital cinema transfer (CICP 17: `L = (52.37 / 48.0) * v^2.6`,
    /// where `L = 1.0` = 48 cd/m² theater white encodes to `(48 / 52.37)^(1/2.6) ≈ 0.967043`).
    ///
    /// Distinct from pure power [`Self::Gamma(Gamma::DCI_2_6)`](Gamma::DCI_2_6) (`L = v^2.6`).
    DciCinema,
    /// Explicit validated pure decoding gamma `L = v^gamma` (JXL, pure 2.6, PNG `gAMA`).
    Gamma(Gamma),
    /// SMPTE ST 2084 Perceptual Quantizer (absolute `0..=10,000 cd/m²`, CICP 16).
    Pq,
    /// ARIB STD-B67 / ITU-R BT.2100 Hybrid Log-Gamma (CICP 18).
    Hlg(HlgMode),
    /// Unspecified / unknown transfer curve.
    Unknown,
}

impl Transfer {
    /// Whether this transfer encodes linear light directly.
    #[inline]
    #[must_use]
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::Linear)
    }

    /// Whether this transfer is an HDR transfer (`Pq` or `Hlg`).
    #[inline]
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Pq | Self::Hlg(_))
    }

    /// Whether this transfer uses the exact BT.709 / BT.601 / BT.2020 / xvYCC transfer equation.
    #[inline]
    #[must_use]
    pub const fn is_bt709_curve(self) -> bool {
        matches!(
            self,
            Self::Bt709
                | Self::Bt601
                | Self::Iec61966_2_4
                | Self::Bt2020_10bit
                | Self::Bt2020_12bit
        )
    }

    /// Whether `self` and `other` evaluate the exact same mathematical transfer curve
    /// (for instance [`Self::Bt709`], [`Self::Bt601`], [`Self::Iec61966_2_4`],
    /// [`Self::Bt2020_10bit`], and [`Self::Bt2020_12bit`], or [`Self::Gamma`] matching a named
    /// pure-power curve bit-for-bit).
    #[inline]
    #[must_use]
    pub const fn same_curve(self, other: Self) -> bool {
        if self.is_bt709_curve() && other.is_bt709_curve() {
            return true;
        }
        match (self, other) {
            (Self::Linear, Self::Linear)
            | (Self::Srgb, Self::Srgb)
            | (Self::Gamma22, Self::Gamma22)
            | (Self::Gamma28, Self::Gamma28)
            | (Self::Smpte240M, Self::Smpte240M)
            | (Self::Log100, Self::Log100)
            | (Self::Log100Sqrt10, Self::Log100Sqrt10)
            | (Self::Bt1361, Self::Bt1361)
            | (Self::AdobeRgb, Self::AdobeRgb)
            | (Self::DciCinema, Self::DciCinema)
            | (Self::Pq, Self::Pq)
            | (Self::Unknown, Self::Unknown) => true,
            (Self::Gamma(a), Self::Gamma(b)) => a.0.get() == b.0.get(),
            (Self::Gamma22, Self::Gamma(g)) | (Self::Gamma(g), Self::Gamma22) => {
                g.0.get() == Gamma::GAMMA_2_2.0.get()
            }
            (Self::Gamma28, Self::Gamma(g)) | (Self::Gamma(g), Self::Gamma28) => {
                g.0.get() == Gamma::GAMMA_2_8.0.get()
            }
            (Self::AdobeRgb, Self::Gamma(g)) | (Self::Gamma(g), Self::AdobeRgb) => {
                g.0.get() == Gamma::ADOBE_RGB.0.get()
            }
            (Self::Linear, Self::Gamma(g)) | (Self::Gamma(g), Self::Linear) => {
                g.0.get() == 1.0f32.to_bits()
            }
            (Self::Hlg(HlgMode::Scene), Self::Hlg(HlgMode::Scene)) => true,
            (Self::Hlg(HlgMode::Display(a)), Self::Hlg(HlgMode::Display(b))) => {
                a.peak().nits().to_bits() == b.peak().nits().to_bits()
                    && a.black_nits().to_bits() == b.black_nits().to_bits()
                    && a.system_gamma().to_bits() == b.system_gamma().to_bits()
            }
            _ => false,
        }
    }

    /// Map an ITU-T H.273 Table 3 `TransferCharacteristics` code to [`Transfer`].
    ///
    /// Lossless bijection across all 16 standardized codes
    /// (`1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18`).
    #[inline]
    #[must_use]
    pub const fn from_cicp(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Bt709),
            4 => Some(Self::Gamma22),
            5 => Some(Self::Gamma28),
            6 => Some(Self::Bt601),
            7 => Some(Self::Smpte240M),
            8 => Some(Self::Linear),
            9 => Some(Self::Log100),
            10 => Some(Self::Log100Sqrt10),
            11 => Some(Self::Iec61966_2_4),
            12 => Some(Self::Bt1361),
            13 => Some(Self::Srgb),
            14 => Some(Self::Bt2020_10bit),
            15 => Some(Self::Bt2020_12bit),
            16 => Some(Self::Pq),
            17 => Some(Self::DciCinema),
            18 => Some(Self::Hlg(HlgMode::Scene)),
            _ => None,
        }
    }

    /// Map [`Transfer`] to an ITU-T H.273 Table 3 `TransferCharacteristics` code, when standardized.
    ///
    /// Note: [`Self::AdobeRgb`] (`563/256`) and pure [`Self::Gamma`] return `None` so they
    /// are never silently relabeled as H.273 TC=4 (`2.2`) or TC=17 (`SMPTE ST 428-1`).
    #[inline]
    #[must_use]
    pub const fn to_cicp(self) -> Option<u8> {
        match self {
            Self::Bt709 => Some(1),
            Self::Gamma22 => Some(4),
            Self::Gamma28 => Some(5),
            Self::Bt601 => Some(6),
            Self::Smpte240M => Some(7),
            Self::Linear => Some(8),
            Self::Log100 => Some(9),
            Self::Log100Sqrt10 => Some(10),
            Self::Iec61966_2_4 => Some(11),
            Self::Bt1361 => Some(12),
            Self::Srgb => Some(13),
            Self::Bt2020_10bit => Some(14),
            Self::Bt2020_12bit => Some(15),
            Self::Pq => Some(16),
            Self::DciCinema => Some(17),
            Self::Hlg(_) => Some(18),
            Self::AdobeRgb | Self::Gamma(_) | Self::Unknown => None,
        }
    }
}

/// Signal quantization range for integer samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SignalRange {
    /// Full range (`0..=255` in `U8`, `0..=65535` in `U16`).
    #[default]
    Full,
    /// Broadcast studio / limited swing (`16..=235` in `U8`, `4096..=60160` in `U16`).
    #[doc(alias = "limited")]
    #[doc(alias = "studio")]
    #[doc(alias = "tv")]
    Narrow,
}

/// Interpretation of an image's alpha (or padding) channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AlphaMode {
    /// No alpha channel is present in the layout.
    #[default]
    None,
    /// Alpha channel is present and logically fully opaque (`1.0` / `255` / `65535`).
    ///
    /// Freshly allocated buffers ([`PixelBuf::new`](crate::PixelBuf::new)) initialize stored alpha
    /// lanes to channel maximum and set `SampleFacts::all_opaque = true`. Zero-copy constructors
    /// ([`PixelBuf::from_typed`](crate::PixelBuf::from_typed), [`PixelBuf::from_bytes`](crate::PixelBuf::from_bytes),
    /// [`PixelView::new`](crate::PixelView::new)) do not mutate caller-supplied storage; converters
    /// and exporters canonicalize unverified `Opaque` alpha lanes to channel maximum unless
    /// `SampleFacts::all_opaque` is proven.
    Opaque,
    /// Unassociated (straight) alpha: RGB is independent of A.
    #[doc(alias = "unpremultiplied")]
    #[doc(alias = "non-premultiplied")]
    #[doc(alias = "unassociated")]
    Straight,
    /// Associated (premultiplied) alpha: RGB is already multiplied by A.
    #[doc(alias = "associated")]
    Premultiplied,
    /// Padding channel (`RGBx` / `BGRx`): bytes carry unspecified values and are ignored.
    Undefined,
}

/// Perceptual / cylindrical color spaces beyond Oklab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PerceptualSpace {
    /// Polar Oklab (`[L, C, h_deg]`).
    Oklch,
    /// CIE 1976 `L*a*b*` (D65).
    CieLab,
    /// Polar CIE `L*C*h°` (D65).
    CieLch,
    /// Perceptual HDR `Jzazbz` (Safdar et al., PQ-based).
    Jzazbz,
    /// Polar `Jzczhz`.
    Jzczhz,
    /// Cylindrical HSL (`[H_deg, S, L]` over sRGB).
    Hsl,
    /// Cylindrical HSV (`[H_deg, S, V]` over sRGB).
    Hsv,
}

/// ICC rendering intent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RenderingIntent {
    /// Perceptual intent (gamut compression preserving visual relationships).
    #[default]
    Perceptual,
    /// Media-relative colorimetric intent.
    RelativeColorimetric,
    /// Saturation intent.
    Saturation,
    /// ICC-absolute colorimetric intent.
    AbsoluteColorimetric,
}

/// High-level data color space recorded in an ICC profile header (bytes 16..20).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IccColorSpace {
    /// `'RGB '`
    Rgb,
    /// `'GRAY'`
    Gray,
    /// `'CMYK'`
    Cmyk,
    /// `'Lab '`
    Lab,
    /// `'XYZ '`
    Xyz,
    /// `'YCbr'` (YCbCr, ICC.1:2022 Table 19)
    Ycbcr,
}

/// Authoritative color meaning of pixel samples — an algebraic enum with zero
/// contradictory or impossible combinations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorSpace {
    /// Standard tristimulus RGB color space (standardized 1-byte [`Primaries`]).
    Rgb {
        /// Chromaticity primaries.
        primaries: Primaries,
        /// Non-linear or linear transfer function.
        transfer: Transfer,
        /// Full or narrow studio signal range.
        range: SignalRange,
        /// Alpha or padding interpretation.
        alpha: AlphaMode,
        /// Luminance of relative-linear `1.0` in cd/m² (required when crossing PQ ↔ relative light).
        white: Option<DiffuseWhite>,
    },
    /// Tristimulus RGB with validated custom CIE 1931 primaries + white point
    /// (PNG `cHRM`, OpenEXR chromaticities, JXL custom primaries, ACES AP0/AP1, extended ICC `cicp`).
    ///
    /// Stored behind [`Arc<CustomPrimaries>`] so `ColorSpace` stays 32 B and cloning is zero-allocation
    /// while keeping standard [`Primaries`] a 1-byte `Copy + const` enum.
    RgbCustom {
        /// Validated custom CIE 1931 primaries and white point.
        primaries: Arc<CustomPrimaries>,
        /// Non-linear or linear transfer function.
        transfer: Transfer,
        /// Full or narrow studio signal range.
        range: SignalRange,
        /// Alpha or padding interpretation.
        alpha: AlphaMode,
        /// Luminance of relative-linear `1.0` in cd/m² (required when crossing PQ ↔ relative light).
        white: Option<DiffuseWhite>,
    },
    /// Achromatic single-channel luminance / luma.
    Gray {
        /// Transfer function.
        transfer: Transfer,
        /// Full or narrow range.
        range: SignalRange,
        /// Alpha interpretation (`None`, `Opaque`, `Straight`, `Premultiplied`).
        alpha: AlphaMode,
        /// Luminance of relative-linear `1.0` in cd/m².
        white: Option<DiffuseWhite>,
    },
    /// CIE 1931 linear XYZ tristimulus space (e.g. TIFF SGILog / LogLuv).
    Xyz {
        /// Reference white point (e.g. `WhitePoint::D65`, `WhitePoint::E`, `WhitePoint::D50`).
        white_point: WhitePoint,
        /// Alpha interpretation (`None`, `Opaque`, `Straight`, `Premultiplied`).
        alpha: AlphaMode,
        /// Luminance of `Y = 1.0` in cd/m², if known.
        white: Option<DiffuseWhite>,
    },
    /// Björn Ottosson's Oklab — CIE XYZ D65-anchored (no primaries or transfer field!).
    Oklab {
        /// Alpha interpretation (`None`, `Opaque`, `Straight`, `Premultiplied`).
        alpha: AlphaMode,
    },
    /// Additional perceptual or cylindrical color space (`Oklch`, `CieLab`, `Jzazbz`, `Hsl`, `Hsv`, …).
    Perceptual {
        /// Which perceptual/cylindrical model the channels represent.
        space: PerceptualSpace,
        /// Alpha interpretation.
        alpha: AlphaMode,
    },
    /// Subtractive printer ink (`CMYK`) — requires an explicit CMS backend and ICC profile to convert to display color.
    Cmyk {
        /// Whether ink polarity is inverted (`max = no ink`, Adobe JPEG/JXL convention).
        inverted: bool,
        /// Alpha interpretation (`None` for 4-channel CMYK).
        alpha: AlphaMode,
        /// Authoritative CMYK ICC profile bytes, if attached.
        icc: Option<Arc<[u8]>>,
    },
    /// Arbitrary authoritative ICC profile — no conflicting CICP primaries/transfer alongside it.
    Icc {
        /// Raw ICC profile bytes.
        profile: Arc<[u8]>,
        /// Number of color channels **excluding** alpha/padding (e.g. `3` for RGB, `1` for Gray, `4` for CMYK).
        color_channels: u8,
        /// Alpha interpretation.
        alpha: AlphaMode,
        /// Preferred rendering intent.
        intent: RenderingIntent,
    },
    /// Non-color numeric data (depth maps, normals, masks, generic signed/wide payloads).
    Untagged {
        /// Total channel count **including** any alpha slot.
        total_channels: u8,
        /// Alpha interpretation (`None` for pure numeric data).
        alpha: AlphaMode,
    },
}

impl ColorSpace {
    /// Standard full-range sRGB (opaque / no alpha).
    pub const SRGB: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// Standard full-range sRGB with straight alpha.
    pub const SRGB_ALPHA: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::Straight,
        white: None,
    };

    /// Linear-light BT.709 / sRGB (no alpha).
    pub const LINEAR_SRGB: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// Linear-light BT.709 / sRGB with straight alpha.
    pub const LINEAR_SRGB_ALPHA: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::Straight,
        white: None,
    };

    /// Display P3 with sRGB transfer (no alpha).
    pub const DISPLAY_P3: Self = ParametricColor::DISPLAY_P3.to_color_space();

    /// Display P3 with sRGB transfer and straight alpha.
    pub const DISPLAY_P3_ALPHA: Self = ParametricColor::DISPLAY_P3_ALPHA.to_color_space();

    /// BT.2100 PQ HDR (BT.2020 primaries, ST 2084 PQ, full range, no alpha).
    pub const BT2100_PQ: Self = Self::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Pq,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// BT.2100 HLG HDR scene-referred (no display OOTF selected yet).
    pub const BT2100_HLG_SCENE: Self = Self::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Hlg(HlgMode::Scene),
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// BT.2100 HLG HDR with explicit 1000-nit reference display rendering.
    pub const BT2100_HLG_1000: Self = Self::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// Grayscale with sRGB transfer (no alpha).
    pub const GRAY_SRGB: Self = Self::Gray {
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// Linear grayscale (no alpha).
    pub const GRAY_LINEAR: Self = Self::Gray {
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };

    /// Oklab perceptual space (CIE XYZ D65-anchored, no alpha).
    pub const OKLAB: Self = Self::Oklab {
        alpha: AlphaMode::None,
    };

    /// Oklab + straight alpha.
    pub const OKLABA: Self = Self::Oklab {
        alpha: AlphaMode::Straight,
    };

    /// Construct an [`Self::RgbCustom`] color space from validated [`CustomPrimaries`].
    #[inline]
    #[must_use]
    pub fn rgb_custom(
        primaries: CustomPrimaries,
        transfer: Transfer,
        range: SignalRange,
        alpha: AlphaMode,
        white: Option<DiffuseWhite>,
    ) -> Self {
        Self::RgbCustom {
            primaries: Arc::new(primaries),
            transfer,
            range,
            alpha,
            white,
        }
    }

    /// Construct an [`Self::RgbCustom`] color space from an existing shared [`Arc<CustomPrimaries>`].
    #[inline]
    #[must_use]
    pub const fn rgb_custom_arc(
        primaries: Arc<CustomPrimaries>,
        transfer: Transfer,
        range: SignalRange,
        alpha: AlphaMode,
        white: Option<DiffuseWhite>,
    ) -> Self {
        Self::RgbCustom {
            primaries,
            transfer,
            range,
            alpha,
            white,
        }
    }

    /// Return the alpha mode of this color space.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> AlphaMode {
        match *self {
            Self::Rgb { alpha, .. }
            | Self::RgbCustom { alpha, .. }
            | Self::Gray { alpha, .. }
            | Self::Xyz { alpha, .. }
            | Self::Oklab { alpha }
            | Self::Perceptual { alpha, .. }
            | Self::Cmyk { alpha, .. }
            | Self::Icc { alpha, .. }
            | Self::Untagged { alpha, .. } => alpha,
        }
    }

    /// Return a copy with `alpha` replaced.
    #[inline]
    #[must_use]
    pub fn with_alpha(mut self, alpha: AlphaMode) -> Self {
        match &mut self {
            Self::Rgb { alpha: a, .. }
            | Self::RgbCustom { alpha: a, .. }
            | Self::Gray { alpha: a, .. }
            | Self::Xyz { alpha: a, .. }
            | Self::Oklab { alpha: a }
            | Self::Perceptual { alpha: a, .. }
            | Self::Cmyk { alpha: a, .. }
            | Self::Icc { alpha: a, .. }
            | Self::Untagged { alpha: a, .. } => *a = alpha,
        }
        self
    }

    /// Set standardized primaries on an RGB color space (`Rgb` or `RgbCustom`, no-op on non-RGB variants).
    ///
    /// Prefer [`try_with_primaries`](Self::try_with_primaries) when applying to an unknown variant
    /// should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub fn with_primaries(self, primaries: Primaries) -> Self {
        match self {
            Self::Rgb {
                transfer,
                range,
                alpha,
                white,
                ..
            }
            | Self::RgbCustom {
                transfer,
                range,
                alpha,
                white,
                ..
            } => Self::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                white,
            },
            other => other,
        }
    }

    /// Set standardized primaries on an RGB color space (`Rgb` or `RgbCustom`), returning `None` on non-RGB variants.
    #[inline]
    #[must_use]
    pub fn try_with_primaries(self, primaries: Primaries) -> Option<Self> {
        match self {
            Self::Rgb {
                transfer,
                range,
                alpha,
                white,
                ..
            }
            | Self::RgbCustom {
                transfer,
                range,
                alpha,
                white,
                ..
            } => Some(Self::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                white,
            }),
            _ => None,
        }
    }

    /// Set custom CIE 1931 primaries on an RGB color space (`Rgb` or `RgbCustom`, no-op on non-RGB variants).
    ///
    /// Prefer [`try_with_custom_primaries`](Self::try_with_custom_primaries) when applying to a non-RGB
    /// variant should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub fn with_custom_primaries(self, primaries: CustomPrimaries) -> Self {
        match self {
            Self::Rgb {
                transfer,
                range,
                alpha,
                white,
                ..
            }
            | Self::RgbCustom {
                transfer,
                range,
                alpha,
                white,
                ..
            } => Self::RgbCustom {
                primaries: Arc::new(primaries),
                transfer,
                range,
                alpha,
                white,
            },
            other => other,
        }
    }

    /// Set custom CIE 1931 primaries on an RGB color space (`Rgb` or `RgbCustom`), returning `None` on non-RGB variants.
    #[inline]
    #[must_use]
    pub fn try_with_custom_primaries(self, primaries: CustomPrimaries) -> Option<Self> {
        match self {
            Self::Rgb {
                transfer,
                range,
                alpha,
                white,
                ..
            }
            | Self::RgbCustom {
                transfer,
                range,
                alpha,
                white,
                ..
            } => Some(Self::RgbCustom {
                primaries: Arc::new(primaries),
                transfer,
                range,
                alpha,
                white,
            }),
            _ => None,
        }
    }

    /// Return standardized [`Primaries`] for [`Self::Rgb`], or `None` for [`Self::RgbCustom`] and non-RGB models.
    #[inline]
    #[must_use]
    pub const fn primaries(&self) -> Option<Primaries> {
        match *self {
            Self::Rgb { primaries, .. } => Some(primaries),
            _ => None,
        }
    }

    /// Return custom primaries reference for [`Self::RgbCustom`], or `None` otherwise.
    #[inline]
    #[must_use]
    pub fn custom_primaries(&self) -> Option<&CustomPrimaries> {
        match self {
            Self::RgbCustom { primaries, .. } => Some(primaries),
            _ => None,
        }
    }

    /// Return explicit [`CustomPrimaries`] for any known RGB space (`Rgb` or `RgbCustom`),
    /// or `None` for [`Primaries::Unknown`] and non-RGB models.
    #[inline]
    #[must_use]
    pub fn effective_custom_primaries(&self) -> Option<CustomPrimaries> {
        match self {
            Self::Rgb { primaries, .. } => primaries.to_custom(),
            Self::RgbCustom { primaries, .. } => Some(**primaries),
            _ => None,
        }
    }

    /// Whether this color space is an RGB space (`Rgb` or `RgbCustom`).
    #[inline]
    #[must_use]
    pub const fn is_rgb(&self) -> bool {
        matches!(self, Self::Rgb { .. } | Self::RgbCustom { .. })
    }

    /// Return the transfer function of an RGB (`Rgb` or `RgbCustom`) or `Gray` color space.
    #[inline]
    #[must_use]
    pub const fn transfer(&self) -> Option<Transfer> {
        match *self {
            Self::Rgb { transfer, .. }
            | Self::RgbCustom { transfer, .. }
            | Self::Gray { transfer, .. } => Some(transfer),
            _ => None,
        }
    }

    /// Linear RGB → CIE XYZ (`Y_white = 1.0`) 3×3 matrix for any known RGB space (`Rgb` or `RgbCustom`).
    #[inline]
    #[must_use]
    pub fn rgb_to_xyz_f64(&self) -> Option<[[f64; 3]; 3]> {
        match self {
            Self::Rgb { primaries, .. } => primaries.rgb_to_xyz_f64(),
            Self::RgbCustom { primaries, .. } => primaries.rgb_to_xyz_f64(),
            _ => None,
        }
    }

    /// Linear-light luminance weights `[Yr, Yg, Yb]` for any known RGB space (`Rgb` or `RgbCustom`).
    #[inline]
    #[must_use]
    pub fn try_luma_weights(&self) -> Option<[f32; 3]> {
        match self {
            Self::Rgb { primaries, .. } => primaries.try_luma_weights(),
            Self::RgbCustom { primaries, .. } => primaries.try_luma_weights(),
            _ => None,
        }
    }

    /// Bradford-adapted 3×3 matrix converting linear RGB in `self` (`Rgb` or `RgbCustom`) → CIE XYZ (at `dst_white`).
    #[inline]
    #[must_use]
    pub fn rgb_to_xyz_f32(&self, dst_white: WhitePoint) -> Option<[[f32; 3]; 3]> {
        match self {
            Self::Rgb { primaries, .. } => primaries.rgb_to_xyz_f32(dst_white),
            Self::RgbCustom { primaries, .. } => primaries.rgb_to_xyz_f32(dst_white),
            _ => None,
        }
    }

    /// Bradford-adapted 3×3 matrix converting CIE XYZ (at `src_white`) → linear RGB in `self` (`Rgb` or `RgbCustom`).
    #[inline]
    #[must_use]
    pub fn xyz_to_rgb_f32(&self, src_white: WhitePoint) -> Option<[[f32; 3]; 3]> {
        match self {
            Self::Rgb { primaries, .. } => primaries.xyz_to_rgb_f32(src_white),
            Self::RgbCustom { primaries, .. } => primaries.xyz_to_rgb_f32(src_white),
            _ => None,
        }
    }

    /// Exact 3×3 linear-light gamut conversion matrix between any two RGB color spaces
    /// (`Rgb` or `RgbCustom`), with automatic Bradford chromatic adaptation across white points.
    #[must_use]
    pub fn gamut_matrix_to(&self, dst: &Self) -> Option<[[f32; 3]; 3]> {
        match (self, dst) {
            (Self::Rgb { primaries: sp, .. }, Self::Rgb { primaries: dp, .. }) => {
                sp.gamut_matrix_to(*dp)
            }
            _ => {
                let sc = self.effective_custom_primaries()?;
                let dc = dst.effective_custom_primaries()?;
                sc.gamut_matrix_to(dc)
            }
        }
    }

    /// Whether two RGB color spaces (`Rgb` or `RgbCustom`) share identical CIE 1931 primaries
    /// and white point (including when both are `Rgb { primaries: Primaries::Unknown, .. }`).
    #[must_use]
    pub fn same_rgb_chromaticity(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Rgb { primaries: a, .. }, Self::Rgb { primaries: b, .. }) => {
                a.same_chromaticity(*b)
            }
            (
                Self::Rgb { .. } | Self::RgbCustom { .. },
                Self::Rgb { .. } | Self::RgbCustom { .. },
            ) => {
                match (
                    self.effective_custom_primaries(),
                    other.effective_custom_primaries(),
                ) {
                    (Some(a), Some(b)) => a.same_chromaticity(b),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Set transfer on an RGB (`Rgb` or `RgbCustom`) or `Gray` color space (no-op on other variants).
    ///
    /// Prefer [`try_with_transfer`](Self::try_with_transfer) when applying to an incompatible
    /// variant should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub fn with_transfer(mut self, transfer: Transfer) -> Self {
        match &mut self {
            Self::Rgb { transfer: t, .. }
            | Self::RgbCustom { transfer: t, .. }
            | Self::Gray { transfer: t, .. } => *t = transfer,
            _ => {}
        }
        self
    }

    /// Set transfer on an RGB (`Rgb` or `RgbCustom`) or `Gray` color space, returning `None` on other variants.
    #[inline]
    #[must_use]
    pub fn try_with_transfer(mut self, transfer: Transfer) -> Option<Self> {
        match &mut self {
            Self::Rgb { transfer: t, .. }
            | Self::RgbCustom { transfer: t, .. }
            | Self::Gray { transfer: t, .. } => {
                *t = transfer;
                Some(self)
            }
            _ => None,
        }
    }

    /// Return the signal range of an RGB (`Rgb` or `RgbCustom`) or Gray color space (`None` for non-range-bearing models).
    #[inline]
    #[must_use]
    pub const fn range(&self) -> Option<SignalRange> {
        match *self {
            Self::Rgb { range, .. } | Self::RgbCustom { range, .. } | Self::Gray { range, .. } => {
                Some(range)
            }
            _ => None,
        }
    }

    /// Set signal range on an RGB (`Rgb` or `RgbCustom`) or `Gray` color space (no-op on other variants).
    ///
    /// Prefer [`try_with_range`](Self::try_with_range) when applying to an incompatible variant
    /// should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub fn with_range(mut self, range: SignalRange) -> Self {
        match &mut self {
            Self::Rgb { range: r, .. }
            | Self::RgbCustom { range: r, .. }
            | Self::Gray { range: r, .. } => *r = range,
            _ => {}
        }
        self
    }

    /// Set signal range on an RGB (`Rgb` or `RgbCustom`) or `Gray` color space, returning `None` on other variants.
    #[inline]
    #[must_use]
    pub fn try_with_range(mut self, range: SignalRange) -> Option<Self> {
        match &mut self {
            Self::Rgb { range: r, .. }
            | Self::RgbCustom { range: r, .. }
            | Self::Gray { range: r, .. } => {
                *r = range;
                Some(self)
            }
            _ => None,
        }
    }

    /// Attach a [`DiffuseWhite`] luminance anchor to an RGB (`Rgb` or `RgbCustom`), `Gray`, or `Xyz` space
    /// (no-op on other variants).
    ///
    /// Prefer [`try_with_white`](Self::try_with_white) when applying to an incompatible variant
    /// should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub fn with_white(mut self, white: DiffuseWhite) -> Self {
        match &mut self {
            Self::Rgb { white: w, .. }
            | Self::RgbCustom { white: w, .. }
            | Self::Gray { white: w, .. }
            | Self::Xyz { white: w, .. } => *w = Some(white),
            _ => {}
        }
        self
    }

    /// Attach a [`DiffuseWhite`] luminance anchor to an RGB (`Rgb` or `RgbCustom`), `Gray`, or `Xyz`
    /// color space, returning `None` on other variants.
    #[inline]
    #[must_use]
    pub fn try_with_white(mut self, white: DiffuseWhite) -> Option<Self> {
        match &mut self {
            Self::Rgb { white: w, .. }
            | Self::RgbCustom { white: w, .. }
            | Self::Gray { white: w, .. }
            | Self::Xyz { white: w, .. } => {
                *w = Some(white);
                Some(self)
            }
            _ => None,
        }
    }

    /// Return the attached [`DiffuseWhite`] anchor, if any.
    #[inline]
    #[must_use]
    pub const fn white(&self) -> Option<DiffuseWhite> {
        match *self {
            Self::Rgb { white, .. }
            | Self::RgbCustom { white, .. }
            | Self::Gray { white, .. }
            | Self::Xyz { white, .. } => white,
            _ => None,
        }
    }

    /// Lossily project this color space to a raw ITU-T H.273 RGB [`Cicp`] syntax tuple when possible.
    ///
    /// Silently drops any explicit [`DiffuseWhite`] anchor and collapses [`HlgMode::Display`]
    /// rendering parameters into scene-referred `(9, 18, 0, true)`. When lossless round-trip
    /// fidelity of display rendering parameters and diffuse white is required, use
    /// [`project_cicp`](Self::project_cicp).
    #[must_use]
    #[doc(alias = "to_cicp")]
    pub fn to_cicp_lossy(&self) -> Option<Cicp> {
        match *self {
            Self::Rgb {
                primaries,
                transfer,
                range,
                ..
            } => Some(Cicp::new(
                primaries.to_cicp()?,
                transfer.to_cicp()?,
                0,
                range == SignalRange::Full,
            )),
            _ => None,
        }
    }

    /// Losslessly project this color space to an ITU-T H.273 [`Cicp`] tuple, refusing when
    /// CICP cannot represent semantics carried on `self` (such as [`HlgMode::Display`] rendering
    /// parameters, custom primaries, or an explicit [`DiffuseWhite`] anchor).
    pub fn project_cicp(&self) -> Result<Cicp, CicpProjectionError> {
        match *self {
            Self::Rgb {
                primaries,
                transfer,
                range,
                white,
                ..
            } => {
                if matches!(transfer, Transfer::Hlg(HlgMode::Display(_))) {
                    return Err(CicpProjectionError::HlgDisplayRenderingLost);
                }
                if white.is_some() {
                    return Err(CicpProjectionError::DiffuseWhiteLost);
                }
                let cp = primaries
                    .to_cicp()
                    .ok_or(CicpProjectionError::UnmappedPrimaries)?;
                let tc = transfer
                    .to_cicp()
                    .ok_or(CicpProjectionError::UnmappedTransfer)?;
                Ok(Cicp::new(cp, tc, 0, range == SignalRange::Full))
            }
            Self::RgbCustom {
                transfer, white, ..
            } => {
                if matches!(transfer, Transfer::Hlg(HlgMode::Display(_))) {
                    return Err(CicpProjectionError::HlgDisplayRenderingLost);
                }
                if white.is_some() {
                    return Err(CicpProjectionError::DiffuseWhiteLost);
                }
                Err(CicpProjectionError::UnmappedPrimaries)
            }
            _ => Err(CicpProjectionError::NotRgb),
        }
    }

    /// Losslessly project this color space to an ICC.1 `cicpType` tag ([`CicpTag`]),
    /// emitting the 12-byte base form for standardized H.273 primaries or the 44-byte
    /// custom-primaries extension (ICC `cicpType` Amendment, 2026-10-19) for
    /// [`Primaries::AdobeRgb`] and [`Self::RgbCustom`].
    pub fn project_cicp_tag(&self) -> Result<CicpTag, CicpProjectionError> {
        CicpTag::from_color_space(self)
    }

    /// Whether this color space is HDR (`Pq` or `Hlg`).
    #[inline]
    #[must_use]
    pub const fn is_hdr(&self) -> bool {
        match *self {
            Self::Rgb { transfer, .. }
            | Self::RgbCustom { transfer, .. }
            | Self::Gray { transfer, .. } => transfer.is_hdr(),
            _ => false,
        }
    }
}

/// Structural validation error for raw ICC profile bytes (ISO 15076-1 / ICC.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IccValidationError {
    /// Profile is shorter than the 132-byte minimum (128-byte header + 4-byte tag count).
    TooShort,
    /// Header bytes `36..40` do not contain the `'acsp'` magic signature.
    MissingSignature,
    /// Header bytes `0..4` declared size is `< 132` or exceeds the slice length.
    InvalidDeclaredSize,
    /// Header bytes `12..16` profile class is not an image color-space class (`mntr`, `scnr`, `prtr`, `spac`).
    UnsupportedProfileClass,
    /// Tag table extends past the declared profile size or overflows.
    TagTableOutOfBounds,
    /// A tag entry's `(offset, size)` overlaps the header/tag-table or extends past the declared profile size.
    TagSpanOutOfBounds,
}

impl fmt::Display for IccValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooShort => "ICC profile is shorter than 132-byte header + tag count",
            Self::MissingSignature => "ICC profile header is missing 'acsp' signature",
            Self::InvalidDeclaredSize => {
                "ICC profile declared size is smaller than 132 bytes or exceeds buffer length"
            }
            Self::UnsupportedProfileClass => {
                "ICC profile class must be Display ('mntr'), Input ('scnr'), Output ('prtr'), or ColorSpace ('spac')"
            }
            Self::TagTableOutOfBounds => "ICC tag table exceeds declared profile size",
            Self::TagSpanOutOfBounds => "ICC tag data span lies outside declared profile bounds",
        })
    }
}

impl core::error::Error for IccValidationError {}

/// Validate an ICC profile's structural framing per ISO 15076-1 / ICC.1:
///
/// - Minimum length of 132 bytes (128-byte header + 4-byte tag count)
/// - `'acsp'` magic signature at bytes `36..40`
/// - Big-endian declared profile size in bytes `0..4` (`132 <= declared_size <= bytes.len()`)
/// - Image color profile class in bytes `12..16` (`mntr`, `scnr`, `prtr`, or `spac`; rejects
///   DeviceLink `link`, Abstract `abst`, NamedColor `nmcl`, and zero/unknown classes)
/// - Tag table length and every tag entry's `(offset, size)` span strictly within
///   `[table_end, declared_size]`
///
/// Does not allocate and requires no `icc` feature tables.
pub fn validate_icc_structure(bytes: &[u8]) -> Result<(), IccValidationError> {
    if bytes.len() < 132 {
        return Err(IccValidationError::TooShort);
    }
    if &bytes[36..40] != b"acsp" {
        return Err(IccValidationError::MissingSignature);
    }
    let declared_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if declared_size < 132 || declared_size > bytes.len() {
        return Err(IccValidationError::InvalidDeclaredSize);
    }
    if !matches!(&bytes[12..16], b"mntr" | b"scnr" | b"prtr" | b"spac") {
        return Err(IccValidationError::UnsupportedProfileClass);
    }
    let tag_count = u32::from_be_bytes([bytes[128], bytes[129], bytes[130], bytes[131]]) as usize;
    let table_end = tag_count
        .checked_mul(12)
        .and_then(|n| n.checked_add(132))
        .ok_or(IccValidationError::TagTableOutOfBounds)?;
    if table_end > declared_size {
        return Err(IccValidationError::TagTableOutOfBounds);
    }
    for i in 0..tag_count {
        let base = 132 + i * 12;
        let off = u32::from_be_bytes([
            bytes[base + 4],
            bytes[base + 5],
            bytes[base + 6],
            bytes[base + 7],
        ]) as usize;
        let len = u32::from_be_bytes([
            bytes[base + 8],
            bytes[base + 9],
            bytes[base + 10],
            bytes[base + 11],
        ]) as usize;
        if off < table_end || off.checked_add(len).is_none_or(|end| end > declared_size) {
            return Err(IccValidationError::TagSpanOutOfBounds);
        }
    }
    Ok(())
}

/// `Copy`, `const`, drop-free color model for every non-ICC [`ColorSpace`] variant.
///
/// Paired with [`SampleLayout`] inside [`ParametricFormat`] so codec capability tables,
/// format presets, and config structs stay `Copy`, `!Drop`, and statically promotable
/// (`&[ParametricFormat::RGB8_SRGB, ParametricFormat::RGBA8_SRGB]`) while converting losslessly
/// into [`ColorSpace`] / [`PixelFormat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ParametricColor {
    /// Standard tristimulus RGB color space.
    Rgb {
        /// Chromaticity primaries.
        primaries: Primaries,
        /// Non-linear or linear transfer function.
        transfer: Transfer,
        /// Full or narrow studio signal range.
        range: SignalRange,
        /// Alpha or padding interpretation.
        alpha: AlphaMode,
        /// Luminance of relative-linear `1.0` in cd/m².
        white: Option<DiffuseWhite>,
    },
    /// Achromatic single-channel luminance / luma.
    Gray {
        /// Transfer function.
        transfer: Transfer,
        /// Full or narrow range.
        range: SignalRange,
        /// Alpha interpretation.
        alpha: AlphaMode,
        /// Luminance of relative-linear `1.0` in cd/m².
        white: Option<DiffuseWhite>,
    },
    /// CIE 1931 linear XYZ tristimulus space.
    Xyz {
        /// Reference white point.
        white_point: WhitePoint,
        /// Alpha interpretation.
        alpha: AlphaMode,
        /// Luminance of `Y = 1.0` in cd/m², if known.
        white: Option<DiffuseWhite>,
    },
    /// Björn Ottosson's Oklab (CIE XYZ D65-anchored).
    Oklab {
        /// Alpha interpretation.
        alpha: AlphaMode,
    },
    /// Additional perceptual or cylindrical color space.
    Perceptual {
        /// Perceptual/cylindrical model.
        space: PerceptualSpace,
        /// Alpha interpretation.
        alpha: AlphaMode,
    },
    /// Unprofiled subtractive printer ink (`CMYK` without attached ICC bytes).
    Cmyk {
        /// Whether ink polarity is inverted (`max = no ink`, Adobe JPEG/JXL convention).
        inverted: bool,
        /// Alpha interpretation.
        alpha: AlphaMode,
    },
    /// Non-color numeric data (depth maps, normals, gain maps, masks).
    Untagged {
        /// Total channel count **including** any alpha slot.
        total_channels: u8,
        /// Alpha interpretation.
        alpha: AlphaMode,
    },
}

impl ParametricColor {
    const DISPLAY_P3: Self = Self::SRGB.with_primaries(Primaries::DisplayP3);
    const DISPLAY_P3_ALPHA: Self = Self::DISPLAY_P3.with_alpha(AlphaMode::Straight);

    /// Standard full-range sRGB (no alpha).
    pub const SRGB: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// Standard full-range sRGB with straight alpha.
    pub const SRGB_ALPHA: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::Straight,
        white: None,
    };
    /// Linear-light BT.709 / sRGB (no alpha).
    pub const LINEAR_SRGB: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// Linear-light BT.709 / sRGB with straight alpha.
    pub const LINEAR_SRGB_ALPHA: Self = Self::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::Straight,
        white: None,
    };
    /// Grayscale with sRGB transfer (no alpha).
    pub const GRAY_SRGB: Self = Self::Gray {
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// Linear grayscale (no alpha).
    pub const GRAY_LINEAR: Self = Self::Gray {
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// BT.2100 PQ HDR (BT.2020 primaries, ST 2084 PQ, full range, no alpha).
    pub const BT2100_PQ: Self = Self::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Pq,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// BT.2100 HLG HDR scene-referred.
    pub const BT2100_HLG_SCENE: Self = Self::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Hlg(HlgMode::Scene),
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// BT.2100 HLG HDR with explicit 1000-nit reference display rendering.
    pub const BT2100_HLG_1000: Self = Self::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        white: None,
    };
    /// Oklab (no alpha).
    pub const OKLAB: Self = Self::Oklab {
        alpha: AlphaMode::None,
    };
    /// Oklab + straight alpha.
    pub const OKLABA: Self = Self::Oklab {
        alpha: AlphaMode::Straight,
    };

    /// Convert losslessly into a full [`ColorSpace`] in `const` context.
    #[inline]
    #[must_use]
    pub const fn to_color_space(self) -> ColorSpace {
        match self {
            Self::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                white,
            } => ColorSpace::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                white,
            },
            Self::Gray {
                transfer,
                range,
                alpha,
                white,
            } => ColorSpace::Gray {
                transfer,
                range,
                alpha,
                white,
            },
            Self::Xyz {
                white_point,
                alpha,
                white,
            } => ColorSpace::Xyz {
                white_point,
                alpha,
                white,
            },
            Self::Oklab { alpha } => ColorSpace::Oklab { alpha },
            Self::Perceptual { space, alpha } => ColorSpace::Perceptual { space, alpha },
            Self::Cmyk { inverted, alpha } => ColorSpace::Cmyk {
                inverted,
                alpha,
                icc: None,
            },
            Self::Untagged {
                total_channels,
                alpha,
            } => ColorSpace::Untagged {
                total_channels,
                alpha,
            },
        }
    }

    /// Borrow-free projection from a [`ColorSpace`]; returns `None` if `color` owns an ICC profile.
    #[inline]
    #[must_use]
    pub const fn from_color_space(color: &ColorSpace) -> Option<Self> {
        match *color {
            ColorSpace::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                white,
            } => Some(Self::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                white,
            }),
            ColorSpace::Gray {
                transfer,
                range,
                alpha,
                white,
            } => Some(Self::Gray {
                transfer,
                range,
                alpha,
                white,
            }),
            ColorSpace::Xyz {
                white_point,
                alpha,
                white,
            } => Some(Self::Xyz {
                white_point,
                alpha,
                white,
            }),
            ColorSpace::Oklab { alpha } => Some(Self::Oklab { alpha }),
            ColorSpace::Perceptual { space, alpha } => Some(Self::Perceptual { space, alpha }),
            ColorSpace::Cmyk {
                inverted,
                alpha,
                icc: None,
            } => Some(Self::Cmyk { inverted, alpha }),
            ColorSpace::Cmyk { icc: Some(_), .. }
            | ColorSpace::Icc { .. }
            | ColorSpace::RgbCustom { .. } => None,
            ColorSpace::Untagged {
                total_channels,
                alpha,
            } => Some(Self::Untagged {
                total_channels,
                alpha,
            }),
        }
    }

    /// Return the alpha mode.
    #[inline]
    #[must_use]
    pub const fn alpha(self) -> AlphaMode {
        match self {
            Self::Rgb { alpha, .. }
            | Self::Gray { alpha, .. }
            | Self::Xyz { alpha, .. }
            | Self::Oklab { alpha }
            | Self::Perceptual { alpha, .. }
            | Self::Cmyk { alpha, .. }
            | Self::Untagged { alpha, .. } => alpha,
        }
    }

    /// Replace the alpha mode.
    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: AlphaMode) -> Self {
        match &mut self {
            Self::Rgb { alpha: a, .. }
            | Self::Gray { alpha: a, .. }
            | Self::Xyz { alpha: a, .. }
            | Self::Oklab { alpha: a }
            | Self::Perceptual { alpha: a, .. }
            | Self::Cmyk { alpha: a, .. }
            | Self::Untagged { alpha: a, .. } => *a = alpha,
        }
        self
    }

    /// Replace primaries on an RGB color (no-op on non-RGB variants).
    ///
    /// Prefer [`try_with_primaries`](Self::try_with_primaries) when applying to an unknown variant
    /// should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub const fn with_primaries(mut self, primaries: Primaries) -> Self {
        if let Self::Rgb { primaries: p, .. } = &mut self {
            *p = primaries;
        }
        self
    }

    /// Replace primaries on an RGB color (returns `None` on non-RGB variants).
    #[inline]
    #[must_use]
    pub const fn try_with_primaries(mut self, primaries: Primaries) -> Option<Self> {
        match &mut self {
            Self::Rgb { primaries: p, .. } => {
                *p = primaries;
                Some(self)
            }
            _ => None,
        }
    }

    /// Replace transfer on an RGB or Gray color (no-op on other variants).
    ///
    /// Prefer [`try_with_transfer`](Self::try_with_transfer) when applying to an incompatible
    /// variant should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub const fn with_transfer(mut self, transfer: Transfer) -> Self {
        match &mut self {
            Self::Rgb { transfer: t, .. } | Self::Gray { transfer: t, .. } => *t = transfer,
            _ => {}
        }
        self
    }

    /// Replace transfer on an RGB or Gray color (returns `None` on other variants).
    #[inline]
    #[must_use]
    pub const fn try_with_transfer(mut self, transfer: Transfer) -> Option<Self> {
        match &mut self {
            Self::Rgb { transfer: t, .. } | Self::Gray { transfer: t, .. } => {
                *t = transfer;
                Some(self)
            }
            _ => None,
        }
    }

    /// Replace signal range on an RGB or Gray color (no-op on other variants).
    ///
    /// Prefer [`try_with_range`](Self::try_with_range) when applying to an incompatible
    /// variant should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub const fn with_range(mut self, range: SignalRange) -> Self {
        match &mut self {
            Self::Rgb { range: r, .. } | Self::Gray { range: r, .. } => *r = range,
            _ => {}
        }
        self
    }

    /// Replace signal range on an RGB or Gray color (returns `None` on other variants).
    #[inline]
    #[must_use]
    pub const fn try_with_range(mut self, range: SignalRange) -> Option<Self> {
        match &mut self {
            Self::Rgb { range: r, .. } | Self::Gray { range: r, .. } => {
                *r = range;
                Some(self)
            }
            _ => None,
        }
    }

    /// Attach a [`DiffuseWhite`] anchor on RGB, Gray, or XYZ (no-op on other variants).
    ///
    /// Prefer [`try_with_white`](Self::try_with_white) when applying to an incompatible
    /// variant should be detected rather than silently ignored.
    #[inline]
    #[must_use]
    pub const fn with_white(mut self, white: DiffuseWhite) -> Self {
        match &mut self {
            Self::Rgb { white: w, .. }
            | Self::Gray { white: w, .. }
            | Self::Xyz { white: w, .. } => *w = Some(white),
            _ => {}
        }
        self
    }

    /// Attach a [`DiffuseWhite`] anchor on RGB, Gray, or XYZ (returns `None` on other variants).
    #[inline]
    #[must_use]
    pub const fn try_with_white(mut self, white: DiffuseWhite) -> Option<Self> {
        match &mut self {
            Self::Rgb { white: w, .. }
            | Self::Gray { white: w, .. }
            | Self::Xyz { white: w, .. } => {
                *w = Some(white);
                Some(self)
            }
            _ => None,
        }
    }
}

impl From<ParametricColor> for ColorSpace {
    #[inline]
    fn from(c: ParametricColor) -> Self {
        c.to_color_space()
    }
}

const fn validate_alpha_order(order: ChannelOrder, alpha: AlphaMode) -> Result<(), ColorError> {
    // Alpha / padding consistency with layout slots.
    if order.has_padding_slot() {
        if !matches!(alpha, AlphaMode::Undefined) {
            return Err(ColorError::AlphaLayoutMismatch);
        }
    } else if order.has_alpha_slot() {
        if matches!(alpha, AlphaMode::None | AlphaMode::Undefined) {
            return Err(ColorError::AlphaLayoutMismatch);
        }
    } else if !matches!(alpha, AlphaMode::None) {
        return Err(ColorError::AlphaLayoutMismatch);
    }
    Ok(())
}

const fn validate_cmyk_order(
    order: ChannelOrder,
    inverted: bool,
    alpha: AlphaMode,
) -> Result<(), ColorError> {
    match (order, inverted, alpha) {
        (ChannelOrder::Cmyk, false, AlphaMode::None)
        | (ChannelOrder::CmykInverted, true, AlphaMode::None) => Ok(()),
        (ChannelOrder::Cmyka, false, mode) | (ChannelOrder::CmykaInverted, true, mode)
            if !matches!(mode, AlphaMode::None) =>
        {
            Ok(())
        }
        _ => Err(ColorError::ColorLayoutMismatch),
    }
}

const fn validate_rgb_samples(layout: SampleLayout, range: SignalRange) -> Result<(), ColorError> {
    if !layout.order().is_rgb_family() {
        return Err(ColorError::ColorLayoutMismatch);
    }
    if matches!(range, SignalRange::Narrow)
        && !matches!(layout.sample(), SampleType::U8 | SampleType::U16)
    {
        return Err(ColorError::NarrowRangeRequiresInteger);
    }
    Ok(())
}

const fn validate_parametric(
    layout: SampleLayout,
    color: ParametricColor,
) -> Result<(), ColorError> {
    let order = layout.order();
    let sample = layout.sample();
    if let Err(error) = validate_alpha_order(order, color.alpha()) {
        return Err(error);
    }

    match color {
        ParametricColor::Rgb {
            primaries,
            transfer,
            range,
            ..
        } => {
            if let Err(error) = validate_rgb_samples(layout, range) {
                return Err(error);
            }
            if matches!(transfer, Transfer::Hlg(HlgMode::Display(_)))
                && (!matches!(primaries, Primaries::Bt2020) || !matches!(range, SignalRange::Full))
            {
                return Err(ColorError::HlgDisplayRequiresBt2020Full);
            }
        }
        ParametricColor::Gray {
            transfer, range, ..
        } => {
            if !order.is_gray_family() {
                return Err(ColorError::ColorLayoutMismatch);
            }
            if matches!(range, SignalRange::Narrow)
                && !matches!(sample, SampleType::U8 | SampleType::U16)
            {
                return Err(ColorError::NarrowRangeRequiresInteger);
            }
            if matches!(transfer, Transfer::Hlg(HlgMode::Display(_))) {
                return Err(ColorError::HlgDisplayRequiresBt2020Full);
            }
        }
        ParametricColor::Xyz { .. } => {
            if !order.is_xyz_family() || !matches!(sample, SampleType::F16 | SampleType::F32) {
                return Err(ColorError::ColorLayoutMismatch);
            }
        }
        ParametricColor::Oklab { .. } => {
            if !order.is_oklab_family() || !matches!(sample, SampleType::F32) {
                return Err(ColorError::ColorLayoutMismatch);
            }
        }
        ParametricColor::Perceptual { .. } => {
            if !matches!(order, ChannelOrder::Perceptual3 | ChannelOrder::Perceptual4)
                || !matches!(sample, SampleType::F32)
            {
                return Err(ColorError::ColorLayoutMismatch);
            }
        }
        ParametricColor::Cmyk { inverted, alpha } => {
            if let Err(error) = validate_cmyk_order(order, inverted, alpha) {
                return Err(error);
            }
        }
        ParametricColor::Untagged { total_channels, .. } => {
            if order.channels() != total_channels as usize {
                return Err(ColorError::ColorLayoutMismatch);
            }
        }
    }
    Ok(())
}

/// `Copy`, `const`, drop-free companion to [`PixelFormat`] covering every non-ICC pixel format.
///
/// Ideal for static codec capability tables (`&[ParametricFormat::RGB8_SRGB, ParametricFormat::RGBA8_SRGB]`),
/// `#[derive(Copy)]` decoder/encoder configuration structs, and const-context format helpers.
/// Converts losslessly into [`PixelFormat`] via [`to_pixel_format`](Self::to_pixel_format) or `From<ParametricFormat>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ParametricFormat {
    /// Physical byte/bit layout.
    layout: SampleLayout,
    /// Non-ICC algebraic color meaning.
    color: ParametricColor,
}

impl ParametricFormat {
    /// Physical storage and channel layout.
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> SampleLayout {
        self.layout
    }

    /// Authoritative interpretation of the samples.
    #[inline]
    #[must_use]
    pub const fn color(&self) -> ParametricColor {
        self.color
    }

    /// 8-bit sRGB RGB (`RGB8`).
    pub const RGB8_SRGB: Self = Self::new(SampleLayout::RGB8, ParametricColor::SRGB);
    /// 8-bit sRGB RGBA straight alpha (`RGBA8`).
    pub const RGBA8_SRGB: Self = Self::new(SampleLayout::RGBA8, ParametricColor::SRGB_ALPHA);
    /// 8-bit sRGB BGR (`BGR8`).
    pub const BGR8_SRGB: Self = Self::new(SampleLayout::BGR8, ParametricColor::SRGB);
    /// 8-bit sRGB BGRA straight alpha (`BGRA8`).
    pub const BGRA8_SRGB: Self = Self::new(SampleLayout::BGRA8, ParametricColor::SRGB_ALPHA);
    /// 8-bit sRGB RGBx (4th byte undefined padding).
    pub const RGBX8_SRGB: Self = Self::new(
        SampleLayout::RGBX8,
        ParametricColor::SRGB.with_alpha(AlphaMode::Undefined),
    );
    /// 8-bit sRGB BGRx (4th byte undefined padding).
    pub const BGRX8_SRGB: Self = Self::new(
        SampleLayout::BGRX8,
        ParametricColor::SRGB.with_alpha(AlphaMode::Undefined),
    );
    /// 16-bit sRGB RGB (`RGB16`).
    pub const RGB16_SRGB: Self = Self::new(SampleLayout::RGB16, ParametricColor::SRGB);
    /// 16-bit sRGB RGBA straight alpha (`RGBA16`).
    pub const RGBA16_SRGB: Self = Self::new(SampleLayout::RGBA16, ParametricColor::SRGB_ALPHA);
    /// 8-bit full-range Display P3 RGB with the sRGB transfer curve.
    pub const RGB8_DISPLAY_P3: Self = Self::new(SampleLayout::RGB8, ParametricColor::DISPLAY_P3);
    /// 16-bit full-range Display P3 RGB with the sRGB transfer curve.
    pub const RGB16_DISPLAY_P3: Self = Self::new(SampleLayout::RGB16, ParametricColor::DISPLAY_P3);
    /// 8-bit full-range Display P3 RGBA with the sRGB transfer curve and straight alpha.
    pub const RGBA8_DISPLAY_P3: Self =
        Self::new(SampleLayout::RGBA8, ParametricColor::DISPLAY_P3_ALPHA);
    /// 16-bit full-range Display P3 RGBA with the sRGB transfer curve and straight alpha.
    pub const RGBA16_DISPLAY_P3: Self =
        Self::new(SampleLayout::RGBA16, ParametricColor::DISPLAY_P3_ALPHA);
    /// 32-bit float linear RGB (`RGBF32`).
    pub const RGBF32_LINEAR: Self = Self::new(SampleLayout::RGBF32, ParametricColor::LINEAR_SRGB);
    /// 32-bit float linear RGBA straight alpha (`RGBAF32`).
    pub const RGBAF32_LINEAR: Self =
        Self::new(SampleLayout::RGBAF32, ParametricColor::LINEAR_SRGB_ALPHA);
    /// 16-bit half-float linear RGB (`RGBF16`).
    pub const RGBF16_LINEAR: Self = Self::new(SampleLayout::RGBF16, ParametricColor::LINEAR_SRGB);
    /// 16-bit half-float linear RGBA straight alpha (`RGBAF16`).
    pub const RGBAF16_LINEAR: Self =
        Self::new(SampleLayout::RGBAF16, ParametricColor::LINEAR_SRGB_ALPHA);
    /// 8-bit sRGB grayscale (`GRAY8`).
    pub const GRAY8_SRGB: Self = Self::new(SampleLayout::GRAY8, ParametricColor::GRAY_SRGB);
    /// 8-bit sRGB grayscale + straight alpha (`GRAYA8`).
    pub const GRAYA8_SRGB: Self = Self::new(
        SampleLayout::GRAYA8,
        ParametricColor::GRAY_SRGB.with_alpha(AlphaMode::Straight),
    );
    /// 16-bit sRGB grayscale (`GRAY16`).
    pub const GRAY16_SRGB: Self = Self::new(SampleLayout::GRAY16, ParametricColor::GRAY_SRGB);
    /// 32-bit float linear grayscale (`GRAYF32`).
    pub const GRAYF32_LINEAR: Self = Self::new(SampleLayout::GRAYF32, ParametricColor::GRAY_LINEAR);
    /// 16-bit BT.2100 PQ HDR RGB (`RGB16`, BT.2020, ST 2084).
    pub const RGB16_BT2100_PQ: Self = Self::new(SampleLayout::RGB16, ParametricColor::BT2100_PQ);
    /// 16-bit BT.2100 HLG HDR RGB, scene-referred.
    pub const RGB16_BT2100_HLG_SCENE: Self =
        Self::new(SampleLayout::RGB16, ParametricColor::BT2100_HLG_SCENE);
    /// 16-bit BT.2100 HLG HDR RGB with explicit 1000-nit reference rendering.
    pub const RGB16_BT2100_HLG_1000: Self =
        Self::new(SampleLayout::RGB16, ParametricColor::BT2100_HLG_1000);
    /// 32-bit float Oklab (no alpha).
    pub const OKLAB_F32: Self = Self::new(SampleLayout::OKLABF32, ParametricColor::OKLAB);
    /// 32-bit float Oklab + straight alpha.
    pub const OKLABA_F32: Self = Self::new(SampleLayout::OKLABAF32, ParametricColor::OKLABA);
    /// 8-bit unprofiled CMYK (`0` = no ink).
    pub const CMYK8: Self = Self::new(
        SampleLayout::CMYK8,
        ParametricColor::Cmyk {
            inverted: false,
            alpha: AlphaMode::None,
        },
    );

    /// Construct a known-compatible parametric format, including in a constant.
    ///
    /// # Panics
    ///
    /// Panics if the layout and color disagree. Use [`try_new`](Self::try_new) for
    /// dynamically supplied layouts or colors.
    #[inline]
    #[must_use]
    pub const fn new(layout: SampleLayout, color: ParametricColor) -> Self {
        match Self::try_new(layout, color) {
            Ok(format) => format,
            Err(_) => panic!("incompatible sample layout and parametric color"),
        }
    }

    /// Construct a format after checking that its layout and parametric color agree.
    pub const fn try_new(layout: SampleLayout, color: ParametricColor) -> Result<Self, ColorError> {
        match validate_parametric(layout, color) {
            Ok(()) => Ok(Self { layout, color }),
            Err(error) => Err(error),
        }
    }

    /// Convert losslessly into an [`PixelFormat`] in `const` context.
    #[inline]
    #[must_use]
    pub const fn to_pixel_format(self) -> PixelFormat {
        PixelFormat {
            layout: self.layout,
            color: self.color.to_color_space(),
        }
    }

    /// Validate that `layout` and `color` agree on channels, alpha/padding, range, and sample types.
    #[inline]
    pub fn validate(self) -> Result<(), At<ColorError>> {
        validate_parametric(self.layout, self.color).map_err(|e| whereat::at!(e))
    }

    /// Replace primaries on an RGB format (no-op on non-RGB; use
    /// [`try_with_primaries`](Self::try_with_primaries) to detect unsupported variants).
    #[inline]
    pub const fn with_primaries(self, primaries: Primaries) -> Result<Self, ColorError> {
        Self::try_new(self.layout, self.color.with_primaries(primaries))
    }

    /// Replace primaries on an RGB format, returning `None` on non-RGB.
    #[inline]
    #[must_use]
    pub const fn try_with_primaries(self, primaries: Primaries) -> Option<Self> {
        match self.color.try_with_primaries(primaries) {
            Some(color) => match Self::try_new(self.layout, color) {
                Ok(format) => Some(format),
                Err(_) => None,
            },
            None => None,
        }
    }

    /// Replace transfer on an RGB or Gray format (no-op on other variants; use
    /// [`try_with_transfer`](Self::try_with_transfer) to detect unsupported variants).
    #[inline]
    pub const fn with_transfer(self, transfer: Transfer) -> Result<Self, ColorError> {
        Self::try_new(self.layout, self.color.with_transfer(transfer))
    }

    /// Replace transfer on an RGB or Gray format, returning `None` on other variants.
    #[inline]
    #[must_use]
    pub const fn try_with_transfer(self, transfer: Transfer) -> Option<Self> {
        match self.color.try_with_transfer(transfer) {
            Some(color) => match Self::try_new(self.layout, color) {
                Ok(format) => Some(format),
                Err(_) => None,
            },
            None => None,
        }
    }

    /// Replace signal range on an RGB or Gray format (no-op on other variants; use
    /// [`try_with_range`](Self::try_with_range) to detect unsupported variants).
    #[inline]
    pub const fn with_range(self, range: SignalRange) -> Result<Self, ColorError> {
        Self::try_new(self.layout, self.color.with_range(range))
    }

    /// Replace signal range on an RGB or Gray format, returning `None` on other variants.
    #[inline]
    #[must_use]
    pub const fn try_with_range(self, range: SignalRange) -> Option<Self> {
        match self.color.try_with_range(range) {
            Some(color) => match Self::try_new(self.layout, color) {
                Ok(format) => Some(format),
                Err(_) => None,
            },
            None => None,
        }
    }

    /// Replace alpha mode, returning an error if it disagrees with the layout.
    #[inline]
    pub const fn with_alpha(self, alpha: AlphaMode) -> Result<Self, ColorError> {
        Self::try_new(self.layout, self.color.with_alpha(alpha))
    }

    /// Attach a [`DiffuseWhite`] anchor (no-op on non-RGB/Gray/XYZ variants; use
    /// [`try_with_white`](Self::try_with_white) to detect unsupported variants).
    #[inline]
    #[must_use]
    pub const fn with_white(mut self, white: DiffuseWhite) -> Self {
        self.color = self.color.with_white(white);
        self
    }

    /// Attach a [`DiffuseWhite`] anchor, returning `None` on non-RGB/Gray/XYZ variants.
    #[inline]
    #[must_use]
    pub const fn try_with_white(mut self, white: DiffuseWhite) -> Option<Self> {
        match self.color.try_with_white(white) {
            Some(c) => {
                self.color = c;
                Some(self)
            }
            None => None,
        }
    }
}

impl From<ParametricFormat> for PixelFormat {
    #[inline]
    fn from(fmt: ParametricFormat) -> Self {
        fmt.to_pixel_format()
    }
}

/// Borrowed-or-owned [`PixelFormat`] carried inside [`PixelView<'a>`](crate::PixelView) and
/// [`PixelViewMut<'a>`](crate::PixelViewMut).
///
/// Eliminates `Arc` refcount bumps on `PixelBuf::as_view()`, `as_view_mut()`, `crop()`,
/// and `sub_rows()`, while storing owned specs behind an [`Arc`] so [`PixelView`](crate::PixelView)
/// and [`PixelViewMut`](crate::PixelViewMut) stay compact (`size_of::<FormatCow<'_>>() == 16`).
///
/// Ordinary view constructors ([`PixelView::new`](crate::PixelView::new),
/// [`PixelViewMut::new`](crate::PixelViewMut::new)) accept `&'a PixelFormat` directly (guaranteed
/// zero heap allocation — pass [`&formats::RGB8_SRGB`](crate::formats::RGB8_SRGB) or `&local_spec`). When a view
/// genuinely needs to own a dynamically constructed [`PixelFormat`], pass an explicit [`FormatCow`]
/// via [`PixelView::new_with_format_cow`](crate::PixelView::new_with_format_cow) using
/// [`FormatCow::from_owned`], [`FormatCow::from_parametric`], or [`FormatCow::from_arc`].
#[derive(Clone, Debug)]
pub enum FormatCow<'a> {
    /// Zero-clone reference to an [`PixelFormat`] owned by a buffer, caller, or static preset.
    Borrowed(&'a PixelFormat),
    /// Heap-shared owned [`PixelFormat`] (e.g. a dynamically constructed custom or ICC spec).
    Owned(Arc<PixelFormat>),
}

impl<'a> FormatCow<'a> {
    /// Wrap an owned [`PixelFormat`], borrowing a zero-allocation `&'static PixelFormat` when `format`
    /// matches a built-in preset, or allocating an [`Arc<PixelFormat>`] otherwise.
    #[inline]
    #[must_use]
    pub fn from_owned(format: PixelFormat) -> Self {
        if let Some(static_ref) = format.as_static_ref() {
            Self::Borrowed(static_ref)
        } else {
            Self::Owned(Arc::new(format))
        }
    }

    /// Wrap a `Copy` [`ParametricFormat`], borrowing a zero-allocation `&'static PixelFormat` for all
    /// built-in presets, or allocating an [`Arc<PixelFormat>`] for custom parametric formats.
    #[inline]
    #[must_use]
    pub fn from_parametric(format: ParametricFormat) -> Self {
        Self::from_owned(format.to_pixel_format())
    }

    /// Wrap an existing [`Arc<PixelFormat>`] with zero additional allocation.
    #[inline]
    #[must_use]
    pub const fn from_arc(format: Arc<PixelFormat>) -> Self {
        Self::Owned(format)
    }

    /// Borrow the underlying [`PixelFormat`].
    #[inline]
    #[must_use]
    pub fn as_format(&self) -> &PixelFormat {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(s) => s,
        }
    }

    /// Re-borrow as a zero-clone [`FormatCow::Borrowed`] tied to `&self`.
    #[inline]
    #[must_use]
    pub fn to_borrowed(&self) -> FormatCow<'_> {
        FormatCow::Borrowed(self.as_format())
    }

    /// Convert into an owned [`PixelFormat`] (cloning only if borrowed or shared).
    #[inline]
    #[must_use]
    pub fn into_owned(self) -> PixelFormat {
        match self {
            Self::Borrowed(s) => s.clone(),
            Self::Owned(s) => Arc::unwrap_or_clone(s),
        }
    }
}

impl core::ops::Deref for FormatCow<'_> {
    type Target = PixelFormat;
    #[inline]
    fn deref(&self) -> &PixelFormat {
        self.as_format()
    }
}

impl AsRef<PixelFormat> for FormatCow<'_> {
    #[inline]
    fn as_ref(&self) -> &PixelFormat {
        self.as_format()
    }
}

impl PartialEq for FormatCow<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_format() == other.as_format()
    }
}

impl Eq for FormatCow<'_> {}

impl Hash for FormatCow<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_format().hash(state);
    }
}

impl<'a> From<&'a PixelFormat> for FormatCow<'a> {
    #[inline]
    fn from(spec: &'a PixelFormat) -> Self {
        Self::Borrowed(spec)
    }
}

impl From<Arc<PixelFormat>> for FormatCow<'_> {
    #[inline]
    fn from(spec: Arc<PixelFormat>) -> Self {
        Self::Owned(spec)
    }
}

/// Complete, validated description of an interleaved pixel: physical [`SampleLayout`] + algebraic [`ColorSpace`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[doc(alias = "ImageSpec")]
#[doc(alias = "PixelDescriptor")]
pub struct PixelFormat {
    /// Physical byte/bit layout.
    layout: SampleLayout,
    /// Authoritative color meaning.
    color: ColorSpace,
}

impl AsRef<PixelFormat> for PixelFormat {
    #[inline]
    fn as_ref(&self) -> &PixelFormat {
        self
    }
}

/// Built-in `'static` [`PixelFormat`] preset instances for zero-allocation borrowed views.
///
/// Use `&formats::RGB8_SRGB` when constructing a [`PixelView`](crate::PixelView) or
/// [`PixelViewMut`](crate::PixelViewMut) (or passing `&PixelFormat` to a planner), and
/// `PixelFormat::RGB8_SRGB` when you need an owned `const` value for [`PixelBuf`](crate::PixelBuf)
/// constructors or builder chaining (`.with_alpha(...)`, `.with_primaries(...)`).
///
/// *(Because [`PixelFormat`] owns an `Arc<[u8]>` inside its `ColorSpace::Icc` variant and
/// therefore has non-trivial `Drop`, Rust does not static-promote `&PixelFormat::RGB8_SRGB`.)*
pub mod formats {
    use super::PixelFormat;

    /// Static `&'static PixelFormat` for [`PixelFormat::RGB8_SRGB`].
    pub static RGB8_SRGB: PixelFormat = PixelFormat::RGB8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBA8_SRGB`].
    pub static RGBA8_SRGB: PixelFormat = PixelFormat::RGBA8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::BGR8_SRGB`].
    pub static BGR8_SRGB: PixelFormat = PixelFormat::BGR8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::BGRA8_SRGB`].
    pub static BGRA8_SRGB: PixelFormat = PixelFormat::BGRA8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBX8_SRGB`].
    pub static RGBX8_SRGB: PixelFormat = PixelFormat::RGBX8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::BGRX8_SRGB`].
    pub static BGRX8_SRGB: PixelFormat = PixelFormat::BGRX8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGB16_SRGB`].
    pub static RGB16_SRGB: PixelFormat = PixelFormat::RGB16_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBA16_SRGB`].
    pub static RGBA16_SRGB: PixelFormat = PixelFormat::RGBA16_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGB8_DISPLAY_P3`].
    pub static RGB8_DISPLAY_P3: PixelFormat = PixelFormat::RGB8_DISPLAY_P3;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGB16_DISPLAY_P3`].
    pub static RGB16_DISPLAY_P3: PixelFormat = PixelFormat::RGB16_DISPLAY_P3;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBA8_DISPLAY_P3`].
    pub static RGBA8_DISPLAY_P3: PixelFormat = PixelFormat::RGBA8_DISPLAY_P3;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBA16_DISPLAY_P3`].
    pub static RGBA16_DISPLAY_P3: PixelFormat = PixelFormat::RGBA16_DISPLAY_P3;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBF32_LINEAR`].
    pub static RGBF32_LINEAR: PixelFormat = PixelFormat::RGBF32_LINEAR;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBAF32_LINEAR`].
    pub static RGBAF32_LINEAR: PixelFormat = PixelFormat::RGBAF32_LINEAR;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBF16_LINEAR`].
    pub static RGBF16_LINEAR: PixelFormat = PixelFormat::RGBF16_LINEAR;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGBAF16_LINEAR`].
    pub static RGBAF16_LINEAR: PixelFormat = PixelFormat::RGBAF16_LINEAR;
    /// Static `&'static PixelFormat` for [`PixelFormat::GRAY8_SRGB`].
    pub static GRAY8_SRGB: PixelFormat = PixelFormat::GRAY8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::GRAYA8_SRGB`].
    pub static GRAYA8_SRGB: PixelFormat = PixelFormat::GRAYA8_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::GRAY16_SRGB`].
    pub static GRAY16_SRGB: PixelFormat = PixelFormat::GRAY16_SRGB;
    /// Static `&'static PixelFormat` for [`PixelFormat::GRAYF32_LINEAR`].
    pub static GRAYF32_LINEAR: PixelFormat = PixelFormat::GRAYF32_LINEAR;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGB16_BT2100_PQ`].
    pub static RGB16_BT2100_PQ: PixelFormat = PixelFormat::RGB16_BT2100_PQ;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGB16_BT2100_HLG_SCENE`].
    pub static RGB16_BT2100_HLG_SCENE: PixelFormat = PixelFormat::RGB16_BT2100_HLG_SCENE;
    /// Static `&'static PixelFormat` for [`PixelFormat::RGB16_BT2100_HLG_1000`].
    pub static RGB16_BT2100_HLG_1000: PixelFormat = PixelFormat::RGB16_BT2100_HLG_1000;
    /// Static `&'static PixelFormat` for [`PixelFormat::OKLAB_F32`].
    pub static OKLAB_F32: PixelFormat = PixelFormat::OKLAB_F32;
    /// Static `&'static PixelFormat` for [`PixelFormat::OKLABA_F32`].
    pub static OKLABA_F32: PixelFormat = PixelFormat::OKLABA_F32;
}

static STATIC_GRAYA16_SRGB: PixelFormat = ParametricFormat::new(
    SampleLayout::GRAYA16,
    ParametricColor::Gray {
        transfer: Transfer::Srgb,
        range: SignalRange::Full,
        alpha: AlphaMode::Straight,
        white: None,
    },
)
.to_pixel_format();
static STATIC_RGBF32_SRGB: PixelFormat =
    ParametricFormat::new(SampleLayout::RGBF32, ParametricColor::SRGB).to_pixel_format();
static STATIC_RGBAF32_SRGB: PixelFormat =
    ParametricFormat::new(SampleLayout::RGBAF32, ParametricColor::SRGB_ALPHA).to_pixel_format();

impl PixelFormat {
    /// Physical storage and channel layout.
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> SampleLayout {
        self.layout
    }

    /// Authoritative interpretation of the samples.
    #[inline]
    #[must_use]
    pub const fn color(&self) -> &ColorSpace {
        &self.color
    }

    /// 8-bit sRGB RGB (`RGB8`).
    ///
    /// For a `'static` borrowed reference (`&'static PixelFormat`) in [`PixelView::new`](crate::PixelView::new),
    /// borrow [`&formats::RGB8_SRGB`](crate::formats::RGB8_SRGB).
    pub const RGB8_SRGB: Self = ParametricFormat::RGB8_SRGB.to_pixel_format();
    /// 8-bit sRGB RGBA straight alpha (`RGBA8`). Borrow [`&formats::RGBA8_SRGB`](crate::formats::RGBA8_SRGB) for views.
    pub const RGBA8_SRGB: Self = ParametricFormat::RGBA8_SRGB.to_pixel_format();
    /// 8-bit sRGB BGR (`BGR8`). Borrow [`&formats::BGR8_SRGB`](crate::formats::BGR8_SRGB) for views.
    pub const BGR8_SRGB: Self = ParametricFormat::BGR8_SRGB.to_pixel_format();
    /// 8-bit sRGB BGRA straight alpha (`BGRA8`). Borrow [`&formats::BGRA8_SRGB`](crate::formats::BGRA8_SRGB) for views.
    pub const BGRA8_SRGB: Self = ParametricFormat::BGRA8_SRGB.to_pixel_format();
    /// 8-bit sRGB RGBx (4th byte undefined padding). Borrow [`&formats::RGBX8_SRGB`](crate::formats::RGBX8_SRGB) for views.
    pub const RGBX8_SRGB: Self = ParametricFormat::RGBX8_SRGB.to_pixel_format();
    /// 8-bit sRGB BGRx (4th byte undefined padding). Borrow [`&formats::BGRX8_SRGB`](crate::formats::BGRX8_SRGB) for views.
    pub const BGRX8_SRGB: Self = ParametricFormat::BGRX8_SRGB.to_pixel_format();
    /// 16-bit sRGB RGB (`RGB16`). Borrow [`&formats::RGB16_SRGB`](crate::formats::RGB16_SRGB) for views.
    pub const RGB16_SRGB: Self = ParametricFormat::RGB16_SRGB.to_pixel_format();
    /// 16-bit sRGB RGBA straight alpha (`RGBA16`). Borrow [`&formats::RGBA16_SRGB`](crate::formats::RGBA16_SRGB) for views.
    pub const RGBA16_SRGB: Self = ParametricFormat::RGBA16_SRGB.to_pixel_format();
    /// 8-bit full-range Display P3 RGB with the sRGB transfer curve. Borrow [`&formats::RGB8_DISPLAY_P3`](crate::formats::RGB8_DISPLAY_P3) for views.
    pub const RGB8_DISPLAY_P3: Self = ParametricFormat::RGB8_DISPLAY_P3.to_pixel_format();
    /// 16-bit full-range Display P3 RGB with the sRGB transfer curve. Borrow [`&formats::RGB16_DISPLAY_P3`](crate::formats::RGB16_DISPLAY_P3) for views.
    pub const RGB16_DISPLAY_P3: Self = ParametricFormat::RGB16_DISPLAY_P3.to_pixel_format();
    /// 8-bit full-range Display P3 RGBA with straight alpha and the sRGB transfer curve.
    /// Borrow [`&formats::RGBA8_DISPLAY_P3`](crate::formats::RGBA8_DISPLAY_P3) for views.
    pub const RGBA8_DISPLAY_P3: Self = ParametricFormat::RGBA8_DISPLAY_P3.to_pixel_format();
    /// 16-bit full-range Display P3 RGBA with straight alpha and the sRGB transfer curve.
    /// Borrow [`&formats::RGBA16_DISPLAY_P3`](crate::formats::RGBA16_DISPLAY_P3) for views.
    pub const RGBA16_DISPLAY_P3: Self = ParametricFormat::RGBA16_DISPLAY_P3.to_pixel_format();
    /// 32-bit float linear RGB (`RGBF32`). Borrow [`&formats::RGBF32_LINEAR`](crate::formats::RGBF32_LINEAR) for views.
    pub const RGBF32_LINEAR: Self = ParametricFormat::RGBF32_LINEAR.to_pixel_format();
    /// 32-bit float linear RGBA straight alpha (`RGBAF32`). Borrow [`&formats::RGBAF32_LINEAR`](crate::formats::RGBAF32_LINEAR) for views.
    pub const RGBAF32_LINEAR: Self = ParametricFormat::RGBAF32_LINEAR.to_pixel_format();
    /// 16-bit half-float linear RGB (`RGBF16`). Borrow [`&formats::RGBF16_LINEAR`](crate::formats::RGBF16_LINEAR) for views.
    pub const RGBF16_LINEAR: Self = ParametricFormat::RGBF16_LINEAR.to_pixel_format();
    /// 16-bit half-float linear RGBA straight alpha (`RGBAF16`). Borrow [`&formats::RGBAF16_LINEAR`](crate::formats::RGBAF16_LINEAR) for views.
    pub const RGBAF16_LINEAR: Self = ParametricFormat::RGBAF16_LINEAR.to_pixel_format();
    /// 8-bit sRGB grayscale (`GRAY8`). Borrow [`&formats::GRAY8_SRGB`](crate::formats::GRAY8_SRGB) for views.
    pub const GRAY8_SRGB: Self = ParametricFormat::GRAY8_SRGB.to_pixel_format();
    /// 8-bit sRGB grayscale + straight alpha (`GRAYA8`). Borrow [`&formats::GRAYA8_SRGB`](crate::formats::GRAYA8_SRGB) for views.
    pub const GRAYA8_SRGB: Self = ParametricFormat::GRAYA8_SRGB.to_pixel_format();
    /// 16-bit sRGB grayscale (`GRAY16`). Borrow [`&formats::GRAY16_SRGB`](crate::formats::GRAY16_SRGB) for views.
    pub const GRAY16_SRGB: Self = ParametricFormat::GRAY16_SRGB.to_pixel_format();
    /// 32-bit float linear grayscale (`GRAYF32`). Borrow [`&formats::GRAYF32_LINEAR`](crate::formats::GRAYF32_LINEAR) for views.
    pub const GRAYF32_LINEAR: Self = ParametricFormat::GRAYF32_LINEAR.to_pixel_format();
    /// 16-bit BT.2100 PQ HDR RGB (`RGB16`, BT.2020, ST 2084). Borrow [`&formats::RGB16_BT2100_PQ`](crate::formats::RGB16_BT2100_PQ) for views.
    pub const RGB16_BT2100_PQ: Self = ParametricFormat::RGB16_BT2100_PQ.to_pixel_format();
    /// 16-bit BT.2100 HLG HDR RGB, scene-referred. Borrow [`&formats::RGB16_BT2100_HLG_SCENE`](crate::formats::RGB16_BT2100_HLG_SCENE) for views.
    pub const RGB16_BT2100_HLG_SCENE: Self =
        ParametricFormat::RGB16_BT2100_HLG_SCENE.to_pixel_format();
    /// 16-bit BT.2100 HLG HDR RGB with explicit 1000-nit reference rendering. Borrow [`&formats::RGB16_BT2100_HLG_1000`](crate::formats::RGB16_BT2100_HLG_1000) for views.
    pub const RGB16_BT2100_HLG_1000: Self =
        ParametricFormat::RGB16_BT2100_HLG_1000.to_pixel_format();
    /// 32-bit float Oklab (no alpha). Borrow [`&formats::OKLAB_F32`](crate::formats::OKLAB_F32) for views.
    pub const OKLAB_F32: Self = ParametricFormat::OKLAB_F32.to_pixel_format();
    /// 32-bit float Oklab + straight alpha. Borrow [`&formats::OKLABA_F32`](crate::formats::OKLABA_F32) for views.
    pub const OKLABA_F32: Self = ParametricFormat::OKLABA_F32.to_pixel_format();

    /// Return a `'static` preset reference if `self` equals one of the built-in common specs.
    ///
    /// Used by [`FormatCow::from_owned`] and interop bridges (`from_pixels_with_color`, `from_imgref`,
    /// `from_image_buffer`) to avoid heap allocation for sRGB, Display P3, linear, HDR, and Oklab presets.
    #[inline]
    #[must_use]
    pub fn as_static_ref(&self) -> Option<&'static Self> {
        let candidate: &'static Self = match self.layout {
            SampleLayout::RGB8 => {
                if self == &formats::RGB8_SRGB {
                    return Some(&formats::RGB8_SRGB);
                }
                &formats::RGB8_DISPLAY_P3
            }
            SampleLayout::RGBA8 => {
                if self == &formats::RGBA8_SRGB {
                    return Some(&formats::RGBA8_SRGB);
                }
                &formats::RGBA8_DISPLAY_P3
            }
            SampleLayout::BGR8 => &formats::BGR8_SRGB,
            SampleLayout::BGRA8 => &formats::BGRA8_SRGB,
            SampleLayout::RGBX8 => &formats::RGBX8_SRGB,
            SampleLayout::BGRX8 => &formats::BGRX8_SRGB,
            SampleLayout::RGB16 => {
                if self == &formats::RGB16_SRGB {
                    return Some(&formats::RGB16_SRGB);
                } else if self == &formats::RGB16_BT2100_PQ {
                    return Some(&formats::RGB16_BT2100_PQ);
                } else if self == &formats::RGB16_BT2100_HLG_SCENE {
                    return Some(&formats::RGB16_BT2100_HLG_SCENE);
                } else if self == &formats::RGB16_BT2100_HLG_1000 {
                    return Some(&formats::RGB16_BT2100_HLG_1000);
                }
                &formats::RGB16_DISPLAY_P3
            }
            SampleLayout::RGBA16 => {
                if self == &formats::RGBA16_SRGB {
                    return Some(&formats::RGBA16_SRGB);
                }
                &formats::RGBA16_DISPLAY_P3
            }
            SampleLayout::RGBF32 => {
                if self == &formats::RGBF32_LINEAR {
                    return Some(&formats::RGBF32_LINEAR);
                } else if self == &STATIC_RGBF32_SRGB {
                    return Some(&STATIC_RGBF32_SRGB);
                }
                return None;
            }
            SampleLayout::RGBAF32 => {
                if self == &formats::RGBAF32_LINEAR {
                    return Some(&formats::RGBAF32_LINEAR);
                } else if self == &STATIC_RGBAF32_SRGB {
                    return Some(&STATIC_RGBAF32_SRGB);
                }
                return None;
            }
            SampleLayout::RGBF16 => &formats::RGBF16_LINEAR,
            SampleLayout::RGBAF16 => &formats::RGBAF16_LINEAR,
            SampleLayout::GRAY8 => &formats::GRAY8_SRGB,
            SampleLayout::GRAYA8 => &formats::GRAYA8_SRGB,
            SampleLayout::GRAY16 => &formats::GRAY16_SRGB,
            SampleLayout::GRAYA16 => &STATIC_GRAYA16_SRGB,
            SampleLayout::GRAYF32 => &formats::GRAYF32_LINEAR,
            SampleLayout::OKLABF32 => &formats::OKLAB_F32,
            SampleLayout::OKLABAF32 => &formats::OKLABA_F32,
            _ => return None,
        };
        if self == candidate {
            Some(candidate)
        } else {
            None
        }
    }

    /// Construct a format after checking layout and color compatibility.
    ///
    /// An attached active ICC profile is checked for structure and compatible channels.
    /// Use [`ColorOrigin`] to retain raw container declarations independently of this format.
    pub fn new(layout: SampleLayout, color: ColorSpace) -> Result<Self, At<ColorError>> {
        let format = Self { layout, color };
        format.validate()?;
        Ok(format)
    }

    /// Construct an [`PixelFormat`] from a drop-free `Copy` [`ParametricFormat`].
    #[inline]
    #[must_use]
    pub const fn from_parametric(format: ParametricFormat) -> Self {
        format.to_pixel_format()
    }

    /// Project this format into a `Copy` [`ParametricFormat`]. ICC and custom RGB formats return `None`.
    #[inline]
    #[must_use]
    pub const fn as_parametric(&self) -> Option<ParametricFormat> {
        match ParametricColor::from_color_space(&self.color) {
            Some(color) => Some(ParametricFormat::new(self.layout, color)),
            None => None,
        }
    }

    /// 8-bit CMYK (`0` = no ink), checking any supplied CMYK ICC profile.
    #[inline]
    pub fn cmyk8(icc: Option<Arc<[u8]>>) -> Result<Self, At<ColorError>> {
        Self::new(
            SampleLayout::CMYK8,
            ColorSpace::Cmyk {
                inverted: false,
                alpha: AlphaMode::None,
                icc,
            },
        )
    }

    /// Replace RGB primaries, checking compatibility with the format. Other color models are unchanged.
    #[inline]
    pub fn with_primaries(self, primaries: Primaries) -> Result<Self, At<ColorError>> {
        Self::new(self.layout, self.color.with_primaries(primaries))
    }

    /// Replace RGB primaries. Returns `None` for other models or incompatible primaries.
    #[inline]
    #[must_use]
    pub fn try_with_primaries(self, primaries: Primaries) -> Option<Self> {
        let color = self.color.try_with_primaries(primaries)?;
        Self::new(self.layout, color).ok()
    }

    /// Replace RGB primaries with [`CustomPrimaries`], checking format compatibility.
    #[inline]
    pub fn with_custom_primaries(self, primaries: CustomPrimaries) -> Result<Self, At<ColorError>> {
        Self::new(self.layout, self.color.with_custom_primaries(primaries))
    }

    /// Replace RGB primaries with [`CustomPrimaries`]. Returns `None` for other models or incompatible primaries.
    #[inline]
    #[must_use]
    pub fn try_with_custom_primaries(self, primaries: CustomPrimaries) -> Option<Self> {
        let color = self.color.try_with_custom_primaries(primaries)?;
        Self::new(self.layout, color).ok()
    }

    /// Replace the RGB or Gray transfer, checking compatibility with the format.
    #[inline]
    pub fn with_transfer(self, transfer: Transfer) -> Result<Self, At<ColorError>> {
        Self::new(self.layout, self.color.with_transfer(transfer))
    }

    /// Replace the RGB or Gray transfer. Returns `None` for other models or an incompatible transfer.
    #[inline]
    #[must_use]
    pub fn try_with_transfer(self, transfer: Transfer) -> Option<Self> {
        let color = self.color.try_with_transfer(transfer)?;
        Self::new(self.layout, color).ok()
    }

    /// Replace the RGB or Gray signal range, checking compatibility with the format.
    #[inline]
    pub fn with_range(self, range: SignalRange) -> Result<Self, At<ColorError>> {
        Self::new(self.layout, self.color.with_range(range))
    }

    /// Replace the RGB or Gray range. Returns `None` for other models or an incompatible range.
    #[inline]
    #[must_use]
    pub fn try_with_range(self, range: SignalRange) -> Option<Self> {
        let color = self.color.try_with_range(range)?;
        Self::new(self.layout, color).ok()
    }

    /// Replace alpha mode, returning an error if it disagrees with the layout.
    #[inline]
    pub fn with_alpha(mut self, alpha: AlphaMode) -> Result<Self, At<ColorError>> {
        validate_alpha_order(self.layout.order(), alpha).map_err(|e| whereat::at!(e))?;
        self.color = self.color.with_alpha(alpha);
        Ok(self)
    }

    /// Attach a [`DiffuseWhite`] anchor (no-op on non-RGB/Gray/XYZ variants).
    #[inline]
    #[must_use]
    pub fn with_white(mut self, white: DiffuseWhite) -> Self {
        self.color = self.color.with_white(white);
        self
    }

    /// Attach a [`DiffuseWhite`] anchor, returning `None` on non-RGB/Gray/XYZ variants.
    #[inline]
    #[must_use]
    pub fn try_with_white(mut self, white: DiffuseWhite) -> Option<Self> {
        self.color = self.color.try_with_white(white)?;
        Some(self)
    }

    /// Whether this spec can represent HDR light levels above SDR diffuse white (`> 1.0`).
    ///
    /// Returns `true` for PQ and HLG transfers (any sample type), linear floating-point
    /// RGB/Gray (`F16`/`F32`/`F64`), floating-point CIE XYZ, and ICC profiles backed by
    /// floating-point storage or carrying an HDR (`PQ`/`HLG`) `cicp` tag.
    #[inline]
    #[must_use]
    pub fn can_represent_hdr(&self) -> bool {
        match &self.color {
            ColorSpace::Rgb { transfer, .. }
            | ColorSpace::RgbCustom { transfer, .. }
            | ColorSpace::Gray { transfer, .. } => {
                matches!(transfer, Transfer::Pq | Transfer::Hlg(_))
                    || (self.layout.sample().is_float() && transfer.is_linear())
            }
            ColorSpace::Xyz { .. } => self.layout.sample().is_float(),
            ColorSpace::Icc { profile, .. } => {
                if self.layout.sample().is_float() {
                    return true;
                }
                #[cfg(feature = "icc")]
                {
                    if let Some(cicp) = crate::Cicp::from_icc(profile) {
                        return matches!(cicp.transfer_characteristics, 16 | 18);
                    }
                }
                let _ = profile;
                false
            }
            _ => false,
        }
    }

    /// Construct a validated [`PixelFormat`] by assuming a conventional default color space for `layout`.
    ///
    /// **Assumption, not signal detection:** chooses full-range sRGB for integer RGB/Gray layouts,
    /// linear sRGB/Gray for floating-point layouts, D65 for XYZ, straight/undefined alpha matching
    /// the layout's alpha/padding slot, and untagged otherwise. Prefer explicit color spaces
    /// whenever container metadata is available.
    pub fn from_layout_assuming_color(layout: SampleLayout) -> Result<Self, At<ColorError>> {
        layout
            .validate()
            .map_err(|e| whereat::at!(ColorError::Layout(e)))?;
        let order = layout.order();
        let alpha = if order.has_padding_slot() {
            AlphaMode::Undefined
        } else if order.has_alpha_slot() {
            AlphaMode::Straight
        } else {
            AlphaMode::None
        };
        let tf = if layout.sample().is_float() {
            Transfer::Linear
        } else {
            Transfer::Srgb
        };
        let color = if order.is_rgb_family() {
            ColorSpace::Rgb {
                primaries: Primaries::Bt709,
                transfer: tf,
                range: SignalRange::Full,
                alpha,
                white: None,
            }
        } else if order.is_gray_family() {
            ColorSpace::Gray {
                transfer: tf,
                range: SignalRange::Full,
                alpha,
                white: None,
            }
        } else if order.is_xyz_family() {
            ColorSpace::Xyz {
                white_point: WhitePoint::D65,
                alpha,
                white: None,
            }
        } else if order.is_oklab_family() {
            ColorSpace::Oklab { alpha }
        } else if order.is_cmyk_family() {
            ColorSpace::Cmyk {
                inverted: matches!(
                    order,
                    ChannelOrder::CmykInverted | ChannelOrder::CmykaInverted
                ),
                alpha,
                icc: None,
            }
        } else if matches!(order, ChannelOrder::Perceptual3 | ChannelOrder::Perceptual4) {
            ColorSpace::Perceptual {
                space: PerceptualSpace::Oklch,
                alpha,
            }
        } else {
            ColorSpace::Untagged {
                total_channels: order.channels() as u8,
                alpha,
            }
        };
        Self::new(layout, color)
    }

    /// Validate that `layout` and `color` agree on channels, alpha/padding, range, and sample types.
    pub fn validate(&self) -> Result<(), At<ColorError>> {
        if let Some(color) = ParametricColor::from_color_space(&self.color) {
            return validate_parametric(self.layout, color).map_err(|e| whereat::at!(e));
        }

        let order = self.layout.order();
        validate_alpha_order(order, self.color.alpha()).map_err(|e| whereat::at!(e))?;
        match &self.color {
            ColorSpace::RgbCustom {
                transfer, range, ..
            } => {
                validate_rgb_samples(self.layout, *range).map_err(|e| whereat::at!(e))?;
                if matches!(transfer, Transfer::Hlg(HlgMode::Display(_))) {
                    return Err(whereat::at!(ColorError::HlgDisplayRequiresBt2020Full));
                }
            }
            ColorSpace::Cmyk {
                inverted,
                alpha,
                icc,
            } => {
                validate_cmyk_order(order, *inverted, *alpha).map_err(|e| whereat::at!(e))?;
                if let Some(profile) = icc {
                    if validate_icc_structure(profile).is_err() {
                        return Err(whereat::at!(ColorError::InvalidIccProfile));
                    }
                    if &profile[16..20] != b"CMYK" {
                        return Err(whereat::at!(ColorError::InvalidIccProfile));
                    }
                }
            }
            ColorSpace::Icc {
                profile,
                color_channels,
                ..
            } => {
                if validate_icc_structure(profile).is_err() {
                    return Err(whereat::at!(ColorError::InvalidIccProfile));
                }
                let expected = (*color_channels as usize)
                    + usize::from(order.has_alpha_slot() || order.has_padding_slot());
                if order.channels() != expected {
                    return Err(whereat::at!(ColorError::ColorLayoutMismatch));
                }
                match &profile[16..20] {
                    b"GRAY" => {
                        if *color_channels != 1
                            || !(order.is_gray_family()
                                || matches!(order, ChannelOrder::Generic(1 | 2)))
                        {
                            return Err(whereat::at!(ColorError::ColorLayoutMismatch));
                        }
                    }
                    b"RGB " => {
                        if *color_channels != 3
                            || !(order.is_rgb_family()
                                || matches!(order, ChannelOrder::Generic(3 | 4)))
                        {
                            return Err(whereat::at!(ColorError::ColorLayoutMismatch));
                        }
                    }
                    b"CMYK" => {
                        if *color_channels != 4
                            || !(order.is_cmyk_family()
                                || matches!(order, ChannelOrder::Generic(4 | 5)))
                        {
                            return Err(whereat::at!(ColorError::ColorLayoutMismatch));
                        }
                    }
                    b"Lab " => {
                        if *color_channels != 3
                            || !matches!(
                                order,
                                ChannelOrder::Perceptual3
                                    | ChannelOrder::Perceptual4
                                    | ChannelOrder::Generic(3 | 4)
                            )
                        {
                            return Err(whereat::at!(ColorError::ColorLayoutMismatch));
                        }
                    }
                    b"XYZ "
                        if *color_channels != 3
                            || !(order.is_xyz_family()
                                || matches!(order, ChannelOrder::Generic(3 | 4))) =>
                    {
                        return Err(whereat::at!(ColorError::ColorLayoutMismatch));
                    }
                    _ => {}
                }
            }
            _ => unreachable!("handled by the parametric projection"),
        }
        Ok(())
    }

    /// Check whether this spec satisfies an [`InteropTarget`]'s zero-copy contract.
    #[must_use]
    pub fn supports_interop(&self, target: InteropTarget) -> bool {
        if !self.layout.packing().is_full() {
            return false;
        }
        let s = self.layout.sample();
        let o = self.layout.order();
        match target {
            InteropTarget::Tight => true,
            InteropTarget::Imgref => {
                s.is_standard_color()
                    && matches!(
                        o,
                        ChannelOrder::Gray
                            | ChannelOrder::GrayAlpha
                            | ChannelOrder::Rgb
                            | ChannelOrder::Rgba
                            | ChannelOrder::Bgr
                            | ChannelOrder::Bgra
                            | ChannelOrder::Rgbx
                            | ChannelOrder::Bgrx
                    )
                    && (!(o.has_padding_slot()) || s == SampleType::U8)
            }
            InteropTarget::FlatSamples => {
                s.is_standard_color()
                    && matches!(
                        o,
                        ChannelOrder::Gray
                            | ChannelOrder::GrayAlpha
                            | ChannelOrder::Rgb
                            | ChannelOrder::Rgba
                    )
            }
            InteropTarget::ImageBuffer => {
                let sample_ok = matches!(s, SampleType::U8 | SampleType::U16 | SampleType::F32);
                let order_ok = matches!(
                    o,
                    ChannelOrder::Gray
                        | ChannelOrder::GrayAlpha
                        | ChannelOrder::Rgb
                        | ChannelOrder::Rgba
                );
                let alpha_ok = matches!(
                    self.color.alpha(),
                    AlphaMode::None | AlphaMode::Straight | AlphaMode::Opaque
                );
                let color_ok = match &self.color {
                    ColorSpace::Rgb {
                        primaries,
                        transfer,
                        range,
                        white,
                        ..
                    } => {
                        *range == SignalRange::Full
                            && white.is_none()
                            && matches!(
                                primaries,
                                Primaries::Bt709 | Primaries::DisplayP3 | Primaries::Bt2020
                            )
                            && matches!(
                                transfer,
                                Transfer::Srgb
                                    | Transfer::Linear
                                    | Transfer::Bt709
                                    | Transfer::Pq
                                    | Transfer::Hlg(HlgMode::Scene)
                            )
                    }
                    ColorSpace::Gray {
                        transfer,
                        range,
                        white,
                        ..
                    } => {
                        *range == SignalRange::Full
                            && white.is_none()
                            && matches!(
                                transfer,
                                Transfer::Srgb
                                    | Transfer::Linear
                                    | Transfer::Bt709
                                    | Transfer::Pq
                                    | Transfer::Hlg(HlgMode::Scene)
                            )
                    }
                    _ => false,
                };
                sample_ok && order_ok && alpha_ok && color_ok
            }
            InteropTarget::DynamicImage => {
                self.supports_interop(InteropTarget::ImageBuffer)
                    && !(s == SampleType::F32
                        && matches!(o, ChannelOrder::Gray | ChannelOrder::GrayAlpha))
            }
        }
    }
}

/// Descriptive HDR container metadata (CLL / ST 2086 mastering display).
///
/// Purely informational — never silently selects a display or tone-mapping peak.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct HdrMetadata {
    /// Content light level (`MaxCLL` / `MaxFALL`).
    pub content_light_level: Option<ContentLightLevel>,
    /// Mastering display color volume (SMPTE ST 2086 / `mDCV`).
    pub mastering: Option<MasteringDisplay>,
}

impl HdrMetadata {
    /// Bundle optional content light level and mastering display metadata.
    #[must_use]
    pub const fn new(
        content_light_level: Option<ContentLightLevel>,
        mastering: Option<MasteringDisplay>,
    ) -> Self {
        Self {
            content_light_level,
            mastering,
        }
    }

    /// Whether neither content light level nor mastering display metadata is present.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.content_light_level.is_none() && self.mastering.is_none()
    }
}

/// How the original file signaled its color space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OriginKind {
    /// No explicit color signaling was present in the file.
    #[default]
    Assumed,
    /// Only a CICP / `nclx` / `cICP` chunk was present.
    Cicp,
    /// Only an ICC profile was present.
    Icc,
    /// Both an ICC profile and a CICP chunk were present in the container.
    IccAndCicp,
    /// Legacy PNG `gAMA` + `cHRM` chunks.
    GamaChrm,
}

/// Immutable provenance of what the original file claimed on disk.
///
/// Kept strictly separate from active [`ColorSpace`] so container provenance
/// can guide encoder re-embedding (`SameAsOrigin`) without ever overriding
/// converted pixel values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ColorOrigin {
    /// Kind of original file signaling.
    kind: OriginKind,
    /// Original raw ICC profile bytes, if present.
    icc: Option<Arc<[u8]>>,
    /// Original raw CICP tuple, if present.
    cicp: Option<Cicp>,
}

impl ColorOrigin {
    /// Preserve optional ICC and CICP declarations from a container as supplied.
    ///
    /// Returns `None` when both are absent, so the caller can fall back to other
    /// provenance such as [`gama_chrm`](Self::gama_chrm) or [`assumed`](Self::assumed).
    #[inline]
    #[must_use]
    pub fn from_icc_cicp(icc: Option<Arc<[u8]>>, cicp: Option<Cicp>) -> Option<Self> {
        match (icc, cicp) {
            (Some(icc), Some(cicp)) => Some(Self::from_icc_and_cicp(icc, cicp)),
            (Some(icc), None) => Some(Self::from_icc(icc)),
            (None, Some(cicp)) => Some(Self::from_cicp(cicp)),
            (None, None) => None,
        }
    }

    /// How the source file declared its color.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> OriginKind {
        self.kind
    }

    /// Original raw ICC profile bytes, if present.
    #[inline]
    #[must_use]
    pub const fn icc(&self) -> Option<&Arc<[u8]>> {
        self.icc.as_ref()
    }

    /// Original raw CICP tuple, if present.
    #[inline]
    #[must_use]
    pub const fn cicp(&self) -> Option<Cicp> {
        self.cicp
    }

    /// Color was declared by legacy PNG gAMA and cHRM chunks.
    #[inline]
    #[must_use]
    pub const fn gama_chrm() -> Self {
        Self {
            kind: OriginKind::GamaChrm,
            icc: None,
            cicp: None,
        }
    }

    /// No explicit color metadata in the source file.
    #[inline]
    #[must_use]
    pub const fn assumed() -> Self {
        Self {
            kind: OriginKind::Assumed,
            icc: None,
            cicp: None,
        }
    }

    /// Source carried only CICP.
    #[inline]
    #[must_use]
    pub const fn from_cicp(cicp: Cicp) -> Self {
        Self {
            kind: OriginKind::Cicp,
            icc: None,
            cicp: Some(cicp),
        }
    }

    /// Source carried only ICC.
    #[inline]
    #[must_use]
    pub fn from_icc(icc: Arc<[u8]>) -> Self {
        Self {
            kind: OriginKind::Icc,
            icc: Some(icc),
            cicp: None,
        }
    }

    /// Source carried both ICC and CICP chunks.
    #[inline]
    #[must_use]
    pub fn from_icc_and_cicp(icc: Arc<[u8]>, cicp: Cicp) -> Self {
        Self {
            kind: OriginKind::IccAndCicp,
            icc: Some(icc),
            cicp: Some(cicp),
        }
    }

    #[inline]
    pub(crate) const fn is_assumed(&self) -> bool {
        matches!(self.kind, OriginKind::Assumed) && self.icc.is_none() && self.cicp.is_none()
    }
}

/// Exact unreduced signed rational (`i32 / NonZeroU32`) per ISO 21496-1 wire format.
///
/// Preserves exact numerator and denominator pairs across lossless transcodes
/// (e.g. `1/64` vs `2/128`) while supporting exact cross-product comparison and
/// `f32`/`f64` projection for pixel math.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SignedFraction {
    /// Signed numerator.
    pub numerator: i32,
    /// Strictly positive denominator.
    pub denominator: NonZeroU32,
}

impl SignedFraction {
    /// Exact `0 / 1`.
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: NonZeroU32::MIN,
    };

    /// Standard ISO 21496-1 / UltraHDR `1 / 64` offset.
    pub const ONE_64TH: Self = Self {
        numerator: 1,
        denominator: match NonZeroU32::new(64) {
            Some(d) => d,
            None => unreachable!(),
        },
    };

    /// Construct from `(numerator, denominator: NonZeroU32)`.
    #[inline]
    #[must_use]
    pub const fn new(numerator: i32, denominator: NonZeroU32) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// Construct from `(numerator, denominator: u32)`, returning `None` if `denominator == 0`.
    #[inline]
    #[must_use]
    pub const fn try_new(numerator: i32, denominator: u32) -> Option<Self> {
        match NonZeroU32::new(denominator) {
            Some(denominator) => Some(Self {
                numerator,
                denominator,
            }),
            None => None,
        }
    }

    /// Exact integer `n / 1`.
    #[inline]
    #[must_use]
    pub const fn from_int(numerator: i32) -> Self {
        Self {
            numerator,
            denominator: NonZeroU32::MIN,
        }
    }

    /// Approximate a finite `f32` as a rational (using denominator `1_000_000` or exact `64` for `1/64` multiples).
    #[must_use]
    pub fn from_f32_approx(v: f32) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        let s64 = (v as f64) * 64.0;
        let r64 = if s64 >= 0.0 {
            (s64 + 0.5) as i64
        } else {
            (s64 - 0.5) as i64
        };
        if (s64 - (r64 as f64)).abs() < 1e-7 && r64 >= i32::MIN as i64 && r64 <= i32::MAX as i64 {
            if r64 % 64 == 0 {
                return Some(Self::from_int((r64 / 64) as i32));
            }
            return Self::try_new(r64 as i32, 64);
        }
        const SCALE: f64 = 1_000_000.0;
        let scaled = (v as f64) * SCALE;
        if scaled < i32::MIN as f64 || scaled > i32::MAX as f64 {
            return None;
        }
        let n = if scaled >= 0.0 {
            (scaled + 0.5) as i32
        } else {
            (scaled - 0.5) as i32
        };
        Self::try_new(n, 1_000_000)
    }

    /// Exact rational value as `f64`.
    #[inline]
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        (self.numerator as f64) / (self.denominator.get() as f64)
    }

    /// Rational value as `f32`.
    #[inline]
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }

    /// Exact rational comparison (`a.numerator * b.denominator` vs `b.numerator * a.denominator` in `i128`).
    #[inline]
    #[must_use]
    pub const fn cmp_rational(self, other: Self) -> Ordering {
        let lhs = (self.numerator as i128) * (other.denominator.get() as i128);
        let rhs = (other.numerator as i128) * (self.denominator.get() as i128);
        if lhs < rhs {
            Ordering::Less
        } else if lhs > rhs {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

/// Exact unreduced unsigned rational (`u32 / NonZeroU32`) per ISO 21496-1 wire format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnsignedFraction {
    /// Unsigned numerator.
    pub numerator: u32,
    /// Strictly positive denominator.
    pub denominator: NonZeroU32,
}

impl UnsignedFraction {
    /// Exact `0 / 1`.
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: NonZeroU32::MIN,
    };

    /// Exact `1 / 1`.
    pub const ONE: Self = Self {
        numerator: 1,
        denominator: NonZeroU32::MIN,
    };

    /// Construct from `(numerator, denominator: NonZeroU32)`.
    #[inline]
    #[must_use]
    pub const fn new(numerator: u32, denominator: NonZeroU32) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// Construct from `(numerator, denominator: u32)`, returning `None` if `denominator == 0`.
    #[inline]
    #[must_use]
    pub const fn try_new(numerator: u32, denominator: u32) -> Option<Self> {
        match NonZeroU32::new(denominator) {
            Some(denominator) => Some(Self {
                numerator,
                denominator,
            }),
            None => None,
        }
    }

    /// Exact unsigned integer `n / 1`.
    #[inline]
    #[must_use]
    pub const fn from_uint(numerator: u32) -> Self {
        Self {
            numerator,
            denominator: NonZeroU32::MIN,
        }
    }

    /// Approximate a finite non-negative `f32` as an unsigned rational.
    #[must_use]
    pub fn from_f32_approx(v: f32) -> Option<Self> {
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        let s64 = (v as f64) * 64.0;
        let r64 = (s64 + 0.5) as u64;
        if (s64 - (r64 as f64)).abs() < 1e-7 && r64 <= u32::MAX as u64 {
            if r64 % 64 == 0 {
                return Some(Self::from_uint((r64 / 64) as u32));
            }
            return Self::try_new(r64 as u32, 64);
        }
        const SCALE: f64 = 1_000_000.0;
        let scaled = (v as f64) * SCALE;
        if scaled > u32::MAX as f64 {
            return None;
        }
        Self::try_new((scaled + 0.5) as u32, 1_000_000)
    }

    /// Exact rational value as `f64`.
    #[inline]
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        (self.numerator as f64) / (self.denominator.get() as f64)
    }

    /// Rational value as `f32`.
    #[inline]
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }

    /// Exact rational comparison (`a.numerator * b.denominator` vs `b.numerator * a.denominator` in `u64`).
    #[inline]
    #[must_use]
    pub const fn cmp_rational(self, other: Self) -> Ordering {
        let lhs = (self.numerator as u64) * (other.denominator.get() as u64);
        let rhs = (other.numerator as u64) * (self.denominator.get() as u64);
        if lhs < rhs {
            Ordering::Less
        } else if lhs > rhs {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

/// Per-channel ISO 21496-1 gain-map parameters in exact rational form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GainMapComponent {
    /// Minimum log₂ gain (often `0/1` or negative).
    min_gain_stops: SignedFraction,
    /// Maximum log₂ gain (e.g. `2.3` stops for ~5× / 1000-nit headroom).
    max_gain_stops: SignedFraction,
    /// Gain-map encoding gamma (strictly positive; default `1/1`).
    gamma: UnsignedFraction,
    /// Linear offset added to base rendition before applying gain (may be negative per ISO 21496-1; typical `1/64`).
    base_offset: SignedFraction,
    /// Linear offset subtracted from alternate rendition (may be negative per ISO 21496-1; typical `1/64`).
    alternate_offset: SignedFraction,
}

impl GainMapComponent {
    /// Construct an exact per-channel record. Rejects zero gamma and inverted gain bounds.
    #[must_use]
    pub const fn new(
        min_gain_stops: SignedFraction,
        max_gain_stops: SignedFraction,
        gamma: UnsignedFraction,
        base_offset: SignedFraction,
        alternate_offset: SignedFraction,
    ) -> Option<Self> {
        let component = Self {
            min_gain_stops,
            max_gain_stops,
            gamma,
            base_offset,
            alternate_offset,
        };
        if component.is_valid() {
            Some(component)
        } else {
            None
        }
    }

    /// Replace gamma while retaining the exact gain bounds and offsets. Rejects zero gamma.
    #[must_use]
    pub const fn with_gamma(self, gamma: UnsignedFraction) -> Option<Self> {
        Self::new(
            self.min_gain_stops,
            self.max_gain_stops,
            gamma,
            self.base_offset,
            self.alternate_offset,
        )
    }

    /// Minimum log₂ gain.
    #[inline]
    #[must_use]
    pub const fn min_gain_stops(self) -> SignedFraction {
        self.min_gain_stops
    }

    /// Maximum log₂ gain.
    #[inline]
    #[must_use]
    pub const fn max_gain_stops(self) -> SignedFraction {
        self.max_gain_stops
    }

    /// Positive gain-map encoding gamma.
    #[inline]
    #[must_use]
    pub const fn gamma(self) -> UnsignedFraction {
        self.gamma
    }

    /// Linear offset added to the base rendition before gain.
    #[inline]
    #[must_use]
    pub const fn base_offset(self) -> SignedFraction {
        self.base_offset
    }

    /// Linear offset subtracted from the alternate rendition after gain.
    #[inline]
    #[must_use]
    pub const fn alternate_offset(self) -> SignedFraction {
        self.alternate_offset
    }

    /// Validate `gamma > 0` and `min_gain_stops <= max_gain_stops` using exact rational math.
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.gamma.numerator > 0
            && !matches!(
                self.min_gain_stops.cmp_rational(self.max_gain_stops),
                Ordering::Greater
            )
    }
}

/// Metadata record arity per ISO 21496-1 §5.2.5.1 — strictly independent of gain-map image channels (1 or 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GainMapChannels {
    /// Single shared parameter record (`is_multichannel = false`).
    Shared(GainMapComponent),
    /// Three explicit per-channel `[R, G, B]` parameter records (`is_multichannel = true`).
    PerChannel([GainMapComponent; 3]),
}

impl GainMapChannels {
    /// Access parameter record for channel `c` (`0..3`).
    #[inline]
    #[must_use]
    pub const fn channel(self, c: usize) -> GainMapComponent {
        match self {
            Self::Shared(comp) => comp,
            Self::PerChannel(arr) => arr[c],
        }
    }

    /// Whether three explicit per-channel records were authored (`is_multichannel`).
    #[inline]
    #[must_use]
    pub const fn is_multichannel(self) -> bool {
        matches!(self, Self::PerChannel(_))
    }

    /// Validate all component records.
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        match self {
            Self::Shared(c) => c.is_valid(),
            Self::PerChannel([r, g, b]) => r.is_valid() && g.is_valid() && b.is_valid(),
        }
    }
}

/// Which rendition's linear RGB primaries host channelwise gain application (ISO 21496-1 `use_base_colour_space`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GainMapColorSpace {
    /// Apply channelwise gain in the base rendition's linear RGB primaries (`use_base_colour_space = true`).
    #[default]
    Base,
    /// Convert base to the alternate rendition's linear RGB primaries before applying gain (`use_base_colour_space = false`).
    Alternate,
}

/// Rendition headroom ordering derived from exact rational comparison of `base_hdr_headroom` vs `alternate_hdr_headroom`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GainMapDirection {
    /// SDR (or lower-headroom) base → HDR (higher-headroom) alternate (`H_alt > H_base`, positive weight sign).
    Forward,
    /// HDR (higher-headroom) base → SDR (lower-headroom) alternate (`H_base > H_alt`, negative weight sign).
    Reverse,
}

/// ISO 21496-1 / UltraHDR gain-map reconstruction parameters in exact rational form.
///
/// Preserves exact unreduced rational pairs for lossless metadata transcoding across
/// JPEG APP2, AVIF `tmap`, and JXL `jhgm` while projecting cleanly to float for rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct GainMapMetadata {
    /// Shared (1-record) or per-channel (3-record) gain curve parameters.
    channels: GainMapChannels,
    /// Minimum display HDR headroom (log₂ stops) where the base rendition is shown unchanged.
    base_hdr_headroom: UnsignedFraction,
    /// Display HDR headroom (log₂ stops) at which full alternate rendition is reached.
    alternate_hdr_headroom: UnsignedFraction,
    /// Whether channelwise gain runs in base or alternate linear RGB primaries.
    application_space: GainMapColorSpace,
    /// Optional explicit ISO 21496-1 `backward_direction` flag override (`None` derives
    /// direction from comparing `base_hdr_headroom` vs `alternate_hdr_headroom`).
    backward_direction: Option<bool>,
}

impl GainMapMetadata {
    /// Construct and validate an exact ISO 21496-1 parameter set.
    ///
    /// Rejects non-positive `gamma`, `min > max`, or equal `base_hdr_headroom == alternate_hdr_headroom`
    /// (ISO 21496-1 §5.2.7 requires unequal headrooms).
    #[must_use]
    pub const fn new(
        channels: GainMapChannels,
        base_hdr_headroom: UnsignedFraction,
        alternate_hdr_headroom: UnsignedFraction,
        application_space: GainMapColorSpace,
    ) -> Option<Self> {
        let m = Self {
            channels,
            base_hdr_headroom,
            alternate_hdr_headroom,
            application_space,
            backward_direction: None,
        };
        if m.is_valid() { Some(m) } else { None }
    }

    /// Set the explicit ISO 21496-1 direction flag when it agrees with the headroom ordering.
    ///
    /// `true` declares the reverse direction. `false` declares the forward direction.
    #[must_use]
    pub const fn with_backward_direction(mut self, backward: bool) -> Option<Self> {
        self.backward_direction = Some(backward);
        if self.is_valid() { Some(self) } else { None }
    }

    /// Replace both exact headrooms. Rejects equal values or a conflict with the explicit direction.
    #[must_use]
    pub const fn with_headrooms(
        mut self,
        base: UnsignedFraction,
        alternate: UnsignedFraction,
    ) -> Option<Self> {
        self.base_hdr_headroom = base;
        self.alternate_hdr_headroom = alternate;
        if self.is_valid() { Some(self) } else { None }
    }

    /// Shared or per-channel gain parameters.
    #[inline]
    #[must_use]
    pub const fn channels(self) -> GainMapChannels {
        self.channels
    }

    /// Exact base rendition headroom in log₂ stops.
    #[inline]
    #[must_use]
    pub const fn base_hdr_headroom(self) -> UnsignedFraction {
        self.base_hdr_headroom
    }

    /// Exact alternate rendition headroom in log₂ stops.
    #[inline]
    #[must_use]
    pub const fn alternate_hdr_headroom(self) -> UnsignedFraction {
        self.alternate_hdr_headroom
    }

    /// RGB primaries in which gain is applied.
    #[inline]
    #[must_use]
    pub const fn application_space(self) -> GainMapColorSpace {
        self.application_space
    }

    /// Explicit ISO 21496-1 direction flag, if present.
    #[inline]
    #[must_use]
    pub const fn backward_direction(self) -> Option<bool> {
        self.backward_direction
    }

    /// Fallibly construct a forward SDR-base (`0` stops) → HDR-alternate (`+max_boost_stops`)
    /// gain-map parameter set with `[0, +max_boost_stops]` gain range and standard `1/64`
    /// base/alternate offsets.
    ///
    /// Returns `None` if `max_boost_stops` is non-finite, `<= 0.0`, or rounds to zero at
    /// `1/1_000_000` precision.
    #[must_use]
    #[doc(alias = "symmetric_stops")]
    pub fn sdr_to_hdr_stops(max_boost_stops: f32) -> Option<Self> {
        if !max_boost_stops.is_finite() || max_boost_stops <= 0.0 {
            return None;
        }
        let max_f = SignedFraction::from_f32_approx(max_boost_stops)?;
        let alt_h = UnsignedFraction::from_f32_approx(max_boost_stops)?;
        if max_f.numerator <= 0 || alt_h.numerator == 0 {
            return None;
        }
        Self::new(
            GainMapChannels::Shared(GainMapComponent {
                min_gain_stops: SignedFraction::ZERO,
                max_gain_stops: max_f,
                gamma: UnsignedFraction::ONE,
                base_offset: SignedFraction::ONE_64TH,
                alternate_offset: SignedFraction::ONE_64TH,
            }),
            UnsignedFraction::ZERO,
            alt_h,
            GainMapColorSpace::Base,
        )
    }

    /// Validate all exact rational invariants (`gamma > 0`, `min <= max`, `H_base != H_alt`,
    /// and any explicit [`backward_direction`](Self::backward_direction) flag agrees with the
    /// headroom ordering).
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.channels.is_valid() && self.direction().is_some()
    }

    /// Exact gain-map direction (`Forward` if `H_alt > H_base`, `Reverse` if `H_base > H_alt`),
    /// returning `None` if headrooms are equal or an explicit [`backward_direction`](Self::backward_direction)
    /// flag contradicts the headroom ordering.
    #[inline]
    #[must_use]
    pub const fn direction(self) -> Option<GainMapDirection> {
        match (
            self.base_hdr_headroom
                .cmp_rational(self.alternate_hdr_headroom),
            self.backward_direction,
        ) {
            (Ordering::Less, None | Some(false)) => Some(GainMapDirection::Forward),
            (Ordering::Greater, None | Some(true)) => Some(GainMapDirection::Reverse),
            _ => None,
        }
    }

    /// Access parameter record for channel `c` (`0..3`).
    #[inline]
    #[must_use]
    pub const fn channel(self, c: usize) -> GainMapComponent {
        self.channels.channel(c)
    }
}

/// Single-pixel color value used for explicit alpha matting and fills.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    /// Linear-light RGB in `primaries` (`1.0` = SDR diffuse white).
    pub rgb_linear: [f32; 3],
    /// Primaries of `rgb_linear`.
    pub primaries: Primaries,
}

impl Color {
    /// Opaque sRGB black `[0, 0, 0]`.
    pub const BLACK: Self = Self {
        rgb_linear: [0.0, 0.0, 0.0],
        primaries: Primaries::Bt709,
    };

    /// Opaque sRGB diffuse white `[1, 1, 1]`.
    pub const WHITE: Self = Self {
        rgb_linear: [1.0, 1.0, 1.0],
        primaries: Primaries::Bt709,
    };

    /// Construct from linear RGB values in `primaries`.
    #[inline]
    #[must_use]
    pub const fn linear(rgb: [f32; 3], primaries: Primaries) -> Self {
        Self {
            rgb_linear: rgb,
            primaries,
        }
    }

    /// Convert this color's linear RGB into `dst` primaries.
    #[inline]
    #[must_use]
    pub fn to_primaries(self, dst: Primaries) -> Option<[f32; 3]> {
        let m = self.primaries.gamut_matrix_to(dst)?;
        let [r, g, b] = self.rgb_linear;
        Some([
            m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b,
        ])
    }

    /// Convert this linear matte color into validated [`CustomPrimaries`], applying Bradford
    /// chromatic adaptation automatically if white points differ.
    #[must_use]
    pub fn to_custom_primaries(self, dst: CustomPrimaries) -> Option<[f32; 3]> {
        let src = self.primaries.to_custom()?;
        let m = src.gamut_matrix_to(dst)?;
        let [r, g, b] = self.rgb_linear;
        Some([
            m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b,
        ])
    }
}

/// Validation errors for [`PixelFormat`] and [`ColorSpace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorError {
    /// Underlying sample layout error.
    Layout(LayoutError),
    /// Alpha mode disagrees with whether the layout has an alpha or padding channel.
    AlphaLayoutMismatch,
    /// Color space variant disagrees with the layout's channel family or sample type.
    ColorLayoutMismatch,
    /// Narrow studio range is only valid on `U8` and `U16` integer samples.
    NarrowRangeRequiresInteger,
    /// Display-rendered HLG requires full-range BT.2020 RGB/RGBA.
    HlgDisplayRequiresBt2020Full,
    /// Attached ICC profile is empty, has a disallowed profile class (DeviceLink/Abstract/NamedColor),
    /// or its header data color space disagrees with the declared color model.
    InvalidIccProfile,
}

impl fmt::Display for ColorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(e) => e.fmt(f),
            Self::AlphaLayoutMismatch => {
                f.write_str("alpha mode does not match layout's alpha/padding slot")
            }
            Self::ColorLayoutMismatch => {
                f.write_str("color space is incompatible with sample layout")
            }
            Self::NarrowRangeRequiresInteger => {
                f.write_str("narrow signal range requires U8 or U16 integer samples")
            }
            Self::HlgDisplayRequiresBt2020Full => {
                f.write_str("HLG display rendering requires full-range BT.2020 RGB/RGBA")
            }
            Self::InvalidIccProfile => {
                f.write_str("ICC profile is empty, unsupported class, or mismatches color space")
            }
        }
    }
}

impl core::error::Error for ColorError {}

#[cfg(test)]
mod gain_map_invariant_tests {
    use super::*;

    #[test]
    fn dual_layer_still_rejects_invalid_internal_metadata() {
        let mut metadata = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
        metadata.alternate_hdr_headroom = metadata.base_hdr_headroom;
        let base = crate::PixelBuf::new(4, 2, PixelFormat::RGB8_SRGB).unwrap();
        let map_format = PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::Untagged {
                total_channels: 1,
                alpha: AlphaMode::None,
            },
        )
        .unwrap();
        let map = crate::PixelBuf::new(4, 2, map_format).unwrap();

        assert_eq!(
            *crate::DualLayerHdrBuf::new(base, map, metadata)
                .unwrap_err()
                .error(),
            crate::BufferError::InvalidGainMapMetadata,
        );
    }
}
