//! Pure memory layout and bit-packing geometry for pixel storage.
//!
//! Layout describes **how bytes and bits sit in memory** without making any
//! claim about color space, transfer curve, or primaries. Pair a
//! [`SampleLayout`] with a [`ColorSpace`](crate::ColorSpace) in an
//! [`PixelFormat`](crate::PixelFormat) to describe real pixels.

use alloc::sync::Arc;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::num::NonZeroU8;

const NZ1: NonZeroU8 = NonZeroU8::new(1).unwrap();
const NZ2: NonZeroU8 = NonZeroU8::new(2).unwrap();
const NZ4: NonZeroU8 = NonZeroU8::new(4).unwrap();
const NZ10: NonZeroU8 = NonZeroU8::new(10).unwrap();
const NZ12: NonZeroU8 = NonZeroU8::new(12).unwrap();

/// Native numeric type of each stored channel sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleType {
    /// Unsigned 8-bit integer (`0..=255`).
    U8,
    /// Signed 8-bit integer (`-128..=127`).
    I8,
    /// Unsigned 16-bit integer (`0..=65535`).
    U16,
    /// Signed 16-bit integer (`-32768..=32767`).
    I16,
    /// IEEE 754 `binary16` half-precision float ([`F16Sample`](crate::F16Sample)).
    F16,
    /// Unsigned 32-bit integer.
    U32,
    /// Signed 32-bit integer.
    I32,
    /// IEEE 754 `binary32` single-precision float (`f32`).
    F32,
    /// Unsigned 64-bit integer.
    U64,
    /// Signed 64-bit integer.
    I64,
    /// IEEE 754 `binary64` double-precision float (`f64`).
    F64,
}

impl SampleType {
    /// Size of one sample in bytes.
    #[inline]
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Required byte alignment for a slice of samples of this type on this target.
    #[inline]
    #[must_use]
    pub const fn min_alignment(self) -> usize {
        match self {
            Self::U8 | Self::I8 => core::mem::align_of::<u8>(),
            Self::U16 | Self::I16 | Self::F16 => core::mem::align_of::<u16>(),
            Self::U32 | Self::I32 => core::mem::align_of::<u32>(),
            Self::F32 => core::mem::align_of::<f32>(),
            Self::U64 | Self::I64 => core::mem::align_of::<u64>(),
            Self::F64 => core::mem::align_of::<f64>(),
        }
    }

    /// Bit width of one sample.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        (self.byte_size() * 8) as u8
    }

    /// Whether this sample type is IEEE floating point (`F16`, `F32`, or `F64`).
    #[inline]
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// Whether this sample type is an integer type (signed or unsigned).
    #[inline]
    #[must_use]
    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }

    /// Whether this sample type is signed (integers `I*` or floats `F*`).
    #[inline]
    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::F16 | Self::I32 | Self::F32 | Self::I64 | Self::F64
        )
    }

    /// Whether this sample type is one of the 4 standard processing types (`U8`, `U16`, `F16`, `F32`).
    #[inline]
    #[must_use]
    pub const fn is_standard_color(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::F16 | Self::F32)
    }
}

/// Bit-level packing of integer codes inside storage words.
///
/// Ordinary full-width samples use [`BitPacking::Full`]. Codec-native 10/12-bit
/// codes inside `U16` words (such as P010 or HEIF/AVIF 10-bit planes) and
/// bitfield words such as `RGB565` or `RGB10A1` are first-class storage
/// descriptions rather than a separate buffer universe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BitPacking {
    /// All bits of each [`SampleType`] word hold the channel value (`0..=255` in `U8`, `0..=65535` in `U16`).
    #[default]
    Full,
    /// Right-aligned `bits`-wide unsigned code in each `U8`/`U16`/`U32` sample (unused high bits ignored on read).
    Lsb {
        /// Significant bit depth (`1..=8` for `U8`, `1..=16` for `U16`, `1..=31` for `U32`).
        bits: NonZeroU8,
    },
    /// Left-aligned `bits`-wide unsigned code in each `U8`/`U16`/`U32` sample (e.g., P010: 10-bit code shifted left by 6).
    Msb {
        /// Significant bit depth (`1..=8` for `U8`, `1..=16` for `U16`, `1..=31` for `U32`).
        bits: NonZeroU8,
    },
    /// Strictly interior bit-shifted `bits`-wide unsigned code sitting at bit offset `shift >= 1`
    /// in each `U8`/`U16`/`U32` sample (`bits + shift < sample.bits()`; use [`Self::Lsb`] for
    /// `shift == 0` and [`Self::Msb`] for `bits + shift == sample.bits()`).
    Shifted {
        /// Significant bit depth (`1..=8` for `U8`, `1..=16` for `U16`, `1..=31` for `U32`).
        bits: NonZeroU8,
        /// Number of low padding bits below the code (`>= 1`).
        shift: NonZeroU8,
    },
    /// Multiple channels bit-packed into a single [`SampleType`] word (e.g. `RGB565` in `U16`, `RGB10A1` in `U32`).
    Bitfields {
        /// Bit widths per channel (0 for unused slots).
        bits: [u8; 4],
        /// Right-shift from bit 0 for each channel.
        shifts: [u8; 4],
    },
}

impl BitPacking {
    /// P010 / 10-bit MSB-aligned code in `U16` (code sits in bits `6..16`).
    pub const P010: Self = Self::Msb { bits: NZ10 };
    /// 10-bit LSB-aligned code in `U16` (code sits in bits `0..10`).
    pub const U10_LSB: Self = Self::Lsb { bits: NZ10 };
    /// 12-bit LSB-aligned code in `U16` (code sits in bits `0..12`).
    pub const U12_LSB: Self = Self::Lsb { bits: NZ12 };
    /// 16-bit `RGB565`: R in `11..16`, G in `5..11`, B in `0..5`.
    pub const RGB565: Self = Self::Bitfields {
        bits: [5, 6, 5, 0],
        shifts: [11, 5, 0, 0],
    };
    /// 32-bit `RGB10A2`: R in `0..10`, G in `10..20`, B in `20..30`, A in `30..32`.
    pub const RGB10A2: Self = Self::Bitfields {
        bits: [10, 10, 10, 2],
        shifts: [0, 10, 20, 30],
    };

    /// Construct [`Self::Lsb`] from a non-zero bit depth, returning `None` if `bits == 0`.
    #[inline]
    #[must_use]
    pub const fn lsb(bits: u8) -> Option<Self> {
        match NonZeroU8::new(bits) {
            Some(bits) => Some(Self::Lsb { bits }),
            None => None,
        }
    }

    /// Construct [`Self::Msb`] from a non-zero bit depth, returning `None` if `bits == 0`.
    #[inline]
    #[must_use]
    pub const fn msb(bits: u8) -> Option<Self> {
        match NonZeroU8::new(bits) {
            Some(bits) => Some(Self::Msb { bits }),
            None => None,
        }
    }

    /// Construct [`Self::Shifted`] from non-zero `bits` and `shift`, returning `None` if either is `0`.
    #[inline]
    #[must_use]
    pub const fn shifted(bits: u8, shift: u8) -> Option<Self> {
        match (NonZeroU8::new(bits), NonZeroU8::new(shift)) {
            (Some(bits), Some(shift)) => Some(Self::Shifted { bits, shift }),
            _ => None,
        }
    }

    /// Fold equivalent representations into canonical form for `sample`:
    /// - `Lsb { bits == word_bits }` and `Msb { bits == word_bits }` → [`Self::Full`]
    /// - `Shifted { bits, shift }` with `bits + shift == word_bits` → [`Self::Msb`]
    #[inline]
    #[must_use]
    pub const fn canonicalize(self, sample: SampleType) -> Self {
        let word_bits = sample.bits();
        match self {
            Self::Lsb { bits } | Self::Msb { bits } if bits.get() == word_bits => Self::Full,
            Self::Shifted { bits, shift }
                if (bits.get() as u16) + (shift.get() as u16) == word_bits as u16 =>
            {
                Self::Msb { bits }
            }
            other => other,
        }
    }

    /// Whether every bit of every sample word is a full-width value.
    #[inline]
    #[must_use]
    pub const fn is_full(self) -> bool {
        matches!(self, Self::Full)
    }

    /// Whether multiple channels share one storage word (`Bitfields`).
    #[inline]
    #[must_use]
    pub const fn is_packed_word(self) -> bool {
        matches!(self, Self::Bitfields { .. })
    }

    /// Effective per-channel code bit depth for this packing and storage `sample`.
    ///
    /// - `Full` returns `sample.bits()` (`8`, `16`, or `32`).
    /// - `Lsb` / `Msb` / `Shifted` return `bits.get()`.
    /// - `Bitfields` returns the maximum bit width across channels (`bits[0..4]`).
    #[inline]
    #[must_use]
    pub const fn code_bits(self, sample: SampleType) -> u8 {
        match self {
            Self::Full => sample.bits(),
            Self::Lsb { bits } | Self::Msb { bits } | Self::Shifted { bits, .. } => bits.get(),
            Self::Bitfields { bits, .. } => {
                let mut max_bits = bits[0];
                if bits[1] > max_bits {
                    max_bits = bits[1];
                }
                if bits[2] > max_bits {
                    max_bits = bits[2];
                }
                if bits[3] > max_bits {
                    max_bits = bits[3];
                }
                max_bits
            }
        }
    }

    /// Validate that this packing fits inside `sample`, is canonical, and matches `channels`.
    pub const fn validate(self, sample: SampleType, channels: usize) -> Result<(), LayoutError> {
        let word_bits = sample.bits();
        match self {
            Self::Full => Ok(()),
            Self::Lsb { bits } | Self::Msb { bits } => {
                if !matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::U32) {
                    return Err(LayoutError::UnsupportedBitPacking);
                }
                let max_bits = if matches!(sample, SampleType::U32) {
                    31
                } else {
                    word_bits
                };
                if bits.get() > max_bits {
                    return Err(LayoutError::InvalidBitDepth);
                }
                Ok(())
            }
            Self::Shifted { bits, shift } => {
                if !matches!(sample, SampleType::U8 | SampleType::U16 | SampleType::U32) {
                    return Err(LayoutError::UnsupportedBitPacking);
                }
                let max_bits = if matches!(sample, SampleType::U32) {
                    31
                } else {
                    word_bits
                };
                let b = bits.get();
                let s = shift.get();
                if b > max_bits || (b as u16) + (s as u16) > word_bits as u16 {
                    return Err(LayoutError::InvalidBitDepth);
                }
                // `bits + shift == word_bits` duplicates `BitPacking::Msb { bits }`; refuse non-canonical form.
                if (b as u16) + (s as u16) == word_bits as u16 {
                    return Err(LayoutError::NonCanonicalBitPacking);
                }
                Ok(())
            }
            Self::Bitfields { bits, shifts } => {
                if !matches!(sample, SampleType::U16 | SampleType::U32) {
                    return Err(LayoutError::UnsupportedBitPacking);
                }
                if channels == 0 || channels > 4 {
                    return Err(LayoutError::InvalidChannelCount);
                }
                let mut used_mask: u32 = 0;
                let mut i = 0;
                while i < channels {
                    let b = bits[i];
                    let s = shifts[i];
                    if b == 0 || (b as u16) + (s as u16) > (word_bits as u16) {
                        return Err(LayoutError::InvalidBitDepth);
                    }
                    let field_mask = if b >= 32 {
                        u32::MAX
                    } else {
                        ((1u32 << b) - 1) << s
                    };
                    if (used_mask & field_mask) != 0 {
                        return Err(LayoutError::UnsupportedBitPacking);
                    }
                    used_mask |= field_mask;
                    i += 1;
                }
                while i < 4 {
                    if bits[i] != 0 || shifts[i] != 0 {
                        return Err(LayoutError::InvalidBitDepth);
                    }
                    i += 1;
                }
                Ok(())
            }
        }
    }

    /// Extract the unsigned integer code for `component` from a `u32`-widened word.
    #[inline]
    #[must_use]
    pub const fn extract_code(self, sample: SampleType, component: usize, word: u32) -> u32 {
        match self {
            Self::Full => word,
            Self::Lsb { bits } => {
                let b = bits.get();
                let mask = if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                word & mask
            }
            Self::Msb { bits } => {
                let b = bits.get();
                let shift = sample.bits().saturating_sub(b);
                if shift >= 32 {
                    return 0;
                }
                let mask = if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                (word >> shift) & mask
            }
            Self::Shifted { bits, shift } => {
                let b = bits.get();
                let s = shift.get();
                if s >= 32 {
                    return 0;
                }
                let mask = if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                (word >> s) & mask
            }
            Self::Bitfields { bits, shifts } => {
                if component >= 4 {
                    return 0;
                }
                let b = bits[component];
                let s = shifts[component];
                if b == 0 || s >= 32 {
                    return 0;
                }
                let mask = if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                (word >> s) & mask
            }
        }
    }

    /// Pack an unsigned integer `code` into its bit position for `component`.
    #[inline]
    #[must_use]
    pub const fn pack_code(self, sample: SampleType, component: usize, code: u32) -> u32 {
        let clamped = {
            let m = self.max_code(sample, component);
            if code > m { m } else { code }
        };
        match self {
            Self::Full | Self::Lsb { .. } => clamped,
            Self::Msb { bits } => {
                let shift = sample.bits().saturating_sub(bits.get());
                if shift >= 32 { 0 } else { clamped << shift }
            }
            Self::Shifted { shift, .. } => {
                let s = shift.get();
                if s >= 32 { 0 } else { clamped << s }
            }
            Self::Bitfields { shifts, .. } => {
                if component >= 4 || shifts[component] >= 32 {
                    0
                } else {
                    clamped << shifts[component]
                }
            }
        }
    }

    /// Maximum representable unsigned code for `component` under this packing.
    #[inline]
    #[must_use]
    pub const fn max_code(self, sample: SampleType, component: usize) -> u32 {
        let b = match self {
            Self::Full => sample.bits(),
            Self::Lsb { bits } | Self::Msb { bits } | Self::Shifted { bits, .. } => bits.get(),
            Self::Bitfields { bits, .. } => {
                if component < 4 {
                    bits[component]
                } else {
                    0
                }
            }
        };
        if b == 0 {
            0
        } else if b >= 32 {
            u32::MAX
        } else {
            (1u32 << b) - 1
        }
    }
}

/// Memory order of interleaved channels within a single pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChannelOrder {
    /// Single-channel grayscale (`[Y]`).
    Gray,
    /// Two-channel grayscale + alpha (`[Y, A]`).
    GrayAlpha,
    /// Three-channel red-green-blue (`[R, G, B]`).
    Rgb,
    /// Three-channel blue-green-red (`[B, G, R]`).
    Bgr,
    /// Four-channel red-green-blue-alpha (`[R, G, B, A]`).
    Rgba,
    /// Four-channel blue-green-red-alpha (`[B, G, R, A]`).
    Bgra,
    /// Four-channel red-green-blue + unused padding (`[R, G, B, X]`).
    Rgbx,
    /// Four-channel blue-green-red + unused padding (`[B, G, R, X]`).
    Bgrx,
    /// Three-channel Oklab (`[L, a, b]`).
    Oklab,
    /// Four-channel Oklab + alpha (`[L, a, b, A]`).
    OklabA,
    /// Four-channel CMYK (`[C, M, Y, K]`, `0` = no ink).
    Cmyk,
    /// Four-channel inverted CMYK (`[C, M, Y, K]`, `max` = no ink, Adobe JPEG/JXL).
    CmykInverted,
    /// Five-channel CMYK + alpha (`[C, M, Y, K, A]`, `0` = no ink, e.g. TIFF CMYKA).
    Cmyka,
    /// Five-channel inverted CMYK + alpha (`[C, M, Y, K, A]`, `max` = no ink).
    CmykaInverted,
    /// Three-channel CIE XYZ (`[X, Y, Z]`, e.g. TIFF LogLuv).
    Xyz,
    /// Four-channel CIE XYZ + alpha (`[X, Y, Z, A]`).
    XyzA,
    /// Three-channel perceptual/cylindrical space (`Oklch`, `Lab`, `Lch`, `Jzazbz`, `HSL`, `HSV`).
    Perceptual3,
    /// Four-channel perceptual/cylindrical space + alpha.
    Perceptual4,
    /// Generic `N`-channel untagged layout (`1..=16`).
    Generic(u8),
}

impl ChannelOrder {
    /// Number of stored channels per pixel.
    #[inline]
    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::GrayAlpha => 2,
            Self::Rgb | Self::Bgr | Self::Oklab | Self::Xyz | Self::Perceptual3 => 3,
            Self::Rgba
            | Self::Bgra
            | Self::Rgbx
            | Self::Bgrx
            | Self::OklabA
            | Self::Cmyk
            | Self::CmykInverted
            | Self::XyzA
            | Self::Perceptual4 => 4,
            Self::Cmyka | Self::CmykaInverted => 5,
            Self::Generic(n) => n as usize,
        }
    }

    /// Whether this layout has a dedicated alpha channel slot (not padding).
    #[inline]
    #[must_use]
    pub const fn has_alpha_slot(self) -> bool {
        matches!(
            self,
            Self::GrayAlpha
                | Self::Rgba
                | Self::Bgra
                | Self::OklabA
                | Self::Cmyka
                | Self::CmykaInverted
                | Self::XyzA
                | Self::Perceptual4
        )
    }

    /// Whether this layout has an unused padding channel slot (`Rgbx` / `Bgrx`).
    #[inline]
    #[must_use]
    pub const fn has_padding_slot(self) -> bool {
        matches!(self, Self::Rgbx | Self::Bgrx)
    }

    /// Number of color (non-alpha, non-padding) channels in this layout.
    #[inline]
    #[must_use]
    pub const fn color_channels(self) -> u8 {
        let extra = if self.has_alpha_slot() || self.has_padding_slot() {
            1
        } else {
            0
        };
        (self.channels() as u8) - extra
    }

    /// Whether this layout stores blue before red (`Bgr`, `Bgra`, `Bgrx`).
    #[inline]
    #[must_use]
    pub const fn is_bgr(self) -> bool {
        matches!(self, Self::Bgr | Self::Bgra | Self::Bgrx)
    }

    /// Whether this layout is an RGB-family pixel arrangement.
    #[inline]
    #[must_use]
    pub const fn is_rgb_family(self) -> bool {
        matches!(
            self,
            Self::Rgb | Self::Bgr | Self::Rgba | Self::Bgra | Self::Rgbx | Self::Bgrx
        )
    }

    /// Whether this layout is grayscale (`Gray` or `GrayAlpha`).
    #[inline]
    #[must_use]
    pub const fn is_gray_family(self) -> bool {
        matches!(self, Self::Gray | Self::GrayAlpha)
    }

    /// Whether this layout is Oklab (`Oklab` or `OklabA`).
    #[inline]
    #[must_use]
    pub const fn is_oklab_family(self) -> bool {
        matches!(self, Self::Oklab | Self::OklabA)
    }

    /// Whether this layout is CIE XYZ (`Xyz` or `XyzA`).
    #[inline]
    #[must_use]
    pub const fn is_xyz_family(self) -> bool {
        matches!(self, Self::Xyz | Self::XyzA)
    }

    /// Whether this layout is CMYK (`Cmyk`, `CmykInverted`, `Cmyka`, `CmykaInverted`).
    #[inline]
    #[must_use]
    pub const fn is_cmyk_family(self) -> bool {
        matches!(
            self,
            Self::Cmyk | Self::CmykInverted | Self::Cmyka | Self::CmykaInverted
        )
    }
}

/// Complete interleaved storage description for a single plane of pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SampleLayout {
    /// Underlying numeric sample storage type.
    sample: SampleType,
    /// Interleaved channel arrangement.
    order: ChannelOrder,
    /// Bit-level packing inside each storage word.
    packing: BitPacking,
}

impl SampleLayout {
    /// The sample of this layout.
    #[inline]
    #[must_use]
    pub const fn sample(self) -> SampleType {
        self.sample
    }

    /// The order of this layout.
    #[inline]
    #[must_use]
    pub const fn order(self) -> ChannelOrder {
        self.order
    }

    /// The packing of this layout.
    #[inline]
    #[must_use]
    pub const fn packing(self) -> BitPacking {
        self.packing
    }

    /// Packed 8-bit RGB (`3 B/px`).
    pub const RGB8: Self = Self::new(SampleType::U8, ChannelOrder::Rgb);
    /// Packed 8-bit RGBA (`4 B/px`).
    pub const RGBA8: Self = Self::new(SampleType::U8, ChannelOrder::Rgba);
    /// Packed 8-bit BGR (`3 B/px`).
    pub const BGR8: Self = Self::new(SampleType::U8, ChannelOrder::Bgr);
    /// Packed 8-bit BGRA (`4 B/px`).
    pub const BGRA8: Self = Self::new(SampleType::U8, ChannelOrder::Bgra);
    /// Packed 8-bit RGBx (`4 B/px`, 4th byte padding).
    pub const RGBX8: Self = Self::new(SampleType::U8, ChannelOrder::Rgbx);
    /// Packed 8-bit BGRx (`4 B/px`, 4th byte padding).
    pub const BGRX8: Self = Self::new(SampleType::U8, ChannelOrder::Bgrx);
    /// Packed 8-bit grayscale (`1 B/px`).
    pub const GRAY8: Self = Self::new(SampleType::U8, ChannelOrder::Gray);
    /// Packed 8-bit grayscale + alpha (`2 B/px`).
    pub const GRAYA8: Self = Self::new(SampleType::U8, ChannelOrder::GrayAlpha);

    /// Packed 16-bit RGB (`6 B/px`).
    pub const RGB16: Self = Self::new(SampleType::U16, ChannelOrder::Rgb);
    /// Packed 16-bit RGBA (`8 B/px`).
    pub const RGBA16: Self = Self::new(SampleType::U16, ChannelOrder::Rgba);
    /// Packed 16-bit grayscale (`2 B/px`).
    pub const GRAY16: Self = Self::new(SampleType::U16, ChannelOrder::Gray);
    /// Packed 16-bit grayscale + alpha (`4 B/px`).
    pub const GRAYA16: Self = Self::new(SampleType::U16, ChannelOrder::GrayAlpha);

    /// Packed `f16` RGB (`6 B/px`).
    pub const RGBF16: Self = Self::new(SampleType::F16, ChannelOrder::Rgb);
    /// Packed `f16` RGBA (`8 B/px`).
    pub const RGBAF16: Self = Self::new(SampleType::F16, ChannelOrder::Rgba);
    /// Packed `f16` grayscale (`2 B/px`).
    pub const GRAYF16: Self = Self::new(SampleType::F16, ChannelOrder::Gray);
    /// Packed `f16` grayscale + alpha (`4 B/px`).
    pub const GRAYAF16: Self = Self::new(SampleType::F16, ChannelOrder::GrayAlpha);

    /// Packed `f32` RGB (`12 B/px`).
    pub const RGBF32: Self = Self::new(SampleType::F32, ChannelOrder::Rgb);
    /// Packed `f32` RGBA (`16 B/px`).
    pub const RGBAF32: Self = Self::new(SampleType::F32, ChannelOrder::Rgba);
    /// Packed `f32` grayscale (`4 B/px`).
    pub const GRAYF32: Self = Self::new(SampleType::F32, ChannelOrder::Gray);
    /// Packed `f32` grayscale + alpha (`8 B/px`).
    pub const GRAYAF32: Self = Self::new(SampleType::F32, ChannelOrder::GrayAlpha);

    /// Packed `f32` CIE XYZ (`12 B/px`).
    pub const XYZF32: Self = Self::new(SampleType::F32, ChannelOrder::Xyz);
    /// Packed `f32` CIE XYZ + alpha (`16 B/px`).
    pub const XYZAF32: Self = Self::new(SampleType::F32, ChannelOrder::XyzA);

    /// Packed `f32` Oklab (`12 B/px`).
    pub const OKLABF32: Self = Self::new(SampleType::F32, ChannelOrder::Oklab);
    /// Packed `f32` Oklab + alpha (`16 B/px`).
    pub const OKLABAF32: Self = Self::new(SampleType::F32, ChannelOrder::OklabA);

    /// Packed 8-bit CMYK (`4 B/px`, `0` = no ink).
    pub const CMYK8: Self = Self::new(SampleType::U8, ChannelOrder::Cmyk);
    /// Packed 8-bit inverted CMYK (`4 B/px`, `255` = no ink).
    pub const CMYK8_INVERTED: Self = Self::new(SampleType::U8, ChannelOrder::CmykInverted);
    /// Packed 8-bit CMYK + alpha (`5 B/px`, `0` = no ink).
    pub const CMYKA8: Self = Self::new(SampleType::U8, ChannelOrder::Cmyka);
    /// Packed 8-bit inverted CMYK + alpha (`5 B/px`, `255` = no ink).
    pub const CMYKA8_INVERTED: Self = Self::new(SampleType::U8, ChannelOrder::CmykaInverted);
    /// Packed 16-bit CMYK (`8 B/px`).
    pub const CMYK16: Self = Self::new(SampleType::U16, ChannelOrder::Cmyk);
    /// Packed `f32` CMYK (`16 B/px`).
    pub const CMYKF32: Self = Self::new(SampleType::F32, ChannelOrder::Cmyk);

    /// Packed 16-bit `RGB565` bitfield word (`2 B/px`).
    pub const RGB565: Self = Self {
        sample: SampleType::U16,
        order: ChannelOrder::Rgb,
        packing: BitPacking::RGB565,
    };

    /// Packed 32-bit `RGB10A2` bitfield word (`4 B/px`).
    pub const RGB10A2: Self = Self {
        sample: SampleType::U32,
        order: ChannelOrder::Rgba,
        packing: BitPacking::RGB10A2,
    };

    /// Construct a full-width interleaved sample layout.
    ///
    /// # Panics
    ///
    /// Panics if the order declares zero or more than 16 channels. Use
    /// [`try_new`](Self::try_new) for a dynamically supplied channel order.
    #[inline]
    #[must_use]
    pub const fn new(sample: SampleType, order: ChannelOrder) -> Self {
        match Self::try_new(sample, order) {
            Ok(layout) => layout,
            Err(_) => panic!("invalid channel count"),
        }
    }

    /// Construct a full-width layout, checking the declared channel count.
    pub const fn try_new(sample: SampleType, order: ChannelOrder) -> Result<Self, LayoutError> {
        let layout = Self {
            sample,
            order,
            packing: BitPacking::Full,
        };
        match layout.validate() {
            Ok(()) => Ok(layout),
            Err(error) => Err(error),
        }
    }

    /// Attach bit packing compatible with the sample type and channel count.
    pub const fn try_with_packing(mut self, packing: BitPacking) -> Result<Self, LayoutError> {
        self.packing = packing;
        match self.validate() {
            Ok(()) => Ok(self),
            Err(error) => Err(error),
        }
    }

    /// Number of channels per pixel.
    #[inline]
    #[must_use]
    pub const fn channels(self) -> usize {
        self.order.channels()
    }

    /// Width of the widest stored component, including alpha. For floating
    /// point this counts the whole word, including sign and exponent.
    /// Use [`Self::color_component_bits`] and [`Self::alpha_bits`] for mixed widths.
    #[must_use]
    pub const fn max_component_bits(self) -> u8 {
        self.packing.code_bits(self.sample)
    }

    /// Active bits for a zero-based color component. RGB families always
    /// use R, G, B order, even for BGR storage. Other models use channel order.
    /// Excludes alpha and padding. Returns `None` for an absent component.
    #[must_use]
    pub const fn color_component_bits(self, index: usize) -> Option<u8> {
        if index >= self.order.color_channels() as usize {
            return None;
        }
        let slot = if self.order.is_bgr() {
            2 - index
        } else {
            index
        };
        Some(self.slot_bits(slot))
    }

    /// Width of an alpha slot, even when declared opaque. X padding has no alpha.
    #[must_use]
    pub const fn alpha_bits(self) -> Option<u8> {
        if self.order.has_alpha_slot() {
            Some(self.slot_bits(self.channels() - 1))
        } else {
            None
        }
    }

    const fn slot_bits(self, slot: usize) -> u8 {
        match self.packing {
            BitPacking::Bitfields { bits, .. } => bits[slot],
            _ => self.max_component_bits(),
        }
    }

    /// Alias for [`Self::max_component_bits`]. A maximum cannot establish that
    /// every component fits a destination layout.
    #[inline]
    #[must_use]
    pub const fn effective_bits(self) -> u8 {
        self.max_component_bits()
    }

    /// Bytes occupied by one pixel in memory.
    ///
    /// For [`BitPacking::Bitfields`] (such as `RGB565`), all channels fit inside
    /// a single storage word, so this equals `self.sample.byte_size()`.
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        if self.packing.is_packed_word() {
            self.sample.byte_size()
        } else {
            self.order.channels() * self.sample.byte_size()
        }
    }

    /// Minimum byte alignment required for row starts and slice pointers.
    #[inline]
    #[must_use]
    pub const fn min_alignment(self) -> usize {
        self.sample.min_alignment()
    }

    /// Validate that channel count and bit packing are well-formed.
    pub const fn validate(self) -> Result<(), LayoutError> {
        let ch = self.order.channels();
        if ch == 0 || ch > 16 {
            return Err(LayoutError::InvalidChannelCount);
        }
        self.packing.validate(self.sample, ch)
    }

    /// Compute the row byte stride for `width` pixels under `align`.
    pub const fn aligned_stride(self, width: u32, align: RowAlign) -> Result<usize, LayoutError> {
        let bpp = self.bytes_per_pixel();
        let Some(row_bytes) = (width as usize).checked_mul(bpp) else {
            return Err(LayoutError::GeometryOverflow);
        };
        if row_bytes == 0 {
            return Ok(0);
        }
        let sample_bytes = self.sample.byte_size();
        match align {
            RowAlign::Tight => Ok(row_bytes),
            RowAlign::Cache64 => {
                let step = if sample_bytes > 64 { sample_bytes } else { 64 };
                let Some(aligned) = round_up_checked(row_bytes, step) else {
                    return Err(LayoutError::GeometryOverflow);
                };
                if aligned % 4096 == 0 {
                    match aligned.checked_add(step) {
                        Some(v) => Ok(v),
                        None => Err(LayoutError::GeometryOverflow),
                    }
                } else {
                    Ok(aligned)
                }
            }
            RowAlign::PixelCache64 => {
                let step = lcm(bpp, 64);
                let Some(aligned) = round_up_checked(row_bytes, step) else {
                    return Err(LayoutError::GeometryOverflow);
                };
                if aligned % 4096 == 0 {
                    match aligned.checked_add(step) {
                        Some(v) => Ok(v),
                        None => Err(LayoutError::GeometryOverflow),
                    }
                } else {
                    Ok(aligned)
                }
            }
            RowAlign::Samples(n) => {
                let mult = if n == 0 { 1 } else { n as usize };
                let Some(step) = mult.checked_mul(sample_bytes) else {
                    return Err(LayoutError::GeometryOverflow);
                };
                match round_up_checked(row_bytes, step) {
                    Some(v) => Ok(v),
                    None => Err(LayoutError::GeometryOverflow),
                }
            }
        }
    }
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd(a, b)) * b
    }
}

const fn round_up_checked(val: usize, step: usize) -> Option<usize> {
    if step <= 1 {
        return Some(val);
    }
    let rem = val % step;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(step - rem)
    }
}

/// Validated physical interleaved component count (`1..=4`).
///
/// Makes `0` or `> 4` components unrepresentable at compile time while keeping
/// [`PlaneFormat`] 16 bytes (zero wasted alignment padding inside [`PlaneView`](crate::PlaneView)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PlaneComponents {
    /// 1 component per element.
    #[default]
    One = 1,
    /// 2 interleaved components per element.
    Two = 2,
    /// 3 interleaved components per element.
    Three = 3,
    /// 4 interleaved components per element.
    Four = 4,
}

impl PlaneComponents {
    /// Construct from `1..=4`, returning `None` for `0` or `> 4`.
    #[inline]
    #[must_use]
    pub const fn from_u8(n: u8) -> Option<Self> {
        match n {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            3 => Some(Self::Three),
            4 => Some(Self::Four),
            _ => None,
        }
    }

    /// Numeric component count (`1`, `2`, `3`, or `4`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> u8 {
        self as u8
    }
}

/// Primary color or alpha component. Auxiliary images live in raster groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlaneRole {
    /// Luma.
    Y,
    /// Blue-difference chroma.
    Cb,
    /// Red-difference chroma.
    Cr,
    /// Interleaved blue/red chroma.
    CbCr,
    /// Interleaved red/blue chroma.
    CrCb,
    /// Red component.
    R,
    /// Green component.
    G,
    /// Blue component.
    B,
    /// Cyan ink.
    Cyan,
    /// Magenta ink.
    Magenta,
    /// Yellow ink.
    Yellow,
    /// Black/key ink.
    Key,
    /// Alpha coverage.
    Alpha,
    /// Indexed generic, spectral, spot-ink, or extra AOV channel (`0`-based).
    Generic(u16),
}
// Keep the established hash/v2 primary-role discriminants despite removal of Packed.
impl core::hash::Hash for PlaneRole {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        let id: isize = match self {
            Self::Y => 1,
            Self::Cb => 2,
            Self::Cr => 3,
            Self::CbCr => 4,
            Self::CrCb => 5,
            Self::R => 6,
            Self::G => 7,
            Self::B => 8,
            Self::Cyan => 9,
            Self::Magenta => 10,
            Self::Yellow => 11,
            Self::Key => 12,
            Self::Alpha => 13,
            Self::Generic(idx) => {
                core::hash::Hash::hash(&14isize, state);
                core::hash::Hash::hash(idx, state);
                return;
            }
        };
        core::hash::Hash::hash(&id, state);
    }
}
impl PlaneRole {
    /// Number of storage components per plane element.
    #[inline]
    pub const fn components(self) -> u8 {
        match self {
            Self::CbCr | Self::CrCb => 2,
            _ => 1,
        }
    }
    /// Whether this component carries chroma.
    #[inline]
    pub const fn is_chroma(self) -> bool {
        matches!(self, Self::Cb | Self::Cr | Self::CbCr | Self::CrCb)
    }
    /// Whether this component is planar RGB.
    #[inline]
    pub const fn is_rgb(self) -> bool {
        matches!(self, Self::R | Self::G | Self::B)
    }
    /// Whether this component belongs to YCbCr.
    #[inline]
    pub const fn is_ycbcr(self) -> bool {
        matches!(
            self,
            Self::Y | Self::Cb | Self::Cr | Self::CbCr | Self::CrCb
        )
    }
    /// Whether this component belongs to planar CMYK.
    #[inline]
    pub const fn is_cmyk(self) -> bool {
        matches!(self, Self::Cyan | Self::Magenta | Self::Yellow | Self::Key)
    }
    /// Whether this component is an indexed generic/extra plane.
    #[inline]
    pub const fn is_generic(self) -> bool {
        matches!(self, Self::Generic(_))
    }
}

/// Rectangular pixel region specified by top-left origin `(x, y)` and `(width, height)` in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PixelRect {
    /// Left edge in pixels (`0`-based).
    pub x: u32,
    /// Top edge in pixels (`0`-based).
    pub y: u32,
    /// Region width in pixels.
    pub width: u32,
    /// Region height in pixels.
    pub height: u32,
}

impl PixelRect {
    /// Construct a pixel rectangle from `(x, y, width, height)`.
    #[inline]
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Storage specification for one plane in a multi-plane image (`16 B`, zero invalid arity or zero subsampling).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[doc(alias = "PlaneSpec")]
pub struct PlaneFormat {
    /// Semantic role of this plane (carries component arity by construction).
    role: PlaneRole,
    /// Sample numeric storage type.
    sample: SampleType,
    /// Bit packing within each sample word.
    packing: BitPacking,
    /// Non-zero horizontal and vertical subsampling divisors `(hx, vy)` relative to frame dimensions.
    subsampling: (NonZeroU8, NonZeroU8),
}

impl PlaneFormat {
    /// The role of this layout.
    #[inline]
    #[must_use]
    pub const fn role(self) -> PlaneRole {
        self.role
    }

    /// The sample of this layout.
    #[inline]
    #[must_use]
    pub const fn sample(self) -> SampleType {
        self.sample
    }

    /// The packing of this layout.
    #[inline]
    #[must_use]
    pub const fn packing(self) -> BitPacking {
        self.packing
    }

    /// Full-resolution `(1, 1)` subsampling divisors (4:4:4).
    pub const SUBSAMPLING_444: (NonZeroU8, NonZeroU8) = (NZ1, NZ1);
    /// Horizontal-half `(2, 1)` subsampling divisors (4:2:2).
    pub const SUBSAMPLING_422: (NonZeroU8, NonZeroU8) = (NZ2, NZ1);
    /// Half-both-axes `(2, 2)` subsampling divisors (4:2:0).
    pub const SUBSAMPLING_420: (NonZeroU8, NonZeroU8) = (NZ2, NZ2);
    /// Vertical-half `(1, 2)` subsampling divisors (4:4:0).
    pub const SUBSAMPLING_440: (NonZeroU8, NonZeroU8) = (NZ1, NZ2);
    /// Quarter-horizontal `(4, 1)` subsampling divisors (4:1:1).
    pub const SUBSAMPLING_411: (NonZeroU8, NonZeroU8) = (NZ4, NZ1);
    /// Quarter-horizontal, half-vertical `(4, 2)` subsampling divisors (4:1:0).
    pub const SUBSAMPLING_410: (NonZeroU8, NonZeroU8) = (NZ4, NZ2);

    /// Construct a full-resolution plane specification (`subsampling = (1, 1)`, `BitPacking::Full`).
    #[inline]
    #[must_use]
    pub const fn new(role: PlaneRole, sample: SampleType) -> Self {
        Self {
            role,
            sample,
            packing: BitPacking::Full,
            subsampling: Self::SUBSAMPLING_444,
        }
    }

    /// Number of interleaved components per element (`1..=4`), derived from [`PlaneRole`].
    #[inline]
    #[must_use]
    pub const fn components(self) -> u8 {
        self.role.components()
    }

    /// Nonzero horizontal and vertical subsampling divisors.
    #[inline]
    #[must_use]
    pub const fn subsampling(self) -> (NonZeroU8, NonZeroU8) {
        self.subsampling
    }

    /// Subsampling divisors `(hx, vy)` as plain `u8` values (both guaranteed `>= 1`).
    #[inline]
    #[must_use]
    pub const fn subsampling_divisors(self) -> (u8, u8) {
        (self.subsampling.0.get(), self.subsampling.1.get())
    }

    /// Set bit packing compatible with the sample type and plane role.
    pub const fn try_with_packing(mut self, packing: BitPacking) -> Result<Self, LayoutError> {
        self.packing = packing;
        match self.validate() {
            Ok(()) => Ok(self),
            Err(error) => Err(error),
        }
    }

    /// Set non-zero subsampling divisors `(horizontal_divisor, vertical_divisor)` infallibly.
    #[inline]
    #[must_use]
    pub const fn with_subsampling_nz(
        mut self,
        horizontal_divisor: NonZeroU8,
        vertical_divisor: NonZeroU8,
    ) -> Self {
        self.subsampling = (horizontal_divisor, vertical_divisor);
        self
    }

    /// Fallibly set subsampling divisors `(horizontal_divisor, vertical_divisor)`, returning
    /// `None` if either divisor is `0`.
    #[inline]
    #[must_use]
    pub const fn try_with_subsampling(
        mut self,
        horizontal_divisor: u8,
        vertical_divisor: u8,
    ) -> Option<Self> {
        match (
            NonZeroU8::new(horizontal_divisor),
            NonZeroU8::new(vertical_divisor),
        ) {
            (Some(hx), Some(vy)) => {
                self.subsampling = (hx, vy);
                Some(self)
            }
            _ => None,
        }
    }

    /// Set subsampling divisors `(horizontal_divisor, vertical_divisor)` (panics if either is `0`;
    /// prefer [`try_with_subsampling`](Self::try_with_subsampling), [`with_subsampling_nz`](Self::with_subsampling_nz),
    /// or [`with_subsampling_420`](Self::with_subsampling_420) for infallible/fallible callers).
    ///
    /// # Panics
    ///
    /// Panics if `horizontal_divisor == 0` or `vertical_divisor == 0`.
    #[inline]
    #[must_use]
    pub const fn with_subsampling(mut self, horizontal_divisor: u8, vertical_divisor: u8) -> Self {
        let Some(hx) = NonZeroU8::new(horizontal_divisor) else {
            panic!("horizontal subsampling divisor must be non-zero");
        };
        let Some(vy) = NonZeroU8::new(vertical_divisor) else {
            panic!("vertical subsampling divisor must be non-zero");
        };
        self.subsampling = (hx, vy);
        self
    }

    /// Set 4:2:0 `(2, 2)` subsampling divisors.
    #[inline]
    #[must_use]
    pub const fn with_subsampling_420(mut self) -> Self {
        self.subsampling = Self::SUBSAMPLING_420;
        self
    }

    /// Set 4:2:2 `(2, 1)` subsampling divisors.
    #[inline]
    #[must_use]
    pub const fn with_subsampling_422(mut self) -> Self {
        self.subsampling = Self::SUBSAMPLING_422;
        self
    }

    /// Set 4:4:0 `(1, 2)` subsampling divisors.
    #[inline]
    #[must_use]
    pub const fn with_subsampling_440(mut self) -> Self {
        self.subsampling = Self::SUBSAMPLING_440;
        self
    }

    /// Set 4:1:1 `(4, 1)` subsampling divisors.
    #[inline]
    #[must_use]
    pub const fn with_subsampling_411(mut self) -> Self {
        self.subsampling = Self::SUBSAMPLING_411;
        self
    }

    /// Set 4:1:0 `(4, 2)` subsampling divisors.
    #[inline]
    #[must_use]
    pub const fn with_subsampling_410(mut self) -> Self {
        self.subsampling = Self::SUBSAMPLING_410;
        self
    }

    /// Set subsampling divisors matching a uniform [`ChromaSubsampling`](crate::ChromaSubsampling)
    /// (`Mono`, `Yuv444`, and `PerPlane` map to `(1, 1)`).
    #[inline]
    #[must_use]
    pub const fn with_chroma_subsampling(mut self, subsampling: crate::ChromaSubsampling) -> Self {
        self.subsampling = match subsampling {
            crate::ChromaSubsampling::Mono
            | crate::ChromaSubsampling::Yuv444
            | crate::ChromaSubsampling::PerPlane => Self::SUBSAMPLING_444,
            crate::ChromaSubsampling::Yuv422 => Self::SUBSAMPLING_422,
            crate::ChromaSubsampling::Yuv420 => Self::SUBSAMPLING_420,
            crate::ChromaSubsampling::Yuv440 => Self::SUBSAMPLING_440,
            crate::ChromaSubsampling::Yuv411 => Self::SUBSAMPLING_411,
            crate::ChromaSubsampling::Yuv410 => Self::SUBSAMPLING_410,
        };
        self
    }

    /// Bytes per plane element (one luma sample or one `CbCr` pair).
    #[inline]
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        if self.packing.is_packed_word() {
            self.sample.byte_size()
        } else {
            (self.components() as usize) * self.sample.byte_size()
        }
    }

    /// Compute this plane's `(width, height)` in elements for a full luma frame of `(frame_width, frame_height)`.
    #[inline]
    #[must_use]
    pub const fn plane_dimensions_for_frame(
        self,
        frame_width: u32,
        frame_height: u32,
    ) -> (u32, u32) {
        let hx = self.subsampling.0.get() as u32;
        let vy = self.subsampling.1.get() as u32;
        (frame_width.div_ceil(hx), frame_height.div_ceil(vy))
    }

    /// Compute this plane's `(width, height)` in elements for a cropped luma rectangle
    /// `crop` (`PixelRect { x, y, width, height }`) within its parent full-resolution luma frame.
    ///
    /// Preserves chroma phase at odd crop origins: a `2×2` subsampled plane for a crop
    /// `[crop.x .. crop.x + crop.width)` covers chroma columns
    /// `[crop.x / hx .. ceil((crop.x + crop.width) / hx))`.
    /// Returns `None` only if `crop.x + crop.width` or `crop.y + crop.height` overflows `u32`.
    #[inline]
    #[must_use]
    pub const fn cropped_plane_dimensions(self, crop: PixelRect) -> Option<(u32, u32)> {
        let hx = self.subsampling.0.get() as u32;
        let vy = self.subsampling.1.get() as u32;
        let Some(end_x) = crop.x.checked_add(crop.width) else {
            return None;
        };
        let Some(end_y) = crop.y.checked_add(crop.height) else {
            return None;
        };
        let pw = end_x.div_ceil(hx) - (crop.x / hx);
        let ph = end_y.div_ceil(vy) - (crop.y / vy);
        Some((pw, ph))
    }

    /// Compute the row byte stride for `plane_width` plane elements (post-subsampling) under `align`.
    pub const fn aligned_stride_for_plane_width(
        self,
        plane_width: u32,
        align: RowAlign,
    ) -> Result<usize, LayoutError> {
        let bpe = self.bytes_per_element();
        let Some(row_bytes) = (plane_width as usize).checked_mul(bpe) else {
            return Err(LayoutError::GeometryOverflow);
        };
        if row_bytes == 0 {
            return Ok(0);
        }
        let sample_bytes = self.sample.byte_size();
        match align {
            RowAlign::Tight => Ok(row_bytes),
            RowAlign::Cache64 => {
                let step = if sample_bytes > 64 { sample_bytes } else { 64 };
                let Some(aligned) = round_up_checked(row_bytes, step) else {
                    return Err(LayoutError::GeometryOverflow);
                };
                if aligned % 4096 == 0 {
                    match aligned.checked_add(step) {
                        Some(v) => Ok(v),
                        None => Err(LayoutError::GeometryOverflow),
                    }
                } else {
                    Ok(aligned)
                }
            }
            RowAlign::PixelCache64 => {
                let step = lcm(bpe, 64);
                let Some(aligned) = round_up_checked(row_bytes, step) else {
                    return Err(LayoutError::GeometryOverflow);
                };
                if aligned % 4096 == 0 {
                    match aligned.checked_add(step) {
                        Some(v) => Ok(v),
                        None => Err(LayoutError::GeometryOverflow),
                    }
                } else {
                    Ok(aligned)
                }
            }
            RowAlign::Samples(n) => {
                let mult = if n == 0 { 1 } else { n as usize };
                let Some(step) = mult.checked_mul(sample_bytes) else {
                    return Err(LayoutError::GeometryOverflow);
                };
                match round_up_checked(row_bytes, step) {
                    Some(v) => Ok(v),
                    None => Err(LayoutError::GeometryOverflow),
                }
            }
        }
    }

    /// Derive the [`SampleEncoding`](crate::SampleEncoding) for unpacked integer planes
    /// (`U8`/`U16`/`U32` with `Full`, `Lsb`, `Msb`, or `Shifted` packing), or `None` for
    /// floating-point or packed bitfield words.
    #[inline]
    #[must_use]
    pub const fn sample_encoding(self) -> Option<crate::SampleEncoding> {
        if !self.sample.is_integer() {
            return None;
        }
        let word_bits = self.sample.bits();
        let (code_bits, bit_shift) = match self.packing {
            BitPacking::Full => (word_bits, 0),
            BitPacking::Lsb { bits } => (bits.get(), 0),
            BitPacking::Msb { bits } => {
                let b = bits.get();
                if b > word_bits {
                    return None;
                }
                (b, word_bits - b)
            }
            BitPacking::Shifted { bits, shift } => (bits.get(), shift.get()),
            BitPacking::Bitfields { .. } => return None,
        };
        match crate::SampleEncoding::new(self.sample, code_bits, bit_shift) {
            Ok(enc) => Some(enc),
            Err(_) => None,
        }
    }

    /// Validate bit packing compatibility with `sample` and `components()`.
    ///
    /// Role component arity (`1..=4`) and non-zero subsampling divisors are guaranteed by type.
    pub const fn validate(self) -> Result<(), LayoutError> {
        self.packing
            .validate(self.sample, self.components() as usize)
    }
}

/// Row-start alignment policy for allocated buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RowAlign {
    /// Tightly packed rows (`stride == width * bytes_per_pixel`).
    #[default]
    Tight,
    /// 64-byte row alignment (widest SIMD vector & cache line), with a `+64 B`
    /// cache-set anti-aliasing bump whenever the rounded stride is a nonzero multiple of
    /// `4096` bytes (4 KiB, preventing L1 cache-set thrashing on vertical stencils/transposes).
    Cache64,
    /// Whole-pixel 64-byte alignment (`lcm(bytes_per_pixel, 64)`), plus one alignment step
    /// whenever the rounded stride is a nonzero multiple of `4096` bytes so whole-pixel
    /// stride consumers like `imgref` stay aligned without 4 KiB set aliasing.
    PixelCache64,
    /// Align row stride to a multiple of `N` samples (`0` treated as `1`).
    Samples(u16),
}

impl RowAlign {
    /// Convert a byte pitch (such as `wgpu`'s 256-byte alignment) into [`RowAlign::Samples`].
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: u16, sample: SampleType) -> Option<Self> {
        let sz = sample.byte_size();
        if bytes == 0 || (bytes as usize) % sz != 0 {
            None
        } else {
            Some(Self::Samples((bytes as usize / sz) as u16))
        }
    }
}

/// Row stride measured in **scalar samples** (not bytes).
///
/// Used by [`PlaneBuf::from_samples_strided`](crate::PlaneBuf::from_samples_strided),
/// [`PlaneView::from_samples_strided`](crate::PlaneView::from_samples_strided), and
/// [`PlaneViewMut::from_samples_strided`](crate::PlaneViewMut::from_samples_strided) so
/// sample-count strides can never be confused with byte strides at the call site.
///
/// For tightly packed planes (`stride == width * spec.components`), use the 4-argument
/// `from_samples` constructors instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct SampleStride(pub usize);

impl SampleStride {
    /// Construct a row stride measured in scalar samples.
    #[inline]
    #[must_use]
    pub const fn new(samples: usize) -> Self {
        Self(samples)
    }

    /// Row stride in scalar samples.
    #[inline]
    #[must_use]
    pub const fn samples(self) -> usize {
        self.0
    }
}

impl fmt::Display for SampleStride {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} samples", self.0)
    }
}

/// Downstream container contract for [`PixelBuf::new_for_interop`](crate::PixelBuf::new_for_interop).
///
/// Validates upfront that an [`PixelFormat`](crate::PixelFormat) can move into the
/// target container **without copying or silently relabeling pixels**.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InteropTarget {
    /// Tightly packed native storage (`stride == width * bytes_per_pixel`, `offset == 0`).
    #[default]
    Tight,
    /// Zero-copy `imgref::ImgVec<P>` / `ImgRef<P>` handoff.
    Imgref,
    /// Zero-copy `image::flat::FlatSamples<Vec<S>>` handoff.
    FlatSamples,
    /// Zero-copy `image::ImageBuffer<P, Vec<S>>` handoff with lossless CICP color preservation.
    ImageBuffer,
    /// Zero-copy `image::DynamicImage` handoff with lossless CICP color preservation.
    DynamicImage,
}

/// Layout validation or stride computation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// Channel count is zero or exceeds the supported maximum.
    InvalidChannelCount,
    /// Bit depth or shift exceeds the underlying sample word.
    InvalidBitDepth,
    /// Bit packing is not supported for the chosen [`SampleType`].
    UnsupportedBitPacking,
    /// Bit packing is redundant with a canonical variant (e.g. `Shifted` with `bits + shift == sample.bits()`, which must use `Msb`).
    NonCanonicalBitPacking,
    /// Plane subsampling divisor is zero or disagrees with the declared [`ChromaSubsampling`](crate::ChromaSubsampling).
    InvalidSubsampling,
    /// Stride or byte-size computation overflowed `usize`.
    GeometryOverflow,
    /// A plane component appears more than once in a [`PlanarLayout`].
    DuplicatePlaneRole(PlaneRole),
    /// A [`PlanarLayout`] mixes YCbCr and RGB planes.
    MixedColorFamilies,
    /// A required plane role is missing from a [`PlanarLayout`].
    MissingPlaneRole(PlaneRole),
    /// A supplied plane slice has the wrong number of planes for a [`PlanarLayout`].
    #[non_exhaustive]
    PlaneCountMismatch {
        /// Planes declared by the layout.
        expected: usize,
        /// Planes supplied.
        actual: usize,
    },
    /// A supplied plane's [`PlaneFormat`] differs from the layout's format at `index`.
    #[non_exhaustive]
    PlaneFormatMismatch {
        /// Plane index.
        index: usize,
    },
    /// A supplied plane's `(width, height)` in elements differs from what the layout requires.
    #[non_exhaustive]
    PlaneDimensionMismatch {
        /// Plane index.
        index: usize,
        /// Required `(width, height)` in plane elements.
        expected: (u32, u32),
        /// Supplied `(width, height)` in plane elements.
        actual: (u32, u32),
    },
    /// Requested plane index is outside a [`PlanarLayout`].
    #[non_exhaustive]
    PlaneIndexOutOfBounds {
        /// Requested index.
        index: usize,
        /// Available plane count.
        count: usize,
    },
}

impl LayoutError {
    /// Construct a [`LayoutError::PlaneCountMismatch`] variant.
    #[inline]
    #[must_use]
    pub const fn plane_count_mismatch(expected: usize, actual: usize) -> Self {
        Self::PlaneCountMismatch { expected, actual }
    }

    /// Construct a [`LayoutError::PlaneFormatMismatch`] variant.
    #[inline]
    #[must_use]
    pub const fn plane_format_mismatch(index: usize) -> Self {
        Self::PlaneFormatMismatch { index }
    }

    /// Construct a [`LayoutError::PlaneDimensionMismatch`] variant.
    #[inline]
    #[must_use]
    pub const fn plane_dimension_mismatch(
        index: usize,
        expected: (u32, u32),
        actual: (u32, u32),
    ) -> Self {
        Self::PlaneDimensionMismatch {
            index,
            expected,
            actual,
        }
    }

    /// Construct a [`LayoutError::PlaneIndexOutOfBounds`] variant.
    #[inline]
    #[must_use]
    pub const fn plane_index_out_of_bounds(index: usize, count: usize) -> Self {
        Self::PlaneIndexOutOfBounds { index, count }
    }
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChannelCount => f.write_str("invalid channel count for layout"),
            Self::InvalidBitDepth => f.write_str("bit-packing depth or shift exceeds storage word"),
            Self::UnsupportedBitPacking => {
                f.write_str("bit packing is unsupported for this sample type")
            }
            Self::NonCanonicalBitPacking => f.write_str(
                "non-canonical bit packing (use BitPacking::Msb when bits + shift == sample width)",
            ),
            Self::InvalidSubsampling => f.write_str(
                "plane subsampling divisor is zero or disagrees with chroma subsampling",
            ),
            Self::GeometryOverflow => f.write_str("row stride or byte size overflow"),
            Self::DuplicatePlaneRole(r) => write!(f, "planar layout holds {r:?} twice"),
            Self::MixedColorFamilies => f.write_str("planar layout mixes YCbCr and RGB components"),
            Self::MissingPlaneRole(r) => write!(f, "planar layout lacks {r:?}"),
            Self::PlaneCountMismatch { expected, actual } => {
                write!(f, "planar layout expects {expected} planes, got {actual}")
            }
            Self::PlaneFormatMismatch { index } => {
                write!(f, "plane {index} format differs from planar layout")
            }
            Self::PlaneDimensionMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "plane {index} is {}x{} elements, layout requires {}x{}",
                actual.0, actual.1, expected.0, expected.1
            ),
            Self::PlaneIndexOutOfBounds { index, count } => {
                write!(f, "plane index {index} out of bounds for {count} planes")
            }
        }
    }
}

impl core::error::Error for LayoutError {}

/// Internal storage for [`PlanarLayout`]: `1..=3` planes inline (`56 B` total on 64-bit),
/// `4..=255` planes behind an exact-sized `Arc<[PlaneFormat]>` (`O(1)` zero-alloc clone).
///
/// Storing `subsampling` and `siting` inside each variant packs both 1-byte fields into the
/// enum's alignment word alongside the discriminant tag so `size_of::<PlanarLayout>() == 56`
/// on 64-bit targets instead of padding out to `64 B`.
#[derive(Clone)]
enum LayoutStorage {
    One {
        subsampling: crate::ChromaSubsampling,
        siting: crate::ChromaSiting,
        planes: [PlaneFormat; 1],
    },
    Two {
        subsampling: crate::ChromaSubsampling,
        siting: crate::ChromaSiting,
        planes: [PlaneFormat; 2],
    },
    Three {
        subsampling: crate::ChromaSubsampling,
        siting: crate::ChromaSiting,
        planes: [PlaneFormat; 3],
    },
    Heap {
        subsampling: crate::ChromaSubsampling,
        siting: crate::ChromaSiting,
        planes: Arc<[PlaneFormat]>,
    },
}

/// Validated, buffer-free planar schema: `1..=255` [`PlaneFormat`] descriptors with
/// derived [`ChromaSubsampling`](crate::ChromaSubsampling) and declared
/// [`ChromaSiting`](crate::ChromaSiting).
///
/// Plane order is the order of [`planes`](Self::planes); it is not implied by roles.
/// Stores `1..=3` planes stack-inline (`56 B` on 64-bit, zero heap allocation) and spills
/// `4..=255` planes to `Arc<[PlaneFormat]>` (`O(1)` refcounted clone).
#[derive(Clone)]
pub struct PlanarLayout(LayoutStorage);

#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::size_of::<PlanarLayout>() == 56);

impl PartialEq for PlanarLayout {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.subsampling() == other.subsampling()
            && self.siting() == other.siting()
            && self.planes() == other.planes()
    }
}

impl Eq for PlanarLayout {}

impl Hash for PlanarLayout {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.planes().hash(state);
        self.subsampling().hash(state);
        self.siting().hash(state);
    }
}

impl fmt::Debug for PlanarLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanarLayout")
            .field("planes", &self.planes())
            .field("subsampling", &self.subsampling())
            .field("siting", &self.siting())
            .finish()
    }
}

impl PlanarLayout {
    /// Validate and construct a buffer-free planar layout (`1..=255` planes), deriving
    /// [`ChromaSubsampling`](crate::ChromaSubsampling) from each plane's own
    /// [`PlaneFormat::subsampling`] divisors.
    ///
    /// Rules:
    /// - `1..=255` planes, each passing [`PlaneFormat::validate`].
    /// - At least one plane must have full-resolution `(1, 1)` divisors to anchor the frame grid.
    /// - Each color/alpha/generic component appears at most once (`Cb`/`Cr` cannot overlap `CbCr`/`CrCb`).
    /// - Primary color families (YCbCr, planar RGB, planar CMYK) cannot be mixed.
    /// - Planar RGB requires `R`, `G`, `B`; planar CMYK requires `Cyan`, `Magenta`, `Yellow`, `Key`;
    ///   YCbCr requires `Y` and complete chroma (`Cb` + `Cr`, or `CbCr`/`CrCb`). Any family may carry
    ///   optional `Alpha` and `Generic(_)` planes with arbitrary per-plane subsampling divisors.
    /// - Non-uniform or non-YCbCr subsampled layouts classify as
    ///   [`ChromaSubsampling::PerPlane`](crate::ChromaSubsampling::PerPlane).
    pub fn from_planes(
        planes: &[PlaneFormat],
        siting: crate::ChromaSiting,
    ) -> Result<Self, LayoutError> {
        if planes.is_empty() || planes.len() > crate::planar::MAX_PLANES {
            return Err(LayoutError::InvalidChannelCount);
        }
        for p in planes {
            p.validate()?;
        }
        if !planes.iter().any(|p| p.subsampling_divisors() == (1, 1)) {
            return Err(LayoutError::InvalidSubsampling);
        }
        let has = |r: PlaneRole| planes.iter().any(|p| p.role() == r);
        let (mut cb, mut cr) = (false, false);
        for (i, p) in planes.iter().enumerate() {
            let role = p.role();
            if planes[..i].iter().any(|q| q.role() == role) {
                return Err(LayoutError::DuplicatePlaneRole(role));
            }
            let (holds_cb, holds_cr) = match role {
                PlaneRole::Cb => (true, false),
                PlaneRole::Cr => (false, true),
                PlaneRole::CbCr | PlaneRole::CrCb => (true, true),
                _ => (false, false),
            };
            if (holds_cb && cb) || (holds_cr && cr) {
                return Err(LayoutError::DuplicatePlaneRole(role));
            }
            cb |= holds_cb;
            cr |= holds_cr;
        }
        let rgb = planes.iter().any(|p| p.role().is_rgb());
        let ycbcr = has(PlaneRole::Y) || cb || cr;
        let cmyk = planes.iter().any(|p| p.role().is_cmyk());
        if u8::from(rgb) + u8::from(ycbcr) + u8::from(cmyk) > 1 {
            return Err(LayoutError::MixedColorFamilies);
        }
        if rgb {
            for r in [PlaneRole::R, PlaneRole::G, PlaneRole::B] {
                if !has(r) {
                    return Err(LayoutError::MissingPlaneRole(r));
                }
            }
        } else if cmyk {
            for r in [
                PlaneRole::Cyan,
                PlaneRole::Magenta,
                PlaneRole::Yellow,
                PlaneRole::Key,
            ] {
                if !has(r) {
                    return Err(LayoutError::MissingPlaneRole(r));
                }
            }
        } else if ycbcr {
            if !has(PlaneRole::Y) {
                return Err(LayoutError::MissingPlaneRole(PlaneRole::Y));
            }
            if cb != cr {
                let missing = if cb { PlaneRole::Cr } else { PlaneRole::Cb };
                return Err(LayoutError::MissingPlaneRole(missing));
            }
        }

        let all_full = planes.iter().all(|p| p.subsampling_divisors() == (1, 1));
        let subsampling = if planes.len() == 1 {
            crate::ChromaSubsampling::Mono
        } else if ycbcr && !cb {
            if all_full {
                crate::ChromaSubsampling::Mono
            } else {
                crate::ChromaSubsampling::PerPlane
            }
        } else if ycbcr && cb {
            let non_chroma_full = planes
                .iter()
                .filter(|p| !p.role().is_chroma())
                .all(|p| p.subsampling_divisors() == (1, 1));
            let mut chroma_divs: Option<(u8, u8)> = None;
            let mut chroma_uniform = true;
            for p in planes.iter().filter(|p| p.role().is_chroma()) {
                let d = p.subsampling_divisors();
                match chroma_divs {
                    None => chroma_divs = Some(d),
                    Some(prev) if prev == d => {}
                    Some(_) => {
                        chroma_uniform = false;
                        break;
                    }
                }
            }
            if non_chroma_full && chroma_uniform {
                match chroma_divs {
                    Some((1, 1)) => crate::ChromaSubsampling::Yuv444,
                    Some((2, 1)) => crate::ChromaSubsampling::Yuv422,
                    Some((2, 2)) => crate::ChromaSubsampling::Yuv420,
                    Some((1, 2)) => crate::ChromaSubsampling::Yuv440,
                    Some((4, 1)) => crate::ChromaSubsampling::Yuv411,
                    Some((4, 2)) => crate::ChromaSubsampling::Yuv410,
                    _ => crate::ChromaSubsampling::PerPlane,
                }
            } else {
                crate::ChromaSubsampling::PerPlane
            }
        } else if all_full {
            crate::ChromaSubsampling::Yuv444
        } else {
            crate::ChromaSubsampling::PerPlane
        };

        let storage = match planes {
            [p0] => LayoutStorage::One {
                subsampling,
                siting,
                planes: [*p0],
            },
            [p0, p1] => LayoutStorage::Two {
                subsampling,
                siting,
                planes: [*p0, *p1],
            },
            [p0, p1, p2] => LayoutStorage::Three {
                subsampling,
                siting,
                planes: [*p0, *p1, *p2],
            },
            many => LayoutStorage::Heap {
                subsampling,
                siting,
                planes: Arc::from(many),
            },
        };
        Ok(Self(storage))
    }

    /// Validate and construct a buffer-free planar layout (`1..=255` planes), verifying that the
    /// derived subsampling matches `subsampling`.
    ///
    /// Prefer [`from_planes`](Self::from_planes) when constructing generic or per-plane subsampled
    /// layouts without repeating a frame-wide [`ChromaSubsampling`](crate::ChromaSubsampling).
    pub fn new(
        planes: &[PlaneFormat],
        subsampling: crate::ChromaSubsampling,
        siting: crate::ChromaSiting,
    ) -> Result<Self, LayoutError> {
        let layout = Self::from_planes(planes, siting)?;
        if layout.subsampling() != subsampling {
            return Err(LayoutError::InvalidSubsampling);
        }
        Ok(layout)
    }

    /// Declared planes in storage order.
    #[inline]
    #[must_use]
    pub fn planes(&self) -> &[PlaneFormat] {
        match &self.0 {
            LayoutStorage::One { planes, .. } => planes,
            LayoutStorage::Two { planes, .. } => planes,
            LayoutStorage::Three { planes, .. } => planes,
            LayoutStorage::Heap { planes, .. } => planes,
        }
    }

    /// Number of declared planes (`1..=255`).
    #[inline]
    #[must_use]
    pub fn plane_count(&self) -> usize {
        self.planes().len()
    }

    /// Iterator over plane roles in storage order.
    #[inline]
    pub fn roles(&self) -> impl Iterator<Item = PlaneRole> + '_ {
        self.planes().iter().map(|p| p.role())
    }

    /// Derived frame-wide chroma subsampling (`Mono` without chroma; `Yuv444` for uniform
    /// full-resolution multi-plane layouts; `PerPlane` for non-uniform or non-YCbCr subsampling).
    #[inline]
    #[must_use]
    pub const fn subsampling(&self) -> crate::ChromaSubsampling {
        match &self.0 {
            LayoutStorage::One { subsampling, .. }
            | LayoutStorage::Two { subsampling, .. }
            | LayoutStorage::Three { subsampling, .. }
            | LayoutStorage::Heap { subsampling, .. } => *subsampling,
        }
    }

    /// Declared sample siting for subsampled planes.
    #[inline]
    #[must_use]
    pub const fn siting(&self) -> crate::ChromaSiting {
        match &self.0 {
            LayoutStorage::One { siting, .. }
            | LayoutStorage::Two { siting, .. }
            | LayoutStorage::Three { siting, .. }
            | LayoutStorage::Heap { siting, .. } => *siting,
        }
    }

    /// Whether any plane has subsampling divisors other than `(1, 1)`.
    #[inline]
    #[must_use]
    pub fn has_subsampled_planes(&self) -> bool {
        self.planes()
            .iter()
            .any(|p| p.subsampling_divisors() != (1, 1))
    }

    /// Whether this layout includes a separate [`PlaneRole::Alpha`] plane.
    #[inline]
    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.planes().iter().any(|p| p.role() == PlaneRole::Alpha)
    }

    /// Required `(width, height)` in plane elements for plane `index` in a `width × height` picture.
    #[inline]
    #[must_use]
    pub fn plane_dimensions(&self, index: usize, width: u32, height: u32) -> Option<(u32, u32)> {
        self.planes()
            .get(index)
            .map(|p| p.plane_dimensions_for_frame(width, height))
    }

    /// Validate that a single [`PlaneView`](crate::PlaneView) matches plane `index` of this layout
    /// for a `width × height` picture.
    pub fn validate_plane_view(
        &self,
        index: usize,
        plane: &crate::PlaneView<'_>,
        width: u32,
        height: u32,
    ) -> Result<(), LayoutError> {
        let spec = self
            .planes()
            .get(index)
            .ok_or(LayoutError::PlaneIndexOutOfBounds {
                index,
                count: self.plane_count(),
            })?;
        if plane.format() != *spec {
            return Err(LayoutError::PlaneFormatMismatch { index });
        }
        let expected = spec.plane_dimensions_for_frame(width, height);
        let actual = (plane.width(), plane.height());
        if actual != expected {
            return Err(LayoutError::PlaneDimensionMismatch {
                index,
                expected,
                actual,
            });
        }
        Ok(())
    }

    /// Validate that `planes` match every plane of this layout for a `width × height` picture.
    pub fn validate_views(
        &self,
        planes: &[crate::PlaneView<'_>],
        width: u32,
        height: u32,
    ) -> Result<(), LayoutError> {
        if planes.len() != self.plane_count() {
            return Err(LayoutError::PlaneCountMismatch {
                expected: self.plane_count(),
                actual: planes.len(),
            });
        }
        for (index, plane) in planes.iter().enumerate() {
            self.validate_plane_view(index, plane, width, height)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod planar_layout_tests {
    use super::*;
    use crate::{ChromaSiting, ChromaSubsampling, PlaneView};

    #[test]
    fn planar_layout_validates_420_nv12_rgb_and_mono() {
        let i420 = PlanarLayout::new(
            &[
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
            ],
            ChromaSubsampling::Yuv420,
            ChromaSiting::Left,
        )
        .unwrap();
        assert_eq!(i420.plane_count(), 3);
        assert!(!i420.has_alpha());
        assert_eq!(i420.plane_dimensions(0, 15, 9), Some((15, 9)));
        assert_eq!(i420.plane_dimensions(1, 15, 9), Some((8, 5)));
        assert_eq!(i420.plane_dimensions(3, 15, 9), None);

        let y_data = [0u8; 15 * 9];
        let c_data = [128u8; 8 * 5];
        let yv = PlaneView::from_samples(&y_data, 15, 9, i420.planes()[0]).unwrap();
        let cbv = PlaneView::from_samples(&c_data, 8, 5, i420.planes()[1]).unwrap();
        let crv = PlaneView::from_samples(&c_data, 8, 5, i420.planes()[2]).unwrap();
        assert_eq!(i420.validate_views(&[yv, cbv, crv], 15, 9), Ok(()));
        assert_eq!(
            i420.validate_views(&[yv, cbv], 15, 9),
            Err(LayoutError::PlaneCountMismatch {
                expected: 3,
                actual: 2
            })
        );

        let nv12 = PlanarLayout::new(
            &[
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::CbCr, SampleType::U8).with_subsampling_420(),
            ],
            ChromaSubsampling::Yuv420,
            ChromaSiting::Center,
        )
        .unwrap();
        assert_eq!(nv12.plane_count(), 2);

        let gbr = PlanarLayout::new(
            &[
                PlaneFormat::new(PlaneRole::G, SampleType::U16),
                PlaneFormat::new(PlaneRole::B, SampleType::U16),
                PlaneFormat::new(PlaneRole::R, SampleType::U16),
                PlaneFormat::new(PlaneRole::Alpha, SampleType::U16),
            ],
            ChromaSubsampling::Yuv444,
            ChromaSiting::Unknown,
        )
        .unwrap();
        assert!(gbr.has_alpha());

        let mono = PlanarLayout::new(
            &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
            ChromaSubsampling::Mono,
            ChromaSiting::Unknown,
        )
        .unwrap();
        assert_eq!(mono.plane_count(), 1);
    }

    #[test]
    fn planar_layout_rejects_inconsistencies() {
        assert_eq!(
            PlanarLayout::new(&[], ChromaSubsampling::Mono, ChromaSiting::Unknown),
            Err(LayoutError::InvalidChannelCount)
        );
        assert_eq!(
            PlanarLayout::new(
                &[
                    PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                    PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
                    PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
                ],
                ChromaSubsampling::Yuv420,
                ChromaSiting::Center,
            ),
            Err(LayoutError::InvalidSubsampling)
        );
        assert_eq!(
            PlanarLayout::new(
                &[
                    PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                    PlaneFormat::new(PlaneRole::R, SampleType::U8),
                ],
                ChromaSubsampling::Mono,
                ChromaSiting::Unknown,
            ),
            Err(LayoutError::MixedColorFamilies)
        );
        assert_eq!(
            PlanarLayout::new(
                &[
                    PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                    PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
                    PlaneFormat::new(PlaneRole::CbCr, SampleType::U8).with_subsampling_420(),
                ],
                ChromaSubsampling::Yuv420,
                ChromaSiting::Center,
            ),
            Err(LayoutError::DuplicatePlaneRole(PlaneRole::CbCr))
        );
    }

    #[test]
    fn planar_layout_compact_inline_spill_and_per_plane_subsampling() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(core::mem::size_of::<PlanarLayout>(), 56);

        // 4..=12 planes spill to Arc<[PlaneFormat]> and clone O(1).
        let spectral: alloc::vec::Vec<PlaneFormat> = (0..12u16)
            .map(|i| PlaneFormat::new(PlaneRole::Generic(i), SampleType::U16))
            .collect();
        let spilled = PlanarLayout::from_planes(&spectral, ChromaSiting::Unknown).unwrap();
        assert_eq!(spilled.plane_count(), 12);
        assert_eq!(spilled.subsampling(), ChromaSubsampling::Yuv444);
        assert!(!spilled.has_subsampled_planes());
        assert_eq!(spilled.clone(), spilled);

        // Single-channel subsampling (e.g. future XYB B-only 2x2 modeled via RGB or Generic).
        let b_sub_rgb = PlanarLayout::from_planes(
            &[
                PlaneFormat::new(PlaneRole::R, SampleType::F32),
                PlaneFormat::new(PlaneRole::G, SampleType::F32),
                PlaneFormat::new(PlaneRole::B, SampleType::F32).with_subsampling_420(),
            ],
            ChromaSiting::Center,
        )
        .unwrap();
        assert_eq!(b_sub_rgb.subsampling(), ChromaSubsampling::PerPlane);
        assert!(b_sub_rgb.has_subsampled_planes());
        assert_eq!(b_sub_rgb.plane_dimensions(0, 15, 9), Some((15, 9)));
        assert_eq!(b_sub_rgb.plane_dimensions(2, 15, 9), Some((8, 5)));

        let b_sub_gen = PlanarLayout::from_planes(
            &[
                PlaneFormat::new(PlaneRole::Generic(0), SampleType::F32),
                PlaneFormat::new(PlaneRole::Generic(1), SampleType::F32),
                PlaneFormat::new(PlaneRole::Generic(2), SampleType::F32).with_subsampling_420(),
            ],
            ChromaSiting::Center,
        )
        .unwrap();
        assert_eq!(b_sub_gen.subsampling(), ChromaSubsampling::PerPlane);

        // Asymmetric YCbCr (Cb 2x1, Cr 2x2) -> PerPlane.
        let asym_yuv = PlanarLayout::from_planes(
            &[
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_422(),
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
            ],
            ChromaSiting::Center,
        )
        .unwrap();
        assert_eq!(asym_yuv.subsampling(), ChromaSubsampling::PerPlane);
        assert!(asym_yuv.has_subsampled_planes());

        // 4:1:0 (4, 2) uniform YCbCr.
        let yuv410 = PlanarLayout::from_planes(
            &[
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_410(),
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_410(),
            ],
            ChromaSiting::Left,
        )
        .unwrap();
        assert_eq!(yuv410.subsampling(), ChromaSubsampling::Yuv410);
        assert_eq!(ChromaSubsampling::Yuv410.factors(), Some((4, 2)));
        assert_eq!(ChromaSubsampling::PerPlane.factors(), None);

        // Must have at least one full-resolution (1, 1) anchor plane.
        assert_eq!(
            PlanarLayout::from_planes(
                &[PlaneFormat::new(PlaneRole::Y, SampleType::U8).with_subsampling_420()],
                ChromaSiting::Center,
            ),
            Err(LayoutError::InvalidSubsampling)
        );
    }
}
