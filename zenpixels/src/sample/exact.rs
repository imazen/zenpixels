//! Proven exact code-depth evidence for canonical `U8`/`U16` images.

use core::fmt;

use crate::buffer::PixelView;
use crate::color::{AlphaMode, ColorSpace, PixelFormat, SignalRange};
use crate::layout::{ChannelOrder, SampleType};

/// Proven exact code depth of the current samples of a canonical `U8`/`U16` image.
///
/// `color_bits = N` states that every current color sample `v` survives
/// re-quantization to `N`-bit codes: narrowing it to `N` bits and widening back
/// to storage depth reproduces `v` **exactly**, using the canonical rule for
/// `range`:
///
/// - **Full range:** nearest full-scale rescaling (`(q * max(M) + max(N)/2) / max(N)`).
///   Full-range grids nest **iff `base` divides `depth`** (because `2^base - 1`
///   divides `2^depth - 1`). For example, 8-bit full-range content in `U16` is
///   exact at 8 and 16 bits, **not** at 10 or 12 bits; 3-bit content in `U16`
///   does **not** embed in `U8` (`8 % 3 != 0`).
/// - **Narrow range:** power-of-two anchor scaling (`q << (M - N)`). Narrow
///   grids require at least 8 bits and nest monotonically (`depth >= base`).
/// - **Alpha:** always full scale, tracked independently in `alpha_bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExactDepth {
    storage: SampleType,
    range: SignalRange,
    color_bits: u8,
    alpha_bits: u8,
}

/// An exact-depth statement is impossible for its storage, range, or layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExactDepthError {
    /// Evidence is defined for canonical `U8` and `U16` full-packing integer storage only.
    UnsupportedStorage,
    /// Depth is zero or exceeds the storage width.
    InvalidBits,
    /// Narrow-range codes need at least eight bits.
    NarrowBelowEightBits,
    /// The evidence names a different storage type or signal range than the pixels.
    FormatMismatch,
    /// Scans cover gray, gray-alpha, RGB, BGR, RGBA, BGRA, RGBX, and BGRX layouts only.
    UnsupportedLayout,
}

impl fmt::Display for ExactDepthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::UnsupportedStorage => {
                "exact-depth evidence requires full-packing U8 or U16 storage"
            }
            Self::InvalidBits => "exact depth must be positive and fit its storage",
            Self::NarrowBelowEightBits => "narrow-range exact depth needs at least 8 bits",
            Self::FormatMismatch => "exact-depth evidence disagrees with the image spec",
            Self::UnsupportedLayout => {
                "exact-depth scans require Gray, GrayAlpha, RGB, BGR, RGBA, BGRA, RGBX, or BGRX"
            }
        })
    }
}

impl core::error::Error for ExactDepthError {}

impl ExactDepth {
    /// State that current color and alpha samples are exact at the given depths.
    ///
    /// Checked for consistency with `storage` and `range`; does not inspect pixel
    /// bytes. Use [`measure`](Self::measure) or [`holds_for`](Self::holds_for) to
    /// verify untrusted buffers.
    pub const fn new(
        storage: SampleType,
        range: SignalRange,
        color_bits: u8,
        alpha_bits: u8,
    ) -> Result<Self, ExactDepthError> {
        let storage_bits = match storage {
            SampleType::U8 => 8,
            SampleType::U16 => 16,
            _ => return Err(ExactDepthError::UnsupportedStorage),
        };
        if color_bits == 0
            || color_bits > storage_bits
            || alpha_bits == 0
            || alpha_bits > storage_bits
        {
            return Err(ExactDepthError::InvalidBits);
        }
        match range {
            SignalRange::Full => {}
            SignalRange::Narrow if color_bits >= 8 => {}
            SignalRange::Narrow => return Err(ExactDepthError::NarrowBelowEightBits),
        }
        Ok(Self {
            storage,
            range,
            color_bits,
            alpha_bits,
        })
    }

    /// Convenience for formats without an alpha channel: states that color channels are exact
    /// at `color_bits` (setting `alpha_bits` to full storage depth, matching [`measure`](Self::measure)).
    pub const fn new_opaque(
        storage: SampleType,
        range: SignalRange,
        color_bits: u8,
    ) -> Result<Self, ExactDepthError> {
        let storage_bits = match storage {
            SampleType::U8 => 8,
            SampleType::U16 => 16,
            _ => return Err(ExactDepthError::UnsupportedStorage),
        };
        Self::new(storage, range, color_bits, storage_bits)
    }

    /// Storage the statement applies to (`SampleType::U8` or `SampleType::U16`).
    #[inline]
    #[must_use]
    pub const fn storage(self) -> SampleType {
        self.storage
    }

    /// Signal range whose canonical rule defines the color grid.
    #[inline]
    #[must_use]
    pub const fn range(self) -> SignalRange {
        self.range
    }

    /// Smallest proven exact color depth (`1..=storage_bits`, or `8..=storage_bits` for narrow).
    #[inline]
    #[must_use]
    pub const fn color_bits(self) -> u8 {
        self.color_bits
    }

    /// Smallest proven exact alpha depth (`1..=storage_bits`, always full scale).
    #[inline]
    #[must_use]
    pub const fn alpha_bits(self) -> u8 {
        self.alpha_bits
    }

    /// Whether quantizing color to `bits` and widening back reproduces every sample.
    #[inline]
    #[must_use]
    pub const fn color_exact_at(self, bits: u8) -> bool {
        grid_nests(
            self.storage_bits(),
            self.color_bits,
            bits,
            matches!(self.range, SignalRange::Narrow),
        )
    }

    /// Whether quantizing alpha to `bits` and widening back reproduces every sample.
    ///
    /// Alpha is always full scale. `alpha_bits == 1` allows both transparent and
    /// opaque samples; it does not by itself prove an opaque image.
    #[inline]
    #[must_use]
    pub const fn alpha_exact_at(self, bits: u8) -> bool {
        grid_nests(self.storage_bits(), self.alpha_bits, bits, false)
    }

    /// Whether the `color_bits`-deep color codes remain recoverable at `bits` (weaker than exactness).
    #[inline]
    #[must_use]
    pub const fn color_codes_recoverable_at(self, bits: u8) -> bool {
        bits >= self.color_bits
    }

    /// Validate that this evidence is compatible with `format` without requiring a pixel buffer.
    pub const fn validate_format(self, format: &PixelFormat) -> Result<(), ExactDepthError> {
        let spec = format;
        if !spec.layout().packing().is_full() {
            return Err(ExactDepthError::UnsupportedStorage);
        }
        let Ok(roles) = Roles::of(spec) else {
            return match spec.layout().sample() {
                SampleType::U8 | SampleType::U16 => Err(ExactDepthError::UnsupportedLayout),
                _ => Err(ExactDepthError::UnsupportedStorage),
            };
        };
        if !matches!(
            (self.storage, spec.layout().sample()),
            (SampleType::U8, SampleType::U8) | (SampleType::U16, SampleType::U16)
        ) {
            return Err(ExactDepthError::FormatMismatch);
        }
        let spec_narrow = roles.narrow;
        let self_narrow = matches!(self.range, SignalRange::Narrow);
        if spec_narrow != self_narrow {
            return Err(ExactDepthError::FormatMismatch);
        }
        Ok(())
    }

    /// Measure the smallest depths whose grids hold every active sample in `view`.
    ///
    /// Color and alpha are measured separately; without real alpha, `alpha_bits`
    /// is the storage depth. Reads only active samples (never row padding or an
    /// `RGBX`/`BGRX` padding slot) and exits early once only storage depth remains.
    pub fn measure(view: &PixelView<'_>) -> Result<Self, ExactDepthError> {
        let spec = view.format();
        let roles = Roles::of(spec)?;
        let mut color = GridScan::new(roles.storage_bits, roles.narrow);
        let mut alpha = GridScan::new(roles.storage_bits, false);
        let has_alpha = roles.alpha.is_some();
        let range = if roles.narrow {
            SignalRange::Narrow
        } else {
            SignalRange::Full
        };
        let mut remaining = 64 * roles.channels;
        let complete = roles.for_each(view, |is_alpha, v| {
            let grid = if is_alpha { &mut alpha } else { &mut color };
            grid.push(v);
            remaining -= 1;
            remaining != 0 && !(color.settled() && (!has_alpha || alpha.settled()))
        });
        let depth = |color: &GridScan, alpha: &GridScan| {
            Self::new(
                spec.layout().sample(),
                range,
                color.bits(),
                if has_alpha {
                    alpha.bits()
                } else {
                    roles.storage_bits
                },
            )
        };
        let candidate = depth(&color, &alpha)?;
        // The prefix rules out every smaller grid. Proving this candidate
        // across the whole view is sufficient, even for non-nested grids.
        if complete || candidate.matches_samples(view, &roles) {
            return Ok(candidate);
        }

        // Commonly only color disproves the prefix while opaque alpha still
        // holds. Keep either independent proof before scanning more grids.
        let color_verified = color.settled()
            || (has_alpha
                && !alpha.settled()
                && Self {
                    alpha_bits: roles.storage_bits,
                    ..candidate
                }
                .matches_samples(view, &roles));
        let alpha_verified = !has_alpha
            || alpha.settled()
            || (!color.settled()
                && Self {
                    color_bits: roles.storage_bits,
                    ..candidate
                }
                .matches_samples(view, &roles));

        // Larger full-range grids can intersect without nesting. Retain all
        // prefix candidates, and check them against every sample if needed.
        roles.for_each(view, |is_alpha, v| {
            if is_alpha {
                if !alpha_verified {
                    alpha.push(v);
                }
            } else if !color_verified {
                color.push(v);
            }
            !((color_verified || color.settled()) && (alpha_verified || alpha.settled()))
        });
        depth(&color, &alpha)
    }

    /// Whether every active sample of `view` lies on this statement's color & alpha grids.
    pub fn holds_for(self, view: &PixelView<'_>) -> Result<bool, ExactDepthError> {
        let spec = view.format();
        self.validate_format(spec)?;
        let roles = Roles::of(spec)?;
        Ok(self.matches_samples(view, &roles))
    }

    fn matches_samples(self, view: &PixelView<'_>, roles: &Roles) -> bool {
        if let Some(grid) = WordGrid::new(self, roles) {
            return grid.matches(view);
        }
        let color = CodeGrid::new(roles.storage_bits, self.color_bits, roles.narrow);
        let last = if roles.alpha.is_some() {
            CodeGrid::new(roles.storage_bits, self.alpha_bits, false)
        } else if roles.padding.is_some() {
            CodeGrid::UNRESTRICTED
        } else {
            return match self.storage {
                SampleType::U8 => check_codes::<u8, 8, 1>(view, color, color),
                _ => check_codes::<u16, 16, 1>(view, color, color),
            };
        };
        match (self.storage, roles.channels) {
            (SampleType::U8, 2) => check_codes::<u8, 8, 2>(view, color, last),
            (SampleType::U8, _) => check_codes::<u8, 8, 4>(view, color, last),
            (_, 2) => check_codes::<u16, 16, 2>(view, color, last),
            _ => check_codes::<u16, 16, 4>(view, color, last),
        }
    }

    /// Intersect two `ExactDepth` claims that both describe the **same** sample set,
    /// returning the tighter proven depth (`min`) for matching storage & range.
    ///
    /// Taking `min` (rather than `gcd`) is intentionally sound under integer rounding:
    /// rounded non-divisor full-range grids can intersect outside `gcd` (for example,
    /// U16 value `64` lies on both the 10-bit and 12-bit grids, but not on the 2-bit grid).
    ///
    /// This is for merging independent evidence about the same buffer (e.g., caller policy
    /// claims plus buffer claims). To merge evidence from **disjoint** strips or regions of
    /// an image into a common containing grid, use [`ExactDepth::union_disjoint_regions`].
    #[must_use]
    pub const fn intersect_same_buffer(a: Self, b: Self) -> Option<Self> {
        if !matches!(
            (a.storage, b.storage),
            (SampleType::U8, SampleType::U8) | (SampleType::U16, SampleType::U16)
        ) {
            return None;
        }
        let a_narrow = matches!(a.range, SignalRange::Narrow);
        let b_narrow = matches!(b.range, SignalRange::Narrow);
        if a_narrow != b_narrow {
            return None;
        }
        let color_bits = if a.color_bits <= b.color_bits {
            a.color_bits
        } else {
            b.color_bits
        };
        let alpha_bits = if a.alpha_bits <= b.alpha_bits {
            a.alpha_bits
        } else {
            b.alpha_bits
        };
        Some(Self {
            storage: a.storage,
            range: a.range,
            color_bits,
            alpha_bits,
        })
    }

    /// Merge two `ExactDepth` measurements from **disjoint** strips or regions of the same
    /// image into the smallest common containing grid holding every sample from both regions.
    ///
    /// - **Narrow range:** monotonic `max(a, b)` (power-of-two anchor grids nest monotonically).
    /// - **Full range:** `lcm(a, b)` when `lcm(a, b) <= storage_bits`, otherwise `storage_bits`
    ///   (because full-range `d1`-bit and `d2`-bit grids embed in `d` iff both `d1` and `d2`
    ///   divide `d`, or `d == storage_bits`).
    ///
    /// Returns `None` if storage type or signal range disagree.
    #[must_use]
    pub const fn union_disjoint_regions(a: Self, b: Self) -> Option<Self> {
        if !matches!(
            (a.storage, b.storage),
            (SampleType::U8, SampleType::U8) | (SampleType::U16, SampleType::U16)
        ) {
            return None;
        }
        let a_narrow = matches!(a.range, SignalRange::Narrow);
        let b_narrow = matches!(b.range, SignalRange::Narrow);
        if a_narrow != b_narrow {
            return None;
        }
        let sb = a.storage_bits();
        let color_bits = if a_narrow {
            if a.color_bits >= b.color_bits {
                a.color_bits
            } else {
                b.color_bits
            }
        } else {
            full_grid_union_bits(sb, a.color_bits, b.color_bits)
        };
        let alpha_bits = full_grid_union_bits(sb, a.alpha_bits, b.alpha_bits);
        Some(Self {
            storage: a.storage,
            range: a.range,
            color_bits,
            alpha_bits,
        })
    }

    const fn storage_bits(self) -> u8 {
        match self.storage {
            SampleType::U8 => 8,
            _ => 16,
        }
    }
}

const fn gcd_u8(mut a: u8, mut b: u8) -> u8 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn full_grid_union_bits(storage_bits: u8, a: u8, b: u8) -> u8 {
    if a >= storage_bits || b >= storage_bits {
        return storage_bits;
    }
    let g = gcd_u8(a, b);
    let lcm = (a as u16 / g as u16) * (b as u16);
    if lcm <= storage_bits as u16 {
        lcm as u8
    } else {
        storage_bits
    }
}

/// Whether the full-range `src_bits` integer code grid embeds **exact** inside the
/// `dst_bits` full-range grid (`2^src_bits - 1` divides `2^dst_bits - 1`, iff `src_bits`
/// divides `dst_bits`).
///
/// Examples:
/// - `2 → 8`: `8 % 2 == 0` → `true` (`255 / 3 = 85`)
/// - `4 → 8`: `8 % 4 == 0` → `true` (`255 / 15 = 17`)
/// - `3 → 8`: `8 % 3 != 0` → `false` (code `1/7` rounds to `36/255` ≠ `1/7`)
/// - `8 → 16`: `16 % 8 == 0` → `true` (`65535 / 255 = 257`)
/// - `10 → 12`: `12 % 10 != 0` → `false`
#[inline]
#[must_use]
pub const fn full_range_grid_nests(src_bits: u8, dst_bits: u8) -> bool {
    if src_bits == 0 || dst_bits == 0 {
        return false;
    }
    dst_bits >= src_bits && dst_bits % src_bits == 0
}

/// Whether the narrow-range `src_bits` integer code grid embeds **exact** inside the
/// `dst_bits` narrow-range grid (power-of-two scaling requires `src_bits >= 8` and `dst_bits >= src_bits`).
#[inline]
#[must_use]
pub const fn narrow_range_grid_nests(src_bits: u8, dst_bits: u8) -> bool {
    src_bits >= 8 && dst_bits >= src_bits
}

/// Whether the `base`-bit grid in `storage_bits` storage is a subset of the
/// `depth`-bit grid.
const fn grid_nests(storage_bits: u8, base: u8, depth: u8, narrow: bool) -> bool {
    if depth == 0 {
        false
    } else if depth >= storage_bits {
        true
    } else if narrow {
        depth >= base
    } else {
        depth % base == 0
    }
}

/// Whether `v` lies on the full-scale `bits`-deep grid of `storage_bits` storage.
const fn on_full_grid(v: u32, storage_bits: u8, bits: u8) -> bool {
    if bits >= storage_bits {
        return true;
    }
    let max = (1u32 << bits) - 1;
    matches_scaled_grid(v, storage_bits, max, max)
}

#[inline]
const fn matches_scaled_grid(v: u32, storage_bits: u8, scale: u32, limit: u32) -> bool {
    let storage_max = (1u32 << storage_bits) - 1;
    // Rounding q * storage_max / max produces v exactly when
    // |v * max - q * storage_max| <= floor(max / 2). Bias the interval to
    // [0, max) and fold modulo storage_max (a Mersenne number).
    let scaled = v * scale + scale / 2;
    let folded = (scaled & storage_max) + (scaled >> storage_bits);
    (folded < limit) | (folded.wrapping_sub(storage_max) < limit)
}

#[derive(Clone, Copy)]
struct CodeGrid {
    scale: u32,
    limit: u32,
    zero_bits: u32,
}

impl CodeGrid {
    const UNRESTRICTED: Self = Self {
        scale: 0,
        limit: 1,
        zero_bits: 0,
    };

    fn new(storage_bits: u8, bits: u8, narrow: bool) -> Self {
        if narrow {
            Self {
                zero_bits: (1 << (storage_bits - bits)) - 1,
                ..Self::UNRESTRICTED
            }
        } else if bits == storage_bits {
            Self::UNRESTRICTED
        } else {
            let max = (1 << bits) - 1;
            Self {
                scale: max,
                limit: max,
                zero_bits: 0,
            }
        }
    }

    #[inline]
    fn matches<const BITS: u8>(self, value: u32) -> bool {
        matches_scaled_grid(value, BITS, self.scale, self.limit) & (value & self.zero_bits == 0)
    }
}

fn check_codes<T: bytemuck::Pod + Into<u32>, const BITS: u8, const CHANNELS: usize>(
    view: &PixelView<'_>,
    color: CodeGrid,
    last: CodeGrid,
) -> bool {
    if let Some(bytes) = view.as_contiguous_bytes() {
        check_code_rows::<T, BITS, CHANNELS>(bytes, color, last)
    } else {
        (0..view.height()).all(|y| check_code_rows::<T, BITS, CHANNELS>(view.row(y), color, last))
    }
}

// Share each vector loop between tight images and strided rows.
#[inline(never)]
fn check_code_rows<T: bytemuck::Pod + Into<u32>, const BITS: u8, const CHANNELS: usize>(
    rows: &[u8],
    color: CodeGrid,
    last: CodeGrid,
) -> bool {
    let codes: &[T] = bytemuck::cast_slice(rows);
    codes.chunks(128 * CHANNELS).all(|block| {
        block.chunks_exact(CHANNELS).fold(true, |ok, pixel| {
            let mut ok = ok & last.matches::<BITS>(pixel[CHANNELS - 1].into());
            for &value in &pixel[..CHANNELS - 1] {
                ok &= color.matches::<BITS>(value.into());
            }
            ok
        })
    })
}

struct Roles {
    storage_bits: u8,
    narrow: bool,
    channels: usize,
    alpha: Option<usize>,
    padding: Option<usize>,
}

/// A whole-word test for periodically replicated full-range codes and
/// bit-aligned narrow-range codes. The masks ignore padding and the bits
/// shifted across lane boundaries.
struct WordGrid {
    color_shift: u8,
    alpha_shift: u8,
    color_mask: u64,
    alpha_mask: u64,
    narrow_mask: u64,
}

impl WordGrid {
    fn new(depth: ExactDepth, roles: &Roles) -> Option<Self> {
        let bits = roles.storage_bits;
        if (!roles.narrow && bits % depth.color_bits != 0)
            || (roles.alpha.is_some() && bits % depth.alpha_bits != 0)
        {
            return None;
        }
        let mut grid = Self {
            color_shift: depth.color_bits,
            alpha_shift: depth.alpha_bits,
            color_mask: 0,
            alpha_mask: 0,
            narrow_mask: 0,
        };
        let lanes = 64 / bits;
        // A three-channel layout uses the same rule for all its lanes.
        let channels = if roles.alpha.is_some() || roles.padding.is_some() {
            roles.channels
        } else {
            1
        };
        let color_mask = (1u64 << (bits - depth.color_bits)) - 1;
        let alpha_mask = (1u64 << (bits - depth.alpha_bits)) - 1;
        for lane in 0..lanes {
            let index = if cfg!(target_endian = "little") {
                lane
            } else {
                lanes - 1 - lane
            } as usize;
            let channel = Some(index % channels);
            let shift = lane * bits;
            if channel == roles.alpha {
                grid.alpha_mask |= alpha_mask << shift;
            } else if channel != roles.padding {
                if roles.narrow {
                    grid.narrow_mask |= color_mask << shift;
                } else {
                    grid.color_mask |= color_mask << shift;
                }
            }
        }
        Some(grid)
    }

    #[inline]
    fn mismatch(&self, word: u64) -> u64 {
        ((word ^ (word >> self.color_shift)) & self.color_mask)
            | ((word ^ (word >> self.alpha_shift)) & self.alpha_mask)
            | (word & self.narrow_mask)
    }

    fn matches(&self, view: &PixelView<'_>) -> bool {
        if (self.color_mask | self.alpha_mask | self.narrow_mask) == 0 {
            return true;
        }
        let matches_rows = |rows: &[u8]| {
            // Reduce whole words in bounded blocks so LLVM can vectorize the
            // inner loop and a failed claim still exits early.
            rows.chunks(512).all(|block| {
                let mut words = block.chunks_exact(8);
                let mismatch = words.by_ref().fold(0, |bad, bytes| {
                    bad | self.mismatch(u64::from_ne_bytes(bytes.try_into().unwrap()))
                });
                let tail = words.remainder();
                if mismatch != 0 || tail.is_empty() {
                    return mismatch == 0;
                }
                let mut last = [0; 8];
                last[..tail.len()].copy_from_slice(tail);
                self.mismatch(u64::from_ne_bytes(last)) == 0
            })
        };
        if let Some(bytes) = view.as_contiguous_bytes() {
            matches_rows(bytes)
        } else {
            (0..view.height()).all(|y| matches_rows(view.row(y)))
        }
    }
}

impl Roles {
    const fn of(spec: &PixelFormat) -> Result<Self, ExactDepthError> {
        if !spec.layout().packing().is_full() {
            return Err(ExactDepthError::UnsupportedStorage);
        }
        let storage_bits = match spec.layout().sample() {
            SampleType::U8 => 8,
            SampleType::U16 => 16,
            _ => return Err(ExactDepthError::UnsupportedStorage),
        };
        let channels = spec.layout().order().channels();
        let (alpha, padding) = match spec.layout().order() {
            ChannelOrder::Gray | ChannelOrder::Rgb | ChannelOrder::Bgr => (None, None),
            ChannelOrder::GrayAlpha | ChannelOrder::Rgba | ChannelOrder::Bgra => {
                if matches!(
                    spec.color().alpha(),
                    AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque
                ) {
                    (Some(channels - 1), None)
                } else {
                    (None, Some(channels - 1))
                }
            }
            ChannelOrder::Rgbx | ChannelOrder::Bgrx => (None, Some(channels - 1)),
            _ => return Err(ExactDepthError::UnsupportedLayout),
        };
        let narrow = match spec.color() {
            ColorSpace::Rgb { range, .. }
            | ColorSpace::RgbCustom { range, .. }
            | ColorSpace::Gray { range, .. } => {
                matches!(range, SignalRange::Narrow)
            }
            ColorSpace::Icc { .. } => false,
            _ => return Err(ExactDepthError::UnsupportedLayout),
        };
        Ok(Self {
            storage_bits,
            narrow,
            channels,
            alpha,
            padding,
        })
    }

    fn for_each(&self, view: &PixelView<'_>, mut visit: impl FnMut(bool, u32) -> bool) -> bool {
        let samples = view.width() as usize * self.channels;
        for y in 0..view.height() {
            let row = view.row(y);
            for i in 0..samples {
                let channel = i % self.channels;
                if Some(channel) == self.padding {
                    continue;
                }
                let v = if self.storage_bits == 8 {
                    u32::from(row[i])
                } else {
                    u32::from(u16::from_ne_bytes([row[2 * i], row[2 * i + 1]]))
                };
                if !visit(Some(channel) == self.alpha, v) {
                    return false;
                }
            }
        }
        true
    }
}

struct GridScan {
    storage_bits: u8,
    narrow: bool,
    candidates: u32,
    or: u32,
}

impl GridScan {
    fn new(storage_bits: u8, narrow: bool) -> Self {
        Self {
            storage_bits,
            narrow,
            candidates: (1u32 << (storage_bits - 1)) - 1,
            or: 0,
        }
    }

    fn push(&mut self, v: u32) {
        if self.narrow {
            self.or |= v;
            return;
        }
        // Both endpoints belong to every full-range grid.
        if v == 0 || v == (1 << self.storage_bits) - 1 {
            return;
        }
        let mut remaining = self.candidates;
        while remaining != 0 {
            let d = remaining.trailing_zeros() as u8 + 1;
            remaining &= remaining - 1;
            if !on_full_grid(v, self.storage_bits, d) {
                self.candidates &= !(1u32 << (d - 1));
            }
        }
    }

    fn settled(&self) -> bool {
        if self.narrow {
            self.or & 1 != 0
        } else {
            self.candidates == 0
        }
    }

    fn bits(&self) -> u8 {
        if self.narrow {
            let zeros = if self.or == 0 {
                16
            } else {
                self.or.trailing_zeros() as u8
            };
            self.storage_bits
                .saturating_sub(zeros)
                .clamp(8, self.storage_bits)
        } else if self.candidates == 0 {
            self.storage_bits
        } else {
            self.candidates.trailing_zeros() as u8 + 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ExactDepth, Roles, SampleType, SignalRange, WordGrid, on_full_grid};

    #[test]
    fn full_grid_membership_matches_the_integer_round_trip() {
        for storage_bits in [8, 16] {
            let max = (1u32 << storage_bits) - 1;
            for bits in 1..=storage_bits {
                let grid = (1u32 << bits) - 1;
                let storage = if storage_bits == 8 {
                    SampleType::U8
                } else {
                    SampleType::U16
                };
                let roles = Roles {
                    storage_bits,
                    narrow: false,
                    channels: 1,
                    alpha: None,
                    padding: None,
                };
                let depth = ExactDepth::new_opaque(storage, SignalRange::Full, bits).unwrap();
                let word_grid = WordGrid::new(depth, &roles);
                for value in 0..=max {
                    let narrowed = (value * grid + max / 2) / max;
                    let widened = (narrowed * max + grid / 2) / grid;
                    assert_eq!(on_full_grid(value, storage_bits, bits), widened == value);
                    if let Some(ref word_grid) = word_grid {
                        let repeated = u64::from(value) * (u64::MAX / u64::from(max));
                        assert_eq!(word_grid.mismatch(repeated) == 0, widened == value);
                    }
                }
            }
        }
    }
}
