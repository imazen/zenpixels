use super::{
    FusedRequest, fused_predicates_rgba8_cg, is_opaque_ga8, is_opaque_ga16, is_opaque_rgba16,
    scan_opacity_and_grayscale,
};
use core::fmt;
use zenpixels::{
    AlphaMode, ChannelOrder, ColorSpace, F16Sample, FloatFacts, PixelRect, PixelView, SampleFacts,
    SampleLayout, SampleType, SignalRange,
};

/// Choose the numeric bounds to check on stored pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SampleBounds {
    /// Require finite float color samples, normalized alpha, and maximum
    /// stored alpha for a format declaring [`AlphaMode::Opaque`]. Allow finite
    /// extended RGB and gray values, and integer footroom and headroom.
    /// Untagged numeric channels retain their full storage domain.
    #[default]
    Format,
    /// Also require narrow-range integer color codes between nominal black
    /// and white and RGB, gray, or CMYK float color samples in `[0, 1]`.
    /// Other color models keep their format-level bounds.
    Nominal,
}

/// A stored sample violated a requested bound or a claimed fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SampleValidationError {
    /// Tagged color has a NaN or infinite sample in this zero-based row.
    NonFiniteColor(u32),
    /// Color is outside the requested nominal range in this zero-based row.
    ColorOutOfRange(u32),
    /// Alpha is outside its normalized range in this zero-based row.
    AlphaOutOfRange(u32),
    /// Stored alpha differs from maximum in this zero-based row.
    NonOpaqueAlpha(u32),
    /// At least one requested sample fact could not be proven.
    UnprovenFacts,
}

impl SampleValidationError {
    fn description(self) -> &'static str {
        match self {
            Self::NonFiniteColor(_) => "non-finite color",
            Self::ColorOutOfRange(_) => "color outside nominal range",
            Self::AlphaOutOfRange(_) => "alpha outside its range",
            Self::NonOpaqueAlpha(_) => "stored alpha differs from maximum",
            Self::UnprovenFacts => "could not verify the requested sample facts",
        }
    }

    fn row(self) -> Option<u32> {
        match self {
            Self::NonFiniteColor(row)
            | Self::ColorOutOfRange(row)
            | Self::AlphaOutOfRange(row)
            | Self::NonOpaqueAlpha(row) => Some(row),
            Self::UnprovenFacts => None,
        }
    }
}

impl fmt::Display for SampleValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.description())?;
        if let Some(row) = self.row() {
            write!(f, " in row {row}")?;
        }
        Ok(())
    }
}

impl core::error::Error for SampleValidationError {}

/// A nominal sample check failed at a specific pixel in the checked view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelCheckError {
    reason: SampleValidationError,
    pixel: PixelRect,
}

impl PixelCheckError {
    /// The violated numeric bound.
    #[must_use]
    pub const fn reason(self) -> SampleValidationError {
        self.reason
    }

    /// A one-pixel rectangle with zero-based coordinates relative to the checked view.
    #[must_use]
    pub const fn pixel(self) -> PixelRect {
        self.pixel
    }
}

impl fmt::Display for PixelCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at pixel ({}, {})",
            self.reason.description(),
            self.pixel.x,
            self.pixel.y
        )
    }
}

impl core::error::Error for PixelCheckError {}

#[cold]
pub(super) fn locate_error(view: &PixelView<'_>, reason: SampleValidationError) -> PixelCheckError {
    let y = reason.row().expect("numeric sample error must name a row");
    let kind = core::mem::discriminant(&reason);
    let mut x = 0;
    let mut width = view.width();
    while width > 1 {
        let half = width / 2;
        let left = view
            .crop(PixelRect::new(x, y, half, 1))
            .expect("subregion stays inside the failing row");
        // In integer layouts, opaque alpha is checked before nominal color.
        // Keep the reported failure class even if another pixel fails for a
        // different reason.
        let same_failure = validate_samples(&left, SampleBounds::Nominal)
            .is_err_and(|error| core::mem::discriminant(&error) == kind);
        if same_failure {
            width = half;
        } else {
            x += half;
            width -= half;
        }
    }
    PixelCheckError {
        reason,
        pixel: PixelRect::new(x, y, 1, 1),
    }
}

pub(super) fn validate_samples(
    view: &PixelView<'_>,
    bounds: SampleBounds,
) -> Result<(), SampleValidationError> {
    let color = view.format().color();
    let layout = view.format().layout();
    let alpha = color.alpha();
    if layout.sample().is_float() {
        let check_color = !matches!(color, ColorSpace::Untagged { .. });
        let nominal = bounds == SampleBounds::Nominal
            && matches!(
                color,
                ColorSpace::Rgb { .. }
                    | ColorSpace::RgbCustom { .. }
                    | ColorSpace::Gray { .. }
                    | ColorSpace::Cmyk { .. }
            );
        return match layout.sample() {
            SampleType::F16 => {
                validate_float::<F16Sample>(view, check_color, nominal, |v| f64::from(v.to_f32()))
            }
            SampleType::F32 => validate_float::<f32>(view, check_color, nominal, f64::from),
            SampleType::F64 => validate_float::<f64>(view, check_color, nominal, |v| v),
            _ => unreachable!("floating-point layout"),
        };
    }

    if alpha == AlphaMode::Opaque {
        verify_alpha(view, true)?;
    } else if layout.order().has_alpha_slot() && layout.sample().is_signed() {
        let alpha_offset = layout.bytes_per_pixel() - layout.sample().byte_size();
        let sign = 1u64 << (layout.sample().bits() - 1);
        for y in 0..view.height() {
            if view
                .row(y)
                .chunks_exact(layout.bytes_per_pixel())
                .any(|pixel| read_word(&pixel[alpha_offset..]) & sign != 0)
            {
                return Err(SampleValidationError::AlphaOutOfRange(y));
            }
        }
    }

    if bounds == SampleBounds::Nominal && color.range() == Some(SignalRange::Narrow) {
        validate_narrow(view)?;
    }
    Ok(())
}

fn validate_float<T: bytemuck::Pod>(
    view: &PixelView<'_>,
    check_color: bool,
    nominal: bool,
    value: impl Fn(T) -> f64,
) -> Result<(), SampleValidationError> {
    let layout = view.format().layout();
    let alpha = view.format().color().alpha();
    let has_alpha = layout.order().has_alpha_slot();
    if !check_color && !has_alpha {
        return Ok(());
    }
    let channels = layout.channels();
    let color_channels = channels - usize::from(has_alpha || layout.order().has_padding_slot());
    for y in 0..view.height() {
        let row: &[T] = bytemuck::cast_slice(view.row(y));
        if color_channels == channels {
            // A dense row can reduce in parallel. Inspect it again only to
            // distinguish non-finite input from a finite range violation.
            let valid = if nominal {
                row.iter().fold(true, |ok, &sample| {
                    ok & (0.0..=1.0).contains(&value(sample))
                })
            } else {
                row.iter()
                    .fold(true, |ok, &sample| ok & value(sample).is_finite())
            };
            if valid {
                continue;
            }
        }
        for pixel in row.chunks_exact(channels) {
            if check_color {
                for &sample in &pixel[..color_channels] {
                    let v = value(sample);
                    if !v.is_finite() {
                        return Err(SampleValidationError::NonFiniteColor(y));
                    }
                    if nominal && !(0.0..=1.0).contains(&v) {
                        return Err(SampleValidationError::ColorOutOfRange(y));
                    }
                }
            }
            if has_alpha {
                let v = value(pixel[color_channels]);
                if !(0.0..=1.0).contains(&v) {
                    return Err(SampleValidationError::AlphaOutOfRange(y));
                }
                if alpha == AlphaMode::Opaque && v != 1.0 {
                    return Err(SampleValidationError::NonOpaqueAlpha(y));
                }
            }
        }
    }
    Ok(())
}

fn validate_narrow(view: &PixelView<'_>) -> Result<(), SampleValidationError> {
    let layout = view.format().layout();
    let sample = layout.sample();
    let packing = layout.packing();
    let color_channels = layout.channels()
        - usize::from(layout.order().has_alpha_slot() || layout.order().has_padding_slot());
    let mut bounds = [(0u32, 0u32); 4];
    for (c, range) in bounds[..color_channels].iter_mut().enumerate() {
        let max = packing.max_code(sample, c);
        let bits = 32 - max.leading_zeros();
        let up = bits.saturating_sub(8);
        let down = 8u32.saturating_sub(bits);
        // Match the white constructor's clipped endpoint for sub-byte codes.
        *range = (((16 << up) >> down).min(max), (235 << up).min(max));
    }
    for y in 0..view.height() {
        for pixel in view.row(y).chunks_exact(layout.bytes_per_pixel()) {
            for (c, &(lo, hi)) in bounds[..color_channels].iter().enumerate() {
                let code = integer_code(layout, pixel, c);
                if code < u64::from(lo) || code > u64::from(hi) {
                    return Err(SampleValidationError::ColorOutOfRange(y));
                }
            }
        }
    }
    Ok(())
}

fn verify_alpha(view: &PixelView<'_>, opaque_only: bool) -> Result<(), SampleValidationError> {
    let layout = view.format().layout();
    if !layout.order().has_alpha_slot() {
        return Ok(());
    }
    let alpha_index = layout.channels() - 1;
    let sample = layout.sample();
    let packing = layout.packing();
    let want = if packing.is_full() {
        match sample {
            SampleType::F16 => u64::from(F16Sample::ONE.to_bits()),
            SampleType::F32 => u64::from(1.0f32.to_bits()),
            SampleType::F64 => 1.0f64.to_bits(),
            _ => u64::MAX >> (64 - sample.bits() + u8::from(sample.is_signed())),
        }
    } else {
        u64::from(packing.max_code(sample, alpha_index))
    };
    let signed_zero = if sample.is_float() {
        1u64 << (sample.bits() - 1)
    } else {
        0
    };
    let row_matches = |row: &[u8]| {
        if opaque_only && packing.is_full() {
            match (sample, layout.order()) {
                (SampleType::U8, ChannelOrder::Rgba | ChannelOrder::Bgra) => {
                    return fused_predicates_rgba8_cg(
                        row,
                        FusedRequest {
                            check_opaque: true,
                            check_grayscale: false,
                        },
                    )
                    .is_opaque;
                }
                (SampleType::U8, ChannelOrder::GrayAlpha) => return is_opaque_ga8(row),
                (SampleType::U16, ChannelOrder::Rgba | ChannelOrder::Bgra) => {
                    return is_opaque_rgba16(bytemuck::cast_slice(row));
                }
                (SampleType::U16, ChannelOrder::GrayAlpha) => {
                    return is_opaque_ga16(bytemuck::cast_slice(row));
                }
                _ => {}
            }
        }
        row.chunks_exact(layout.bytes_per_pixel()).all(|pixel| {
            let code = integer_code(layout, pixel, alpha_index);
            code == want || (!opaque_only && (code == 0 || code == signed_zero))
        })
    };
    for y in 0..view.height() {
        if !row_matches(view.row(y)) {
            return Err(if opaque_only {
                SampleValidationError::NonOpaqueAlpha(y)
            } else {
                SampleValidationError::UnprovenFacts
            });
        }
    }
    Ok(())
}

fn integer_code(layout: SampleLayout, pixel: &[u8], channel: usize) -> u64 {
    let packing = layout.packing();
    let sample = layout.sample();
    let size = sample.byte_size();
    let word = if packing.is_packed_word() {
        read_word(pixel)
    } else {
        read_word(&pixel[channel * size..(channel + 1) * size])
    };
    if packing.is_full() {
        word
    } else {
        u64::from(packing.extract_code(sample, channel, word as u32))
    }
}

fn read_word(bytes: &[u8]) -> u64 {
    match *bytes {
        [a] => u64::from(a),
        [a, b] => u64::from(u16::from_ne_bytes([a, b])),
        [a, b, c, d] => u64::from(u32::from_ne_bytes([a, b, c, d])),
        [a, b, c, d, e, f, g, h] => u64::from_ne_bytes([a, b, c, d, e, f, g, h]),
        _ => unreachable!("validated sample layout"),
    }
}

pub(super) fn verify_facts(
    view: &PixelView<'_>,
    expected: SampleFacts,
) -> Result<(), SampleValidationError> {
    if let Some(depth) = expected.depth
        && !depth.holds_for(view).unwrap_or(false)
    {
        return Err(SampleValidationError::UnprovenFacts);
    }
    if expected.all_opaque || expected.binary_alpha {
        verify_alpha(view, expected.all_opaque)?;
    }
    if expected.float != FloatFacts::NONE && !view.measure_float_facts().contains(expected.float) {
        return Err(SampleValidationError::UnprovenFacts);
    }
    if expected.all_grayscale && !scan_opacity_and_grayscale(view, false).1 {
        return Err(SampleValidationError::UnprovenFacts);
    }
    Ok(())
}
