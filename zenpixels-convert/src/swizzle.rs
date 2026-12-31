//! SIMD-accelerated in-place channel swizzling (`Rgb ↔ Bgr`, `Rgba ↔ Bgra`, `Rgbx ↔ Bgrx`)
//! via the sealed [`PixelSwizzleExt`] extension trait on [`PixelBuf`].
//!
//! Routes `U8` rows through `garb` in-place SIMD kernels via [`Accelerators`]
//! ([`Accelerators::LAYOUT`] and supersets), guaranteeing **0-bit identical** output to
//! [`Accelerators::SCALAR`] while dead-stripping SIMD when unused. Works uniformly on
//! single-slab and banded [`PixelBuf`]s with zero heap allocation on owned mutable storage,
//! preserving all [`SampleClaims`](zenpixels::SampleClaims) (`float`, `depth`, `all_opaque`,
//! `all_grayscale`, `binary_alpha`), [`ColorOrigin`](zenpixels::ColorOrigin),
//! [`HdrMetadata`](zenpixels::HdrMetadata), and [`Orientation`](zenpixels::Orientation),
//! and rolling back both pixels and claims atomically on cooperative [`Pulse`] cancellation.

use how_far::Pulse;
use whereat::At;
use zenpixels::{BufferError, ChannelOrder, PixelBuf, PixelFormat, SampleLayout};

use crate::accelerators::{self, Accelerators};
use crate::error::{ConvertError, err_at};
use crate::pulse::{check_pulse, live_pulse, step_pulse};

mod sealed {
    pub trait Sealed {}
    impl Sealed for zenpixels::PixelBuf {}
}

/// Sealed extension trait providing SIMD-accelerated in-place R/B channel swizzling on
/// [`PixelBuf`].
///
/// Supports `Rgb ↔ Bgr`, `Rgba ↔ Bgra`, and `Rgbx ↔ Bgrx` across `U8` (via `garb` SIMD under
/// [`Accelerators::LAYOUT`]), `U16`, `F16`, `F32`, and other non-packed-word sample types, on
/// both single-slab and banded buffers.
pub trait PixelSwizzleExt: sealed::Sealed {
    /// Swizzle equal-width R/B channels in place using the active [`Accelerators`] bundle.
    ///
    /// Allocates zero heap memory on owned mutable storage (copy-on-write promotes shared or
    /// immutable external storage fallibly). Updates [`SampleLayout`] and [`PixelFormat`] to
    /// `target_order` while preserving color space, bit packing, [`SampleClaims`](zenpixels::SampleClaims),
    /// [`ColorOrigin`](zenpixels::ColorOrigin), [`HdrMetadata`](zenpixels::HdrMetadata), and
    /// [`Orientation`](zenpixels::Orientation).
    #[doc(alias = "swizzle_in_place")]
    #[doc(alias = "swap_rb")]
    fn swizzle_channels_in_place(
        &mut self,
        target_order: ChannelOrder,
    ) -> Result<(), At<ConvertError>>;

    /// Swizzle equal-width R/B channels in place with optional cooperative cancellation and
    /// row progress via `pulse` (pass `None` when not needed).
    ///
    /// If cancelled mid-buffer, any already-swizzled rows and prior claims are restored so
    /// the buffer remains bit-identical to its pre-call state.
    fn swizzle_channels_in_place_with_pulse(
        &mut self,
        target_order: ChannelOrder,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>>;

    /// Swizzle equal-width R/B channels in place using an explicit [`Accelerators`] bundle
    /// and optional cooperative [`Pulse`].
    ///
    /// Prefer this over mutating process-global accelerator state inside library crates; pass
    /// [`Accelerators::LAYOUT`] for SIMD `U8` swizzling or [`Accelerators::SCALAR`] for the
    /// pure-scalar baseline.
    fn swizzle_channels_in_place_with_accelerators(
        &mut self,
        target_order: ChannelOrder,
        accel: Accelerators,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>>;
}

impl PixelSwizzleExt for PixelBuf {
    #[inline]
    fn swizzle_channels_in_place(
        &mut self,
        target_order: ChannelOrder,
    ) -> Result<(), At<ConvertError>> {
        self.swizzle_channels_in_place_with_accelerators(
            target_order,
            accelerators::resolve(None),
            None,
        )
    }

    #[inline]
    fn swizzle_channels_in_place_with_pulse(
        &mut self,
        target_order: ChannelOrder,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        self.swizzle_channels_in_place_with_accelerators(
            target_order,
            accelerators::resolve(None),
            pulse,
        )
    }

    fn swizzle_channels_in_place_with_accelerators(
        &mut self,
        target_order: ChannelOrder,
        accel: Accelerators,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        swizzle_buf_in_place(self, target_order, accel, pulse)
    }
}

/// Dead-strippable `garb` in-place U8 swizzle dispatcher referenced ONLY by
/// [`Accelerators::with_byte_layout`].
pub(crate) fn exec_garb_swizzle_in_place_u8(row: &mut [u8], bpp: usize) -> bool {
    // Packed-word byte permutations in garb assume a little-endian host.
    if cfg!(target_endian = "big") {
        return false;
    }
    match bpp {
        3 => garb::bytes::rgb_to_bgr_inplace(row).is_ok(),
        4 => garb::bytes::rgba_to_bgra_inplace(row).is_ok(),
        _ => false,
    }
}

fn swizzle_buf_in_place(
    buf: &mut PixelBuf,
    target_order: ChannelOrder,
    accel: Accelerators,
    pulse: Option<&dyn Pulse>,
) -> Result<(), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;

    let src_layout = buf.format().layout();
    let src_order = src_layout.order();
    if src_order == target_order {
        return Ok(());
    }
    if src_layout.packing().is_packed_word() {
        return Err(err_at(ConvertError::Buffer(
            BufferError::IncompatibleLayout,
        )));
    }
    if !is_rb_swizzle_pair(src_order, target_order) {
        return Err(err_at(ConvertError::Buffer(
            BufferError::IncompatibleLayout,
        )));
    }

    let new_layout = SampleLayout::new(src_layout.sample(), target_order)
        .try_with_packing(src_layout.packing())
        .map_err(|e| err_at(ConvertError::InvalidLayout(e)))?;
    let new_spec = PixelFormat::new(new_layout, buf.format().color().clone())
        .map_err(|e| err_at(ConvertError::InvalidFormat(*e.error())))?;
    let sz = src_layout.sample().byte_size();
    let bpp = new_layout.bytes_per_pixel();

    // All SampleClaims fields (`float`, `depth`, `all_opaque`, `all_grayscale`, `binary_alpha`)
    // are strictly invariant under R <-> B channel permutation.
    let saved_claims = buf.attached_claims();
    let mut done_rows = 0u32;
    let mut cancel_err: Option<At<ConvertError>> = None;
    {
        let mut view = buf
            .try_cow_view_mut()
            .map_err(|e| err_at((*e.error()).into()))?;
        'bands: for mut band in view.bands_mut() {
            for row in band.rows_mut() {
                if let Err(e) = check_pulse(pulse) {
                    cancel_err = Some(e);
                    break 'bands;
                }
                swizzle_row_in_place(row, sz, bpp, &accel);
                done_rows += 1;
                if let Err(e) = step_pulse(pulse, 1) {
                    cancel_err = Some(e);
                    break 'bands;
                }
            }
        }
        if cancel_err.is_some() {
            // R/B swap is an involution: restore already-swizzled rows atomically.
            let mut rem = done_rows;
            'rollback: for mut band in view.bands_mut() {
                for row in band.rows_mut() {
                    if rem == 0 {
                        break 'rollback;
                    }
                    swizzle_row_in_place(row, sz, bpp, &accel);
                    rem -= 1;
                }
            }
        }
    }
    if let Some(err) = cancel_err {
        buf.assume_claims(saved_claims);
        return Err(err);
    }
    buf.relabel_format_in_place(new_spec)
        .map_err(|e| err_at((*e.error()).into()))?;
    buf.assume_claims(saved_claims);
    Ok(())
}

#[inline]
const fn is_rb_swizzle_pair(src: ChannelOrder, dst: ChannelOrder) -> bool {
    matches!(
        (src, dst),
        (ChannelOrder::Rgb, ChannelOrder::Bgr)
            | (ChannelOrder::Bgr, ChannelOrder::Rgb)
            | (ChannelOrder::Rgba, ChannelOrder::Bgra)
            | (ChannelOrder::Bgra, ChannelOrder::Rgba)
            | (ChannelOrder::Rgbx, ChannelOrder::Bgrx)
            | (ChannelOrder::Bgrx, ChannelOrder::Rgbx)
    )
}

#[inline]
fn swizzle_row_in_place(row: &mut [u8], sz: usize, bpp: usize, accel: &Accelerators) {
    if sz == 1 {
        if let Some(garb_fn) = accel.swizzle_in_place_u8
            && garb_fn(row, bpp)
        {
            return;
        }
        for px in row.chunks_exact_mut(bpp) {
            px.swap(0, 2);
        }
    } else if sz == 2 {
        for px in row.chunks_exact_mut(bpp) {
            let r0 = px[0];
            let r1 = px[1];
            px[0] = px[4];
            px[1] = px[5];
            px[4] = r0;
            px[5] = r1;
        }
    } else if sz == 4 {
        for px in row.chunks_exact_mut(bpp) {
            let mut r = [0u8; 4];
            r.copy_from_slice(&px[0..4]);
            px.copy_within(8..12, 0);
            px[8..12].copy_from_slice(&r);
        }
    } else {
        let c2 = 2 * sz;
        for px in row.chunks_exact_mut(bpp) {
            let (first, rest) = px.split_at_mut(c2);
            first[..sz].swap_with_slice(&mut rest[..sz]);
        }
    }
}
