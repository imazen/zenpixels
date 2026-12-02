//! Internal [`how_far::Pulse`] helpers with zero dynamic dispatch when `None` or inert.

use how_far::{ProgressExt, Pulse};
use whereat::At;

use crate::error::{ConvertError, err_at};

/// Resolve an optional pulse once before a loop.
///
/// Returns `None` for `None`, `Some(&how_far::NoPulse)`, or any pulse whose
/// `may_stop()` and `may_report()` are both permanently `false`, allowing
/// loops to hoist the check and avoid dynamic dispatch entirely.
#[inline]
pub(crate) fn live_pulse(pulse: Option<&dyn Pulse>) -> Option<&dyn Pulse> {
    pulse.and_then(ProgressExt::live)
}

/// Check cooperative cancellation if a pulse is present.
#[inline]
#[track_caller]
pub(crate) fn check_pulse(pulse: Option<&dyn Pulse>) -> Result<(), At<ConvertError>> {
    if let Some(p) = pulse {
        p.check().map_err(|r| err_at(ConvertError::from(r)))?;
    }
    Ok(())
}

/// Record `units` of completed work and check cooperative cancellation if a pulse is present.
#[inline]
#[track_caller]
pub(crate) fn step_pulse(pulse: Option<&dyn Pulse>, units: u64) -> Result<(), At<ConvertError>> {
    if let Some(p) = pulse {
        p.step(units).map_err(|r| err_at(ConvertError::from(r)))?;
    }
    Ok(())
}

/// Classify whether a located conversion error represents cooperative cancellation.
#[inline]
pub(crate) fn is_stop_at(err: &At<ConvertError>) -> bool {
    how_far::AsStopReason::as_stop_reason(err.error()).is_some()
}
