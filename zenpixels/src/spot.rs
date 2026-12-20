//! Indexed spot-channel parameters and primary composition state.

/// Whether a retained spot plane has already contributed to the returned primary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorContribution {
    /// The spot plane is separate and has not been composited into the primary.
    Separate,
    /// The spot plane has already been rendered into the primary. Do not apply it again.
    Applied,
}

/// Codec-space RGB and solidity parameters for an indexed spot coverage channel.
///
/// Its [`GroupRole::Channel`](crate::GroupRole::Channel) index identifies the plane within the
/// image. Labels may repeat. Interpret the RGB coordinates in the codec’s composition
/// context. Converting the primary to another output profile leaves these parameters
/// unchanged. Neither `rgb` nor `solidity` encodes display alpha.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotColor {
    rgb: [f32; 3],
    solidity: f32,
    contribution: ColorContribution,
}

impl SpotColor {
    /// Store finite codec-space RGB coordinates, finite solidity, and composition state without
    /// clipping or assuming a `0.0..=1.0` range.
    ///
    /// Returns `None` if any coordinate or `solidity` is `NaN` or infinite.
    #[inline]
    #[must_use]
    pub const fn codec_rgb(
        rgb: [f32; 3],
        solidity: f32,
        contribution: ColorContribution,
    ) -> Option<Self> {
        if rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite() && solidity.is_finite() {
            Some(Self {
                rgb,
                solidity,
                contribution,
            })
        } else {
            None
        }
    }

    /// Original finite codec-space RGB coordinates, unclipped.
    #[inline]
    #[must_use]
    pub const fn rgb(&self) -> [f32; 3] {
        self.rgb
    }

    /// Original finite solidity weight at full spot coverage, independent of display alpha.
    #[inline]
    #[must_use]
    pub const fn solidity(&self) -> f32 {
        self.solidity
    }

    /// Whether this spot channel has already contributed to the primary signal.
    #[inline]
    #[must_use]
    pub const fn contribution(&self) -> ColorContribution {
        self.contribution
    }

    /// Return an identical [`SpotColor`] with an updated [`ColorContribution`].
    #[inline]
    #[must_use]
    pub const fn with_contribution(self, contribution: ColorContribution) -> Self {
        Self {
            contribution,
            ..self
        }
    }
}
