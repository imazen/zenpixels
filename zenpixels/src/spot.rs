//! Spot plates and their optional preview colors.

use crate::{AlphaMode, ColorSpace, IccColorSpace, validate_icc_structure};
use alloc::sync::Arc;

/// Appearance at full tint. A preview says nothing about ink identity, overprint
/// or how to interpolate other tints. Components are straight, without alpha.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorSample(ColorCoordinates);

/// Borrowed through [`ColorSample::coordinates`]. Coordinates and interpretation stay paired.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ColorCoordinates {
    /// CIE L*a*b* relative to D50, distinct from the D65 perceptual pixel format.
    #[non_exhaustive]
    LabD50 {
        /// L* in 0..=100, followed by a* and b*.
        lab: [f32; 3],
    },
    /// One component in a gray space.
    #[non_exhaustive]
    Gray {
        /// Gray coordinate.
        gray: f32,
        /// Gray space or gray ICC profile.
        space: ColorSpace,
    },
    /// Three coordinates in the declared order, including extended RGB and XYZ.
    #[non_exhaustive]
    Triplet {
        /// Coordinates in the declared space. No gamut clipping is applied.
        components: [f32; 3],
        /// Source interpretation, independent of the image underneath the plate.
        space: ColorSpace,
    },
    /// Four process ink coordinates. The absence of a profile leaves the device unspecified.
    #[non_exhaustive]
    Cmyk {
        /// C, M, Y, K normalized to 0..=1 in the declared polarity.
        components: [f32; 4],
        /// CMYK interpretation or CMYK ICC profile.
        space: ColorSpace,
    },
}

impl ColorSample {
    /// Preserve Lab coordinates without a white-point conversion.
    #[must_use]
    pub fn lab_d50(lab: [f32; 3]) -> Option<Self> {
        (lab.iter().all(|v| v.is_finite()) && (0.0..=100.0).contains(&lab[0]))
            .then_some(Self(ColorCoordinates::LabD50 { lab }))
    }

    /// Pair finite coordinates with an alpha-free interpretation. Reject mismatched
    /// profiles and component counts. CMYK uses fractions in 0..=1, including
    /// inverted CMYK. ICC Lab uses L* in 0..=100. Other spaces use their native
    /// coordinates. Interpretation does not imply CMS support.
    #[must_use]
    pub fn new(space: ColorSpace, components: &[f32]) -> Option<Self> {
        if space.alpha() != AlphaMode::None
            || !(1..=4).contains(&components.len())
            || !components.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let count = match &space {
            ColorSpace::Gray { .. } => 1,
            ColorSpace::Rgb { .. }
            | ColorSpace::RgbCustom { .. }
            | ColorSpace::Xyz { .. }
            | ColorSpace::Oklab { .. }
            | ColorSpace::Perceptual { .. } => 3,
            ColorSpace::Cmyk { icc, .. } => {
                if let Some(profile) = icc {
                    validate_icc_structure(profile).ok()?;
                    if IccColorSpace::from_icc(profile)? != IccColorSpace::Cmyk {
                        return None;
                    }
                }
                4
            }
            ColorSpace::Icc {
                profile,
                color_channels,
                intent,
                ..
            } => {
                ColorSpace::from_icc(profile.clone(), AlphaMode::None, *intent)
                    .ok()
                    .filter(|checked| checked == &space)?;
                if IccColorSpace::from_icc(profile)? == IccColorSpace::Lab
                    && !(0.0..=100.0).contains(&components[0])
                {
                    return None;
                }
                usize::from(*color_channels)
            }
            ColorSpace::Untagged { .. } => return None,
        };
        if components.len() != count
            || (count == 4 && components.iter().any(|v| !(0.0..=1.0).contains(v)))
        {
            return None;
        }
        match *components {
            [gray] => Some(Self(ColorCoordinates::Gray { gray, space })),
            [a, b, c] => Some(Self(ColorCoordinates::Triplet {
                components: [a, b, c],
                space,
            })),
            [c, m, y, k] => Some(Self(ColorCoordinates::Cmyk {
                components: [c, m, y, k],
                space,
            })),
            _ => None,
        }
    }

    /// Inspect the validated representation without copying or allocating.
    #[must_use]
    pub const fn coordinates(&self) -> &ColorCoordinates {
        &self.0
    }
}

/// Whether retained samples have already contributed to the returned primary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorContribution {
    /// The plate is separate.
    Separate,
    /// The plate has already been rendered into the primary. Do not apply it again.
    Applied,
}

/// Meaning of a spot coverage plane. Its index identifies it within the image.
/// Labels may repeat. Preserve document ink references and tint transforms at source.
#[derive(Clone, Debug, PartialEq)]
pub struct SpotColor(SpotInterpretation);

/// Borrowed through [`SpotColor::interpretation`]. Coordinates and interpretation stay paired.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SpotInterpretation {
    /// Original RGB parameters and solidity. Rendering requires the codec's composition
    /// context. The output profile is not evidence of the source primaries.
    #[non_exhaustive]
    CodecRgb {
        /// Original finite codec coordinates, including out-of-gamut values.
        rgb: [f32; 3],
        /// Effect at full coverage, independent of image alpha.
        solidity: f32,
        /// Rendering state of the returned primary.
        contribution: ColorContribution,
    },
    /// An ink plate, possibly without a meaningful color preview (e.g. varnish).
    #[non_exhaustive]
    Plate {
        /// True if the maximum sample denotes no ink, false if zero denotes no ink.
        inverted: bool,
        /// Optional full-tint preview, shared across views.
        alternate: Option<Arc<ColorSample>>,
        /// Rendering state of the returned primary.
        contribution: ColorContribution,
    },
}

impl SpotColor {
    /// Keep source RGB and solidity inline. Preserve the native transfer and primaries
    /// in the codec context. These numbers alone cannot establish a display color.
    /// Reject nonfinite coordinates and solidity outside 0..=1.
    #[must_use]
    pub fn source_rgb(
        rgb: [f32; 3],
        solidity: f32,
        contribution: ColorContribution,
    ) -> Option<Self> {
        (rgb.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&solidity)).then_some(Self(
            SpotInterpretation::CodecRgb {
                rgb,
                solidity,
                contribution,
            },
        ))
    }

    /// Describe an ink plate. When `inverted` is true, a maximum sample means no ink.
    #[must_use]
    pub fn plate(
        inverted: bool,
        alternate: Option<Arc<ColorSample>>,
        contribution: ColorContribution,
    ) -> Self {
        Self(SpotInterpretation::Plate {
            inverted,
            alternate,
            contribution,
        })
    }

    /// Rendering state, independent of the kind of ink.
    #[must_use]
    pub const fn contribution(&self) -> ColorContribution {
        match &self.0 {
            SpotInterpretation::CodecRgb { contribution, .. }
            | SpotInterpretation::Plate { contribution, .. } => *contribution,
        }
    }

    /// Inspect the validated representation without copying or allocating.
    #[must_use]
    pub const fn interpretation(&self) -> &SpotInterpretation {
        &self.0
    }
}
