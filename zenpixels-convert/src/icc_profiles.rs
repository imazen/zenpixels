//! Embedded CC0-licensed ICC profiles for common wide-gamut color spaces.
//!
//! The four compact constants are from [Compact-ICC-Profiles](https://github.com/saucecontrol/Compact-ICC-Profiles)
//! by Clinton Ingram, released under the [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
//! public domain dedication. They are embedded at compile time via `include_bytes!()`.
//! The full `icc-db` CICP database is generated separately; it is not this
//! collection of compact constants.
//!
//! # Available profiles
//!
//! | Constant | Color space | Format | Size | TRC form |
//! |----------|-------------|--------|------|----------|
//! | [`DISPLAY_P3_V4`] | Display P3 | ICC v4 | 480 bytes | paraType-3 sRGB |
//! | [`DISPLAY_P3_V2`] | Display P3 | ICC v2 | 736 bytes | 182-point sampled sRGB |
//! | [`ADOBE_RGB`] | Adobe RGB (1998) | ICC v2 | 374 bytes | **curv count=1** (pure gamma) |
//! | `REC2020_V4` | Rec. 2020 | ICC v4 | 480 bytes | paraType-3 BT.709 |
//!
//! # Notes on choices
//!
//! ## Adobe RGB — pure gamma, not paraType-3
//!
//! We deliberately bundle the saucecontrol **v2** variant (`curv count=1`,
//! gamma 2.19921875, no linear toe) rather than their **v4** variant
//! (`paraType funcType=3` with linear toe). Rationale: surveying the in-the-wild
//! corpus, ~85% of Adobe RGB ICC profiles encode the TRC as pure gamma
//! (Adobe CS4 distribution, Windows `ClayRGB1998` / `AdobeRGB1998`, macOS
//! `AdobeRGB1998`, Linux `AdobeRGB1998`/`compatibleWithAdobeRGB1998`, Nikon,
//! and per-camera profiles). The Adobe RGB 1998 encoding spec (§4.3.4.2)
//! itself defines pure gamma with no toe. Bundling the pure-gamma form
//! matches both the spec and the majority of the ecosystem, and means the
//! embedded profile round-trips byte-exact against moxcms's `new_adobe_rgb()`
//! canonical reference.
//!
//! ## ProPhoto — not bundled
//!
//! Unlike Adobe RGB, real-world ProPhoto / ROMM ICC profiles are fragmented:
//! ~50% pure gamma 1.8, ~30% `paraType funcType=3` with the ISO 22028-2 toe
//! (`c=1/16, d=1/32`), some with a non-standard Apple `d=1/512`, one
//! `ProPhotoLin.icm` with a linear TRC despite the name, and two ISO 22028-2
//! v4 profiles that are mAB/mBA LUTs (no rTRC at all). Picking any single
//! "canonical" ProPhoto profile to embed would misrepresent the other
//! variants. Instead we leave ProPhoto un-accelerated: callers handing us a
//! ProPhoto ICC profile fall through to full CMS so the exact encoded curve
//! is honored.
//!
//! ## Display P3 / Rec. 2020 — compact constants, not what synthesis emits
//!
//! The DisplayP3Compat and Rec2020Compat profiles use saucecontrol's
//! compatibility rebalancing: the adapted red primary's negative Z is set to
//! zero, with other colorants and `chad` adjusted to compensate. This changes
//! the represented colorimetry, and these constants carry no `cicp` tag.
//! ICC.1:2022 permits negative PCSXYZ in signed `s15Fixed16Number` `XYZType`
//! colorant tags (and float32 `multiProcessElementsType`); retaining such a
//! value is spec-conformant. Older ICC wording and reader behavior motivated the
//! separate compatibility variants. See the linked correctness overview below.
//! Some readers identify a gamut by colorant tags within a tolerance:
//! our libultrahdr colorant-matching regression (0.001 tolerance) rejects
//! `DISPLAY_P3_V4` as an exact P3 match. P3 synthesis uses separately qualified
//! compact P3/sRGB and P3/BT.709 exports in both default and no-db builds.
//! Other database-supported pairs use the generated CICP-tagged bundle.
//! Compatibility constants remain available for callers selecting them explicitly.
//!
//! Profile format, colorimetry, precision and reader compatibility are separate
//! checks: <https://github.com/imazen/zenpixels/blob/review/first-class-lcms-20261108/docs/color-correctness-and-compatibility.md>.
//!
//! # Precision warnings
//!
//! Rec. 2020 has a very wide gamut. Using 8-bit precision with Rec. 2020
//! will cause visible banding in gradients. Use 16-bit or f32 precision.

use alloc::borrow::Cow;

use zenpixels::{Cicp, Primaries, Transfer};

#[cfg(feature = "icc-db")]
mod cicp_bundle;
#[cfg(feature = "icc-db")]
#[rustfmt::skip]
mod cicp_bundle_index;
#[cfg(test)]
mod canonical;
#[cfg(all(test, feature = "icc-db"))]
mod colourimetry_tests;
#[cfg(all(test, feature = "cms-moxcms", feature = "cms-lcms"))]
mod synthesis;

// ---------------------------------------------------------------------------
// Embedded ICC profiles (CC0 license from Compact-ICC-Profiles)
// https://github.com/saucecontrol/Compact-ICC-Profiles
// ---------------------------------------------------------------------------

/// Display P3 Compatible ICC profile, v4 format (480 bytes).
///
/// This compatibility variant adjusts the colorants to avoid negative red Z.
/// For CICP synthesis, prefer [`SynthesizedIcc::for_cicp`], which uses the
/// generated database when `icc-db` is enabled.
///
/// Source: <https://github.com/saucecontrol/Compact-ICC-Profiles> (CC0)
pub const DISPLAY_P3_V4: &[u8] = include_bytes!("profiles/DisplayP3Compat-v4.icc");

// Small qualified exports: exact bytes of the canonical H.273 synthesis recipe.
// Historical constants remain unchanged for explicit compatibility/recognition.
const P3_EXPORT_SRGB: &[u8] = include!("icc_profiles/p3_export_13.inc");
const P3_EXPORT_BT709: &[u8] = include!("icc_profiles/p3_export_1.inc");
const SRGB_EXPORT: &[u8] = include!("icc_profiles/srgb_export_13.inc");
const SRGB_GRAY_EXPORT: &[u8] = include!("icc_profiles/srgb_gray_export_13.inc");

/// Display P3 Compatible ICC profile, v2 format (736 bytes).
///
/// Use this for compatibility with older software that doesn't support ICC v4.
/// The "magic" variant stores an optimized 182-point sampled curve.
///
/// Source: <https://github.com/saucecontrol/Compact-ICC-Profiles> (CC0)
pub const DISPLAY_P3_V2: &[u8] = include_bytes!("profiles/DisplayP3Compat-v2-magic.icc");

/// Adobe RGB (1998) Compatible ICC profile, v2 format (374 bytes, **pure gamma**).
///
/// Encodes the rTRC/gTRC/bTRC as `curv count=1` with gamma 2.19921875 (= 563/256),
/// matching the Adobe RGB 1998 spec and ~85% of real-world Adobe RGB ICC
/// profiles. See the module-level docs for the rationale on picking pure gamma
/// over the paraType-3 toe form.
///
/// Source: <https://github.com/saucecontrol/Compact-ICC-Profiles> (CC0)
pub const ADOBE_RGB: &[u8] = include_bytes!("profiles/AdobeCompat-v2.icc");

/// Rec. 2020 Compatible ICC profile, v4 format (480 bytes).
///
/// Rec. 2020 has a very wide gamut (~75% of visible colors).
/// **Use 16-bit or f32 precision** to avoid banding.
///
/// Source: <https://github.com/saucecontrol/Compact-ICC-Profiles> (CC0)
pub(crate) const REC2020_V4: &[u8] = include_bytes!("profiles/Rec2020Compat-v4.icc");

// ProPhoto / ROMM RGB is intentionally not bundled — see the module-level
// "ProPhoto — not bundled" note for the fragmentation analysis.

/// Get a bundled `&'static` ICC profile whose tone curve is exactly the
/// requested transfer function on exactly the requested primaries.
///
/// This accessor matches against the TRC encoded in each bundled profile, so `(Bt2020,
/// Bt709)` gets the Rec. 2020 profile while `(Bt2020, Srgb)` and `(Bt2020,
/// Pq)` get `None`. sRGB and BT.709 are different curves (at linear 0.18 they
/// encode 0.461 and 0.409, 13 code values apart at 8 bits), so neither stands
/// in for the other.
///
/// # Currently bundled combinations
///
/// | Primaries | Transfer | Returned profile |
/// |-----------|----------|------------------|
/// | [`Primaries::Bt709`] | [`Transfer::Srgb`] | `None` — sRGB is the assumed default (use [`SynthesizedIcc::for_cicp_explicit`] to embed an sRGB profile) |
/// | [`Primaries::DisplayP3`] | [`Transfer::Srgb`] or [`Transfer::Bt709`] | compact generated export |
/// | [`Primaries::Bt2020`] | [`Transfer::Bt709`] | `REC2020_V4` |
/// | [`Primaries::AdobeRgb`] | [`Transfer::AdobeRgb`] | [`ADOBE_RGB`] |
///
/// # Not bundled (returns `None`)
///
/// - HDR transfers ([`Transfer::Pq`], [`Transfer::Hlg`])
///   on any primaries. Ultra HDR / HDR10 / HLG broadcast workflows that need
///   a PQ- or HLG-tagged profile should either generate one via a CMS crate
///   (e.g., `moxcms::ColorProfile::new_bt2020_pq().encode()`) or signal color
///   via CICP instead of ICC.
/// - [`Transfer::Linear`] on any primaries. Linear-light
///   working spaces are typically expressed with CICP transfer code 8
///   rather than an ICC profile.
/// - Adobe RGB with any transfer other than [`Transfer::AdobeRgb`] (`563/256`).
/// - Display P3 with any transfer other than `Srgb` or `Bt709`, and BT.2020 with any
///   transfer other than `Bt709`.
///
/// [`SynthesizedIcc::for_cicp`] serves every assigned pair (these included)
/// from the `icc-db` blob; this table is its fallback without that feature.
#[inline]
pub const fn bundled_icc_profile(
    primaries: Primaries,
    transfer: Transfer,
) -> Option<&'static [u8]> {
    match (primaries, transfer) {
        (Primaries::DisplayP3, Transfer::Srgb) => Some(P3_EXPORT_SRGB),
        (Primaries::DisplayP3, Transfer::Bt709) => Some(P3_EXPORT_BT709),
        (Primaries::Bt2020, Transfer::Bt709) => Some(REC2020_V4),
        (Primaries::AdobeRgb, Transfer::AdobeRgb) => Some(ADOBE_RGB),
        _ => None,
    }
}

/// Whether `p` is an assigned H.273 colour-primaries code in the CICP export grid.
#[inline]
const fn is_assigned_primaries(p: u8) -> bool {
    matches!(p, 1 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 22)
}

/// Whether `t` is an assigned H.273 transfer-characteristics code in the CICP export grid.
#[inline]
const fn is_assigned_transfer(t: u8) -> bool {
    matches!(
        t,
        1 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18
    )
}

/// Outcome of [`SynthesizedIcc::for_cicp`] — what ICC profile (if any) to embed for a
/// CICP color description, and *why* there are no bytes when there aren't.
///
/// The point is to make lowering an `IccDisposition::SynthesizeFrom` explicit:
/// an implementer can tell apart "got bytes", "no profile needed", "we'd need a
/// CMS for this one", and "even the CMS couldn't" — instead of an ambiguous
/// `Option` that conflates them.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SynthesizedIcc {
    /// A profile is available — embed these bytes. From
    /// [`SynthesizedIcc::for_cicp`] this is always `Cow::Borrowed`: either a
    /// bundled `&'static` const, or a zero-copy slice of a decoded bundle group
    /// held in a `'static` cache (no allocation per call). `Cow::Owned` remains
    /// part of the type for callers that construct their own outcomes.
    Profile(Cow<'static, [u8]>),
    /// No ICC is needed: the CICP is the universally-assumed sRGB / BT.709 default,
    /// so omitting a profile loses nothing.
    ///
    /// Callers that must embed an explicit sRGB ICC profile (for example Ultra HDR
    /// JPEG writers or archival encoders) should use [`SynthesizedIcc::for_cicp_explicit`]
    /// or [`SynthesizedIcc::for_gray_cicp_explicit`].
    ///
    /// In the encode pipeline this *shouldn't* occur — `resolve_color_emit` never
    /// asks to synthesize for sRGB (its `synth_worthwhile` test excludes it) — but
    /// it's surfaced explicitly rather than masquerading as a missing profile.
    NotNeeded,
    /// The requested assigned H.273 pair is covered by the `icc-db` bundle, which is
    /// disabled in this build (and no curated compact fallback exists for it).
    ///
    /// Note that enabling a transform backend (`cms-moxcms` / `cms-lcms`) does **not**
    /// synthesize export bytes here — enable the `icc-db` feature to serve the full grid.
    /// Unassigned / reserved code points, CIE XYZ RGB (`CP=10`), and HLG (`TC=18`)
    /// always return [`Unsupported`](Self::Unsupported) regardless of `icc-db`.
    #[doc(alias = "NeedsCms")]
    IccDbDisabled,
    /// This export path cannot supply a qualified profile for the CICP.
    /// This includes unsupported/reserved code points, CIE XYZ RGB (`CP=10`), and HLG
    /// without a rendering target. Preserve native CICP where the container permits it;
    /// an ICC-only caller must report the limitation or explicitly convert to a supported output.
    #[doc(alias = "CmsUnsupported")]
    Unsupported,
}

impl SynthesizedIcc {
    /// The profile to embed for `cicp`, by transfer and primaries together.
    ///
    /// The input supplies color primaries and transfer only. Matrix coefficients
    /// and signal range describe coded samples and are not applied by synthesis.
    /// The returned RGB profile describes samples after the caller has decoded
    /// the matrix and expanded range. It must not be attached to raw YCbCr or
    /// limited-range code values as though synthesis had converted them.
    /// See the variants and precision caveats for supported combinations.
    /// Assumed sRGB defaults return [`NotNeeded`](Self::NotNeeded); use
    /// [`for_cicp_explicit`](Self::for_cicp_explicit) when an explicit sRGB ICC
    /// profile must be embedded. HLG returns [`Unsupported`](Self::Unsupported)
    /// without a rendering target.
    #[must_use]
    pub fn for_cicp(cicp: Cicp) -> Self {
        synthesize_icc_for_cicp(cicp)
    }

    /// Like [`for_cicp`](Self::for_cicp), but returns an explicit sRGB ICC profile
    /// for [`Cicp::SRGB`] (`color_primaries == 1`, `transfer_characteristics == 13`)
    /// instead of [`NotNeeded`](Self::NotNeeded).
    ///
    /// Intended for writers and formats that must embed an ICC profile even for sRGB
    /// (such as Ultra HDR JPEG APP2 blocks or archival PNG/JPEG exports). The returned
    /// sRGB profile is available in every build (with or without `icc-db`), carries
    /// exact H.273 D50-adapted colorants, PCS D50 `wtpt`, full Bradford `chad`, a
    /// `paraType-3` sRGB TRC, `cicp` `(1, 13, 0, true)`, and required `desc`/`cprt`
    /// tags.
    ///
    /// Unlike [`for_cicp`](Self::for_cicp), tuples with `Unspecified` (`2`) primaries
    /// or transfer return [`Unsupported`](Self::Unsupported) rather than silently
    /// relabeling unspecified colorimetry as sRGB. Never returns
    /// [`NotNeeded`](Self::NotNeeded).
    ///
    /// # Examples
    /// ```
    /// use zenpixels_convert::icc_profiles::SynthesizedIcc;
    /// use zenpixels_convert::Cicp;
    ///
    /// // Explicit sRGB returns a valid embedded ICC profile (never NotNeeded).
    /// let SynthesizedIcc::Profile(bytes) = SynthesizedIcc::for_cicp_explicit(Cicp::SRGB) else {
    ///     panic!("sRGB explicit export must return a profile");
    /// };
    /// assert_eq!(&bytes[36..40], b"acsp");
    /// assert_eq!(Cicp::from_icc(&bytes), Some(Cicp::SRGB));
    ///
    /// // Unspecified code points are refused rather than silently relabeled as sRGB.
    /// assert_eq!(
    ///     SynthesizedIcc::for_cicp_explicit(Cicp::new(2, 2, 0, true)),
    ///     SynthesizedIcc::Unsupported
    /// );
    /// ```
    #[must_use]
    pub fn for_cicp_explicit(cicp: Cicp) -> Self {
        synthesize_icc_for_cicp_explicit(cicp)
    }

    /// The GRAY-class counterpart of [`for_cicp`](Self::for_cicp), for gray images: containers such as
    /// PNG refuse an RGB profile on a gray image.
    /// As with `for_cicp`, the caller must first decode coded matrix/range;
    /// synthesis describes color and does not transform sample values.
    /// Assumed sRGB defaults return [`NotNeeded`](Self::NotNeeded); use
    /// [`for_gray_cicp_explicit`](Self::for_gray_cicp_explicit) when an explicit
    /// GRAY-class sRGB profile must be embedded.
    #[must_use]
    pub fn for_gray_cicp(cicp: Cicp) -> Self {
        synthesize_gray_icc_for_cicp(cicp)
    }

    /// Like [`for_gray_cicp`](Self::for_gray_cicp), but returns an explicit GRAY-class
    /// sRGB ICC profile for D65 sRGB (`transfer_characteristics == 13` with
    /// `color_primaries` `1` or `2`) instead of [`NotNeeded`](Self::NotNeeded).
    ///
    /// Available in every build (with or without `icc-db`). Unspecified transfer
    /// (`transfer_characteristics == 2`) and HLG (`18`) return
    /// [`Unsupported`](Self::Unsupported). Never returns [`NotNeeded`](Self::NotNeeded).
    #[must_use]
    pub fn for_gray_cicp_explicit(cicp: Cicp) -> Self {
        synthesize_gray_icc_for_cicp_explicit(cicp)
    }
}

/// Resolve an ICC profile for a full [`Cicp`] color description (primaries **and**
/// transfer), returning a [`SynthesizedIcc`] that says exactly what happened.
///
/// Resolve primaries and transfer together. Reserved/unsupported code points
/// return [`Unsupported`](SynthesizedIcc::Unsupported). HLG also refuses:
/// CICP alone provides no rendering target for its full RGB OOTF. Preserve native
/// CICP where permitted; ICC-only output requires an explicit supported choice.
///
/// With `icc-db`, 149 non-default RGB pairs are eligible after excluding CIE XYZ
/// primaries and HLG. Runtime reads the stored bundle without a CMS. The current
/// asset retains historical quantized curves; staged corrected definitions and
/// qualification limits are documented in `docs/corrected-icc-export.md`.
///
/// Without `icc-db`, compact generated P3/sRGB and P3/BT.709 exports plus the
/// curated BT.2020/BT.709 and Adobe RGB constants
/// serve their respective combinations; other eligible pairs return
/// [`IccDbDisabled`](SynthesizedIcc::IccDbDisabled). The constants have compatibility-adjusted
/// colorimetry and are distinct from the generated definitions.
///
/// sRGB and unspecified defaults return [`NotNeeded`](SynthesizedIcc::NotNeeded).
/// Primaries 10 denotes XYZ, not a valid RGB gamut for this constructor.
///
/// # PQ precision
///
/// The current integer PQ curve loses positive shadow values through both tested
/// CMS engines. This is a property of its serialized representation and evaluator,
/// not an unavoidable limit of every ICC profile. Prefer native CICP when possible.
/// A float-pipeline representation is being qualified separately; enabling a CMS
/// feature does not regenerate the stored bytes or supply missing HLG conditions.
///
/// # Examples
/// ```
/// use zenpixels_convert::icc_profiles::SynthesizedIcc;
/// use zenpixels_convert::Cicp;
///
/// // Display-P3 → a bundled profile.
/// assert!(matches!(SynthesizedIcc::for_cicp(Cicp::DISPLAY_P3), SynthesizedIcc::Profile(_)));
/// // sRGB → no profile needed.
/// assert_eq!(SynthesizedIcc::for_cicp(Cicp::SRGB), SynthesizedIcc::NotNeeded);
/// ```
pub(crate) fn synthesize_icc_for_cicp(cicp: Cicp) -> SynthesizedIcc {
    // CICP alone does not supply the target display/OOTF. A fixed neutral
    // gamma is not a faithful substitute for a complete HLG RGB transform.
    if cicp.transfer_characteristics == 18 {
        return SynthesizedIcc::Unsupported;
    }
    // sRGB / unspecified defaults need no embedded ICC. BT.709 transfer
    // with specified BT.709 primaries (1,1) is a different curve from sRGB.
    //
    // This is gated on the **raw** H.273 code points, NOT the enum mapping:
    // `color_primaries_enum` folds every gamut zenpixels doesn't model (BT.601 = 6,
    // SMPTE240 = 7, BT.470M/BG = 4/5, EBU3213 = 22, …) into `Unknown`, so an
    // enum-based check would treat those real, non-sRGB gamuts as "sRGB default"
    // and drop their colour — and worse, skip the blob lookup below that actually
    // carries them. Only colour-primaries 1 (BT.709) / 2 (unspecified) with
    // transfer 2 (unspecified) / 13 (sRGB) is the assumed default;
    // (2,1) has no specified gamut to describe.
    if cicp.is_assumed_srgb_default() {
        return SynthesizedIcc::NotNeeded;
    }

    // H.273 primaries 10 denotes CIE XYZ. The generator's RGB model
    // collapses its colorants to rank 1; never serve those bytes, including
    // in builds without the database.
    if cicp.color_primaries == 10
        || !is_assigned_primaries(cicp.color_primaries)
        || !is_assigned_transfer(cicp.transfer_characteristics)
    {
        return SynthesizedIcc::Unsupported;
    }

    // Stored export bytes are keyed on raw code points, independent of the
    // smaller enum set. A CICP tag is metadata, not proof of transform accuracy.
    #[cfg(feature = "icc-db")]
    {
        if let Some(bytes) = cicp_bundle::bundled_profile_for_cicp(
            cicp.color_primaries,
            cicp.transfer_characteristics,
        ) {
            return SynthesizedIcc::Profile(bytes);
        }

        // The supported table has no entry. Transform backends are separate
        // from export synthesis and cannot silently invent a replacement here.
        SynthesizedIcc::Unsupported
    }
    // Without the database: a curated const whose curve is exactly the
    // requested transfer, else IccDbDisabled ("enable `icc-db`") for eligible assigned pairs.
    #[cfg(not(feature = "icc-db"))]
    {
        let cp = Primaries::from_cicp(cicp.color_primaries).unwrap_or(Primaries::Unknown);
        let tf = Transfer::from_cicp(cicp.transfer_characteristics).unwrap_or(Transfer::Unknown);
        match bundled_icc_profile(cp, tf) {
            Some(bytes) => SynthesizedIcc::Profile(Cow::Borrowed(bytes)),
            None => SynthesizedIcc::IccDbDisabled,
        }
    }
}

pub(crate) fn synthesize_icc_for_cicp_explicit(cicp: Cicp) -> SynthesizedIcc {
    if cicp.transfer_characteristics == 18 {
        return SynthesizedIcc::Unsupported;
    }
    if cicp.color_primaries == 1 && cicp.transfer_characteristics == 13 {
        return SynthesizedIcc::Profile(Cow::Borrowed(SRGB_EXPORT));
    }
    // Refuse Unspecified (2), XYZ (10), and reserved codes explicitly so we never
    // return `NotNeeded` or relabel unspecified primaries/transfer as sRGB.
    if cicp.color_primaries == 10
        || !is_assigned_primaries(cicp.color_primaries)
        || !is_assigned_transfer(cicp.transfer_characteristics)
    {
        return SynthesizedIcc::Unsupported;
    }
    synthesize_icc_for_cicp(cicp)
}

pub(crate) fn synthesize_gray_icc_for_cicp_explicit(cicp: Cicp) -> SynthesizedIcc {
    if cicp.transfer_characteristics == 18 {
        return SynthesizedIcc::Unsupported;
    }
    // Follow `synthesize_gray_icc_for_cicp`'s B13 rule: CP=2 (Unspecified) on a known
    // assigned transfer assumes D65 white (CP=1). Unspecified transfer (TC=2) is refused.
    let eff_cp = if cicp.color_primaries == 2 {
        1
    } else {
        cicp.color_primaries
    };
    if !is_assigned_primaries(eff_cp) || !is_assigned_transfer(cicp.transfer_characteristics) {
        return SynthesizedIcc::Unsupported;
    }
    if eff_cp == 1 && cicp.transfer_characteristics == 13 {
        return SynthesizedIcc::Profile(Cow::Borrowed(SRGB_GRAY_EXPORT));
    }
    #[cfg(feature = "icc-db")]
    {
        if let Some(bytes) =
            cicp_bundle::bundled_gray_profile_for_cicp(eff_cp, cicp.transfer_characteristics)
        {
            return SynthesizedIcc::Profile(bytes);
        }
        SynthesizedIcc::Unsupported
    }
    #[cfg(not(feature = "icc-db"))]
    {
        SynthesizedIcc::IccDbDisabled
    }
}

/// Resolve a **GRAY-class** ICC profile for a [`Cicp`] color description —
/// the profile to embed alongside single-channel (Gray / GrayAlpha) output
/// whose color is described by CICP code points.
///
/// An ICC profile's header declares a device color space class (`'RGB '`,
/// `'GRAY'`, …), and consumers enforce it: libpng rejects a gray PNG paired
/// with an RGB-class profile. So a gray image can't reuse
/// [`SynthesizedIcc::for_cicp`]'s output — it needs this single-channel
/// variant. Matrix coefficients are ignored for gray; H.273 primaries select
/// its native white rather than an RGB gamut.
///
/// Unspecified primaries (`CP=2`) on a known non-default transfer (such as
/// `(2, 8)` linear gray or `(2, 4)` gamma-2.2 gray) default explicitly to D65
/// white (`CP=1`), matching standard sRGB/H.273 grayscale display white.
///
/// After HLG refusal, 164 non-default gray pairs remain eligible with `icc-db`.
/// Primaries 10 is valid here because only its equal-energy white is needed.
/// Without `icc-db`, eligible assigned pairs return [`IccDbDisabled`](SynthesizedIcc::IccDbDisabled);
/// unassigned/reserved codes and HLG return [`CmsUnsupported`](SynthesizedIcc::Unsupported)
/// in every build.
pub(crate) fn synthesize_gray_icc_for_cicp(cicp: Cicp) -> SynthesizedIcc {
    if cicp.transfer_characteristics == 18 {
        return SynthesizedIcc::Unsupported;
    }
    // Same raw-code-point default gate as the RGB variant (see its comment
    // for why the enum mapping must not be used here).
    if cicp.is_assumed_srgb_default() {
        return SynthesizedIcc::NotNeeded;
    }

    // B13: Gray images with CP=2 (Unspecified) + a known non-default assigned transfer
    // (e.g., Linear TC=8, Gamma 2.2 TC=4) explicitly assume D65 white (CP=1).
    let eff_cp = if cicp.color_primaries == 2 {
        1
    } else {
        cicp.color_primaries
    };
    if !is_assigned_primaries(eff_cp) || !is_assigned_transfer(cicp.transfer_characteristics) {
        return SynthesizedIcc::Unsupported;
    }

    // The bundle's gray table covers the full assigned grid (`icc-db`);
    // there are no curated `&'static` gray consts (nothing in the wild to
    // byte-match).
    #[cfg(feature = "icc-db")]
    {
        if let Some(bytes) =
            cicp_bundle::bundled_gray_profile_for_cicp(eff_cp, cicp.transfer_characteristics)
        {
            return SynthesizedIcc::Profile(bytes);
        }

        // Outside the assigned grid — same terminal state as the RGB
        // variant.
        SynthesizedIcc::Unsupported
    }
    #[cfg(not(feature = "icc-db"))]
    {
        SynthesizedIcc::IccDbDisabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v4_profiles_valid_structure() {
        let profiles: &[(&[u8], &str)] = &[
            (DISPLAY_P3_V4, "Display P3 v4"),
            (REC2020_V4, "Rec. 2020 v4"),
        ];

        for (profile, name) in profiles {
            assert_eq!(profile.len(), 480, "{name}: expected 480 bytes");
            assert_eq!(
                &profile[36..40],
                b"acsp",
                "{name}: missing ICC 'acsp' signature at offset 36"
            );
            assert_eq!(
                &profile[12..16],
                b"mntr",
                "{name}: expected 'mntr' (monitor) profile class at offset 12"
            );
        }
    }

    #[test]
    fn adobe_rgb_profile_valid_structure() {
        assert_eq!(
            ADOBE_RGB.len(),
            374,
            "Adobe RGB: expected 374 bytes (ICC v2)"
        );
        assert_eq!(
            &ADOBE_RGB[36..40],
            b"acsp",
            "Adobe RGB: missing ICC 'acsp' signature at offset 36"
        );
        assert_eq!(
            &ADOBE_RGB[12..16],
            b"mntr",
            "Adobe RGB: expected 'mntr' (monitor) profile class at offset 12"
        );
        // TRC is `curv count=1` (pure gamma) — offset at rTRC tag, 14 bytes.
        // `curv` signature (4) + reserved (4) + count=1 (4) + u16 gamma (2) = 14.
        // This is the marker distinguishing the v2 pure-gamma variant from the
        // v4 paraType-3 variant (32+ bytes).
        let tag_count = u32::from_be_bytes([
            ADOBE_RGB[128],
            ADOBE_RGB[129],
            ADOBE_RGB[130],
            ADOBE_RGB[131],
        ]) as usize;
        let mut found_pure_gamma_trc = false;
        for i in 0..tag_count {
            let b = 132 + i * 12;
            if &ADOBE_RGB[b..b + 4] == b"rTRC" {
                let off = u32::from_be_bytes([
                    ADOBE_RGB[b + 4],
                    ADOBE_RGB[b + 5],
                    ADOBE_RGB[b + 6],
                    ADOBE_RGB[b + 7],
                ]) as usize;
                assert_eq!(
                    &ADOBE_RGB[off..off + 4],
                    b"curv",
                    "Adobe RGB: rTRC must be curveType (pure gamma)"
                );
                let count = u32::from_be_bytes([
                    ADOBE_RGB[off + 8],
                    ADOBE_RGB[off + 9],
                    ADOBE_RGB[off + 10],
                    ADOBE_RGB[off + 11],
                ]);
                assert_eq!(
                    count, 1,
                    "Adobe RGB: curveType count must be 1 (pure gamma, no toe)"
                );
                found_pure_gamma_trc = true;
                break;
            }
        }
        assert!(found_pure_gamma_trc, "Adobe RGB: rTRC tag not found");
    }

    #[test]
    fn v2_profile_valid_structure() {
        assert_eq!(
            DISPLAY_P3_V2.len(),
            736,
            "Display P3 v2: expected 736 bytes"
        );
        assert_eq!(
            &DISPLAY_P3_V2[36..40],
            b"acsp",
            "Display P3 v2: missing ICC 'acsp' signature at offset 36"
        );
        assert_eq!(
            &DISPLAY_P3_V2[12..16],
            b"mntr",
            "Display P3 v2: expected 'mntr' (monitor) profile class at offset 12"
        );
    }

    #[cfg(feature = "icc-db")]
    #[test]
    fn compact_p3_exports_match_current_bundle() {
        for (transfer, expected) in [(13, P3_EXPORT_SRGB), (1, P3_EXPORT_BT709)] {
            let mut cicp = Cicp::DISPLAY_P3;
            cicp.transfer_characteristics = transfer;
            let SynthesizedIcc::Profile(bytes) = SynthesizedIcc::for_cicp(cicp) else {
                panic!("missing P3 export")
            };
            assert_eq!(&*bytes, expected);
        }
    }

    #[test]
    fn bundled_icc_profile_hits_combinations() {
        assert_eq!(
            bundled_icc_profile(Primaries::DisplayP3, Transfer::Srgb),
            Some(P3_EXPORT_SRGB)
        );
        assert_eq!(
            bundled_icc_profile(Primaries::Bt2020, Transfer::Bt709),
            Some(REC2020_V4)
        );
        assert_eq!(
            bundled_icc_profile(Primaries::AdobeRgb, Transfer::AdobeRgb),
            Some(ADOBE_RGB)
        );
        assert_eq!(
            bundled_icc_profile(Primaries::AdobeRgb, Transfer::Gamma22),
            None
        );
    }

    #[test]
    fn bundled_icc_profile_rejects_hdr_transfers() {
        assert!(bundled_icc_profile(Primaries::Bt2020, Transfer::Pq).is_none());
        assert!(
            bundled_icc_profile(Primaries::Bt2020, Transfer::Hlg(zenpixels::HlgMode::Scene))
                .is_none()
        );
        assert!(bundled_icc_profile(Primaries::DisplayP3, Transfer::Pq).is_none());
        assert!(
            bundled_icc_profile(
                Primaries::DisplayP3,
                Transfer::Hlg(zenpixels::HlgMode::Scene)
            )
            .is_none()
        );
        assert!(bundled_icc_profile(Primaries::Bt2020, Transfer::Linear).is_none());
        assert!(bundled_icc_profile(Primaries::DisplayP3, Transfer::Linear).is_none());
    }

    #[test]
    fn synthesize_icc_for_cicp_srgb_is_not_needed() {
        // sRGB / BT.709 is the universally-assumed default — no profile to embed.
        assert_eq!(
            synthesize_icc_for_cicp(Cicp::SRGB),
            SynthesizedIcc::NotNeeded
        );
    }

    #[test]
    fn synthesize_icc_for_cicp_display_p3_is_bundled_borrowed() {
        // Display P3 (sRGB TRC) resolves with no CMS and no allocation: a
        // borrowed profile. With `icc-db` it is the blob's cicp-tagged
        // profile, not the curated const (zenpixels#87).
        match synthesize_icc_for_cicp(Cicp::DISPLAY_P3) {
            SynthesizedIcc::Profile(Cow::Borrowed(bytes)) => {
                #[cfg(feature = "icc-db")]
                assert_ne!(bytes, DISPLAY_P3_V4);
                #[cfg(not(feature = "icc-db"))]
                assert_eq!(bytes, P3_EXPORT_SRGB);
            }
            other => panic!("expected bundled borrowed Display P3 profile, got {other:?}"),
        }
    }

    /// An s15Fixed16 XYZ triple from tag `sig` of an ICC profile.
    #[cfg(feature = "icc-db")]
    fn xyz_tag(icc: &[u8], sig: &[u8; 4]) -> Option<[f64; 3]> {
        let count = u32::from_be_bytes(icc[128..132].try_into().ok()?) as usize;
        (0..count).find_map(|i| {
            let e = 132 + 12 * i;
            let entry = icc.get(e..e + 12)?;
            if &entry[..4] != sig {
                return None;
            }
            let off = u32::from_be_bytes(entry[4..8].try_into().ok()?) as usize;
            let body = icc.get(off..off + 20)?;
            let s15 = |b: &[u8]| f64::from(i32::from_be_bytes(b.try_into().unwrap())) / 65536.0;
            Some([s15(&body[8..12]), s15(&body[12..16]), s15(&body[16..20])])
        })
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn synthesized_profiles_carry_their_own_cicp_over_the_full_grid() {
        // Every synthesized profile names its own pair in a `cicp` tag
        // (matrix 0, full range), so a reader resolving the tag gets the
        // signal the caller asked for. And identification, where it
        // recognises the bytes, agrees with the pair: the curated aliases
        // (zenpixels#86) would fail here.
        const ASSIGNED_PRIMARIES: &[u8] = &[1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22];
        const ASSIGNED_TRANSFERS: &[u8] =
            &[1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut checked = 0;
        for &p in ASSIGNED_PRIMARIES {
            for &t in ASSIGNED_TRANSFERS {
                let asked = Cicp::new(p, t, 0, true);
                let SynthesizedIcc::Profile(bytes) = synthesize_icc_for_cicp(asked) else {
                    continue;
                };
                let tag = zenpixels::Cicp::from_icc(&bytes)
                    .unwrap_or_else(|| panic!("({p}, {t}): no cicp tag"));
                assert_eq!(tag, asked, "({p}, {t}): cicp tag names another signal");
                // Identification, where it recognises the bytes, names the
                // same primaries and transfer wherever the CICP code maps to
                // a known enum value. (Code 4, BT.470M "gamma 2.2", maps to
                // Unknown while the profile identifies as Gamma22: a mapping
                // gap, not a profile error, so Unknown fields are skipped.)
                if let Some(id) = zenpixels::icc::IccIdentification::from_icc(&bytes) {
                    if let Some(want_p) = Primaries::from_cicp(asked.color_primaries) {
                        assert!(
                            id.primaries().same_chromaticity(want_p),
                            "({p}, {t}): identified primaries {:?} vs {want_p:?}",
                            id.primaries()
                        );
                    }
                    if let Some(want_t) = Transfer::from_cicp(asked.transfer_characteristics) {
                        // ICC v4 TRC tags only encode `[0, 1]`, where BT.1361 (TC=12) is
                        // identical to BT.709 (TC=1); only negative extended values differ.
                        let unit_trc_match = id.transfer().same_curve(want_t)
                            || (id.transfer() == Transfer::Bt709 && want_t == Transfer::Bt1361);
                        assert!(
                            unit_trc_match,
                            "({p}, {t}): identified transfer {:?} vs {want_t:?}",
                            id.transfer()
                        );
                    }
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 149);
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn display_p3_colorants_match_libultrahdr_within_its_tolerance() {
        // libultrahdr reads a `cicp` tag first, then matches colorant tags
        // against its own table within 0.001 (`lib/src/icc.cpp`,
        // `IccHelper::tagsEqualToMatrix`; table `kDisplayP3` in
        // `lib/include/ultrahdr/icc.h`). The curated DISPLAY_P3_V4 fails both
        // (no tag; red Z 0 and blue Z 0.783081), so libultrahdr decoded
        // Display P3 Ultra HDR bases as BT.709 (zenpixels#87).
        const KDISPLAYP3: [[f64; 3]; 3] = [
            [0.515102, 0.241182, -0.00104941],
            [0.291965, 0.692236, 0.0418818],
            [0.157153, 0.0665819, 0.784378],
        ];
        for transfer in [13u8, 1] {
            let SynthesizedIcc::Profile(bytes) =
                synthesize_icc_for_cicp(Cicp::new(12, transfer, 0, true))
            else {
                panic!("Display P3 (transfer {transfer}) not synthesized");
            };
            for (sig, want) in [b"rXYZ", b"gXYZ", b"bXYZ"].iter().zip(KDISPLAYP3) {
                let got = xyz_tag(&bytes, sig).expect("colorant tag");
                for (g, w) in got.iter().zip(want) {
                    assert!(
                        (g - w).abs() <= 0.001,
                        "transfer {transfer}: {} {got:?} vs libultrahdr {want:?}",
                        core::str::from_utf8(*sig).unwrap()
                    );
                }
            }
        }
        // The curated const misses, which is why synthesis must not serve it.
        let curated = xyz_tag(DISPLAY_P3_V4, b"rXYZ").unwrap();
        assert!((curated[2] - KDISPLAYP3[0][2]).abs() > 0.001);
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn sdr_bt2020_with_srgb_transfer_gets_the_srgb_curve() {
        // zenpixels#86: (BT.2020, sRGB) got REC2020_V4, whose curve is
        // BT.709's. The synthesized profile names (9, 13) and is not the
        // BT.709-curve const.
        let SynthesizedIcc::Profile(bytes) = synthesize_icc_for_cicp(Cicp::new(9, 13, 0, true))
        else {
            panic!("BT.2020 + sRGB not synthesized");
        };
        assert_ne!(&*bytes, REC2020_V4);
        assert_eq!(
            zenpixels::Cicp::from_icc(&bytes),
            Some(Cicp::new(9, 13, 0, true))
        );
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn synthesize_icc_for_cicp_hdr_pq_is_bundled_in_every_build() {
        // BT.2020 PQ: an HDR transfer with no `&'static` const, but it IS in the
        // full-grid blob now — so a profile comes back in BOTH builds, never a
        // mis-tagged SDR profile and never `IccDbDisabled`. (The bytes are the
        // blob's; byte-equality with moxcms is verified by the roundtrip test.)
        let bt2020_pq = Cicp::new(9, 16, 9, false); // primaries 9, transfer 16 (PQ)
        match synthesize_icc_for_cicp(bt2020_pq) {
            SynthesizedIcc::Profile(bytes) => {
                assert!(!bytes.is_empty());
                assert_eq!(&bytes[36..40], b"acsp", "must be a valid ICC profile");
            }
            other => panic!("expected a bundled PQ profile, got {other:?}"),
        }
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn synthesize_icc_for_cicp_reserved_transfer_is_unsupported_not_mistagged() {
        // Recognized primaries (BT.2020) but a *reserved* transfer code (0). It's
        // outside the assigned H.273 grid, so it isn't in the blob — synthesis
        // must refuse rather than mis-tag. The blob is the coverage source now,
        // so a no-CMS build reports `CmsUnsupported` (not `IccDbDisabled`): there is
        // no CMS that could add what the blob lacks for an unassigned code.
        let bt2020_reserved_trc = Cicp::new(9, 0, 9, false);
        assert_eq!(
            synthesize_icc_for_cicp(bt2020_reserved_trc),
            SynthesizedIcc::Unsupported
        );
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn synthesize_icc_for_cicp_real_gamut_not_assumed_srgb() {
        // BT.601 primaries (code 6) + gamma-2.2 transfer (code 4): a real, non-sRGB
        // colour description that zenpixels' enum folds into `Unknown`/`Unknown`.
        // It must NOT be treated as the sRGB default — that would silently drop the
        // gamut. The `NotNeeded` gate keys on raw code points, and it's an assigned
        // grid point, so it resolves from the blob in EVERY build.
        let bt601_g22 = Cicp::new(6, 4, 0, false);
        let got = synthesize_icc_for_cicp(bt601_g22);
        assert_ne!(
            got,
            SynthesizedIcc::NotNeeded,
            "a real non-sRGB gamut must never be assumed to be the sRGB default"
        );
        assert!(
            matches!(got, SynthesizedIcc::Profile(_)),
            "an assigned H.273 grid point must resolve from the blob in every build, got {got:?}"
        );
    }

    #[test]
    #[cfg(feature = "icc-db")]
    fn synthesize_icc_for_cicp_full_grid_coverage_without_cms() {
        // The headline property: the blob gives a profile for every assigned-grid
        // combo except primaries 10 and the sRGB-default `NotNeeded` pair — with no dependence
        // on a CMS. The blob lookup sits *before* the moxcms fallback, so every
        // covered combo comes back as a `Cow::Borrowed` (the blob's zero-copy
        // slice, or one of the 4 `&'static` consts) — never a `Cow::Owned`, which
        // is what moxcms would produce. Asserting `Borrowed` proves the no-CMS
        // path serves these regardless of whether `cms-moxcms` is compiled in
        // (it's forced on for this crate's tests by a dev-dependency).
        const ASSIGNED_PRIMARIES: &[u8] = &[1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22];
        const ASSIGNED_TRANSFERS: &[u8] =
            &[1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut profiles = 0usize;
        let mut not_needed = 0usize;
        let mut unsupported = 0usize;
        for &p in ASSIGNED_PRIMARIES {
            for &t in ASSIGNED_TRANSFERS {
                let got = synthesize_icc_for_cicp(Cicp::new(p, t, 0, true));
                match got {
                    SynthesizedIcc::Profile(bytes) => {
                        assert!(
                            matches!(bytes, Cow::Borrowed(_)),
                            "({p}, {t}) was served by the CMS (Cow::Owned) — must come \
                             from the blob/const (Cow::Borrowed) so coverage holds without a CMS"
                        );
                        assert_eq!(&bytes[36..40], b"acsp", "({p}, {t}) produced non-ICC bytes");
                        profiles += 1;
                    }
                    SynthesizedIcc::NotNeeded => {
                        // Only the BT.709 sRGB-default pairs.
                        assert!(p == 1 && t == 13, "({p}, {t}) unexpectedly NotNeeded");
                        not_needed += 1;
                    }
                    SynthesizedIcc::Unsupported if p == 10 || t == 18 => unsupported += 1,
                    other => panic!("({p}, {t}) gave {other:?} — expected full blob coverage"),
                }
            }
        }
        assert_eq!(profiles, 149, "expected 149 profile-yielding combos");
        assert_eq!(unsupported, 26, "XYZ and HLG pairs refused");
        assert_eq!(
            not_needed, 1,
            "expected exactly 1 sRGB-default NotNeeded combo"
        );
    }

    #[test]
    fn explicit_srgb_exports_are_available_in_every_build_and_refuse_unspecified() {
        // Default `for_cicp` / `for_gray_cicp` keep `NotNeeded` semantics unchanged.
        assert_eq!(
            SynthesizedIcc::for_cicp(Cicp::SRGB),
            SynthesizedIcc::NotNeeded
        );
        assert_eq!(
            SynthesizedIcc::for_gray_cicp(Cicp::SRGB),
            SynthesizedIcc::NotNeeded
        );
        assert_eq!(bundled_icc_profile(Primaries::Bt709, Transfer::Srgb), None);

        // Explicit sRGB RGB profile is available in every build (with or without `icc-db`).
        let SynthesizedIcc::Profile(Cow::Borrowed(rgb)) =
            SynthesizedIcc::for_cicp_explicit(Cicp::SRGB)
        else {
            panic!("for_cicp_explicit(Cicp::SRGB) must return Cow::Borrowed profile");
        };
        assert_eq!(rgb, SRGB_EXPORT);
        assert!(rgb.len() > 128);
        assert_eq!(&rgb[36..40], b"acsp");
        assert_eq!(&rgb[12..16], b"mntr");
        assert_eq!(&rgb[16..20], b"RGB ");
        assert_eq!(zenpixels::Cicp::from_icc(rgb), Some(Cicp::SRGB));

        // Explicit sRGB GRAY profile is available in every build (CP=1 or CP=2 D65 default).
        for cp in [1u8, 2] {
            let SynthesizedIcc::Profile(Cow::Borrowed(gray)) =
                SynthesizedIcc::for_gray_cicp_explicit(Cicp::new(cp, 13, 0, true))
            else {
                panic!("for_gray_cicp_explicit(({cp}, 13)) must return Cow::Borrowed profile");
            };
            assert_eq!(gray, SRGB_GRAY_EXPORT);
            assert!(gray.len() > 128);
            assert_eq!(&gray[36..40], b"acsp");
            assert_eq!(&gray[16..20], b"GRAY");
            assert_eq!(zenpixels::Cicp::from_icc(gray), None);
            let id = zenpixels::icc::IccIdentification::from_icc(gray)
                .expect("explicit sRGB gray must be hash-identifiable");
            assert_eq!(id.primaries(), Primaries::Bt709);
            assert_eq!(id.transfer(), Transfer::Srgb);
        }

        // Unspecified code points are refused rather than silently relabeled as sRGB.
        for unspec in [
            Cicp::new(2, 2, 0, true),
            Cicp::new(2, 13, 0, true),
            Cicp::new(1, 2, 0, true),
            Cicp::new(2, 1, 0, true),
        ] {
            assert_eq!(
                SynthesizedIcc::for_cicp_explicit(unspec),
                SynthesizedIcc::Unsupported,
                "RGB explicit synthesis must refuse unspecified {unspec:?}"
            );
        }
        for unspec_gray in [Cicp::new(1, 2, 0, true), Cicp::new(2, 2, 0, true)] {
            assert_eq!(
                SynthesizedIcc::for_gray_cicp_explicit(unspec_gray),
                SynthesizedIcc::Unsupported,
                "Gray explicit synthesis must refuse unspecified transfer {unspec_gray:?}"
            );
        }
        // HLG and XYZ RGB remain refused.
        assert_eq!(
            SynthesizedIcc::for_cicp_explicit(Cicp::BT2100_HLG_RGB),
            SynthesizedIcc::Unsupported
        );
        assert_eq!(
            SynthesizedIcc::for_cicp_explicit(Cicp::new(10, 13, 0, true)),
            SynthesizedIcc::Unsupported
        );
        assert_eq!(
            SynthesizedIcc::for_gray_cicp_explicit(Cicp::BT2100_HLG_RGB),
            SynthesizedIcc::Unsupported
        );

        // Non-sRGB pairs match `for_cicp` identically; `for_cicp_explicit` never returns NotNeeded.
        for p in 0u8..=25 {
            for t in 0u8..=20 {
                let c = Cicp::new(p, t, 0, true);
                let exp_rgb = SynthesizedIcc::for_cicp_explicit(c);
                assert_ne!(exp_rgb, SynthesizedIcc::NotNeeded);
                if !c.is_assumed_srgb_default() {
                    assert_eq!(exp_rgb, SynthesizedIcc::for_cicp(c));
                }
                let exp_gray = SynthesizedIcc::for_gray_cicp_explicit(c);
                assert_ne!(exp_gray, SynthesizedIcc::NotNeeded);
                if !c.is_assumed_srgb_default() {
                    assert_eq!(exp_gray, SynthesizedIcc::for_gray_cicp(c));
                }
            }
        }
    }

    #[cfg(all(feature = "cms-moxcms", feature = "cms-lcms"))]
    #[test]
    fn explicit_srgb_exports_match_synthesis_recipe_byte_for_byte() {
        assert_eq!(SRGB_EXPORT, synthesis::rgb(1, 13).unwrap().as_slice());
        assert_eq!(SRGB_GRAY_EXPORT, synthesis::gray(1, 13).unwrap().as_slice());
        assert_eq!(P3_EXPORT_SRGB, synthesis::rgb(12, 13).unwrap().as_slice());
    }

    #[cfg(feature = "icc-db")]
    #[test]
    fn explicit_srgb_gray_matches_bundle_d65_srgb_gray_and_libultrahdr_srgb_colorants() {
        // Gray (1, 13) shares D65 white + sRGB TRC with bundle Gray (12, 13).
        let p3_gray = cicp_bundle::bundled_gray_profile_for_cicp(12, 13).unwrap();
        assert_eq!(SRGB_GRAY_EXPORT, p3_gray.as_ref());

        // libultrahdr `kSRGB` colorant table (`lib/include/ultrahdr/icc.h`, tolerance 0.001).
        // Our recipe uses ICC.1:2022 PCS D50 (0.9642, 1.0, 0.8249) so colorants sum to PCS D50.
        const KSRGB: [[f64; 3]; 3] = [
            [0.436066, 0.222488, 0.013916],
            [0.385147, 0.716873, 0.097076],
            [0.143066, 0.060608, 0.714096],
        ];
        let mut d50_sum = [0.0f64; 3];
        for (sig, want) in [b"rXYZ", b"gXYZ", b"bXYZ"].iter().zip(KSRGB) {
            let got = xyz_tag(SRGB_EXPORT, sig).expect("colorant tag");
            for i in 0..3 {
                d50_sum[i] += got[i];
                assert!(
                    (got[i] - want[i]).abs() <= 0.001,
                    "{} {got:?} vs libultrahdr kSRGB {want:?}",
                    core::str::from_utf8(*sig).unwrap()
                );
            }
        }
        for (got, want) in d50_sum.iter().zip([0.96420288, 1.0, 0.82490540]) {
            assert!(
                (got - want).abs() <= 1e-4,
                "sRGB colorants must sum to ICC PCS D50: got {d50_sum:?}"
            );
        }
    }

    #[test]
    fn cicp_synthesis_predicates_match_synthesizer() {
        for p in 0u8..=25 {
            for t in 0u8..=20 {
                let cicp = Cicp::new(p, t, 0, true);
                let rgb_ok = !matches!(
                    SynthesizedIcc::for_cicp(cicp),
                    SynthesizedIcc::NotNeeded | SynthesizedIcc::Unsupported
                );
                assert_eq!(
                    cicp.can_synthesize_rgb_icc(),
                    rgb_ok,
                    "RGB synthesis predicate mismatch for ({p}, {t})"
                );
                let gray_ok = !matches!(
                    SynthesizedIcc::for_gray_cicp(cicp),
                    SynthesizedIcc::NotNeeded | SynthesizedIcc::Unsupported
                );
                assert_eq!(
                    cicp.can_synthesize_gray_icc(),
                    gray_ok,
                    "Gray synthesis predicate mismatch for ({p}, {t})"
                );
            }
        }
    }
}
