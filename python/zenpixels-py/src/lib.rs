#![forbid(unsafe_code)]

use std::sync::Arc;

use numpy::ndarray::ArrayD;
use numpy::{IntoPyArray, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use zenpixels::{
    AlphaMode, ChannelOrder, Color, ColorSpace, Orientation, PixelBuf,
    PixelFormat as ZenPixelFormat, PixelRect, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole,
    Primaries, RenderingIntent, SampleLayout, SampleType, Transfer,
};
use zenpixels_convert::{
    AlphaPolicy, ColorServices, ConvertExt, ConvertPolicy, Lcms, PlanarReconstructionOptions,
    bake_orientation, icc_profiles, reconstruct_planar_f32,
};

const RGBF32_SRGB: ZenPixelFormat =
    ZenPixelFormat::new_const(SampleLayout::RGBF32, ColorSpace::SRGB);
const RGBAF32_SRGB: ZenPixelFormat =
    ZenPixelFormat::new_const(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA);

fn to_py_val_err(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn parse_intent(intent: &str) -> PyResult<RenderingIntent> {
    match intent.trim().to_ascii_lowercase().as_str() {
        "perceptual" => Ok(RenderingIntent::Perceptual),
        "relative" | "relative_colorimetric" => Ok(RenderingIntent::RelativeColorimetric),
        "saturation" => Ok(RenderingIntent::Saturation),
        "absolute" | "absolute_colorimetric" => Ok(RenderingIntent::AbsoluteColorimetric),
        other => Err(PyValueError::new_err(format!(
            "unknown rendering intent: {other:?}"
        ))),
    }
}

fn parse_alpha_mode(mode: &str) -> PyResult<AlphaMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(AlphaMode::None),
        "straight" | "unassociated" => Ok(AlphaMode::Straight),
        "premultiplied" | "associated" => Ok(AlphaMode::Premultiplied),
        "opaque" => Ok(AlphaMode::Opaque),
        "undefined" => Ok(AlphaMode::Undefined),
        other => Err(PyValueError::new_err(format!(
            "unknown alpha mode: {other:?}"
        ))),
    }
}

fn format_from_name(name: &str) -> PyResult<ZenPixelFormat> {
    let key = name.trim().to_ascii_uppercase().replace('-', "_");
    match key.as_str() {
        "RGB8_SRGB" => Ok(ZenPixelFormat::RGB8_SRGB),
        "RGBA8_SRGB" => Ok(ZenPixelFormat::RGBA8_SRGB),
        "BGR8_SRGB" => Ok(ZenPixelFormat::BGR8_SRGB),
        "BGRA8_SRGB" => Ok(ZenPixelFormat::BGRA8_SRGB),
        "GRAY8_SRGB" => Ok(ZenPixelFormat::GRAY8_SRGB),
        "GRAYA8_SRGB" => Ok(ZenPixelFormat::GRAYA8_SRGB),
        "GRAY16_SRGB" => Ok(ZenPixelFormat::GRAY16_SRGB),
        "GRAYF32_LINEAR" => Ok(ZenPixelFormat::GRAYF32_LINEAR),
        "RGB16_SRGB" => Ok(ZenPixelFormat::RGB16_SRGB),
        "RGBA16_SRGB" => Ok(ZenPixelFormat::RGBA16_SRGB),
        "RGB8_DISPLAY_P3" => Ok(ZenPixelFormat::RGB8_DISPLAY_P3),
        "RGBA8_DISPLAY_P3" => Ok(ZenPixelFormat::RGBA8_DISPLAY_P3),
        "RGB16_DISPLAY_P3" => Ok(ZenPixelFormat::RGB16_DISPLAY_P3),
        "RGBA16_DISPLAY_P3" => Ok(ZenPixelFormat::RGBA16_DISPLAY_P3),
        "RGB16_BT2100_PQ" => Ok(ZenPixelFormat::RGB16_BT2100_PQ),
        "RGB16_BT2100_HLG_1000" => Ok(ZenPixelFormat::RGB16_BT2100_HLG_1000),
        "RGB16_BT2100_HLG_SCENE" => Ok(ZenPixelFormat::RGB16_BT2100_HLG_SCENE),
        "RGBF32_LINEAR" => Ok(ZenPixelFormat::RGBF32_LINEAR),
        "RGBAF32_LINEAR" => Ok(ZenPixelFormat::RGBAF32_LINEAR),
        "RGBF32_SRGB" => Ok(RGBF32_SRGB),
        "RGBAF32_SRGB" => Ok(RGBAF32_SRGB),
        _ => Err(PyValueError::new_err(format!(
            "unknown pixel format name: {name:?}"
        ))),
    }
}

fn sample_type_str(s: SampleType) -> &'static str {
    match s {
        SampleType::U8 => "u8",
        SampleType::I8 => "i8",
        SampleType::U16 => "u16",
        SampleType::I16 => "i16",
        SampleType::F16 => "f16",
        SampleType::U32 => "u32",
        SampleType::I32 => "i32",
        SampleType::F32 => "f32",
        SampleType::U64 => "u64",
        SampleType::I64 => "i64",
        SampleType::F64 => "f64",
        _ => "unknown",
    }
}

fn primaries_str(p: Primaries) -> &'static str {
    match p {
        Primaries::Bt709 => "bt709",
        Primaries::DisplayP3 => "display_p3",
        Primaries::Bt2020 => "bt2020",
        Primaries::AdobeRgb => "adobe_rgb",
        Primaries::Unknown => "unknown",
        _ => "other",
    }
}

fn transfer_str(t: Transfer) -> &'static str {
    match t {
        Transfer::Linear => "linear",
        Transfer::Srgb => "srgb",
        Transfer::Bt709 => "bt709",
        Transfer::Pq => "pq",
        Transfer::Hlg(_) => "hlg",
        Transfer::Gamma(_) => "gamma",
        Transfer::Unknown => "unknown",
        _ => "other",
    }
}

fn canonical_format_name(fmt: &ZenPixelFormat) -> String {
    if fmt == &ZenPixelFormat::RGB8_SRGB {
        return "RGB8_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::RGBA8_SRGB {
        return "RGBA8_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::BGR8_SRGB {
        return "BGR8_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::BGRA8_SRGB {
        return "BGRA8_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::GRAY8_SRGB {
        return "GRAY8_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::GRAYA8_SRGB {
        return "GRAYA8_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::GRAY16_SRGB {
        return "GRAY16_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::GRAYF32_LINEAR {
        return "GRAYF32_LINEAR".to_owned();
    }
    if fmt == &ZenPixelFormat::RGB16_SRGB {
        return "RGB16_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::RGBA16_SRGB {
        return "RGBA16_SRGB".to_owned();
    }
    if fmt == &ZenPixelFormat::RGB8_DISPLAY_P3 {
        return "RGB8_DISPLAY_P3".to_owned();
    }
    if fmt == &ZenPixelFormat::RGBA8_DISPLAY_P3 {
        return "RGBA8_DISPLAY_P3".to_owned();
    }
    if fmt == &ZenPixelFormat::RGB16_DISPLAY_P3 {
        return "RGB16_DISPLAY_P3".to_owned();
    }
    if fmt == &ZenPixelFormat::RGBA16_DISPLAY_P3 {
        return "RGBA16_DISPLAY_P3".to_owned();
    }
    if fmt == &ZenPixelFormat::RGB16_BT2100_PQ {
        return "RGB16_BT2100_PQ".to_owned();
    }
    if fmt == &ZenPixelFormat::RGB16_BT2100_HLG_1000 {
        return "RGB16_BT2100_HLG_1000".to_owned();
    }
    if fmt == &ZenPixelFormat::RGB16_BT2100_HLG_SCENE {
        return "RGB16_BT2100_HLG_SCENE".to_owned();
    }
    if fmt == &ZenPixelFormat::RGBF32_LINEAR {
        return "RGBF32_LINEAR".to_owned();
    }
    if fmt == &ZenPixelFormat::RGBAF32_LINEAR {
        return "RGBAF32_LINEAR".to_owned();
    }
    if fmt == &RGBF32_SRGB {
        return "RGBF32_SRGB".to_owned();
    }
    if fmt == &RGBAF32_SRGB {
        return "RGBAF32_SRGB".to_owned();
    }

    let order = match fmt.layout().order() {
        ChannelOrder::Gray => "GRAY",
        ChannelOrder::GrayAlpha => "GRAYA",
        ChannelOrder::Rgb => "RGB",
        ChannelOrder::Rgba => "RGBA",
        ChannelOrder::Bgr => "BGR",
        ChannelOrder::Bgra => "BGRA",
        ChannelOrder::Cmyk | ChannelOrder::CmykInverted => "CMYK",
        _ => "PIX",
    };
    let bits = match fmt.layout().sample() {
        SampleType::U8 => "8",
        SampleType::U16 => "16",
        SampleType::F16 => "F16",
        SampleType::F32 => "F32",
        SampleType::F64 => "F64",
        _ => "X",
    };
    let space = match fmt.color() {
        ColorSpace::Icc { .. } => "ICC",
        ColorSpace::Cmyk { icc: Some(_), .. } => "ICC",
        ColorSpace::Cmyk { icc: None, .. } => "UNTAGGED",
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Srgb,
            ..
        } => "SRGB",
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Linear,
            ..
        } => "LINEAR",
        ColorSpace::Rgb {
            primaries: Primaries::DisplayP3,
            transfer: Transfer::Srgb,
            ..
        } => "DISPLAY_P3",
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            ..
        } => "BT2100_PQ",
        ColorSpace::Gray {
            transfer: Transfer::Srgb,
            ..
        } => "SRGB",
        ColorSpace::Gray {
            transfer: Transfer::Linear,
            ..
        } => "LINEAR",
        ColorSpace::Untagged { .. } => "UNTAGGED",
        _ => "CUSTOM",
    };
    format!("{order}{bits}_{space}")
}

fn icc_bytes_of(fmt: &ZenPixelFormat) -> Option<&[u8]> {
    match fmt.color() {
        ColorSpace::Icc { profile, .. } => Some(profile.as_ref()),
        ColorSpace::Cmyk {
            icc: Some(profile), ..
        } => Some(profile.as_ref()),
        _ => None,
    }
}

fn require_known_color(fmt: &ZenPixelFormat) -> PyResult<()> {
    match fmt.color() {
        ColorSpace::Untagged { .. } => Err(PyValueError::new_err(
            "refusing untagged color space: specify an explicit PixelFormat",
        )),
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } if matches!(primaries, Primaries::Unknown) || matches!(transfer, Transfer::Unknown) => {
            Err(PyValueError::new_err(
                "refusing RGB format with unknown primaries or transfer",
            ))
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. }
            if matches!(transfer, Transfer::Unknown) =>
        {
            Err(PyValueError::new_err(
                "refusing format with unknown transfer function",
            ))
        }
        ColorSpace::Cmyk { icc: None, .. } => Err(PyValueError::new_err(
            "refusing CMYK image without an ICC profile",
        )),
        _ => Ok(()),
    }
}

/// Immutable pixel format pairing sample layout with an algebraic color space.
#[pyclass(frozen, name = "PixelFormat", module = "zenpixels")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyPixelFormat {
    inner: ZenPixelFormat,
}

impl PyPixelFormat {
    fn from_zen(inner: ZenPixelFormat) -> Self {
        Self { inner }
    }
}

fn resolve_format(obj: &Bound<'_, PyAny>) -> PyResult<ZenPixelFormat> {
    if let Ok(pf) = obj.extract::<PyRef<'_, PyPixelFormat>>() {
        require_known_color(&pf.inner)?;
        return Ok(pf.inner.clone());
    }
    if let Ok(name) = obj.extract::<String>() {
        let fmt = format_from_name(&name)?;
        require_known_color(&fmt)?;
        return Ok(fmt);
    }
    Err(PyTypeError::new_err(
        "format must be a PixelFormat or format name string",
    ))
}

#[pymethods]
impl PyPixelFormat {
    #[classattr]
    #[allow(non_snake_case)]
    fn RGB8_SRGB() -> Self {
        Self::from_zen(ZenPixelFormat::RGB8_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBA8_SRGB() -> Self {
        Self::from_zen(ZenPixelFormat::RGBA8_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn GRAY8_SRGB() -> Self {
        Self::from_zen(ZenPixelFormat::GRAY8_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn GRAY16_SRGB() -> Self {
        Self::from_zen(ZenPixelFormat::GRAY16_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn GRAYF32_LINEAR() -> Self {
        Self::from_zen(ZenPixelFormat::GRAYF32_LINEAR)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGB16_SRGB() -> Self {
        Self::from_zen(ZenPixelFormat::RGB16_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBA16_SRGB() -> Self {
        Self::from_zen(ZenPixelFormat::RGBA16_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGB8_DISPLAY_P3() -> Self {
        Self::from_zen(ZenPixelFormat::RGB8_DISPLAY_P3)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBA8_DISPLAY_P3() -> Self {
        Self::from_zen(ZenPixelFormat::RGBA8_DISPLAY_P3)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGB16_DISPLAY_P3() -> Self {
        Self::from_zen(ZenPixelFormat::RGB16_DISPLAY_P3)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBA16_DISPLAY_P3() -> Self {
        Self::from_zen(ZenPixelFormat::RGBA16_DISPLAY_P3)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGB16_BT2100_PQ() -> Self {
        Self::from_zen(ZenPixelFormat::RGB16_BT2100_PQ)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBF32_LINEAR() -> Self {
        Self::from_zen(ZenPixelFormat::RGBF32_LINEAR)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBAF32_LINEAR() -> Self {
        Self::from_zen(ZenPixelFormat::RGBAF32_LINEAR)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBF32_SRGB() -> Self {
        Self::from_zen(RGBF32_SRGB)
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn RGBAF32_SRGB() -> Self {
        Self::from_zen(RGBAF32_SRGB)
    }

    #[staticmethod]
    fn from_name(name: &str) -> PyResult<Self> {
        Ok(Self::from_zen(format_from_name(name)?))
    }

    /// Return a new PixelFormat governed by an authoritative ICC profile.
    #[pyo3(signature = (icc_bytes, intent = "relative_colorimetric"))]
    fn with_icc(&self, icc_bytes: &[u8], intent: &str) -> PyResult<Self> {
        if icc_bytes.is_empty() {
            return Err(PyValueError::new_err("ICC profile bytes must not be empty"));
        }
        let rendering_intent = parse_intent(intent)?;
        let alpha = self.inner.color().alpha();
        let color = ColorSpace::from_icc(Arc::from(icc_bytes), alpha, rendering_intent)
            .map_err(to_py_val_err)?;
        let fmt = ZenPixelFormat::new(self.inner.layout(), color).map_err(to_py_val_err)?;
        Ok(Self::from_zen(fmt))
    }

    /// Return a new PixelFormat with the given alpha mode.
    fn with_alpha_mode(&self, mode: &str) -> PyResult<Self> {
        let alpha = parse_alpha_mode(mode)?;
        let fmt = self
            .inner
            .clone()
            .with_alpha(alpha)
            .map_err(to_py_val_err)?;
        Ok(Self::from_zen(fmt))
    }

    #[getter]
    fn name(&self) -> String {
        canonical_format_name(&self.inner)
    }

    #[getter]
    fn channels(&self) -> usize {
        self.inner.layout().order().channels()
    }

    #[getter]
    fn sample_type(&self) -> &'static str {
        sample_type_str(self.inner.layout().sample())
    }

    #[getter]
    fn has_alpha(&self) -> bool {
        self.inner.layout().order().has_alpha_slot()
    }

    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        icc_bytes_of(&self.inner).map(|b| PyBytes::new(py, b))
    }

    #[getter]
    fn primaries(&self) -> Option<&'static str> {
        match self.inner.color() {
            ColorSpace::Rgb { primaries, .. } => Some(primaries_str(*primaries)),
            ColorSpace::RgbCustom { .. } => Some("custom"),
            _ => None,
        }
    }

    #[getter]
    fn transfer(&self) -> Option<&'static str> {
        match self.inner.color() {
            ColorSpace::Rgb { transfer, .. }
            | ColorSpace::RgbCustom { transfer, .. }
            | ColorSpace::Gray { transfer, .. } => Some(transfer_str(*transfer)),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!("PixelFormat({})", self.name())
    }

    fn __str__(&self) -> String {
        self.name()
    }
}

#[derive(Clone)]
enum FrameStorage {
    Packed(PixelBuf),
    Planar {
        buf: PlanarBuf,
        format: ZenPixelFormat,
    },
}

fn extract_packed_vec<T: Copy + numpy::Element>(
    arr: &Bound<'_, PyAny>,
    expected_channels: usize,
) -> PyResult<(Vec<T>, u32, u32)> {
    let ro: PyReadonlyArrayDyn<'_, T> = arr.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "array dtype does not match expected format sample type (expected {})",
            std::any::type_name::<T>()
        ))
    })?;
    let shape = ro.shape();
    let (h, w, c) = match shape {
        [h, w] if expected_channels == 1 => (*h, *w, 1usize),
        [h, w, c] if *c == expected_channels => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(format!(
                "array shape {shape:?} is incompatible with {expected_channels}-channel packed format"
            )));
        }
    };
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("image dimensions must be non-zero"));
    }
    let w_u32 = u32::try_from(w).map_err(|_| PyValueError::new_err("width exceeds u32"))?;
    let h_u32 = u32::try_from(h).map_err(|_| PyValueError::new_err("height exceeds u32"))?;

    let view = ro.as_array();
    let total = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(c))
        .ok_or_else(|| PyValueError::new_err("buffer size overflow"))?;

    if view.is_standard_layout()
        && let Some(slice) = view.as_slice()
        && slice.len() == total
    {
        return Ok((slice.to_vec(), w_u32, h_u32));
    }

    let mut out = Vec::with_capacity(total);
    if shape.len() == 2 {
        for y in 0..h {
            for x in 0..w {
                out.push(view[[y, x]]);
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                for ch in 0..c {
                    out.push(view[[y, x, ch]]);
                }
            }
        }
    }
    Ok((out, w_u32, h_u32))
}

fn extract_planar_f32(
    arr: &Bound<'_, PyAny>,
    fmt: &ZenPixelFormat,
    orient: Orientation,
) -> PyResult<PlanarBuf> {
    if fmt.layout().sample() != SampleType::F32 || fmt.layout().order().channels() != 3 {
        return Err(PyValueError::new_err(
            "planar=True requires a 3-channel f32 PixelFormat (e.g. RGBF32_LINEAR or RGBF32_SRGB)",
        ));
    }
    let ro: PyReadonlyArrayDyn<'_, f32> = arr
        .extract()
        .map_err(|_| PyValueError::new_err("planar=True requires a float32 NumPy array"))?;
    let shape = ro.shape();
    let (h, w) = match shape {
        [3, h, w] => (*h, *w),
        _ => {
            return Err(PyValueError::new_err(format!(
                "planar=True requires shape (3, H, W), got {shape:?}"
            )));
        }
    };
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("image dimensions must be non-zero"));
    }
    let w_u32 = u32::try_from(w).map_err(|_| PyValueError::new_err("width exceeds u32"))?;
    let h_u32 = u32::try_from(h).map_err(|_| PyValueError::new_err("height exceeds u32"))?;
    let plane_len = w
        .checked_mul(h)
        .ok_or_else(|| PyValueError::new_err("plane size overflow"))?;

    let view = ro.as_array();
    let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
    let mut planes = Vec::with_capacity(3);
    if view.is_standard_layout()
        && let Some(slice) = view.as_slice()
        && slice.len() == plane_len * 3
    {
        for (idx, role) in roles.into_iter().enumerate() {
            let start = idx * plane_len;
            let p_vec = slice[start..start + plane_len].to_vec();
            let pb = PlaneBuf::from_samples(
                p_vec,
                w_u32,
                h_u32,
                PlaneFormat::new(role, SampleType::F32),
            )
            .map_err(to_py_val_err)?;
            planes.push(pb);
        }
    } else {
        for (idx, role) in roles.into_iter().enumerate() {
            let mut p_vec = Vec::with_capacity(plane_len);
            for y in 0..h {
                for x in 0..w {
                    p_vec.push(view[[idx, y, x]]);
                }
            }
            let pb = PlaneBuf::from_samples(
                p_vec,
                w_u32,
                h_u32,
                PlaneFormat::new(role, SampleType::F32),
            )
            .map_err(to_py_val_err)?;
            planes.push(pb);
        }
    }

    let mut planar_buf = PlanarBuf::new(w_u32, h_u32, planes)
        .map_err(to_py_val_err)?
        .with_color(fmt.color().clone());
    planar_buf.set_orientation(orient);
    Ok(planar_buf)
}

fn packed_from_planar(buf: &PlanarBuf, fmt: &ZenPixelFormat) -> PyResult<PixelBuf> {
    if matches!(fmt.color(), ColorSpace::Rgb { .. }) {
        let view = buf.as_view();
        if let Ok(reconstructed) =
            reconstruct_planar_f32(&view, &PlanarReconstructionOptions::nearest())
        {
            return Ok(reconstructed);
        }
    }
    let w = buf.width();
    let h = buf.height();
    let plane_count = buf.planes().len();
    if plane_count != 3 {
        return Err(PyValueError::new_err(
            "expected 3-plane planar buffer for RGB reconstruction",
        ));
    }
    let mut interleaved = Vec::with_capacity((w as usize) * (h as usize) * 3);
    let r_plane = &buf.planes()[0];
    let g_plane = &buf.planes()[1];
    let b_plane = &buf.planes()[2];
    for y in 0..h {
        let r_row = read_f32_row(r_plane.row(y));
        let g_row = read_f32_row(g_plane.row(y));
        let b_row = read_f32_row(b_plane.row(y));
        for x in 0..(w as usize) {
            interleaved.push(r_row[x]);
            interleaved.push(g_row[x]);
            interleaved.push(b_row[x]);
        }
    }
    let mut packed = PixelBuf::from_typed(interleaved, w, h, fmt.clone()).map_err(to_py_val_err)?;
    packed.set_orientation(buf.orientation());
    Ok(packed)
}

fn planar_from_packed_f32(buf: &PixelBuf) -> PyResult<PlanarBuf> {
    let fmt = buf.format();
    if fmt.layout().sample() != SampleType::F32 || fmt.layout().order().channels() != 3 {
        return Err(PyValueError::new_err(
            "planar output requires a 3-channel f32 PixelFormat",
        ));
    }
    let w = buf.width();
    let h = buf.height();
    let n = (w as usize) * (h as usize);
    let mut r_vec = Vec::with_capacity(n);
    let mut g_vec = Vec::with_capacity(n);
    let mut b_vec = Vec::with_capacity(n);
    for y in 0..h {
        let row = read_f32_row(buf.row(y));
        for px in row.as_chunks::<3>().0 {
            r_vec.push(px[0]);
            g_vec.push(px[1]);
            b_vec.push(px[2]);
        }
    }
    let planes = vec![
        PlaneBuf::from_samples(r_vec, w, h, PlaneFormat::new(PlaneRole::R, SampleType::F32))
            .map_err(to_py_val_err)?,
        PlaneBuf::from_samples(g_vec, w, h, PlaneFormat::new(PlaneRole::G, SampleType::F32))
            .map_err(to_py_val_err)?,
        PlaneBuf::from_samples(b_vec, w, h, PlaneFormat::new(PlaneRole::B, SampleType::F32))
            .map_err(to_py_val_err)?,
    ];
    let mut planar = PlanarBuf::new(w, h, planes)
        .map_err(to_py_val_err)?
        .with_color(fmt.color().clone());
    planar.set_orientation(buf.orientation());
    Ok(planar)
}

fn read_u16_row(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes(*b))
        .collect()
}

fn read_f32_row(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect()
}

fn packed_to_numpy<'py>(py: Python<'py>, buf: &PixelBuf) -> PyResult<Bound<'py, PyAny>> {
    let w = buf.width() as usize;
    let h = buf.height() as usize;
    let c = buf.format().layout().order().channels();
    let shape: Vec<usize> = if c == 1 { vec![h, w] } else { vec![h, w, c] };
    let total = h * w * c;

    match buf.format().layout().sample() {
        SampleType::U8 => {
            let mut out = Vec::with_capacity(total);
            for y in 0..buf.height() {
                out.extend_from_slice(buf.row(y));
            }
            let arr = ArrayD::from_shape_vec(shape, out).map_err(to_py_val_err)?;
            Ok(arr.into_pyarray(py).into_any())
        }
        SampleType::U16 => {
            let mut out = Vec::with_capacity(total);
            for y in 0..buf.height() {
                if let Ok(row) = buf.row_samples::<u16>(y) {
                    out.extend_from_slice(row);
                } else {
                    out.extend(read_u16_row(buf.row(y)));
                }
            }
            let arr = ArrayD::from_shape_vec(shape, out).map_err(to_py_val_err)?;
            Ok(arr.into_pyarray(py).into_any())
        }
        SampleType::F32 => {
            let mut out = Vec::with_capacity(total);
            for y in 0..buf.height() {
                if let Ok(row) = buf.row_samples::<f32>(y) {
                    out.extend_from_slice(row);
                } else {
                    out.extend(read_f32_row(buf.row(y)));
                }
            }
            let arr = ArrayD::from_shape_vec(shape, out).map_err(to_py_val_err)?;
            Ok(arr.into_pyarray(py).into_any())
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported sample type for NumPy export: {other:?}"
        ))),
    }
}

fn planar_to_numpy<'py>(py: Python<'py>, buf: &PlanarBuf) -> PyResult<Bound<'py, PyAny>> {
    let w = buf.width() as usize;
    let h = buf.height() as usize;
    let p_count = buf.planes().len();
    let mut out = Vec::with_capacity(p_count * h * w);
    for plane in buf.planes() {
        for y in 0..plane.height() {
            out.extend(read_f32_row(plane.row(y)));
        }
    }
    let arr = ArrayD::from_shape_vec(vec![p_count, h, w], out).map_err(to_py_val_err)?;
    Ok(arr.into_pyarray(py).into_any())
}

fn parse_policy(
    policy: &str,
    services: &ColorServices,
    alpha_matte: Option<(f32, f32, f32)>,
) -> PyResult<ConvertPolicy> {
    let base = match policy.trim().to_ascii_lowercase().as_str() {
        "lossless" => ConvertPolicy::lossless(),
        "working_linear" => ConvertPolicy::working_linear(),
        "permissive" => ConvertPolicy::permissive(),
        "codec_fit" => ConvertPolicy::codec_fit(),
        "canvas_render" => ConvertPolicy::canvas_render(),
        "display_sdr" => ConvertPolicy::display_sdr_bt2408(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown conversion policy: {other:?}"
            )));
        }
    };
    let mut configured = base
        .with_color_services(services)
        .with_icc_substitution(false);
    if let Some((r, g, b)) = alpha_matte {
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            return Err(PyValueError::new_err(
                "alpha_matte components must be finite",
            ));
        }
        configured = configured.with_alpha(AlphaPolicy::CompositeOnto(Color::linear(
            [r, g, b],
            Primaries::Bt709,
        )));
    }
    Ok(configured)
}

fn convert_packed_with_policy(
    src: &PixelBuf,
    target: &ZenPixelFormat,
    conv_policy: &ConvertPolicy,
    alpha_matte: Option<(f32, f32, f32)>,
) -> PyResult<PixelBuf> {
    require_known_color(src.format())?;
    require_known_color(target)?;

    let view = src.as_view();
    match view.convert_to(target, conv_policy) {
        Ok(out) => Ok(out),
        Err(first_err) => {
            // If ICC-tagged RGBA is dropping alpha onto an explicit matte, convert ICC -> linear RGBA
            // first and then composite onto the matte into the final target.
            let src_has_icc = icc_bytes_of(src.format()).is_some();
            let dropping_alpha = src.format().color().alpha() != AlphaMode::None
                && target.color().alpha() == AlphaMode::None;
            if src_has_icc && dropping_alpha && alpha_matte.is_some() {
                let linear_rgba = view
                    .convert_to(&ZenPixelFormat::RGBAF32_LINEAR, conv_policy)
                    .map_err(to_py_val_err)?;
                let mut out = linear_rgba
                    .as_view()
                    .convert_to(target, conv_policy)
                    .map_err(to_py_val_err)?;
                out.set_orientation(src.orientation());
                Ok(out)
            } else {
                Err(to_py_val_err(first_err))
            }
        }
    }
}

/// Color-tagged image frame backing either packed (`PixelBuf`) or 3-plane `f32` (`PlanarBuf`) data.
#[pyclass(name = "Frame", module = "zenpixels")]
#[derive(Clone)]
pub struct PyFrame {
    storage: FrameStorage,
}

impl PyFrame {
    fn format_ref(&self) -> &ZenPixelFormat {
        match &self.storage {
            FrameStorage::Packed(buf) => buf.format(),
            FrameStorage::Planar { format, .. } => format,
        }
    }

    fn orientation_val(&self) -> Orientation {
        match &self.storage {
            FrameStorage::Packed(buf) => buf.orientation(),
            FrameStorage::Planar { buf, .. } => buf.orientation(),
        }
    }
}

#[pymethods]
impl PyFrame {
    /// Construct a Frame from a NumPy array with an explicit color-tagged PixelFormat.
    #[staticmethod]
    #[pyo3(signature = (arr, *, format, planar = false, orientation = 1))]
    fn from_numpy(
        arr: &Bound<'_, PyAny>,
        format: &Bound<'_, PyAny>,
        planar: bool,
        orientation: u8,
    ) -> PyResult<Self> {
        let orient = Orientation::from_exif(orientation).ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid EXIF orientation {orientation} (expected 1..=8)"
            ))
        })?;
        let fmt = resolve_format(format)?;

        if planar {
            let planar_buf = extract_planar_f32(arr, &fmt, orient)?;
            return Ok(Self {
                storage: FrameStorage::Planar {
                    buf: planar_buf,
                    format: fmt,
                },
            });
        }

        let channels = fmt.layout().order().channels();
        let mut buf = match fmt.layout().sample() {
            SampleType::U8 => {
                let (data, w, h) = extract_packed_vec::<u8>(arr, channels)?;
                PixelBuf::from_typed(data, w, h, fmt).map_err(to_py_val_err)?
            }
            SampleType::U16 => {
                let (data, w, h) = extract_packed_vec::<u16>(arr, channels)?;
                PixelBuf::from_typed(data, w, h, fmt).map_err(to_py_val_err)?
            }
            SampleType::F32 => {
                let (data, w, h) = extract_packed_vec::<f32>(arr, channels)?;
                PixelBuf::from_typed(data, w, h, fmt).map_err(to_py_val_err)?
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported sample type {other:?}"
                )));
            }
        };
        buf.set_orientation(orient);
        Ok(Self {
            storage: FrameStorage::Packed(buf),
        })
    }

    /// Construct a Frame from a PyTorch tensor (zero-copy CPU numpy bridge).
    #[staticmethod]
    #[pyo3(signature = (tensor, *, format, planar = None, orientation = 1))]
    fn from_torch(
        py: Python<'_>,
        tensor: &Bound<'_, PyAny>,
        format: &Bound<'_, PyAny>,
        planar: Option<bool>,
        orientation: u8,
    ) -> PyResult<Self> {
        let torch = py.import("torch")?;
        let tensor_cls = torch.getattr("Tensor")?;
        if !tensor.is_instance(&tensor_cls)? {
            return Err(PyTypeError::new_err(
                "from_torch expects a torch.Tensor instance",
            ));
        }
        let arr = tensor
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("contiguous")?
            .call_method0("numpy")?;

        let detected_planar = match planar {
            Some(p) => p,
            None => {
                let ndim: usize = tensor.getattr("ndim")?.extract()?;
                let shape: Vec<usize> = tensor.getattr("shape")?.extract()?;
                let f32_dtype = torch.getattr("float32")?;
                let dtype = tensor.getattr("dtype")?;
                ndim == 3 && shape.first() == Some(&3) && dtype.eq(&f32_dtype)?
            }
        };
        Self::from_numpy(&arr, format, detected_planar, orientation)
    }

    /// Construct a Frame from a Pillow Image, preserving ICC profiles and EXIF orientation tag 274.
    #[staticmethod]
    fn from_pil(py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mode: String = img.getattr("mode")?.extract()?;
        let info = img.getattr("info")?;
        let icc_obj = info.call_method1("get", ("icc_profile",))?;
        let icc_bytes: Option<Vec<u8>> = if icc_obj.is_none() {
            None
        } else {
            let b: Vec<u8> = icc_obj.extract()?;
            if b.is_empty() { None } else { Some(b) }
        };

        let base_fmt = match mode.as_str() {
            "L" => ZenPixelFormat::GRAY8_SRGB,
            "RGB" => ZenPixelFormat::RGB8_SRGB,
            "RGBA" => ZenPixelFormat::RGBA8_SRGB,
            "I;16" => ZenPixelFormat::GRAY16_SRGB,
            "CMYK" => {
                let Some(icc) = icc_bytes.as_deref() else {
                    return Err(PyValueError::new_err(
                        "refusing CMYK PIL.Image without an icc_profile (color honesty)",
                    ));
                };
                ZenPixelFormat::cmyk8(Some(Arc::from(icc))).map_err(to_py_val_err)?
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported PIL image mode: {other:?}"
                )));
            }
        };

        let fmt = if mode != "CMYK" {
            if let Some(icc) = icc_bytes.as_deref() {
                let alpha = base_fmt.color().alpha();
                let color = ColorSpace::from_icc(
                    Arc::from(icc),
                    alpha,
                    RenderingIntent::RelativeColorimetric,
                )
                .map_err(to_py_val_err)?;
                ZenPixelFormat::new(base_fmt.layout(), color).map_err(to_py_val_err)?
            } else {
                base_fmt
            }
        } else {
            base_fmt
        };

        let mut orientation: u8 = 1;
        if let Ok(exif) = img.call_method0("getexif")
            && !exif.is_none()
            && let Ok(tag_val) = exif.call_method1("get", (274u16, 1u8))
            && let Ok(v) = tag_val.extract::<u8>()
            && (1..=8).contains(&v)
        {
            orientation = v;
        }

        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (img,))?;
        let py_fmt = Py::new(py, PyPixelFormat::from_zen(fmt))?;
        Self::from_numpy(&arr, py_fmt.bind(py).as_any(), false, orientation)
    }

    /// Export to a NumPy array: (H, W) gray, (H, W, C) packed, or (3, H, W) float32 planar.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.storage {
            FrameStorage::Packed(buf) => packed_to_numpy(py, buf),
            FrameStorage::Planar { buf, .. } => planar_to_numpy(py, buf),
        }
    }

    /// Export to a PyTorch CPU tensor sharing memory with the NumPy array.
    fn to_torch<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let torch = py.import("torch")?;
        let arr = self.to_numpy(py)?;
        torch.call_method1("from_numpy", (arr,))
    }

    /// Export to a Pillow Image, preserving ICC profile and non-identity EXIF orientation tag 274.
    fn to_pil<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let packed_buf = match &self.storage {
            FrameStorage::Packed(buf) => buf.clone(),
            FrameStorage::Planar { buf, format } => packed_from_planar(buf, format)?,
        };
        let fmt = packed_buf.format();
        let sample = fmt.layout().sample();
        let order = fmt.layout().order();

        let pil_mode: Option<&str> = match (sample, order) {
            (SampleType::U8, ChannelOrder::Gray) => Some("L"),
            (SampleType::U8, ChannelOrder::Rgb) => Some("RGB"),
            (SampleType::U8, ChannelOrder::Rgba) => Some("RGBA"),
            (SampleType::U8, ChannelOrder::Cmyk | ChannelOrder::CmykInverted) => Some("CMYK"),
            (SampleType::U16, ChannelOrder::Gray) => None, // Pillow infers "I;16" from uint16 2D array
            _ => {
                return Err(PyValueError::new_err(format!(
                    "format {} cannot be exported directly to PIL.Image; convert to RGB8_SRGB, RGBA8_SRGB, GRAY8_SRGB, or GRAY16_SRGB first",
                    canonical_format_name(fmt)
                )));
            }
        };

        let arr = packed_to_numpy(py, &packed_buf)?;
        let pil_image = py.import("PIL.Image")?;
        let img = match pil_mode {
            Some(mode) => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("mode", mode)?;
                pil_image.call_method("fromarray", (arr,), Some(&kwargs))?
            }
            None => pil_image.call_method1("fromarray", (arr,))?,
        };

        if let Some(icc) = icc_bytes_of(fmt) {
            img.getattr("info")?
                .set_item("icc_profile", PyBytes::new(py, icc))?;
        }

        let orient = packed_buf.orientation();
        if !orient.is_identity() {
            let exif = img.call_method0("getexif")?;
            exif.set_item(274u16, orient.to_exif())?;
            let exif_bytes = exif.call_method0("tobytes")?;
            img.getattr("info")?.set_item("exif", exif_bytes)?;
        }

        Ok(img)
    }

    /// Convert pixel format/color space using zenpixels-convert and pure-Rust Lcms.
    #[pyo3(signature = (target, *, policy = "lossless", alpha_matte = None, planar = None))]
    fn convert_to(
        &self,
        target: &Bound<'_, PyAny>,
        policy: &str,
        alpha_matte: Option<(f32, f32, f32)>,
        planar: Option<bool>,
    ) -> PyResult<Self> {
        let target_fmt = resolve_format(target)?;
        let services = ColorServices::with_cms_binding(Lcms::binding());
        let conv_policy = parse_policy(policy, &services, alpha_matte)?;

        let want_planar = planar.unwrap_or(false);
        let src_packed = match &self.storage {
            FrameStorage::Packed(buf) => buf.clone(),
            FrameStorage::Planar { buf, format } => packed_from_planar(buf, format)?,
        };

        let converted_packed = if src_packed.format() == &target_fmt && alpha_matte.is_none() {
            src_packed
        } else {
            convert_packed_with_policy(&src_packed, &target_fmt, &conv_policy, alpha_matte)?
        };

        if want_planar {
            let planar_buf = planar_from_packed_f32(&converted_packed)?;
            Ok(Self {
                storage: FrameStorage::Planar {
                    buf: planar_buf,
                    format: target_fmt,
                },
            })
        } else {
            Ok(Self {
                storage: FrameStorage::Packed(converted_packed),
            })
        }
    }

    /// Crop a rectangular region (x, y, width, height) from this Frame.
    fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> PyResult<Self> {
        let rect = PixelRect::new(x, y, width, height);
        match &self.storage {
            FrameStorage::Packed(buf) => {
                // Validate via crop_view and build owned cropped buffer via into_crop.
                let _ = buf.crop_view(rect).map_err(to_py_val_err)?;
                let cropped = buf.clone().into_crop(rect).map_err(to_py_val_err)?;
                Ok(Self {
                    storage: FrameStorage::Packed(cropped),
                })
            }
            FrameStorage::Planar { buf, format } => {
                let _ = buf.crop_view(rect).map_err(to_py_val_err)?;
                let cropped = buf.clone().into_crop(rect).map_err(to_py_val_err)?;
                Ok(Self {
                    storage: FrameStorage::Planar {
                        buf: cropped,
                        format: format.clone(),
                    },
                })
            }
        }
    }

    /// Return a copy of this Frame tagged with EXIF orientation 1..=8.
    fn with_orientation(&self, exif_tag: u8) -> PyResult<Self> {
        let orient = Orientation::from_exif(exif_tag).ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid EXIF orientation {exif_tag} (expected 1..=8)"
            ))
        })?;
        let mut next = self.clone();
        match &mut next.storage {
            FrameStorage::Packed(buf) => buf.set_orientation(orient),
            FrameStorage::Planar { buf, .. } => buf.set_orientation(orient),
        }
        Ok(next)
    }

    /// Physically bake this Frame's pending EXIF orientation into its pixels (yielding orientation 1).
    fn apply_orientation(&self) -> PyResult<Self> {
        match &self.storage {
            FrameStorage::Packed(buf) => {
                let baked = bake_orientation(&buf.as_view()).map_err(to_py_val_err)?;
                Ok(Self {
                    storage: FrameStorage::Packed(baked),
                })
            }
            FrameStorage::Planar { buf, format } => {
                let orient = buf.orientation();
                if orient.is_identity() {
                    return Ok(self.clone());
                }
                let w = buf.width();
                let h = buf.height();
                let (ow, oh) = orient.output_dimensions(w, h);
                let mut out_planes = Vec::with_capacity(buf.planes().len());
                for plane in buf.planes() {
                    let mut dst = vec![0.0f32; (ow as usize) * (oh as usize)];
                    for sy in 0..h {
                        let row = read_f32_row(plane.row(sy));
                        for sx in 0..w {
                            let (dx, dy) = orient.map_pixel_coordinates((sx, sy), (w, h));
                            dst[(dy as usize) * (ow as usize) + (dx as usize)] = row[sx as usize];
                        }
                    }
                    let pb = PlaneBuf::from_samples(dst, ow, oh, plane.format())
                        .map_err(to_py_val_err)?;
                    out_planes.push(pb);
                }
                let mut out_planar = PlanarBuf::new(ow, oh, out_planes).map_err(to_py_val_err)?;
                if let Some(color) = buf.color() {
                    out_planar = out_planar.with_color(color.clone());
                }
                out_planar.set_orientation(Orientation::Identity);
                Ok(Self {
                    storage: FrameStorage::Planar {
                        buf: out_planar,
                        format: format.clone(),
                    },
                })
            }
        }
    }

    /// Cross-wheel zero-coupling metadata interchange protocol.
    fn __zenpixels_meta__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fmt = self.format_ref();
        let dict = PyDict::new(py);
        dict.set_item("width", self.width())?;
        dict.set_item("height", self.height())?;
        dict.set_item("is_planar", self.is_planar())?;
        dict.set_item("sample_type", sample_type_str(fmt.layout().sample()))?;
        dict.set_item("channels", fmt.layout().order().channels())?;
        dict.set_item("format_name", canonical_format_name(fmt))?;
        match icc_bytes_of(fmt) {
            Some(bytes) => dict.set_item("icc_profile", PyBytes::new(py, bytes))?,
            None => dict.set_item("icc_profile", py.None())?,
        }
        dict.set_item("orientation", self.orientation_val().to_exif())?;
        dict.set_item("array", self.to_numpy(py)?)?;
        Ok(dict)
    }

    #[getter]
    fn width(&self) -> u32 {
        match &self.storage {
            FrameStorage::Packed(buf) => buf.width(),
            FrameStorage::Planar { buf, .. } => buf.width(),
        }
    }

    #[getter]
    fn height(&self) -> u32 {
        match &self.storage {
            FrameStorage::Packed(buf) => buf.height(),
            FrameStorage::Planar { buf, .. } => buf.height(),
        }
    }

    #[getter]
    fn format(&self) -> PyPixelFormat {
        PyPixelFormat::from_zen(self.format_ref().clone())
    }

    #[getter]
    fn is_planar(&self) -> bool {
        matches!(self.storage, FrameStorage::Planar { .. })
    }

    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        icc_bytes_of(self.format_ref()).map(|b| PyBytes::new(py, b))
    }

    #[getter]
    fn orientation(&self) -> u8 {
        self.orientation_val().to_exif()
    }

    fn __repr__(&self) -> String {
        let layout = if self.is_planar() { "planar" } else { "packed" };
        format!(
            "Frame({}x{}, {}, {}, orientation={})",
            self.width(),
            self.height(),
            canonical_format_name(self.format_ref()),
            layout,
            self.orientation()
        )
    }
}

/// Return built-in standard ICC profile bytes ("display_p3", "display_p3_v2", "adobe_rgb", "bt2020").
#[pyfunction]
fn builtin_icc_profile<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
    let bytes: &[u8] = match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "display_p3" | "display_p3_v4" | "p3" => icc_profiles::DISPLAY_P3_V4,
        "display_p3_v2" => icc_profiles::DISPLAY_P3_V2,
        "adobe_rgb" | "adobergb" => icc_profiles::ADOBE_RGB,
        "bt2020" | "rec2020" => {
            icc_profiles::bundled_icc_profile(Primaries::Bt2020, Transfer::Bt709)
                .ok_or_else(|| PyValueError::new_err("BT.2020 ICC profile unavailable"))?
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown built-in ICC profile: {other:?}"
            )));
        }
    };
    Ok(PyBytes::new(py, bytes))
}

#[pymodule]
fn _zenpixels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPixelFormat>()?;
    m.add_class::<PyFrame>()?;
    m.add_function(wrap_pyfunction!(builtin_icc_profile, m)?)?;
    Ok(())
}
