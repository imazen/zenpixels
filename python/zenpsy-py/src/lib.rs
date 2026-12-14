#![forbid(unsafe_code)]

use std::num::NonZeroUsize;
use std::sync::Arc;

use numpy::ndarray::ArrayD;
use numpy::{IntoPyArray, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use zenpixels::{
    ColorSpace, Orientation, PixelBuf, PixelFormat as ZenPixelFormat, PixelRect, PlanarBuf,
    PlaneBuf, PlaneFormat, PlaneRole, RenderingIntent, SampleLayout, SampleType,
};
use zenpsy_api::convert::{to_linear_bt709, to_srgb8};
use zenpsy_api::cues::{
    CueEvaluation as ZenCueEvaluation, CueKind, CueModel, CueScale, CueSpec, CueView as ZenCueView,
    PrecomputedCues as ZenPrecomputedCues, RegionKind, SemanticRegion as ZenSemanticRegion,
    analyze_cues as zen_analyze_cues,
};
use zenpsy_api::helpers::{Assessment, MapData, RgbData, extract_rgb, validate_map_request};
use zenpsy_api::resource::{
    FrameSpec, MemoryFormula, MetricCostProfile, OperationKind, ResourcePlan as ZenResourcePlan,
    ResourceQuery, ScaleLayout,
};
use zenpsy_api::{
    Backend, Direction, ErrorKind, EvalOpts, Evaluation as ZenEvaluation, EvaluationRef, FrameView,
    MapGrid, MapNormalization, MapRequest, MapView as ZenMapView, Metric, MetricError, MetricId,
    MetricResult, PatchSession as ZenPatchSession, PreparePatchSession, PrepareReference,
    PrepareRegion, PreparedPatchSession, PreparedReference as ZenPreparedReference, ScoreScale,
    ScoreSpec as ZenScoreSpec, SpatialPooling, WarmReference, fail, implementation,
    plan_prepare as zen_plan_prepare, plan_score as zen_plan_score,
    prepare_reference as zen_prepare_reference, score as zen_score,
};

const RGBF32_SRGB: ZenPixelFormat =
    ZenPixelFormat::new_const(SampleLayout::RGBF32, ColorSpace::SRGB);
const RGBAF32_SRGB: ZenPixelFormat =
    ZenPixelFormat::new_const(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA);

fn to_py_val_err(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

// ============================================================================
// Format & String Helpers
// ============================================================================

fn format_from_name(name: &str) -> PyResult<ZenPixelFormat> {
    let key = name.trim().to_ascii_uppercase().replace('-', "_");
    match key.as_str() {
        "RGB8_SRGB" | "RGB8_ICC" => Ok(ZenPixelFormat::RGB8_SRGB),
        "RGBA8_SRGB" | "RGBA8_ICC" => Ok(ZenPixelFormat::RGBA8_SRGB),
        "BGR8_SRGB" => Ok(ZenPixelFormat::BGR8_SRGB),
        "BGRA8_SRGB" => Ok(ZenPixelFormat::BGRA8_SRGB),
        "GRAY8_SRGB" | "GRAY8_ICC" => Ok(ZenPixelFormat::GRAY8_SRGB),
        "GRAYA8_SRGB" => Ok(ZenPixelFormat::GRAYA8_SRGB),
        "GRAY16_SRGB" | "GRAY16_ICC" => Ok(ZenPixelFormat::GRAY16_SRGB),
        "GRAYF32_LINEAR" => Ok(ZenPixelFormat::GRAYF32_LINEAR),
        "RGB16_SRGB" | "RGB16_ICC" => Ok(ZenPixelFormat::RGB16_SRGB),
        "RGBA16_SRGB" | "RGBA16_ICC" => Ok(ZenPixelFormat::RGBA16_SRGB),
        "RGB8_DISPLAY_P3" => Ok(ZenPixelFormat::RGB8_DISPLAY_P3),
        "RGBA8_DISPLAY_P3" => Ok(ZenPixelFormat::RGBA8_DISPLAY_P3),
        "RGB16_DISPLAY_P3" => Ok(ZenPixelFormat::RGB16_DISPLAY_P3),
        "RGBA16_DISPLAY_P3" => Ok(ZenPixelFormat::RGBA16_DISPLAY_P3),
        "RGB16_BT2100_PQ" => Ok(ZenPixelFormat::RGB16_BT2100_PQ),
        "RGB16_BT2100_HLG_1000" => Ok(ZenPixelFormat::RGB16_BT2100_HLG_1000),
        "RGB16_BT2100_HLG_SCENE" => Ok(ZenPixelFormat::RGB16_BT2100_HLG_SCENE),
        "RGBF32_LINEAR" | "RGBF32_ICC" => Ok(ZenPixelFormat::RGBF32_LINEAR),
        "RGBAF32_LINEAR" | "RGBAF32_ICC" => Ok(ZenPixelFormat::RGBAF32_LINEAR),
        "RGBF32_SRGB" => Ok(RGBF32_SRGB),
        "RGBAF32_SRGB" => Ok(RGBAF32_SRGB),
        _ => Err(PyValueError::new_err(format!(
            "unknown pixel format name: {name:?}"
        ))),
    }
}

fn resolve_format_arg(obj: &Bound<'_, PyAny>) -> PyResult<ZenPixelFormat> {
    if let Ok(name) = obj.extract::<String>() {
        return format_from_name(&name);
    }
    if obj.hasattr("name")? {
        let name: String = obj.getattr("name")?.extract()?;
        let base = format_from_name(&name)?;
        if obj.hasattr("icc_profile")? {
            let icc_obj = obj.getattr("icc_profile")?;
            if !icc_obj.is_none() {
                let icc: Vec<u8> = icc_obj.extract()?;
                if !icc.is_empty() {
                    let color = ColorSpace::from_icc(
                        Arc::from(icc),
                        base.color().alpha(),
                        RenderingIntent::RelativeColorimetric,
                    )
                    .map_err(to_py_val_err)?;
                    return ZenPixelFormat::new(base.layout(), color).map_err(to_py_val_err);
                }
            }
        }
        return Ok(base);
    }
    Err(PyTypeError::new_err(
        "format must be a format name string or PixelFormat",
    ))
}

fn direction_str(d: Direction) -> &'static str {
    match d {
        Direction::Higher => "higher",
        Direction::Lower => "lower",
        Direction::Unordered => "unordered",
        _ => "unknown",
    }
}

fn parse_direction(s: &str) -> PyResult<Direction> {
    match s.trim().to_ascii_lowercase().as_str() {
        "higher" => Ok(Direction::Higher),
        "lower" => Ok(Direction::Lower),
        "unordered" => Ok(Direction::Unordered),
        other => Err(PyValueError::new_err(format!(
            "unknown direction: {other:?}"
        ))),
    }
}

fn score_scale_str(s: ScoreScale) -> &'static str {
    match s {
        ScoreScale::Unspecified => "unspecified",
        ScoreScale::Psychophysical => "psychophysical",
        ScoreScale::PerceptualDistance => "perceptual_distance",
        ScoreScale::LinearEnergy => "linear_energy",
        _ => "unknown",
    }
}

fn parse_score_scale(s: &str) -> PyResult<ScoreScale> {
    match s.trim().to_ascii_lowercase().as_str() {
        "unspecified" => Ok(ScoreScale::Unspecified),
        "psychophysical" => Ok(ScoreScale::Psychophysical),
        "perceptual_distance" => Ok(ScoreScale::PerceptualDistance),
        "linear_energy" => Ok(ScoreScale::LinearEnergy),
        other => Err(PyValueError::new_err(format!(
            "unknown score scale: {other:?}"
        ))),
    }
}

fn map_norm_str(n: MapNormalization) -> &'static str {
    match n {
        MapNormalization::Unspecified => "unspecified",
        MapNormalization::Density => "density",
        MapNormalization::AdditiveShare => "additive_share",
        MapNormalization::DiagnosticField => "diagnostic_field",
        _ => "unknown",
    }
}

fn parse_map_norm(s: &str) -> PyResult<MapNormalization> {
    match s.trim().to_ascii_lowercase().as_str() {
        "unspecified" => Ok(MapNormalization::Unspecified),
        "density" => Ok(MapNormalization::Density),
        "additive_share" => Ok(MapNormalization::AdditiveShare),
        "diagnostic_field" => Ok(MapNormalization::DiagnosticField),
        other => Err(PyValueError::new_err(format!(
            "unknown map normalization: {other:?}"
        ))),
    }
}

fn spatial_pooling_str(p: SpatialPooling) -> String {
    match p {
        SpatialPooling::Unspecified => "unspecified".to_owned(),
        SpatialPooling::Mean => "mean".to_owned(),
        SpatialPooling::Max => "max".to_owned(),
        SpatialPooling::Lp(k) => format!("lp({k})"),
        _ => "unknown".to_owned(),
    }
}

fn parse_spatial_pooling(s: &str) -> PyResult<SpatialPooling> {
    let low = s.trim().to_ascii_lowercase();
    match low.as_str() {
        "unspecified" => Ok(SpatialPooling::Unspecified),
        "mean" => Ok(SpatialPooling::Mean),
        "max" => Ok(SpatialPooling::Max),
        other => {
            if let Some(inner) = other.strip_prefix("lp(").and_then(|v| v.strip_suffix(')'))
                && let Ok(p) = inner.trim().parse::<u8>()
                && p > 0
            {
                return Ok(SpatialPooling::Lp(p));
            }
            Err(PyValueError::new_err(format!(
                "unknown spatial pooling: {s:?}"
            )))
        }
    }
}

fn operation_str(op: OperationKind) -> &'static str {
    match op {
        OperationKind::Evaluate => "evaluate",
        OperationKind::PrepareReference => "prepare_reference",
        OperationKind::WarmEvaluate => "warm_evaluate",
        OperationKind::PrepareRegion { .. } => "prepare_region",
        OperationKind::WarmRegionEvaluate { .. } => "warm_region_evaluate",
        OperationKind::PreparePatchSession => "prepare_patch_session",
        OperationKind::PatchProbe { .. } => "patch_probe",
        OperationKind::AnalyzeCues => "analyze_cues",
        _ => "other",
    }
}

fn parse_cue_kind(kind: &str) -> PyResult<CueKind> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "saliency" | "cue.saliency" => Ok(CueKind::Saliency),
        "person_matte" | "cue.person_matte" => Ok(CueKind::PersonMatte),
        "subject_matte" | "cue.subject_matte" => Ok(CueKind::SubjectMatte),
        "text_mask" | "cue.text_mask" => Ok(CueKind::TextMask),
        "edge_energy" | "cue.edge_energy" => Ok(CueKind::EdgeEnergy),
        "depth" | "cue.depth" => Ok(CueKind::Depth),
        other => Err(PyValueError::new_err(format!(
            "unknown cue kind: {other:?}"
        ))),
    }
}

fn cue_kind_str(k: CueKind) -> &'static str {
    match k {
        CueKind::Saliency => "saliency",
        CueKind::PersonMatte => "person_matte",
        CueKind::SubjectMatte => "subject_matte",
        CueKind::TextMask => "text_mask",
        CueKind::EdgeEnergy => "edge_energy",
        CueKind::Depth => "depth",
        CueKind::Custom(s) => s,
        _ => "other",
    }
}

fn parse_cue_scale(scale: &str) -> PyResult<CueScale> {
    match scale.trim().to_ascii_lowercase().as_str() {
        "unit_interval" => Ok(CueScale::UnitInterval),
        "probability_mass" => Ok(CueScale::ProbabilityMass),
        "log_density" => Ok(CueScale::LogDensity),
        "unbounded_energy" => Ok(CueScale::UnboundedEnergy),
        other => Err(PyValueError::new_err(format!(
            "unknown cue scale: {other:?}"
        ))),
    }
}

fn cue_scale_str(s: CueScale) -> &'static str {
    match s {
        CueScale::UnitInterval => "unit_interval",
        CueScale::ProbabilityMass => "probability_mass",
        CueScale::LogDensity => "log_density",
        CueScale::UnboundedEnergy => "unbounded_energy",
        _ => "other",
    }
}

fn parse_region_kind(kind: &str) -> PyResult<RegionKind> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "face" => Ok(RegionKind::Face),
        "person" => Ok(RegionKind::Person),
        "text" => Ok(RegionKind::Text),
        "subject" => Ok(RegionKind::Subject),
        "focus" => Ok(RegionKind::Focus),
        "pet" => Ok(RegionKind::Pet),
        "product" => Ok(RegionKind::Product),
        other => Err(PyValueError::new_err(format!(
            "unknown region kind: {other:?}"
        ))),
    }
}

// ============================================================================
// Frame Coercion (zenpixels.Frame, PIL.Image, (np.ndarray | torch.Tensor, fmt))
// ============================================================================

enum CoercedFrame {
    Packed(PixelBuf),
    Planar(PlanarBuf),
}

impl CoercedFrame {
    fn as_view(&self) -> FrameView<'_> {
        match self {
            Self::Packed(b) => FrameView::from(b.as_view()),
            Self::Planar(b) => FrameView::from(b.as_view()),
        }
    }
}

fn coerce_to_numpy<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    // Support PyTorch CPU/CUDA/MPS tensors cleanly via detach().cpu().contiguous().numpy()
    if obj.hasattr("detach")? && obj.hasattr("cpu")? && obj.hasattr("numpy")? {
        let cpu = obj.call_method0("detach")?.call_method0("cpu")?;
        let contig = if cpu.hasattr("contiguous")? {
            cpu.call_method0("contiguous")?
        } else {
            cpu
        };
        return contig.call_method0("numpy");
    }
    let np = py.import("numpy")?;
    let ndarray_cls = np.getattr("ndarray")?;
    if obj.is_instance(&ndarray_cls)? {
        return Ok(obj.clone());
    }
    Err(PyTypeError::new_err(
        "expected a numpy.ndarray or torch.Tensor",
    ))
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
                "array shape {shape:?} does not match {expected_channels}-channel packed format"
            )));
        }
    };
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("image dimensions must be non-zero"));
    }
    let w_u32 = u32::try_from(w).map_err(|_| PyValueError::new_err("width exceeds u32"))?;
    let h_u32 = u32::try_from(h).map_err(|_| PyValueError::new_err("height exceeds u32"))?;
    let total = w * h * c;
    let view = ro.as_array();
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

fn build_planar_f32(
    arr: &Bound<'_, PyAny>,
    fmt: &ZenPixelFormat,
    orient: Orientation,
) -> PyResult<PlanarBuf> {
    if fmt.layout().sample() != SampleType::F32 || fmt.layout().order().channels() != 3 {
        return Err(PyValueError::new_err(
            "planar input requires a 3-channel f32 format (e.g. RGBF32_LINEAR)",
        ));
    }
    let ro: PyReadonlyArrayDyn<'_, f32> = arr
        .extract()
        .map_err(|_| PyValueError::new_err("planar input requires a float32 array"))?;
    let shape = ro.shape();
    let (h, w) = match shape {
        [3, h, w] => (*h, *w),
        _ => {
            return Err(PyValueError::new_err(format!(
                "planar input requires shape (3, H, W), got {shape:?}"
            )));
        }
    };
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("image dimensions must be non-zero"));
    }
    let w_u32 = u32::try_from(w).map_err(|_| PyValueError::new_err("width exceeds u32"))?;
    let h_u32 = u32::try_from(h).map_err(|_| PyValueError::new_err("height exceeds u32"))?;
    let plane_len = w * h;
    let view = ro.as_array();
    let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
    let mut planes = Vec::with_capacity(3);
    if view.is_standard_layout()
        && let Some(slice) = view.as_slice()
        && slice.len() == 3 * plane_len
    {
        for (idx, role) in roles.into_iter().enumerate() {
            let start = idx * plane_len;
            let pb = PlaneBuf::from_samples(
                slice[start..start + plane_len].to_vec(),
                w_u32,
                h_u32,
                PlaneFormat::new(role, SampleType::F32),
            )
            .map_err(to_py_val_err)?;
            planes.push(pb);
        }
    } else {
        for (idx, role) in roles.into_iter().enumerate() {
            let mut p = Vec::with_capacity(plane_len);
            for y in 0..h {
                for x in 0..w {
                    p.push(view[[idx, y, x]]);
                }
            }
            let pb =
                PlaneBuf::from_samples(p, w_u32, h_u32, PlaneFormat::new(role, SampleType::F32))
                    .map_err(to_py_val_err)?;
            planes.push(pb);
        }
    }
    let mut planar = PlanarBuf::new(w_u32, h_u32, planes)
        .map_err(to_py_val_err)?
        .with_color(fmt.color().clone());
    planar.set_orientation(orient);
    Ok(planar)
}

fn build_packed_from_array(
    arr: &Bound<'_, PyAny>,
    fmt: ZenPixelFormat,
    orient: Orientation,
) -> PyResult<PixelBuf> {
    let channels = fmt.layout().order().channels();
    let mut buf = match fmt.layout().sample() {
        SampleType::U8 => {
            let (v, w, h) = extract_packed_vec::<u8>(arr, channels)?;
            PixelBuf::from_typed(v, w, h, fmt).map_err(to_py_val_err)?
        }
        SampleType::U16 => {
            let (v, w, h) = extract_packed_vec::<u16>(arr, channels)?;
            PixelBuf::from_typed(v, w, h, fmt).map_err(to_py_val_err)?
        }
        SampleType::F32 => {
            let (v, w, h) = extract_packed_vec::<f32>(arr, channels)?;
            PixelBuf::from_typed(v, w, h, fmt).map_err(to_py_val_err)?
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported sample type {other:?}"
            )));
        }
    };
    buf.set_orientation(orient);
    Ok(buf)
}

fn coerce_frame(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<CoercedFrame> {
    // 1. Cross-wheel zero-coupling protocol: zenpixels.Frame (or compatible)
    if obj.hasattr("__zenpixels_meta__")? {
        let meta = obj.call_method0("__zenpixels_meta__")?;
        let is_planar: bool = meta.get_item("is_planar")?.extract()?;
        let format_name: String = meta.get_item("format_name")?.extract()?;
        let orientation_u8: u8 = meta.get_item("orientation")?.extract()?;
        let orient = Orientation::from_exif(orientation_u8).ok_or_else(|| {
            PyValueError::new_err(format!("invalid EXIF orientation: {orientation_u8}"))
        })?;
        let icc_obj = meta.get_item("icc_profile")?;
        let base_fmt = format_from_name(&format_name)?;
        let fmt = if icc_obj.is_none() {
            base_fmt
        } else {
            let icc: Vec<u8> = icc_obj.extract()?;
            if icc.is_empty() {
                base_fmt
            } else {
                let color = ColorSpace::from_icc(
                    Arc::from(icc),
                    base_fmt.color().alpha(),
                    RenderingIntent::RelativeColorimetric,
                )
                .map_err(to_py_val_err)?;
                ZenPixelFormat::new(base_fmt.layout(), color).map_err(to_py_val_err)?
            }
        };
        let arr = meta.get_item("array")?;
        if is_planar {
            return Ok(CoercedFrame::Planar(build_planar_f32(&arr, &fmt, orient)?));
        }
        return Ok(CoercedFrame::Packed(build_packed_from_array(
            &arr, fmt, orient,
        )?));
    }

    // 2. Tuple (np.ndarray | torch.Tensor, format)
    if let Ok((data, fmt_obj)) = obj.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>() {
        let fmt = resolve_format_arg(&fmt_obj)?;
        let arr = coerce_to_numpy(py, &data)?;
        let ndim: usize = arr.getattr("ndim")?.extract()?;
        let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
        let dtype_str: String = arr.getattr("dtype")?.str()?.extract()?;
        let is_planar = ndim == 3
            && shape.first() == Some(&3)
            && dtype_str == "float32"
            && fmt.layout().sample() == SampleType::F32
            && fmt.layout().order().channels() == 3;
        if is_planar {
            return Ok(CoercedFrame::Planar(build_planar_f32(
                &arr,
                &fmt,
                Orientation::Identity,
            )?));
        }
        return Ok(CoercedFrame::Packed(build_packed_from_array(
            &arr,
            fmt,
            Orientation::Identity,
        )?));
    }

    // 3. Pillow Image
    if let Ok(pil_image) = py.import("PIL.Image")
        && let Ok(img_cls) = pil_image.getattr("Image")
        && obj.is_instance(&img_cls)?
    {
        let mode: String = obj.getattr("mode")?.extract()?;
        let info = obj.getattr("info")?;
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
                        "refusing CMYK PIL.Image without icc_profile",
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
                let color = ColorSpace::from_icc(
                    Arc::from(icc),
                    base_fmt.color().alpha(),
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
        if let Ok(exif) = obj.call_method0("getexif")
            && !exif.is_none()
            && let Ok(tag_val) = exif.call_method1("get", (274u16, 1u8))
            && let Ok(v) = tag_val.extract::<u8>()
            && (1..=8).contains(&v)
        {
            orientation = v;
        }
        let orient = Orientation::from_exif(orientation).unwrap_or(Orientation::Identity);

        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (obj,))?;
        return Ok(CoercedFrame::Packed(build_packed_from_array(
            &arr, fmt, orient,
        )?));
    }

    Err(PyTypeError::new_err(
        "expected zenpixels.Frame, PIL.Image.Image, or (np.ndarray | torch.Tensor, format) tuple; untagged arrays/tensors are refused",
    ))
}

fn frame_view_to_numpy<'py>(py: Python<'py>, frame: &FrameView<'_>) -> PyResult<Bound<'py, PyAny>> {
    match frame {
        FrameView::Packed(p) => {
            let w = p.width() as usize;
            let h = p.height() as usize;
            let c = p.format().layout().order().channels();
            let shape = if c == 1 { vec![h, w] } else { vec![h, w, c] };
            match p.format().layout().sample() {
                SampleType::U8 => {
                    let mut out = Vec::with_capacity(h * w * c);
                    for y in 0..p.height() {
                        out.extend_from_slice(p.row(y));
                    }
                    let arr = ArrayD::from_shape_vec(shape, out).map_err(to_py_val_err)?;
                    Ok(arr.into_pyarray(py).into_any())
                }
                SampleType::U16 => {
                    let mut out = Vec::with_capacity(h * w * c);
                    for y in 0..p.height() {
                        for b in p.row(y).as_chunks::<2>().0 {
                            out.push(u16::from_ne_bytes(*b));
                        }
                    }
                    let arr = ArrayD::from_shape_vec(shape, out).map_err(to_py_val_err)?;
                    Ok(arr.into_pyarray(py).into_any())
                }
                SampleType::F32 => {
                    let mut out = Vec::with_capacity(h * w * c);
                    for y in 0..p.height() {
                        for b in p.row(y).as_chunks::<4>().0 {
                            out.push(f32::from_ne_bytes(*b));
                        }
                    }
                    let arr = ArrayD::from_shape_vec(shape, out).map_err(to_py_val_err)?;
                    Ok(arr.into_pyarray(py).into_any())
                }
                other => Err(PyValueError::new_err(format!(
                    "unsupported sample type in callback conversion: {other:?}"
                ))),
            }
        }
        FrameView::Planar(p) => {
            let w = p.width() as usize;
            let h = p.height() as usize;
            let n = p.planes().len();
            let mut out = Vec::with_capacity(n * h * w);
            for plane in p.planes() {
                for y in 0..plane.height() {
                    for b in plane.row(y).as_chunks::<4>().0 {
                        out.push(f32::from_ne_bytes(*b));
                    }
                }
            }
            let arr = ArrayD::from_shape_vec(vec![n, h, w], out).map_err(to_py_val_err)?;
            Ok(arr.into_pyarray(py).into_any())
        }
        _ => Err(PyValueError::new_err("unsupported FrameView variant")),
    }
}

fn extract_2d_f32(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, u32, u32)> {
    let arr = coerce_to_numpy(py, obj)?;
    let np = py.import("numpy")?;
    let f32_dtype = np.getattr("float32")?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("dtype", f32_dtype)?;
    let f32_arr = np.call_method("ascontiguousarray", (arr,), Some(&kwargs))?;
    let ro: PyReadonlyArrayDyn<'_, f32> = f32_arr.extract().map_err(to_py_val_err)?;
    let shape = ro.shape();
    let (h, w) = match shape {
        [h, w] => (*h, *w),
        _ => {
            return Err(PyValueError::new_err(format!(
                "expected 2D (H, W) array/tensor for map/cue, got shape {shape:?}"
            )));
        }
    };
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("map/cue dimensions must be non-zero"));
    }
    let w_u32 = u32::try_from(w).map_err(|_| PyValueError::new_err("width exceeds u32"))?;
    let h_u32 = u32::try_from(h).map_err(|_| PyValueError::new_err("height exceeds u32"))?;
    let view = ro.as_array();
    let values = if let Some(s) = view.as_slice() {
        s.to_vec()
    } else {
        let mut out = Vec::with_capacity(h * w);
        for y in 0..h {
            for x in 0..w {
                out.push(view[[y, x]]);
            }
        }
        out
    };
    Ok((values, w_u32, h_u32))
}

// ============================================================================
// Built-in Reference Rust Metrics (MeanAbsDiff, Mse, Psnr)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuiltInKind {
    Mad,
    Mse,
    Psnr,
}

static MAD_SCORE_SPEC: ZenScoreSpec =
    ZenScoreSpec::new_with_unit("mad", Direction::Lower, "abs_diff")
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy);
static MAD_MAP_SPEC: ZenScoreSpec =
    ZenScoreSpec::new_with_unit("mad.map", Direction::Lower, "abs_diff")
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy)
        .with_map_normalization(MapNormalization::Density)
        .with_spatial_pooling(SpatialPooling::Mean);

static MSE_SCORE_SPEC: ZenScoreSpec =
    ZenScoreSpec::new_with_unit("mse", Direction::Lower, "squared_error")
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy);
static MSE_MAP_SPEC: ZenScoreSpec =
    ZenScoreSpec::new_with_unit("mse.share", Direction::Lower, "squared_error_share")
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy)
        .with_map_normalization(MapNormalization::AdditiveShare)
        .with_spatial_pooling(SpatialPooling::Mean);

static PSNR_SCORE_SPEC: ZenScoreSpec = ZenScoreSpec::new_with_unit("psnr", Direction::Higher, "dB")
    .with_perfect(f64::INFINITY)
    .with_scale(ScoreScale::Psychophysical);

impl BuiltInKind {
    const fn score_specs(self) -> &'static [ZenScoreSpec] {
        match self {
            Self::Mad => std::slice::from_ref(&MAD_SCORE_SPEC),
            Self::Mse => std::slice::from_ref(&MSE_SCORE_SPEC),
            Self::Psnr => std::slice::from_ref(&PSNR_SCORE_SPEC),
        }
    }

    const fn map_specs(self) -> &'static [ZenScoreSpec] {
        match self {
            Self::Mad => std::slice::from_ref(&MAD_MAP_SPEC),
            Self::Mse => std::slice::from_ref(&MSE_MAP_SPEC),
            Self::Psnr => &[],
        }
    }

    const fn allowed_map_keys(self) -> &'static [&'static str] {
        match self {
            Self::Mad => &["mad.map"],
            Self::Mse => &["mse.share"],
            Self::Psnr => &[],
        }
    }

    fn metric_id(self) -> MetricId {
        match self {
            Self::Mad => MetricId::new("mad", implementation!(1)),
            Self::Mse => MetricId::new("mse", implementation!(1)),
            Self::Psnr => MetricId::new("psnr", implementation!(1)),
        }
    }

    const fn cost_profile(self) -> MetricCostProfile {
        let retained = MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(24));
        let prepare_peak = MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(36));
        let eval_scratch = MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(24));
        let map_bpp = match self {
            Self::Mad | Self::Mse => MemoryFormula::bpp(4),
            Self::Psnr => 0,
        };
        MetricCostProfile::new(ScaleLayout::SINGLE, (1, 1))
            .with_threading(4, true)
            .with_host_formulas(prepare_peak, retained, eval_scratch)
            .with_map_deltas(MemoryFormula::ZERO, MemoryFormula::ZERO, map_bpp)
            .with_patch_formulas(0, retained, retained, eval_scratch)
            .with_wall_ns_per_px(5, 10)
    }

    fn pixel_error(self, r1: f64, g1: f64, b1: f64, r2: f64, g2: f64, b2: f64) -> f64 {
        match self {
            Self::Mad => ((r1 - r2).abs() + (g1 - g2).abs() + (b1 - b2).abs()) / 3.0,
            Self::Mse | Self::Psnr => {
                let dr = r1 - r2;
                let dg = g1 - g2;
                let db = b1 - b2;
                (dr * dr + dg * dg + db * db) / 3.0
            }
        }
    }

    fn finalize_scalar(self, sum: f64, pixel_count: u64) -> f64 {
        let mean = sum / (pixel_count as f64);
        match self {
            Self::Mad | Self::Mse => mean,
            Self::Psnr => {
                if mean <= 0.0 {
                    f64::INFINITY
                } else {
                    -10.0 * mean.log10()
                }
            }
        }
    }
}

fn extract_normalized_rgb(
    frame: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<(Vec<f64>, u32, u32)> {
    let extracted = extract_rgb(frame, opts, (1, 1))?;
    let w = extracted.w as u32;
    let h = extracted.h as u32;
    let out = match extracted.data {
        RgbData::Srgb(bytes) => bytes.into_iter().map(|b| f64::from(b) / 255.0).collect(),
        RgbData::Linear(floats) => floats.into_iter().map(f64::from).collect(),
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
    };
    Ok((out, w, h))
}

fn evaluate_buffers(
    kind: BuiltInKind,
    ref_rgb: &[f64],
    cand_rgb: &[f64],
    w: u32,
    h: u32,
    opts: EvalOpts<'_>,
) -> MetricResult<Assessment> {
    opts.checkpoint()?;
    validate_map_request(opts, kind.allowed_map_keys().iter().copied())?;
    if opts.diagnostics() && kind.map_specs().is_empty() {
        return fail(MetricError::new(ErrorKind::NoMap));
    }

    let n_px = (w as usize) * (h as usize);
    let want_map = opts.diagnostics();
    let mut map_vals = if want_map {
        Vec::with_capacity(n_px)
    } else {
        Vec::new()
    };
    let inv_area = 1.0 / (n_px as f64);
    let mut sum = 0.0f64;

    for i in 0..n_px {
        let base = i * 3;
        let e = kind.pixel_error(
            ref_rgb[base],
            ref_rgb[base + 1],
            ref_rgb[base + 2],
            cand_rgb[base],
            cand_rgb[base + 1],
            cand_rgb[base + 2],
        );
        sum += e;
        if want_map {
            let cell = match kind {
                BuiltInKind::Mad => e as f32,
                BuiltInKind::Mse => (e * inv_area) as f32,
                BuiltInKind::Psnr => 0.0,
            };
            map_vals.push(cell);
        }
    }

    let scalar = kind.finalize_scalar(sum, n_px as u64);
    let maps = if want_map {
        let grid = MapGrid::new(w, h)?;
        let map_spec = kind.map_specs()[0].clone();
        vec![MapData::new(
            map_spec,
            map_vals,
            (w as usize, h as usize),
            w as usize,
            grid,
        )?]
    } else {
        Vec::new()
    };
    Assessment::new(kind.score_specs(), vec![scalar], maps)
}

#[derive(Clone, Copy)]
struct BuiltInMetric {
    kind: BuiltInKind,
}

impl BuiltInMetric {
    const fn new(kind: BuiltInKind) -> Self {
        Self { kind }
    }
}

struct PreparedRefData {
    kind: BuiltInKind,
    w: u32,
    h: u32,
    rgb: Vec<f64>,
}

#[derive(Clone)]
struct BuiltInPrepared {
    data: Arc<PreparedRefData>,
}

struct BuiltInRegion<'a> {
    data: &'a PreparedRefData,
    region: PixelRect,
}

struct BuiltInPatchSession {
    ref_data: Arc<PreparedRefData>,
    cand_rgb: Vec<f64>,
    running_sum: f64,
}

impl BuiltInPatchSession {
    fn compute_full_sum(ref_data: &PreparedRefData, cand_rgb: &[f64]) -> f64 {
        let n_px = (ref_data.w as usize) * (ref_data.h as usize);
        let mut sum = 0.0f64;
        for i in 0..n_px {
            let b = i * 3;
            sum += ref_data.kind.pixel_error(
                ref_data.rgb[b],
                ref_data.rgb[b + 1],
                ref_data.rgb[b + 2],
                cand_rgb[b],
                cand_rgb[b + 1],
                cand_rgb[b + 2],
            );
        }
        sum
    }

    fn build_eval_with_optional_patch(
        &self,
        total_sum: f64,
        patched: Option<(PixelRect, &[f64])>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        validate_map_request(opts, self.ref_data.kind.allowed_map_keys().iter().copied())?;
        if opts.diagnostics() && self.ref_data.kind.map_specs().is_empty() {
            return fail(MetricError::new(ErrorKind::NoMap));
        }
        let w = self.ref_data.w;
        let h = self.ref_data.h;
        let n_px = (w as usize) * (h as usize);
        let scalar = self.ref_data.kind.finalize_scalar(total_sum, n_px as u64);
        let maps = if opts.diagnostics() {
            let inv_area = 1.0 / (n_px as f64);
            let mut vals = Vec::with_capacity(n_px);
            for y in 0..h {
                for x in 0..w {
                    let full_idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
                    let (cr, cg, cb) = if let Some((rect, p_rgb)) = patched
                        && x >= rect.x
                        && x < rect.x + rect.width
                        && y >= rect.y
                        && y < rect.y + rect.height
                    {
                        let lx = (x - rect.x) as usize;
                        let ly = (y - rect.y) as usize;
                        let pi = (ly * (rect.width as usize) + lx) * 3;
                        (p_rgb[pi], p_rgb[pi + 1], p_rgb[pi + 2])
                    } else {
                        (
                            self.cand_rgb[full_idx],
                            self.cand_rgb[full_idx + 1],
                            self.cand_rgb[full_idx + 2],
                        )
                    };
                    let e = self.ref_data.kind.pixel_error(
                        self.ref_data.rgb[full_idx],
                        self.ref_data.rgb[full_idx + 1],
                        self.ref_data.rgb[full_idx + 2],
                        cr,
                        cg,
                        cb,
                    );
                    let cell = match self.ref_data.kind {
                        BuiltInKind::Mad => e as f32,
                        BuiltInKind::Mse => (e * inv_area) as f32,
                        BuiltInKind::Psnr => 0.0,
                    };
                    vals.push(cell);
                }
            }
            let grid = MapGrid::new(w, h)?;
            vec![MapData::new(
                self.ref_data.kind.map_specs()[0].clone(),
                vals,
                (w as usize, h as usize),
                w as usize,
                grid,
            )?]
        } else {
            Vec::new()
        };
        Assessment::new(self.ref_data.kind.score_specs(), vec![scalar], maps)
    }
}

impl Metric for BuiltInMetric {
    type Output = Assessment;

    fn id(&self) -> MetricId {
        self.kind.metric_id()
    }

    fn score_specs(&self) -> &[ZenScoreSpec] {
        self.kind.score_specs()
    }

    fn map_specs(&self) -> &[ZenScoreSpec] {
        self.kind.map_specs()
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ZenResourcePlan> {
        self.kind.cost_profile().plan(
            OperationKind::Evaluate,
            query,
            self.kind.allowed_map_keys(),
            None,
        )
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (ref_rgb, rw, rh) = extract_normalized_rgb(reference, opts)?;
        let (cand_rgb, cw, ch) = extract_normalized_rgb(candidate, opts)?;
        if (rw, rh) != (cw, ch) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        evaluate_buffers(self.kind, &ref_rgb, &cand_rgb, rw, rh, opts)
    }
}

impl PrepareReference for BuiltInMetric {
    type Prepared = BuiltInPrepared;

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ZenResourcePlan> {
        self.kind.cost_profile().plan(
            OperationKind::PrepareReference,
            query,
            self.kind.allowed_map_keys(),
            None,
        )
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        let (rgb, w, h) = extract_normalized_rgb(reference, opts)?;
        Ok(BuiltInPrepared {
            data: Arc::new(PreparedRefData {
                kind: self.kind,
                w,
                h,
                rgb,
            }),
        })
    }
}

impl WarmReference for BuiltInPrepared {
    type Output = Assessment;

    fn score_specs(&self) -> &[ZenScoreSpec] {
        self.data.kind.score_specs()
    }

    fn map_specs(&self) -> &[ZenScoreSpec] {
        self.data.kind.map_specs()
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ZenResourcePlan> {
        self.data.kind.cost_profile().plan(
            OperationKind::WarmEvaluate,
            query,
            self.data.kind.allowed_map_keys(),
            Some((self.data.w, self.data.h)),
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.evaluate_shared(candidate, opts)
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (cand_rgb, cw, ch) = extract_normalized_rgb(candidate, opts)?;
        if (cw, ch) != (self.data.w, self.data.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        evaluate_buffers(self.data.kind, &self.data.rgb, &cand_rgb, cw, ch, opts)
    }
}

impl PrepareRegion for BuiltInPrepared {
    type Region<'a> = BuiltInRegion<'a>;

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ZenResourcePlan> {
        self.data.kind.cost_profile().plan(
            OperationKind::PrepareRegion { region },
            query,
            self.data.kind.allowed_map_keys(),
            Some((self.data.w, self.data.h)),
        )
    }

    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        Ok(BuiltInRegion {
            data: &self.data,
            region,
        })
    }
}

impl WarmReference for BuiltInRegion<'_> {
    type Output = Assessment;

    fn score_specs(&self) -> &[ZenScoreSpec] {
        self.data.kind.score_specs()
    }

    fn map_specs(&self) -> &[ZenScoreSpec] {
        self.data.kind.map_specs()
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (cand_rgb, cw, ch) = extract_normalized_rgb(candidate, opts)?;
        if (cw, ch) != (self.region.width, self.region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let mut ref_crop = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
        let full_w = self.data.w as usize;
        for ly in 0..ch {
            let fy = (self.region.y + ly) as usize;
            let start = (fy * full_w + (self.region.x as usize)) * 3;
            let end = start + (cw as usize) * 3;
            ref_crop.extend_from_slice(&self.data.rgb[start..end]);
        }
        evaluate_buffers(self.data.kind, &ref_crop, &cand_rgb, cw, ch, opts)
    }
}

impl PreparePatchSession for BuiltInPrepared {
    // Owns Arc<PreparedRefData> so PreparedPatchSession<BuiltInPatchSession> is 'static without self-references.
    type Session<'a> = BuiltInPatchSession;

    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(0)
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ZenResourcePlan> {
        self.data.kind.cost_profile().plan(
            OperationKind::PreparePatchSession,
            query,
            self.data.kind.allowed_map_keys(),
            Some((self.data.w, self.data.h)),
        )
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        let (cand_rgb, cw, ch) = extract_normalized_rgb(baseline, opts)?;
        if (cw, ch) != (self.data.w, self.data.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let running_sum = BuiltInPatchSession::compute_full_sum(&self.data, &cand_rgb);
        Ok(BuiltInPatchSession {
            ref_data: Arc::clone(&self.data),
            cand_rgb,
            running_sum,
        })
    }
}

impl ZenPatchSession for BuiltInPatchSession {
    type Output = Assessment;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ZenResourcePlan> {
        self.ref_data.kind.cost_profile().plan(
            OperationKind::PatchProbe { region },
            query,
            self.ref_data.kind.allowed_map_keys(),
            Some((self.ref_data.w, self.ref_data.h)),
        )
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = self.build_eval_with_optional_patch(self.running_sum, None, EvalOpts::new())?;
        consumer(&EvaluationRef::new(&out))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (cand_rgb, cw, ch) = extract_normalized_rgb(baseline, opts)?;
        if (cw, ch) != (self.ref_data.w, self.ref_data.h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        self.running_sum = Self::compute_full_sum(&self.ref_data, &cand_rgb);
        self.cand_rgb = cand_rgb;
        self.build_eval_with_optional_patch(self.running_sum, None, opts)
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (patch_rgb, pw, ph) = extract_normalized_rgb(patch, opts)?;
        if (pw, ph) != (region.width, region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let full_w = self.ref_data.w as usize;
        let mut delta = 0.0f64;
        for ly in 0..ph {
            let fy = (region.y + ly) as usize;
            for lx in 0..pw {
                let fx = (region.x + lx) as usize;
                let fi = (fy * full_w + fx) * 3;
                let pi = ((ly as usize) * (pw as usize) + (lx as usize)) * 3;
                let old_e = self.ref_data.kind.pixel_error(
                    self.ref_data.rgb[fi],
                    self.ref_data.rgb[fi + 1],
                    self.ref_data.rgb[fi + 2],
                    self.cand_rgb[fi],
                    self.cand_rgb[fi + 1],
                    self.cand_rgb[fi + 2],
                );
                let new_e = self.ref_data.kind.pixel_error(
                    self.ref_data.rgb[fi],
                    self.ref_data.rgb[fi + 1],
                    self.ref_data.rgb[fi + 2],
                    patch_rgb[pi],
                    patch_rgb[pi + 1],
                    patch_rgb[pi + 2],
                );
                delta += new_e - old_e;
            }
        }
        let probed_sum = (self.running_sum + delta).max(0.0);
        self.build_eval_with_optional_patch(probed_sum, Some((region, &patch_rgb)), opts)
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (patch_rgb, pw, ph) = extract_normalized_rgb(patch, opts)?;
        if (pw, ph) != (region.width, region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let full_w = self.ref_data.w as usize;
        for ly in 0..ph {
            let fy = (region.y + ly) as usize;
            for lx in 0..pw {
                let fx = (region.x + lx) as usize;
                let fi = (fy * full_w + fx) * 3;
                let pi = ((ly as usize) * (pw as usize) + (lx as usize)) * 3;
                self.cand_rgb[fi] = patch_rgb[pi];
                self.cand_rgb[fi + 1] = patch_rgb[pi + 1];
                self.cand_rgb[fi + 2] = patch_rgb[pi + 2];
            }
        }
        self.running_sum = Self::compute_full_sum(&self.ref_data, &self.cand_rgb);
        self.build_eval_with_optional_patch(self.running_sum, None, opts)
    }
}

// ============================================================================
// Bidirectional Python -> Rust Callbacks (PyMetric & PyCueModel)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PyInputFormat {
    Passthrough,
    LinearBt709,
    Srgb8,
}

impl PyInputFormat {
    fn parse(opt: Option<&str>) -> PyResult<Self> {
        let Some(s) = opt else {
            return Ok(Self::Passthrough);
        };
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "passthrough" => Ok(Self::Passthrough),
            "linear_bt709" => Ok(Self::LinearBt709),
            "srgb8" => Ok(Self::Srgb8),
            other => Err(PyValueError::new_err(format!(
                "unknown input_format: {other:?} (expected 'passthrough', 'linear_bt709', or 'srgb8')"
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Passthrough => "passthrough",
            Self::LinearBt709 => "linear_bt709",
            Self::Srgb8 => "srgb8",
        }
    }
}

fn parse_backend(s: &str) -> PyResult<Backend> {
    let norm = s.trim().to_ascii_lowercase();
    let api = norm.split(':').next().unwrap_or("");
    match api {
        "cpu" => Ok(Backend::Cpu),
        "cuda" => Ok(Backend::gpu("cuda")),
        "mps" => Ok(Backend::gpu("mps")),
        "metal" => Ok(Backend::gpu("metal")),
        "wgpu" => Ok(Backend::gpu("wgpu")),
        "rocm" => Ok(Backend::gpu("rocm")),
        "vulkan" => Ok(Backend::gpu("vulkan")),
        "opencl" => Ok(Backend::gpu("opencl")),
        "xpu" => Ok(Backend::gpu("xpu")),
        "directml" => Ok(Backend::gpu("directml")),
        "gpu" => Ok(Backend::gpu("gpu")),
        _ => Err(PyValueError::new_err(format!(
            "unknown backend: {s:?} (expected 'cpu' or a GPU backend such as 'cuda', 'mps', 'wgpu', 'metal')"
        ))),
    }
}

fn backend_str(b: Backend) -> &'static str {
    match b {
        Backend::Cpu => "cpu",
        Backend::Gpu { api, .. } => api,
        _ => "unknown",
    }
}

#[derive(Clone, Copy, Debug)]
struct JxlSteeringCfg {
    scale: f64,
    exponent: f64,
    block_p_norm: f64,
}

#[derive(Clone, Copy, Debug)]
struct JxlTargetCfg {
    scale: f64,
    exponent: f64,
}

fn extract_dict_f64(dict: &Bound<'_, PyDict>, key: &str, ctx: &str) -> PyResult<f64> {
    let val = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("{ctx} missing required key {key:?}")))?;
    let f: f64 = val.extract()?;
    if !f.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{ctx}.{key} must be finite, got {f}"
        )));
    }
    Ok(f)
}

fn parse_jxl_steering(obj: Option<&Bound<'_, PyDict>>) -> PyResult<Option<JxlSteeringCfg>> {
    let Some(dict) = obj else {
        return Ok(None);
    };
    for (k, _) in dict.iter() {
        let key: String = k.extract()?;
        if !matches!(key.as_str(), "scale" | "exponent" | "block_p_norm") {
            return Err(PyValueError::new_err(format!(
                "unknown jxl_steering key: {key:?}"
            )));
        }
    }
    let scale = extract_dict_f64(dict, "scale", "jxl_steering")?;
    let exponent = extract_dict_f64(dict, "exponent", "jxl_steering")?;
    let block_p_norm = extract_dict_f64(dict, "block_p_norm", "jxl_steering")?;
    if scale <= 0.0 || exponent <= 0.0 || block_p_norm < 1.0 {
        return Err(PyValueError::new_err(
            "jxl_steering requires scale > 0, exponent > 0, and block_p_norm >= 1",
        ));
    }
    Ok(Some(JxlSteeringCfg {
        scale,
        exponent,
        block_p_norm,
    }))
}

fn parse_jxl_target(obj: Option<&Bound<'_, PyDict>>) -> PyResult<Option<JxlTargetCfg>> {
    let Some(dict) = obj else {
        return Ok(None);
    };
    for (k, _) in dict.iter() {
        let key: String = k.extract()?;
        if !matches!(key.as_str(), "scale" | "exponent") {
            return Err(PyValueError::new_err(format!(
                "unknown jxl_target key: {key:?}"
            )));
        }
    }
    let scale = extract_dict_f64(dict, "scale", "jxl_target")?;
    let exponent = extract_dict_f64(dict, "exponent", "jxl_target")?;
    if scale <= 0.0 || exponent <= 0.0 {
        return Err(PyValueError::new_err(
            "jxl_target requires scale > 0 and exponent > 0",
        ));
    }
    Ok(Some(JxlTargetCfg { scale, exponent }))
}

#[derive(Clone, Copy, Debug)]
struct CallableHints {
    pass_want_map_kw: bool,
    pass_want_score_kw: bool,
    pass_map_keys_kw: bool,
    pass_want_map_pos3: bool,
    fallback_try: bool,
}

fn inspect_callable_hints(py: Python<'_>, func: &Bound<'_, PyAny>) -> CallableHints {
    let inspect = match py.import("inspect") {
        Ok(m) => m,
        Err(_) => {
            return CallableHints {
                pass_want_map_kw: false,
                pass_want_score_kw: false,
                pass_map_keys_kw: false,
                pass_want_map_pos3: false,
                fallback_try: true,
            };
        }
    };
    let target = if let Ok(fwd) = func.getattr("forward")
        && fwd.is_callable()
    {
        fwd
    } else {
        func.clone()
    };
    let Ok(sig) = inspect.call_method1("signature", (&target,)) else {
        return CallableHints {
            pass_want_map_kw: false,
            pass_want_score_kw: false,
            pass_map_keys_kw: false,
            pass_want_map_pos3: false,
            fallback_try: true,
        };
    };
    let Ok(params) = sig.getattr("parameters") else {
        return CallableHints {
            pass_want_map_kw: false,
            pass_want_score_kw: false,
            pass_map_keys_kw: false,
            pass_want_map_pos3: false,
            fallback_try: true,
        };
    };
    let Ok(values) = params.call_method0("values") else {
        return CallableHints {
            pass_want_map_kw: false,
            pass_want_score_kw: false,
            pass_map_keys_kw: false,
            pass_want_map_pos3: false,
            fallback_try: true,
        };
    };
    let Ok(iter) = values.try_iter() else {
        return CallableHints {
            pass_want_map_kw: false,
            pass_want_score_kw: false,
            pass_map_keys_kw: false,
            pass_want_map_pos3: false,
            fallback_try: true,
        };
    };
    let mut has_var_kw = false;
    let mut has_var_pos = false;
    let mut positional_count = 0usize;
    let mut has_want_map = false;
    let mut has_want_score = false;
    let mut has_map_keys = false;

    for item in iter.flatten() {
        let name: String = item
            .getattr("name")
            .and_then(|n| n.extract())
            .unwrap_or_default();
        let kind_name: String = item
            .getattr("kind")
            .and_then(|k| k.getattr("name"))
            .and_then(|n| n.extract())
            .unwrap_or_default();
        match kind_name.as_str() {
            "POSITIONAL_ONLY" => positional_count += 1,
            "POSITIONAL_OR_KEYWORD" => {
                positional_count += 1;
                if name == "want_map" {
                    has_want_map = true;
                } else if name == "want_score" {
                    has_want_score = true;
                } else if name == "map_keys" {
                    has_map_keys = true;
                }
            }
            "KEYWORD_ONLY" => {
                if name == "want_map" {
                    has_want_map = true;
                } else if name == "want_score" {
                    has_want_score = true;
                } else if name == "map_keys" {
                    has_map_keys = true;
                }
            }
            "VAR_POSITIONAL" => has_var_pos = true,
            "VAR_KEYWORD" => has_var_kw = true,
            _ => {}
        }
    }

    let pass_want_map_kw = has_var_kw || has_want_map;
    let pass_want_score_kw = has_var_kw || has_want_score;
    let pass_map_keys_kw = has_var_kw || has_map_keys;
    let pass_want_map_pos3 = !pass_want_map_kw
        && !pass_want_score_kw
        && !pass_map_keys_kw
        && (positional_count >= 3 || has_var_pos);
    CallableHints {
        pass_want_map_kw,
        pass_want_score_kw,
        pass_map_keys_kw,
        pass_want_map_pos3,
        fallback_try: false,
    }
}

fn convert_frame_for_py<'a>(
    frame: &FrameView<'a>,
    input_format: PyInputFormat,
    opts: EvalOpts<'_>,
) -> MetricResult<Option<zenpsy_api::convert::ConvertedFrame<'a>>> {
    match input_format {
        PyInputFormat::Passthrough => Ok(None),
        PyInputFormat::LinearBt709 => Ok(Some(to_linear_bt709(frame, None, opts)?)),
        PyInputFormat::Srgb8 => Ok(Some(to_srgb8(frame, opts)?)),
    }
}

fn extract_scalar_f64(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(v);
    }
    if obj.hasattr("item")? {
        return obj.call_method0("item")?.extract::<f64>();
    }
    Err(PyTypeError::new_err(
        "metric score must be a float or scalar tensor",
    ))
}

type RawPyMap = (String, Vec<f32>, u32, u32);
type ParsedPyMetricOut = (Option<f64>, Vec<RawPyMap>);

struct InvokeFlags<'a> {
    want_map: bool,
    want_score: bool,
    map_keys: Option<&'a [&'a str]>,
}

fn invoke_py_metric<'py>(
    py: Python<'py>,
    func: &Py<PyAny>,
    hints: CallableHints,
    ref_or_state: &Bound<'py, PyAny>,
    cand_np: &Bound<'py, PyAny>,
    flags: InvokeFlags<'_>,
) -> PyResult<Bound<'py, PyAny>> {
    let InvokeFlags {
        want_map,
        want_score,
        map_keys,
    } = flags;
    let build_map_keys_obj = |py: Python<'py>| -> PyResult<Py<PyAny>> {
        match map_keys {
            Some(ks) => Ok(PyList::new(py, ks)?.into_any().unbind()),
            None => Ok(py.None()),
        }
    };

    if hints.pass_want_map_kw || hints.pass_want_score_kw || hints.pass_map_keys_kw {
        let kwargs = PyDict::new(py);
        if hints.pass_want_map_kw {
            kwargs.set_item("want_map", want_map)?;
        }
        if hints.pass_want_score_kw {
            kwargs.set_item("want_score", want_score)?;
        }
        if hints.pass_map_keys_kw {
            kwargs.set_item("map_keys", build_map_keys_obj(py)?)?;
        }
        return Ok(func
            .call(py, (ref_or_state, cand_np), Some(&kwargs))?
            .into_bound(py));
    }

    if hints.pass_want_map_pos3 {
        return Ok(func
            .call1(py, (ref_or_state, cand_np, want_map))?
            .into_bound(py));
    }

    if hints.fallback_try {
        let kwargs = PyDict::new(py);
        kwargs.set_item("want_map", want_map)?;
        kwargs.set_item("want_score", want_score)?;
        kwargs.set_item("map_keys", build_map_keys_obj(py)?)?;
        match func.call(py, (ref_or_state, cand_np), Some(&kwargs)) {
            Ok(res) => return Ok(res.into_bound(py)),
            Err(err) if err.is_instance_of::<PyTypeError>(py) => {}
            Err(err) => return Err(err),
        }
        match func.call1(py, (ref_or_state, cand_np, want_map)) {
            Ok(res) => return Ok(res.into_bound(py)),
            Err(err) if err.is_instance_of::<PyTypeError>(py) => {}
            Err(err) => return Err(err),
        }
    }

    Ok(func.call1(py, (ref_or_state, cand_np))?.into_bound(py))
}

fn parse_py_metric_return(
    py: Python<'_>,
    bound: &Bound<'_, PyAny>,
    metric_name: &str,
    default_map_key: &str,
) -> PyResult<ParsedPyMetricOut> {
    if let Ok((score_obj, map_obj)) = bound.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>() {
        let score_opt = if score_obj.is_none() {
            None
        } else {
            Some(extract_scalar_f64(&score_obj)?)
        };
        let maps = if map_obj.is_none() {
            Vec::new()
        } else if let Ok(dict) = map_obj.cast::<PyDict>() {
            let mut out = Vec::with_capacity(dict.len());
            for (k, v) in dict.iter() {
                let key: String = k.extract()?;
                let (vals, mw, mh) = extract_2d_f32(py, &v)?;
                out.push((key, vals, mw, mh));
            }
            out
        } else {
            let (vals, mw, mh) = extract_2d_f32(py, &map_obj)?;
            vec![(default_map_key.to_owned(), vals, mw, mh)]
        };
        return Ok((score_opt, maps));
    }

    if let Ok(val) = extract_scalar_f64(bound) {
        return Ok((Some(val), Vec::new()));
    }

    Err(PyTypeError::new_err(format!(
        "PyMetric({metric_name}) callable must return float, (float | None, 2d_array_or_tensor), or (float | None, dict[str, 2d_array_or_tensor])"
    )))
}

struct RustPyMetric {
    name: String,
    evaluate_fn: Py<PyAny>,
    prepare_fn: Option<Py<PyAny>>,
    hints: CallableHints,
    score_spec: ZenScoreSpec,
    map_spec: ZenScoreSpec,
    backend: Backend,
    symmetric: bool,
    input_format: PyInputFormat,
    jxl_steering: Option<JxlSteeringCfg>,
    jxl_target: Option<JxlTargetCfg>,
}

struct RustPyPrepared {
    name: String,
    evaluate_fn: Py<PyAny>,
    hints: CallableHints,
    state: Py<PyAny>,
    score_spec: ZenScoreSpec,
    map_spec: ZenScoreSpec,
    input_format: PyInputFormat,
}

impl Metric for RustPyMetric {
    type Output = Assessment;

    fn id(&self) -> MetricId {
        let mut id = MetricId::new("py_metric", implementation!(1))
            .with_backend(self.backend)
            .with_config("py.name", &self.name);
        if let Some(st) = self.jxl_steering {
            id = id
                .with_config("jxl.steering.scale", st.scale)
                .with_config("jxl.steering.exponent", st.exponent)
                .with_config("jxl.steering.block_p_norm", st.block_p_norm);
        }
        if let Some(tg) = self.jxl_target {
            id = id
                .with_config("jxl.target.scale", tg.scale)
                .with_config("jxl.target.exponent", tg.exponent);
        }
        id
    }

    fn score_specs(&self) -> &[ZenScoreSpec] {
        std::slice::from_ref(&self.score_spec)
    }

    fn map_specs(&self) -> &[ZenScoreSpec] {
        std::slice::from_ref(&self.map_spec)
    }

    fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let mut prep_opts = EvalOpts::new().with_pulse(opts.pulse());
        if let Some(mp) = opts.max_pixels() {
            prep_opts = prep_opts.with_max_pixels(mp);
        }
        if let Some(mt) = opts.max_threads() {
            prep_opts = prep_opts.with_max_threads(mt);
        }
        let mut prepared = self.warm_reference(reference, prep_opts)?;
        prepared.evaluate(candidate, opts)
    }
}

impl PrepareReference for RustPyMetric {
    type Prepared = RustPyPrepared;

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let converted = convert_frame_for_py(reference, self.input_format, opts)?;
        let ref_view = match &converted {
            Some(c) => c.as_view(),
            None => reference.clone(),
        };

        let state_res: PyResult<(Py<PyAny>, Py<PyAny>)> = Python::attach(|py| {
            let ref_np = frame_view_to_numpy(py, &ref_view)?;
            let state = if let Some(ref pfn) = self.prepare_fn {
                pfn.call1(py, (ref_np,))?
            } else {
                ref_np.unbind()
            };
            Ok((state, self.evaluate_fn.clone_ref(py)))
        });

        let (state, evaluate_fn) = state_res.map_err(|e| {
            zenpsy_api::whereat::at(
                MetricError::new(ErrorKind::Internal).with_message(e.to_string()),
            )
        })?;

        Ok(RustPyPrepared {
            name: self.name.clone(),
            evaluate_fn,
            hints: self.hints,
            state,
            score_spec: self.score_spec.clone(),
            map_spec: self.map_spec.clone(),
            input_format: self.input_format,
        })
    }
}

impl WarmReference for RustPyPrepared {
    type Output = Assessment;

    fn score_specs(&self) -> &[ZenScoreSpec] {
        std::slice::from_ref(&self.score_spec)
    }

    fn map_specs(&self) -> &[ZenScoreSpec] {
        std::slice::from_ref(&self.map_spec)
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (w, h) = candidate.size();
        let converted = convert_frame_for_py(candidate, self.input_format, opts)?;
        let cand_view = match &converted {
            Some(c) => c.as_view(),
            None => candidate.clone(),
        };

        let want_map = opts.diagnostics();
        let want_score = !opts.skip_scores();
        let map_keys_vec: Option<Vec<&str>> = match opts.map_request() {
            MapRequest::None => None,
            MapRequest::Native => Some(vec![self.map_spec.key()]),
            MapRequest::Named(k) => Some(vec![k]),
            MapRequest::NamedSet(ks) => Some(ks.to_vec()),
            _ => Some(vec![self.map_spec.key()]),
        };

        let py_res: PyResult<ParsedPyMetricOut> = Python::attach(|py| {
            let cand_np = frame_view_to_numpy(py, &cand_view)?;
            let bound = invoke_py_metric(
                py,
                &self.evaluate_fn,
                self.hints,
                self.state.bind(py),
                &cand_np,
                InvokeFlags {
                    want_map,
                    want_score,
                    map_keys: map_keys_vec.as_deref(),
                },
            )?;
            parse_py_metric_return(py, &bound, &self.name, self.map_spec.key())
        });

        let (scalar_opt, raw_maps) = py_res.map_err(|e| {
            zenpsy_api::whereat::at(
                MetricError::new(ErrorKind::Internal).with_message(e.to_string()),
            )
        })?;

        let mut maps = Vec::with_capacity(raw_maps.len());
        for (key, vals, mw, mh) in raw_maps {
            let cell_w = w.div_ceil(mw).max(1);
            let cell_h = h.div_ceil(mh).max(1);
            let grid = MapGrid::new(w, h)?.with_cells(0, 0, cell_w, cell_h)?;
            let spec = if key == self.map_spec.key() {
                self.map_spec.clone()
            } else {
                self.map_spec.clone().with_key(key)
            };
            maps.push(MapData::new(
                spec,
                vals,
                (mw as usize, mh as usize),
                mw as usize,
                grid,
            )?);
        }

        match scalar_opt {
            Some(scalar) => {
                Assessment::new(std::slice::from_ref(&self.score_spec), vec![scalar], maps)
            }
            None => {
                if !opts.skip_scores() {
                    return fail(
                        MetricError::new(ErrorKind::Internal)
                            .with_message("PyMetric returned None score without skip_scores"),
                    );
                }
                Assessment::from_maps(maps)
            }
        }
    }
}

struct RustPyCueModel {
    name: String,
    func: Py<PyAny>,
    cue_spec: CueSpec,
}

impl CueModel for RustPyCueModel {
    type Output = ZenPrecomputedCues;

    fn id(&self) -> MetricId {
        MetricId::new("py_cue_model", implementation!(1))
    }

    fn cue_specs(&self) -> &[CueSpec] {
        std::slice::from_ref(&self.cue_spec)
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (w, h) = frame.size();
        let func_ref = &self.func;
        let model_name = self.name.as_str();
        let cue_spec = self.cue_spec.clone();

        enum CueCallbackOut {
            Precomputed(ZenPrecomputedCues),
            Grid(Vec<f32>, u32, u32, Vec<ZenSemanticRegion>),
        }

        let py_res: PyResult<CueCallbackOut> = Python::attach(|py| {
            let frame_np = frame_view_to_numpy(py, frame)?;
            let result = func_ref.call1(py, (frame_np,))?;
            let bound = result.bind(py);
            if let Ok(pre) = bound.extract::<PyRef<'_, PyPrecomputedCues>>() {
                return Ok(CueCallbackOut::Precomputed(pre.inner.clone()));
            }
            if let Ok((map_obj, regions_obj)) =
                bound.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
            {
                let (vals, gw, gh) = extract_2d_f32(py, &map_obj)?;
                let py_regions: Vec<PySemanticRegion> = regions_obj.extract()?;
                let regions = py_regions.into_iter().map(|r| r.inner).collect();
                return Ok(CueCallbackOut::Grid(vals, gw, gh, regions));
            }
            let (vals, gw, gh) = extract_2d_f32(py, bound).map_err(|_| {
                PyTypeError::new_err(format!(
                    "PyCueModel({model_name}) callable must return a 2D array/tensor, (2D array, regions), or PrecomputedCues"
                ))
            })?;
            Ok(CueCallbackOut::Grid(vals, gw, gh, Vec::new()))
        });

        let out = py_res.map_err(|e| {
            zenpsy_api::whereat::at(
                MetricError::new(ErrorKind::Internal).with_message(e.to_string()),
            )
        })?;

        match out {
            CueCallbackOut::Precomputed(pre) => Ok(pre),
            CueCallbackOut::Grid(vals, gw, gh, regions) => {
                let cell_w = w.div_ceil(gw).max(1);
                let cell_h = h.div_ceil(gh).max(1);
                let grid = MapGrid::new(w, h)?.with_cells(0, 0, cell_w, cell_h)?;
                let cues = ZenPrecomputedCues::new(w, h)
                    .with_cue_f32(cue_spec, gw, gh, grid, vals)?
                    .with_regions(regions);
                Ok(cues)
            }
        }
    }
}

// ============================================================================
// Python Exposed Types
// ============================================================================

#[pyclass(frozen, name = "ScoreSpec", module = "zenpsy")]
#[derive(Clone)]
pub struct PyScoreSpec {
    inner: ZenScoreSpec,
}

#[pymethods]
impl PyScoreSpec {
    #[getter]
    fn key(&self) -> &str {
        self.inner.key()
    }

    #[getter]
    fn direction(&self) -> &'static str {
        direction_str(self.inner.direction())
    }

    #[getter]
    fn unit(&self) -> &str {
        self.inner.unit()
    }

    #[getter]
    fn perfect(&self) -> Option<f64> {
        self.inner.perfect()
    }

    #[getter]
    fn scale(&self) -> &'static str {
        score_scale_str(self.inner.scale())
    }

    #[getter]
    fn map_normalization(&self) -> &'static str {
        map_norm_str(self.inner.map_normalization())
    }

    #[getter]
    fn spatial_pooling(&self) -> String {
        spatial_pooling_str(self.inner.spatial_pooling())
    }

    fn __repr__(&self) -> String {
        format!(
            "ScoreSpec(key={:?}, direction={:?}, scale={:?}, normalization={:?}, pooling={:?})",
            self.key(),
            self.direction(),
            self.scale(),
            self.map_normalization(),
            self.spatial_pooling()
        )
    }
}

#[pyclass(frozen, name = "Score", module = "zenpsy")]
#[derive(Clone)]
pub struct PyScore {
    spec: ZenScoreSpec,
    value: f64,
}

#[pymethods]
impl PyScore {
    #[getter]
    fn key(&self) -> &str {
        self.spec.key()
    }

    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    #[getter]
    fn loss(&self) -> Option<f64> {
        self.spec.loss(self.value)
    }

    #[getter]
    fn direction(&self) -> &'static str {
        direction_str(self.spec.direction())
    }

    #[getter]
    fn scale(&self) -> &'static str {
        score_scale_str(self.spec.scale())
    }

    #[getter]
    fn spatial_pooling(&self) -> String {
        spatial_pooling_str(self.spec.spatial_pooling())
    }

    #[getter]
    fn map_normalization(&self) -> &'static str {
        map_norm_str(self.spec.map_normalization())
    }

    #[getter]
    fn unit(&self) -> &str {
        self.spec.unit()
    }

    #[getter]
    fn perfect(&self) -> Option<f64> {
        self.spec.perfect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Score(key={:?}, value={}, loss={:?}, scale={:?})",
            self.key(),
            self.value,
            self.loss(),
            self.scale()
        )
    }
}

#[pyclass(frozen, name = "MapView", module = "zenpsy")]
#[derive(Clone)]
pub struct PyMapView {
    spec: ZenScoreSpec,
    grid: MapGrid,
    width: u32,
    height: u32,
    values: Vec<f32>,
}

impl PyMapView {
    fn from_zen(m: ZenMapView<'_>) -> Self {
        let w = m.width();
        let h = m.height();
        let mut values = Vec::with_capacity((w as usize) * (h as usize));
        for y in 0..h {
            if let Some(row) = m.f32_row(y) {
                values.extend_from_slice(row);
            } else {
                for x in 0..w {
                    values.push(m.sample_f64(x, y).unwrap_or(0.0) as f32);
                }
            }
        }
        Self {
            spec: m.spec.clone(),
            grid: m.grid,
            width: w,
            height: h,
            values,
        }
    }

    fn as_zen(&self) -> PyResult<ZenMapView<'_>> {
        let view = ZenMapView::from_f32(&self.spec, &self.values, self.width, self.height)
            .map_err(to_py_val_err)?;
        Ok(view.with_grid(self.grid))
    }
}

#[pymethods]
impl PyMapView {
    #[getter]
    fn key(&self) -> &str {
        self.spec.key()
    }

    #[getter]
    fn width(&self) -> u32 {
        self.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.height
    }

    #[getter]
    fn cell_size(&self) -> (u32, u32) {
        (self.grid.cell_width(), self.grid.cell_height())
    }

    #[getter]
    fn input_size(&self) -> (u32, u32) {
        (self.grid.input_width(), self.grid.input_height())
    }

    #[getter]
    fn normalization(&self) -> &'static str {
        map_norm_str(self.spec.map_normalization())
    }

    #[getter]
    fn spatial_pooling(&self) -> String {
        spatial_pooling_str(self.spec.spatial_pooling())
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let arr = ArrayD::from_shape_vec(
            vec![self.height as usize, self.width as usize],
            self.values.clone(),
        )
        .map_err(to_py_val_err)?;
        Ok(arr.into_pyarray(py).into_any())
    }

    fn to_torch<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let torch = py.import("torch")?;
        let arr = self.to_numpy(py)?;
        torch.call_method1("from_numpy", (arr,))
    }

    fn mean_rect_density(&self, x: u32, y: u32, w: u32, h: u32) -> PyResult<f64> {
        let view = self.as_zen()?;
        view.mean_rect_density(PixelRect::new(x, y, w, h))
            .map_err(to_py_val_err)
    }

    fn max_rect_density(&self, x: u32, y: u32, w: u32, h: u32) -> PyResult<f64> {
        let view = self.as_zen()?;
        view.max_rect_density(PixelRect::new(x, y, w, h))
            .map_err(to_py_val_err)
    }

    fn cue_weighted_mean_rect_density(
        &self,
        cue: &PyCueView,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        strength: f64,
    ) -> PyResult<f64> {
        let map_view = self.as_zen()?;
        let cue_view = cue.as_zen()?;
        map_view
            .cue_weighted_mean_rect_density(&cue_view, PixelRect::new(x, y, w, h), strength)
            .map_err(to_py_val_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "MapView(key={:?}, {}x{}, normalization={:?}, pooling={:?})",
            self.key(),
            self.width,
            self.height,
            self.normalization(),
            self.spatial_pooling()
        )
    }
}

#[pyclass(frozen, name = "Evaluation", module = "zenpsy")]
#[derive(Clone)]
pub struct PyEvaluation {
    scores: Vec<PyScore>,
    linear_energy: Option<PyScore>,
    maps: Vec<PyMapView>,
}

impl PyEvaluation {
    fn from_zen<E: ZenEvaluation>(eval: &E) -> Self {
        let mut scores = Vec::new();
        eval.visit_scores(&mut |s| {
            scores.push(PyScore {
                spec: s.spec.clone(),
                value: s.value,
            });
        });
        let linear_energy = eval.linear_energy_score().map(|s| PyScore {
            spec: s.spec.clone(),
            value: s.value,
        });
        let mut maps = Vec::new();
        eval.visit_maps(&mut |m| {
            maps.push(PyMapView::from_zen(m));
        });
        Self {
            scores,
            linear_energy,
            maps,
        }
    }

    fn from_ref(eval: &EvaluationRef<'_>) -> Self {
        let mut scores = Vec::new();
        eval.visit_scores(|s| {
            scores.push(PyScore {
                spec: s.spec.clone(),
                value: s.value,
            });
        });
        let linear_energy = eval.linear_energy_score().map(|s| PyScore {
            spec: s.spec.clone(),
            value: s.value,
        });
        let mut maps = Vec::new();
        eval.visit_maps(|m| {
            maps.push(PyMapView::from_zen(m));
        });
        Self {
            scores,
            linear_energy,
            maps,
        }
    }
}

#[pymethods]
impl PyEvaluation {
    fn primary_score(&self) -> Option<PyScore> {
        self.scores.first().cloned()
    }

    fn linear_energy_score(&self) -> Option<PyScore> {
        self.linear_energy.clone()
    }

    fn score(&self, key: &str) -> Option<PyScore> {
        self.scores.iter().find(|s| s.spec.key() == key).cloned()
    }

    fn scores(&self) -> Vec<PyScore> {
        self.scores.clone()
    }

    fn primary_map(&self) -> Option<PyMapView> {
        self.maps.first().cloned()
    }

    fn map(&self, key: &str) -> Option<PyMapView> {
        self.maps.iter().find(|m| m.spec.key() == key).cloned()
    }

    fn maps(&self) -> Vec<PyMapView> {
        self.maps.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Evaluation(scores={}, maps={})",
            self.scores.len(),
            self.maps.len()
        )
    }
}

#[pyclass(frozen, name = "ResourcePlan", module = "zenpsy")]
#[derive(Clone)]
pub struct PyResourcePlan {
    inner: ZenResourcePlan,
}

#[pymethods]
impl PyResourcePlan {
    #[getter]
    fn operation(&self) -> &'static str {
        operation_str(self.inner.operation())
    }

    #[getter]
    fn retained_host_bytes(&self) -> Option<u64> {
        self.inner.retained().host().estimate_bytes()
    }

    #[getter]
    fn eval_scratch_host_bytes(&self) -> Option<u64> {
        self.inner.eval_scratch().host().estimate_bytes()
    }

    #[getter]
    fn output_host_bytes(&self) -> Option<u64> {
        self.inner.output().host().estimate_bytes()
    }

    #[getter]
    fn prepare_peak_host_bytes(&self) -> Option<u64> {
        self.inner.prepare_peak().host().estimate_bytes()
    }

    #[getter]
    fn wall_ms(&self) -> Option<u64> {
        self.inner.wall_ms()
    }

    #[getter]
    fn max_scaling_threads(&self) -> u16 {
        self.inner.max_scaling_threads()
    }

    fn total_host_bytes_for_concurrency(&self, lanes: u32) -> Option<u64> {
        self.inner
            .total_host_bytes_for_concurrency(lanes)
            .estimate_bytes()
    }

    fn __repr__(&self) -> String {
        format!(
            "ResourcePlan(op={:?}, retained={:?}, scratch={:?}, output={:?}, wall_ms={:?}, max_threads={})",
            self.operation(),
            self.retained_host_bytes(),
            self.eval_scratch_host_bytes(),
            self.output_host_bytes(),
            self.wall_ms(),
            self.max_scaling_threads()
        )
    }
}

// Built-in metric classes exposed to Python

#[pyclass(frozen, name = "MeanAbsDiff", module = "zenpsy")]
#[derive(Clone, Copy)]
pub struct PyMeanAbsDiff;

#[pymethods]
impl PyMeanAbsDiff {
    #[new]
    fn new() -> Self {
        Self
    }

    fn score_specs(&self) -> Vec<PyScoreSpec> {
        BuiltInKind::Mad
            .score_specs()
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn map_specs(&self) -> Vec<PyScoreSpec> {
        BuiltInKind::Mad
            .map_specs()
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn __repr__(&self) -> &'static str {
        "MeanAbsDiff()"
    }
}

#[pyclass(frozen, name = "Mse", module = "zenpsy")]
#[derive(Clone, Copy)]
pub struct PyMse;

#[pymethods]
impl PyMse {
    #[new]
    fn new() -> Self {
        Self
    }

    fn score_specs(&self) -> Vec<PyScoreSpec> {
        BuiltInKind::Mse
            .score_specs()
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn map_specs(&self) -> Vec<PyScoreSpec> {
        BuiltInKind::Mse
            .map_specs()
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn __repr__(&self) -> &'static str {
        "Mse()"
    }
}

#[pyclass(frozen, name = "Psnr", module = "zenpsy")]
#[derive(Clone, Copy)]
pub struct PyPsnr;

#[pymethods]
impl PyPsnr {
    #[new]
    fn new() -> Self {
        Self
    }

    fn score_specs(&self) -> Vec<PyScoreSpec> {
        BuiltInKind::Psnr
            .score_specs()
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn map_specs(&self) -> Vec<PyScoreSpec> {
        BuiltInKind::Psnr
            .map_specs()
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn __repr__(&self) -> &'static str {
        "Psnr()"
    }
}

#[pyclass(name = "PyMetric", module = "zenpsy")]
pub struct PyMetricWrapper {
    name: String,
    evaluate_fn: Py<PyAny>,
    prepare_fn: Option<Py<PyAny>>,
    hints: CallableHints,
    score_spec: ZenScoreSpec,
    map_spec: ZenScoreSpec,
    backend: Backend,
    symmetric: bool,
    input_format: PyInputFormat,
    jxl_steering: Option<JxlSteeringCfg>,
    jxl_target: Option<JxlTargetCfg>,
}

impl PyMetricWrapper {
    fn to_rust(&self, py: Python<'_>) -> RustPyMetric {
        RustPyMetric {
            name: self.name.clone(),
            evaluate_fn: self.evaluate_fn.clone_ref(py),
            prepare_fn: self.prepare_fn.as_ref().map(|f| f.clone_ref(py)),
            hints: self.hints,
            score_spec: self.score_spec.clone(),
            map_spec: self.map_spec.clone(),
            backend: self.backend,
            symmetric: self.symmetric,
            input_format: self.input_format,
            jxl_steering: self.jxl_steering,
            jxl_target: self.jxl_target,
        }
    }
}

#[pymethods]
impl PyMetricWrapper {
    #[new]
    #[pyo3(signature = (
        name,
        evaluate_fn,
        *,
        prepare_fn = None,
        direction = "lower",
        perfect = Some(0.0),
        scale = "psychophysical",
        map_key = "diffmap",
        map_normalization = "density",
        spatial_pooling = "mean",
        backend = "cpu",
        jxl_steering = None,
        jxl_target = None,
        symmetric = false,
        input_format = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        name: String,
        evaluate_fn: Py<PyAny>,
        prepare_fn: Option<Py<PyAny>>,
        direction: &str,
        perfect: Option<f64>,
        scale: &str,
        map_key: &str,
        map_normalization: &str,
        spatial_pooling: &str,
        backend: &str,
        jxl_steering: Option<&Bound<'_, PyDict>>,
        jxl_target: Option<&Bound<'_, PyDict>>,
        symmetric: bool,
        input_format: Option<&str>,
    ) -> PyResult<Self> {
        if name.trim().is_empty() {
            return Err(PyValueError::new_err("PyMetric name must not be empty"));
        }
        if map_key.trim().is_empty() {
            return Err(PyValueError::new_err("PyMetric map_key must not be empty"));
        }
        let dir = parse_direction(direction)?;
        let sc = parse_score_scale(scale)?;
        let norm = parse_map_norm(map_normalization)?;
        let pool = parse_spatial_pooling(spatial_pooling)?;
        let parsed_backend = parse_backend(backend)?;
        let parsed_steering = parse_jxl_steering(jxl_steering)?;
        let parsed_target = parse_jxl_target(jxl_target)?;
        let parsed_input_format = PyInputFormat::parse(input_format)?;
        let hints = inspect_callable_hints(py, evaluate_fn.bind(py));

        let mut score_spec = ZenScoreSpec::new("py", dir)
            .with_key(name.clone())
            .with_scale(sc)
            .with_spatial_pooling(pool);
        if let Some(p) = perfect {
            if p.is_nan() || p == f64::NEG_INFINITY {
                return Err(PyValueError::new_err("invalid perfect value"));
            }
            score_spec = score_spec.with_perfect(p);
        }

        let mut map_spec = ZenScoreSpec::new("diffmap", dir)
            .with_key(map_key.to_owned())
            .with_scale(sc)
            .with_map_normalization(norm)
            .with_spatial_pooling(pool);
        if let Some(p) = perfect {
            map_spec = map_spec.with_perfect(p);
        }

        Ok(Self {
            name,
            evaluate_fn,
            prepare_fn,
            hints,
            score_spec,
            map_spec,
            backend: parsed_backend,
            symmetric,
            input_format: parsed_input_format,
            jxl_steering: parsed_steering,
            jxl_target: parsed_target,
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn evaluate_fn(&self, py: Python<'_>) -> Py<PyAny> {
        self.evaluate_fn.clone_ref(py)
    }

    #[getter]
    fn prepare_fn(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.prepare_fn.as_ref().map(|f| f.clone_ref(py))
    }

    #[getter]
    fn direction(&self) -> &'static str {
        direction_str(self.score_spec.direction())
    }

    #[getter]
    fn perfect(&self) -> Option<f64> {
        self.score_spec.perfect()
    }

    #[getter]
    fn scale(&self) -> &'static str {
        score_scale_str(self.score_spec.scale())
    }

    #[getter]
    fn map_key(&self) -> &str {
        self.map_spec.key()
    }

    #[getter]
    fn map_normalization(&self) -> &'static str {
        map_norm_str(self.map_spec.map_normalization())
    }

    #[getter]
    fn spatial_pooling(&self) -> String {
        spatial_pooling_str(self.map_spec.spatial_pooling())
    }

    #[getter]
    fn backend(&self) -> &'static str {
        backend_str(self.backend)
    }

    #[getter]
    fn symmetric(&self) -> bool {
        self.symmetric
    }

    #[getter]
    fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[getter]
    fn input_format(&self) -> &'static str {
        self.input_format.as_str()
    }

    #[getter]
    fn jxl_steering(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let Some(st) = self.jxl_steering else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("scale", st.scale)?;
        d.set_item("exponent", st.exponent)?;
        d.set_item("block_p_norm", st.block_p_norm)?;
        Ok(Some(d.unbind()))
    }

    #[getter]
    fn jxl_target(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let Some(tg) = self.jxl_target else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("scale", tg.scale)?;
        d.set_item("exponent", tg.exponent)?;
        Ok(Some(d.unbind()))
    }

    fn metric_id_config(&self, py: Python<'_>) -> Vec<(String, String)> {
        let id = self.to_rust(py).id();
        id.config()
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn metric_id_backend(&self, py: Python<'_>) -> &'static str {
        backend_str(self.to_rust(py).id().implementation().backend())
    }

    fn metric_id_str(&self, py: Python<'_>) -> String {
        self.to_rust(py).id().to_string()
    }

    fn score_specs(&self) -> Vec<PyScoreSpec> {
        vec![PyScoreSpec {
            inner: self.score_spec.clone(),
        }]
    }

    fn map_specs(&self) -> Vec<PyScoreSpec> {
        vec![PyScoreSpec {
            inner: self.map_spec.clone(),
        }]
    }

    fn __repr__(&self) -> String {
        format!("PyMetric({:?}, backend={:?})", self.name, self.backend())
    }
}

enum PreparedInner {
    BuiltIn(ZenPreparedReference<BuiltInPrepared>),
    Py(ZenPreparedReference<RustPyPrepared>),
}

#[pyclass(name = "PreparedReference", module = "zenpsy")]
pub struct PyPreparedReference {
    inner: PreparedInner,
}

#[pymethods]
impl PyPreparedReference {
    #[getter]
    fn size(&self) -> (u32, u32) {
        match &self.inner {
            PreparedInner::BuiltIn(p) => p.size(),
            PreparedInner::Py(p) => p.size(),
        }
    }

    fn score_specs(&self) -> Vec<PyScoreSpec> {
        let specs = match &self.inner {
            PreparedInner::BuiltIn(p) => p.score_specs(),
            PreparedInner::Py(p) => p.score_specs(),
        };
        specs
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    fn map_specs(&self) -> Vec<PyScoreSpec> {
        let specs = match &self.inner {
            PreparedInner::BuiltIn(p) => p.map_specs(),
            PreparedInner::Py(p) => p.map_specs(),
        };
        specs
            .iter()
            .cloned()
            .map(|inner| PyScoreSpec { inner })
            .collect()
    }

    #[pyo3(signature = (candidate, *, native_map = false, map_key = None, map_keys = None, skip_scores = false, max_threads = None))]
    #[allow(clippy::too_many_arguments)]
    fn score(
        &mut self,
        py: Python<'_>,
        candidate: &Bound<'_, PyAny>,
        native_map: bool,
        map_key: Option<String>,
        map_keys: Option<Vec<String>>,
        skip_scores: bool,
        max_threads: Option<usize>,
    ) -> PyResult<PyEvaluation> {
        let cand = coerce_frame(py, candidate)?;
        let key_refs: Option<Vec<&str>> = map_keys
            .as_ref()
            .map(|ks| ks.iter().map(String::as_str).collect());
        let opts = build_eval_opts(
            native_map,
            map_key.as_deref(),
            key_refs.as_deref(),
            skip_scores,
            max_threads,
        )?;
        match &mut self.inner {
            PreparedInner::BuiltIn(p) => {
                let eval = p.score(&cand.as_view(), opts).map_err(to_py_val_err)?;
                Ok(PyEvaluation::from_zen(&eval))
            }
            PreparedInner::Py(p) => {
                let eval = p.score(&cand.as_view(), opts).map_err(to_py_val_err)?;
                Ok(PyEvaluation::from_zen(&eval))
            }
        }
    }

    #[pyo3(signature = (x, y, width, height, tile_candidate, *, native_map = false, map_key = None, map_keys = None, skip_scores = false, max_threads = None))]
    #[allow(clippy::too_many_arguments)]
    fn score_region(
        &self,
        py: Python<'_>,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        tile_candidate: &Bound<'_, PyAny>,
        native_map: bool,
        map_key: Option<String>,
        map_keys: Option<Vec<String>>,
        skip_scores: bool,
        max_threads: Option<usize>,
    ) -> PyResult<PyEvaluation> {
        let PreparedInner::BuiltIn(ref inner) = self.inner else {
            return Err(PyTypeError::new_err(
                "PyMetric does not implement PrepareRegion",
            ));
        };
        let cand = coerce_frame(py, tile_candidate)?;
        let rect = PixelRect::new(x, y, width, height);
        let prep_opts = build_eval_opts(false, None, None, false, max_threads)?;
        let mut reg = inner
            .prepare_region(rect, prep_opts)
            .map_err(to_py_val_err)?;
        let key_refs: Option<Vec<&str>> = map_keys
            .as_ref()
            .map(|ks| ks.iter().map(String::as_str).collect());
        let score_opts = build_eval_opts(
            native_map,
            map_key.as_deref(),
            key_refs.as_deref(),
            skip_scores,
            max_threads,
        )?;
        let eval = reg
            .score(&cand.as_view(), score_opts)
            .map_err(to_py_val_err)?;
        Ok(PyEvaluation::from_zen(&eval))
    }

    #[pyo3(signature = (baseline, *, max_threads = None))]
    fn prepare_patch_session(
        &self,
        py: Python<'_>,
        baseline: &Bound<'_, PyAny>,
        max_threads: Option<usize>,
    ) -> PyResult<PyPatchSession> {
        let PreparedInner::BuiltIn(ref inner) = self.inner else {
            return Err(PyTypeError::new_err(
                "PyMetric does not implement PreparePatchSession",
            ));
        };
        let base_frame = coerce_frame(py, baseline)?;
        let opts = build_eval_opts(false, None, None, false, max_threads)?;
        let session = inner
            .prepare_patch_session(&base_frame.as_view(), opts)
            .map_err(to_py_val_err)?;
        Ok(PyPatchSession { inner: session })
    }
}

#[pyclass(name = "PatchSession", module = "zenpsy")]
pub struct PyPatchSession {
    inner: PreparedPatchSession<BuiltInPatchSession>,
}

#[pymethods]
impl PyPatchSession {
    #[getter]
    fn size(&self) -> (u32, u32) {
        self.inner.size()
    }

    fn current(&self) -> PyResult<PyEvaluation> {
        let mut out = None;
        self.inner
            .with_current(&mut |view| {
                out = Some(PyEvaluation::from_ref(view));
                Ok(())
            })
            .map_err(to_py_val_err)?;
        out.ok_or_else(|| PyValueError::new_err("no current evaluation"))
    }

    #[pyo3(signature = (x, y, patch, *, native_map = false, map_key = None))]
    fn probe_patch(
        &mut self,
        py: Python<'_>,
        x: u32,
        y: u32,
        patch: &Bound<'_, PyAny>,
        native_map: bool,
        map_key: Option<String>,
    ) -> PyResult<PyEvaluation> {
        let patch_frame = coerce_frame(py, patch)?;
        let (pw, ph) = patch_frame.as_view().size();
        let rect = PixelRect::new(x, y, pw, ph);
        let opts = build_eval_opts(native_map, map_key.as_deref(), None, false, None)?;
        let eval = self
            .inner
            .probe_patch(rect, &patch_frame.as_view(), opts)
            .map_err(to_py_val_err)?;
        Ok(PyEvaluation::from_zen(&eval))
    }

    #[pyo3(signature = (x, y, patch, *, native_map = false, map_key = None))]
    fn apply_patch(
        &mut self,
        py: Python<'_>,
        x: u32,
        y: u32,
        patch: &Bound<'_, PyAny>,
        native_map: bool,
        map_key: Option<String>,
    ) -> PyResult<PyEvaluation> {
        let patch_frame = coerce_frame(py, patch)?;
        let (pw, ph) = patch_frame.as_view().size();
        let rect = PixelRect::new(x, y, pw, ph);
        let opts = build_eval_opts(native_map, map_key.as_deref(), None, false, None)?;
        let eval = self
            .inner
            .apply_patch(rect, &patch_frame.as_view(), opts)
            .map_err(to_py_val_err)?;
        Ok(PyEvaluation::from_zen(&eval))
    }
}

// ============================================================================
// Cues & Semantic Regions
// ============================================================================

#[pyclass(frozen, from_py_object, name = "SemanticRegion", module = "zenpsy")]
#[derive(Clone)]
pub struct PySemanticRegion {
    inner: ZenSemanticRegion,
}

#[pymethods]
impl PySemanticRegion {
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind().as_str()
    }

    #[getter]
    fn bbox(&self) -> (f32, f32, f32, f32) {
        let b = self.inner.bbox();
        (b[0], b[1], b[2], b[3])
    }

    #[getter]
    fn core_bbox(&self) -> Option<(f32, f32, f32, f32)> {
        self.inner.core_bbox().map(|b| (b[0], b[1], b[2], b[3]))
    }

    #[getter]
    fn confidence(&self) -> f32 {
        self.inner.confidence()
    }

    fn to_pixel_rect(&self, img_w: u32, img_h: u32) -> Option<(u32, u32, u32, u32)> {
        self.inner
            .to_pixel_rect(img_w, img_h)
            .map(|r| (r.x, r.y, r.width, r.height))
    }

    fn __repr__(&self) -> String {
        format!(
            "SemanticRegion(kind={:?}, bbox={:?}, conf={:.3})",
            self.kind(),
            self.bbox(),
            self.confidence()
        )
    }
}

#[pyclass(frozen, name = "CueView", module = "zenpsy")]
#[derive(Clone)]
pub struct PyCueView {
    spec: CueSpec,
    grid: MapGrid,
    width: u32,
    height: u32,
    values: Vec<f32>,
}

impl PyCueView {
    fn from_zen(c: ZenCueView<'_>) -> Self {
        let w = c.width();
        let h = c.height();
        let mut values = Vec::with_capacity((w as usize) * (h as usize));
        for y in 0..h {
            for x in 0..w {
                values.push(c.raw_at(x, y).unwrap_or(0.0) as f32);
            }
        }
        Self {
            spec: c.spec().clone(),
            grid: c.grid(),
            width: w,
            height: h,
            values,
        }
    }

    fn as_zen(&self) -> PyResult<ZenCueView<'_>> {
        ZenCueView::from_f32(&self.spec, &self.values, self.width, self.height, self.grid)
            .map_err(to_py_val_err)
    }
}

#[pymethods]
impl PyCueView {
    #[getter]
    fn kind(&self) -> &'static str {
        cue_kind_str(self.spec.kind())
    }

    #[getter]
    fn key(&self) -> &str {
        self.spec.key()
    }

    #[getter]
    fn scale(&self) -> &'static str {
        cue_scale_str(self.spec.scale())
    }

    #[getter]
    fn width(&self) -> u32 {
        self.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.height
    }

    fn mean_rect(&self, x: u32, y: u32, w: u32, h: u32) -> PyResult<f64> {
        let view = self.as_zen()?;
        view.mean_rect(PixelRect::new(x, y, w, h))
            .map_err(to_py_val_err)
    }

    fn max_rect(&self, x: u32, y: u32, w: u32, h: u32) -> PyResult<f64> {
        let view = self.as_zen()?;
        view.max_rect(PixelRect::new(x, y, w, h))
            .map_err(to_py_val_err)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let arr = ArrayD::from_shape_vec(
            vec![self.height as usize, self.width as usize],
            self.values.clone(),
        )
        .map_err(to_py_val_err)?;
        Ok(arr.into_pyarray(py).into_any())
    }

    fn to_torch<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let torch = py.import("torch")?;
        let arr = self.to_numpy(py)?;
        torch.call_method1("from_numpy", (arr,))
    }

    fn __repr__(&self) -> String {
        format!(
            "CueView(kind={:?}, key={:?}, {}x{}, scale={:?})",
            self.kind(),
            self.key(),
            self.width,
            self.height,
            self.scale()
        )
    }
}

#[pyclass(frozen, name = "CueEvaluation", module = "zenpsy")]
#[derive(Clone)]
pub struct PyCueEvaluation {
    cues: Vec<PyCueView>,
    regions: Vec<PySemanticRegion>,
}

impl PyCueEvaluation {
    fn from_zen<E: ZenCueEvaluation>(eval: &E) -> Self {
        let mut cues = Vec::new();
        eval.visit_cues(&mut |c| {
            cues.push(PyCueView::from_zen(c));
        });
        let regions = eval
            .regions()
            .iter()
            .copied()
            .map(|inner| PySemanticRegion { inner })
            .collect();
        Self { cues, regions }
    }
}

#[pymethods]
impl PyCueEvaluation {
    fn cue(&self, kind: &str) -> PyResult<Option<PyCueView>> {
        if let Ok(parsed) = parse_cue_kind(kind) {
            return Ok(self.cues.iter().find(|c| c.spec.kind() == parsed).cloned());
        }
        Ok(self.cues.iter().find(|c| c.spec.key() == kind).cloned())
    }

    fn cue_by_key(&self, key: &str) -> Option<PyCueView> {
        self.cues.iter().find(|c| c.spec.key() == key).cloned()
    }

    fn cues(&self) -> Vec<PyCueView> {
        self.cues.clone()
    }

    fn regions(&self) -> Vec<PySemanticRegion> {
        self.regions.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "CueEvaluation(cues={}, regions={})",
            self.cues.len(),
            self.regions.len()
        )
    }
}

#[pyclass(frozen, name = "PrecomputedCues", module = "zenpsy")]
#[derive(Clone)]
pub struct PyPrecomputedCues {
    inner: ZenPrecomputedCues,
}

#[pymethods]
impl PyPrecomputedCues {
    #[new]
    fn new(input_w: u32, input_h: u32) -> PyResult<Self> {
        if input_w == 0 || input_h == 0 {
            return Err(PyValueError::new_err(
                "PrecomputedCues input dimensions must be non-zero",
            ));
        }
        Ok(Self {
            inner: ZenPrecomputedCues::new(input_w, input_h),
        })
    }

    #[getter]
    fn input_size(&self) -> (u32, u32) {
        self.inner.input_size()
    }

    #[pyo3(signature = (kind, scale, array_or_tensor, *, origin_x = 0, origin_y = 0, cell_w = None, cell_h = None, key = None))]
    #[allow(clippy::too_many_arguments)]
    fn with_cue(
        &self,
        py: Python<'_>,
        kind: &str,
        scale: &str,
        array_or_tensor: &Bound<'_, PyAny>,
        origin_x: i64,
        origin_y: i64,
        cell_w: Option<u32>,
        cell_h: Option<u32>,
        key: Option<String>,
    ) -> PyResult<Self> {
        let cue_kind = parse_cue_kind(kind)?;
        let cue_scale = parse_cue_scale(scale)?;
        let mut spec = CueSpec::new(cue_kind).with_scale(cue_scale);
        if let Some(k) = key {
            spec = spec.with_key(k);
        }
        let (values, gw, gh) = extract_2d_f32(py, array_or_tensor)?;
        let (iw, ih) = self.inner.input_size();
        let cw = cell_w.unwrap_or_else(|| iw.div_ceil(gw).max(1));
        let ch = cell_h.unwrap_or_else(|| ih.div_ceil(gh).max(1));
        let grid = MapGrid::new(iw, ih)
            .and_then(|g| g.with_cells(origin_x, origin_y, cw, ch))
            .map_err(to_py_val_err)?;
        let next = self
            .inner
            .clone()
            .with_cue_f32(spec, gw, gh, grid, values)
            .map_err(to_py_val_err)?;
        Ok(Self { inner: next })
    }

    #[pyo3(signature = (kind, bbox, confidence, *, coord_space = "unit", core_bbox = None))]
    fn with_region(
        &self,
        kind: &str,
        bbox: (f32, f32, f32, f32),
        confidence: f32,
        coord_space: &str,
        core_bbox: Option<(f32, f32, f32, f32)>,
    ) -> PyResult<Self> {
        let rkind = parse_region_kind(kind)?;
        let b = [bbox.0, bbox.1, bbox.2, bbox.3];
        let (iw, ih) = self.inner.input_size();
        let mut region = match coord_space.trim().to_ascii_lowercase().as_str() {
            "unit" => ZenSemanticRegion::from_unit(rkind, b, confidence),
            "percent" => ZenSemanticRegion::from_percent(rkind, b, confidence),
            "pixels" => ZenSemanticRegion::from_pixels(rkind, b, iw, ih, confidence)
                .ok_or_else(|| PyValueError::new_err("invalid pixel bbox for SemanticRegion"))?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown coord_space {other:?} (expected 'unit', 'percent', or 'pixels')"
                )));
            }
        };
        if let Some(cb) = core_bbox {
            let c = [cb.0, cb.1, cb.2, cb.3];
            region = match coord_space.trim().to_ascii_lowercase().as_str() {
                "unit" => region.with_core_unit(c),
                "percent" => region.with_core_percent(c),
                "pixels" => {
                    let inv_w = 1.0 / f64::from(iw);
                    let inv_h = 1.0 / f64::from(ih);
                    region.with_core_unit([
                        (f64::from(c[0]) * inv_w) as f32,
                        (f64::from(c[1]) * inv_h) as f32,
                        (f64::from(c[2]) * inv_w) as f32,
                        (f64::from(c[3]) * inv_h) as f32,
                    ])
                }
                _ => region,
            };
        }
        let mut regions = self.inner.regions().to_vec();
        regions.push(region);
        let next = self.inner.clone().with_regions(regions);
        Ok(Self { inner: next })
    }

    #[pyo3(signature = (width, height, format = None))]
    fn plan_cues(
        &self,
        width: u32,
        height: u32,
        format: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyResourcePlan> {
        let fmt = match format {
            Some(f) => resolve_format_arg(f)?,
            None => ZenPixelFormat::RGB8_SRGB,
        };
        let query = ResourceQuery::new(FrameSpec::packed(width, height, fmt));
        let plan = CueModel::plan_cues(&self.inner, &query).map_err(to_py_val_err)?;
        Ok(PyResourcePlan { inner: plan })
    }
}

#[pyclass(name = "PyCueModel", module = "zenpsy")]
pub struct PyCueModelWrapper {
    name: String,
    func: Py<PyAny>,
    cue_spec: CueSpec,
}

#[pymethods]
impl PyCueModelWrapper {
    #[new]
    #[pyo3(signature = (name, r#fn, *, kind = "saliency", scale = "unit_interval"))]
    fn new(name: String, r#fn: Py<PyAny>, kind: &str, scale: &str) -> PyResult<Self> {
        if name.trim().is_empty() {
            return Err(PyValueError::new_err("PyCueModel name must not be empty"));
        }
        let cue_kind = parse_cue_kind(kind)?;
        let cue_scale = parse_cue_scale(scale)?;
        let cue_spec = CueSpec::new(cue_kind).with_scale(cue_scale);
        Ok(Self {
            name,
            func: r#fn,
            cue_spec,
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!("PyCueModel({:?})", self.name)
    }
}

// ============================================================================
// Top-level Checked Functions
// ============================================================================

fn build_eval_opts<'a>(
    native_map: bool,
    map_key: Option<&'a str>,
    map_keys: Option<&'a [&'a str]>,
    skip_scores: bool,
    max_threads: Option<usize>,
) -> PyResult<EvalOpts<'a>> {
    if map_key.is_some() && map_keys.is_some() {
        return Err(PyValueError::new_err(
            "pass either map_key or map_keys, not both",
        ));
    }
    let mut opts = EvalOpts::new();
    if let Some(keys) = map_keys {
        opts = opts.with_maps(keys);
    } else if let Some(k) = map_key {
        opts = opts.with_map(k);
    } else if native_map {
        opts = opts.with_native_map();
    }
    if skip_scores {
        opts = opts.with_skip_scores(true);
    }
    if let Some(t) = max_threads {
        let nz = NonZeroUsize::new(t)
            .ok_or_else(|| PyValueError::new_err("max_threads must be >= 1"))?;
        opts = opts.with_max_threads(nz);
    }
    Ok(opts)
}

fn resolve_builtin_metric(obj: &Bound<'_, PyAny>) -> Option<BuiltInKind> {
    if obj.is_instance_of::<PyMeanAbsDiff>() {
        Some(BuiltInKind::Mad)
    } else if obj.is_instance_of::<PyMse>() {
        Some(BuiltInKind::Mse)
    } else if obj.is_instance_of::<PyPsnr>() {
        Some(BuiltInKind::Psnr)
    } else {
        None
    }
}

/// Checked one-shot full-reference scoring over any built-in metric or PyMetric.
#[pyfunction]
#[pyo3(signature = (metric, reference, candidate, *, native_map = false, map_key = None, map_keys = None, skip_scores = false, max_threads = None))]
#[allow(clippy::too_many_arguments)]
fn score(
    py: Python<'_>,
    metric: &Bound<'_, PyAny>,
    reference: &Bound<'_, PyAny>,
    candidate: &Bound<'_, PyAny>,
    native_map: bool,
    map_key: Option<String>,
    map_keys: Option<Vec<String>>,
    skip_scores: bool,
    max_threads: Option<usize>,
) -> PyResult<PyEvaluation> {
    let ref_frame = coerce_frame(py, reference)?;
    let cand_frame = coerce_frame(py, candidate)?;
    let key_refs: Option<Vec<&str>> = map_keys
        .as_ref()
        .map(|ks| ks.iter().map(String::as_str).collect());
    let opts = build_eval_opts(
        native_map,
        map_key.as_deref(),
        key_refs.as_deref(),
        skip_scores,
        max_threads,
    )?;

    if let Some(kind) = resolve_builtin_metric(metric) {
        let mut m = BuiltInMetric::new(kind);
        let eval = zen_score(&mut m, &ref_frame.as_view(), &cand_frame.as_view(), opts)
            .map_err(to_py_val_err)?;
        return Ok(PyEvaluation::from_zen(&eval));
    }

    if let Ok(py_m) = metric.extract::<PyRef<'_, PyMetricWrapper>>() {
        let mut rust_m = py_m.to_rust(py);
        let eval = zen_score(
            &mut rust_m,
            &ref_frame.as_view(),
            &cand_frame.as_view(),
            opts,
        )
        .map_err(to_py_val_err)?;
        return Ok(PyEvaluation::from_zen(&eval));
    }

    Err(PyTypeError::new_err(
        "metric must be MeanAbsDiff, Mse, Psnr, or PyMetric",
    ))
}

/// Prepare a reusable reference cache for scoring multiple candidates or running patch sessions.
#[pyfunction]
#[pyo3(signature = (metric, reference, *, max_threads = None))]
fn prepare_reference(
    py: Python<'_>,
    metric: &Bound<'_, PyAny>,
    reference: &Bound<'_, PyAny>,
    max_threads: Option<usize>,
) -> PyResult<PyPreparedReference> {
    let ref_frame = coerce_frame(py, reference)?;
    let opts = build_eval_opts(false, None, None, false, max_threads)?;
    if let Some(kind) = resolve_builtin_metric(metric) {
        let m = BuiltInMetric::new(kind);
        let prepared =
            zen_prepare_reference(&m, &ref_frame.as_view(), opts).map_err(to_py_val_err)?;
        return Ok(PyPreparedReference {
            inner: PreparedInner::BuiltIn(prepared),
        });
    }
    if let Ok(py_m) = metric.extract::<PyRef<'_, PyMetricWrapper>>() {
        let rust_m = py_m.to_rust(py);
        let prepared =
            zen_prepare_reference(&rust_m, &ref_frame.as_view(), opts).map_err(to_py_val_err)?;
        return Ok(PyPreparedReference {
            inner: PreparedInner::Py(prepared),
        });
    }
    Err(PyTypeError::new_err(
        "prepare_reference requires MeanAbsDiff, Mse, Psnr, or PyMetric",
    ))
}

/// Pre-allocation resource plan for prepare_reference.
#[pyfunction]
#[pyo3(signature = (metric, width, height, format = None, *, native_map = false, map_key = None, max_threads = None, concurrency = 1))]
#[allow(clippy::too_many_arguments)]
fn plan_prepare(
    metric: &Bound<'_, PyAny>,
    width: u32,
    height: u32,
    format: Option<&Bound<'_, PyAny>>,
    native_map: bool,
    map_key: Option<String>,
    max_threads: Option<usize>,
    concurrency: usize,
) -> PyResult<PyResourcePlan> {
    let fmt = match format {
        Some(f) => resolve_format_arg(f)?,
        None => ZenPixelFormat::RGB8_SRGB,
    };
    let mut query = ResourceQuery::new(FrameSpec::packed(width, height, fmt));
    if let Some(ref k) = map_key {
        query = query.with_map_request(MapRequest::Named(k.as_str()));
    } else if native_map {
        query = query.with_native_map();
    }
    if let Some(t) = max_threads {
        let nz = NonZeroUsize::new(t)
            .ok_or_else(|| PyValueError::new_err("max_threads must be >= 1"))?;
        query = query.with_max_threads(nz);
    }
    let lanes = NonZeroUsize::new(concurrency)
        .ok_or_else(|| PyValueError::new_err("concurrency must be >= 1"))?;
    query = query.with_concurrency(lanes);

    if let Some(kind) = resolve_builtin_metric(metric) {
        let m = BuiltInMetric::new(kind);
        let plan = zen_plan_prepare(&m, &query).map_err(to_py_val_err)?;
        return Ok(PyResourcePlan { inner: plan });
    }
    if let Ok(py_m) = metric.extract::<PyRef<'_, PyMetricWrapper>>() {
        let rust_m = py_m.to_rust(metric.py());
        let plan = zen_plan_prepare(&rust_m, &query).map_err(to_py_val_err)?;
        return Ok(PyResourcePlan { inner: plan });
    }
    Err(PyTypeError::new_err(
        "plan_prepare requires MeanAbsDiff, Mse, Psnr, or PyMetric",
    ))
}

/// Pre-allocation resource plan for one-shot score.
#[pyfunction]
#[pyo3(signature = (metric, width, height, format = None, *, native_map = false, map_key = None, max_threads = None, concurrency = 1))]
#[allow(clippy::too_many_arguments)]
fn plan_score(
    metric: &Bound<'_, PyAny>,
    width: u32,
    height: u32,
    format: Option<&Bound<'_, PyAny>>,
    native_map: bool,
    map_key: Option<String>,
    max_threads: Option<usize>,
    concurrency: usize,
) -> PyResult<PyResourcePlan> {
    let fmt = match format {
        Some(f) => resolve_format_arg(f)?,
        None => ZenPixelFormat::RGB8_SRGB,
    };
    let mut query = ResourceQuery::new(FrameSpec::packed(width, height, fmt));
    if let Some(ref k) = map_key {
        query = query.with_map_request(MapRequest::Named(k.as_str()));
    } else if native_map {
        query = query.with_native_map();
    }
    if let Some(t) = max_threads {
        let nz = NonZeroUsize::new(t)
            .ok_or_else(|| PyValueError::new_err("max_threads must be >= 1"))?;
        query = query.with_max_threads(nz);
    }
    let lanes = NonZeroUsize::new(concurrency)
        .ok_or_else(|| PyValueError::new_err("concurrency must be >= 1"))?;
    query = query.with_concurrency(lanes);

    if let Some(kind) = resolve_builtin_metric(metric) {
        let m = BuiltInMetric::new(kind);
        let plan = zen_plan_score(&m, &query).map_err(to_py_val_err)?;
        return Ok(PyResourcePlan { inner: plan });
    }
    if let Ok(py_m) = metric.extract::<PyRef<'_, PyMetricWrapper>>() {
        let rust_m = py_m.to_rust(metric.py());
        let plan = zen_plan_score(&rust_m, &query).map_err(to_py_val_err)?;
        return Ok(PyResourcePlan { inner: plan });
    }
    Err(PyTypeError::new_err(
        "metric must be MeanAbsDiff, Mse, Psnr, or PyMetric",
    ))
}

/// Checked single-frame visual cue analysis through zenpsy_api::cues::analyze_cues.
#[pyfunction]
#[pyo3(signature = (cue_model, frame, *, max_threads = None))]
fn analyze_cues(
    py: Python<'_>,
    cue_model: &Bound<'_, PyAny>,
    frame: &Bound<'_, PyAny>,
    max_threads: Option<usize>,
) -> PyResult<PyCueEvaluation> {
    let coerced = coerce_frame(py, frame)?;
    let opts = build_eval_opts(false, None, None, false, max_threads)?;

    if let Ok(pre) = cue_model.extract::<PyRef<'_, PyPrecomputedCues>>() {
        let mut model = pre.inner.clone();
        let eval = zen_analyze_cues(&mut model, &coerced.as_view(), opts).map_err(to_py_val_err)?;
        return Ok(PyCueEvaluation::from_zen(&eval));
    }

    if let Ok(py_cue) = cue_model.extract::<PyRef<'_, PyCueModelWrapper>>() {
        let mut model = RustPyCueModel {
            name: py_cue.name.clone(),
            func: py_cue.func.clone_ref(py),
            cue_spec: py_cue.cue_spec.clone(),
        };
        let eval = zen_analyze_cues(&mut model, &coerced.as_view(), opts).map_err(to_py_val_err)?;
        return Ok(PyCueEvaluation::from_zen(&eval));
    }

    Err(PyTypeError::new_err(
        "cue_model must be PrecomputedCues or PyCueModel",
    ))
}

#[pymodule]
fn _zenpsy(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScoreSpec>()?;
    m.add_class::<PyScore>()?;
    m.add_class::<PyMapView>()?;
    m.add_class::<PyEvaluation>()?;
    m.add_class::<PyResourcePlan>()?;
    m.add_class::<PyMeanAbsDiff>()?;
    m.add_class::<PyMse>()?;
    m.add_class::<PyPsnr>()?;
    m.add_class::<PyMetricWrapper>()?;
    m.add_class::<PyPreparedReference>()?;
    m.add_class::<PyPatchSession>()?;
    m.add_class::<PySemanticRegion>()?;
    m.add_class::<PyCueView>()?;
    m.add_class::<PyCueEvaluation>()?;
    m.add_class::<PyPrecomputedCues>()?;
    m.add_class::<PyCueModelWrapper>()?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_reference, m)?)?;
    m.add_function(wrap_pyfunction!(plan_prepare, m)?)?;
    m.add_function(wrap_pyfunction!(plan_score, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_cues, m)?)?;
    Ok(())
}
