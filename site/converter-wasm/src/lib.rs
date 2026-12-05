//! Executable zenpixels 0.6 Raster aliases and conversion kernels for the docs site.
#![forbid(unsafe_code)]

mod storage;

use serde_json::{Value, json};
use wasm_bindgen::prelude::*;
use zenpixels::{
    AlphaMode, ChannelOrder, ColorSpace, DiffuseWhite, HlgMode, HlgRendering, Nits, PixelBuf,
    PixelFormat, Primaries, SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpixels_convert::{AlphaPolicy, ConvertPolicy, DepthPolicy, LumaCoefficients, RowPlan};

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v[key]
        .as_str()
        .ok_or_else(|| format!("Missing string: {key}"))
}
fn sample(v: &Value) -> Result<SampleType, String> {
    match field(v, "ct")? {
        "U8" => Ok(SampleType::U8),
        "U16" => Ok(SampleType::U16),
        "F16" => Ok(SampleType::F16),
        "F32" => Ok(SampleType::F32),
        "I8" => Ok(SampleType::I8),
        "I16" => Ok(SampleType::I16),
        "U32" => Ok(SampleType::U32),
        "I32" => Ok(SampleType::I32),
        "U64" => Ok(SampleType::U64),
        "I64" => Ok(SampleType::I64),
        "F64" => Ok(SampleType::F64),
        other => Err(format!("Unknown ct: {other}")),
    }
}
fn order(v: &Value, pad: bool) -> Result<ChannelOrder, String> {
    match (field(v, "layout")?, pad) {
        ("Rgb", false) => Ok(ChannelOrder::Rgb),
        ("Bgr", false) => Ok(ChannelOrder::Bgr),
        ("Rgba", false) => Ok(ChannelOrder::Rgba),
        ("Rgba", true) | ("Rgbx", _) => Ok(ChannelOrder::Rgbx),
        ("Bgra", false) => Ok(ChannelOrder::Bgra),
        ("Bgra", true) | ("Bgrx", _) => Ok(ChannelOrder::Bgrx),
        ("Gray", false) => Ok(ChannelOrder::Gray),
        ("GrayAlpha", false) => Ok(ChannelOrder::GrayAlpha),
        ("Oklab", false) => Ok(ChannelOrder::Oklab),
        ("OklabA", false) => Ok(ChannelOrder::OklabA),
        ("Cmyk", false) => Ok(ChannelOrder::Cmyk),
        ("CmykInverted", false) => Ok(ChannelOrder::CmykInverted),
        (other, _) => Err(format!("Unknown layout: {other}")),
    }
}
fn transfer(v: &Value) -> Result<Transfer, String> {
    match field(v, "transfer")? {
        "Srgb" => Ok(Transfer::Srgb),
        "Linear" => Ok(Transfer::Linear),
        "Bt709" => Ok(Transfer::Bt709),
        "Gamma22" => Ok(Transfer::Gamma22),
        "AdobeRgb" => Ok(Transfer::AdobeRgb),
        "DciCinema" => Ok(Transfer::DciCinema),
        "Pq" => Ok(Transfer::Pq),
        "Hlg" => Ok(Transfer::Hlg(HlgMode::Scene)),
        "Unknown" => Ok(Transfer::Unknown),
        other => Err(format!("Unknown transfer: {other}")),
    }
}
fn primaries(v: &Value) -> Result<Primaries, String> {
    match field(v, "primaries")? {
        "Bt709" => Ok(Primaries::Bt709),
        "DisplayP3" => Ok(Primaries::DisplayP3),
        "Bt2020" => Ok(Primaries::Bt2020),
        "AdobeRgb" => Ok(Primaries::AdobeRgb),
        "DciP3" => Ok(Primaries::DciP3),
        "Unknown" => Ok(Primaries::Unknown),
        other => Err(format!("Unknown primaries: {other}")),
    }
}
fn alpha(v: &Value) -> Result<AlphaMode, String> {
    match field(v, "alphaMode")? {
        "Undefined" | "None" => Ok(AlphaMode::None),
        "Straight" => Ok(AlphaMode::Straight),
        "Premultiplied" => Ok(AlphaMode::Premultiplied),
        "Opaque" => Ok(AlphaMode::Opaque),
        other => Err(format!("Unknown alphaMode: {other}")),
    }
}
fn luma(v: &Value) -> Result<LumaCoefficients, String> {
    match field(v, "luma")? {
        "Bt709" => Ok(LumaCoefficients::Bt709),
        "Bt601" => Ok(LumaCoefficients::Bt601),
        "Bt2020" => Ok(LumaCoefficients::Bt2020),
        "DisplayP3" => Ok(LumaCoefficients::FromSourcePrimaries),
        other => Err(format!("Unknown luma: {other}")),
    }
}

fn spec_from_json(v: &Value) -> Result<PixelFormat, String> {
    let alpha_kind = field(v, "alphaKind")?;
    let is_pad = alpha_kind == "pad";
    let alpha_mode = match alpha_kind {
        "alpha" => alpha(v)?,
        "pad" => AlphaMode::Undefined,
        "none" => AlphaMode::None,
        _ => return Err("Unknown alpha kind".into()),
    };
    let ord = order(v, is_pad)?;
    let layout = SampleLayout::new(sample(v)?, ord);
    let range = match field(v, "range")? {
        "Full" => SignalRange::Full,
        "Narrow" => SignalRange::Narrow,
        _ => return Err("Unknown signal range".into()),
    };
    let color = match ord {
        ChannelOrder::Rgb
        | ChannelOrder::Bgr
        | ChannelOrder::Rgba
        | ChannelOrder::Bgra
        | ChannelOrder::Rgbx
        | ChannelOrder::Bgrx => ColorSpace::Rgb {
            primaries: primaries(v)?,
            transfer: transfer(v)?,
            range,
            alpha: alpha_mode,
            diffuse_white: None,
        },
        ChannelOrder::Gray | ChannelOrder::GrayAlpha => ColorSpace::Gray {
            transfer: transfer(v)?,
            range,
            alpha: alpha_mode,
            diffuse_white: None,
        },
        ChannelOrder::Oklab | ChannelOrder::OklabA => ColorSpace::Oklab { alpha: alpha_mode },
        ChannelOrder::Cmyk => ColorSpace::Cmyk {
            icc: None,
            alpha: alpha_mode,
            inverted: false,
        },
        ChannelOrder::CmykInverted => ColorSpace::Cmyk {
            icc: None,
            alpha: alpha_mode,
            inverted: true,
        },
        _ => return Err("Unsupported channel order".into()),
    };
    PixelFormat::new(layout, color).map_err(|e| e.to_string())
}

fn integer(v: &Value, name: &str, max: u32) -> Result<u32, String> {
    let n = v[name]
        .as_u64()
        .ok_or_else(|| format!("Missing integer: {name}"))?;
    if n == 0 || n > u64::from(max) {
        return Err(format!("{name} must be in 1..={max}"));
    }
    Ok(n as u32)
}

fn run(v: &Value) -> Result<Value, String> {
    let from = spec_from_json(&v["from"])?;
    let to = spec_from_json(&v["to"])?;
    let width = integer(v, "width", 8)?;
    let rows = integer(v, "rows", 4)?;
    let stride = integer(v, "stride", 4096)? as usize;
    let source = v["bytes"].as_array().ok_or("Missing bytes array")?;
    let row_bytes = width as usize * from.layout().bytes_per_pixel();
    if stride < row_bytes || source.len() != stride * rows as usize {
        return Err("Input bytes do not match dimensions/stride".into());
    }
    let bytes: Vec<u8> = source
        .iter()
        .map(|v| {
            v.as_u64()
                .filter(|n| *n <= 255)
                .map(|n| n as u8)
                .ok_or("Invalid byte".to_string())
        })
        .collect::<Result<_, _>>()?;
    let mut input =
        PixelBuf::new(width, rows, from.clone()).map_err(|e| format!("{:?}", e.error()))?;
    for y in 0..rows {
        input
            .as_view_mut()
            .row_mut(y)
            .copy_from_slice(&bytes[y as usize * stride..y as usize * stride + row_bytes]);
    }
    let mut policy = ConvertPolicy::permissive()
        .with_depth(DepthPolicy::Round)
        .with_alpha(AlphaPolicy::DiscardUnchecked)
        .with_luma(luma(v)?);
    let mut hdr_peak: Option<Nits> = None;
    for (key, destination) in [("sdrWhite", 0), ("hdrPeak", 1), ("sdrPeak", 2)] {
        if let Some(value) = v[key].as_f64() {
            let value = value as f32;
            if destination == 0 {
                let white = DiffuseWhite::new(value)
                    .ok_or_else(|| format!("{key} must be positive and finite"))?;
                policy = policy.with_diffuse_white(white);
            } else {
                let nits = Nits::new_positive(value)
                    .ok_or_else(|| format!("{key} must be positive and finite"))?;
                if destination == 1 {
                    hdr_peak = Some(nits);
                } else {
                    policy = policy.with_sdr_peak(nits);
                }
            }
        }
    }
    if let Some(h) = v.get("hlgRendering").filter(|h| !h.is_null()) {
        let number = |name: &str| {
            h[name]
                .as_f64()
                .map(|n| n as f32)
                .ok_or_else(|| format!("Missing HLG {name}"))
        };
        let peak =
            Nits::new_positive(number("peak")?).ok_or("HLG peak must be finite and positive")?;
        let rendering = HlgRendering::new(zenpixels_convert::HlgRenderingParams {
            peak,
            black_nits: number("black")?,
            system_gamma: number("gamma")?,
        })
        .ok_or("HLG black must be 0..=1% of peak; gamma must be 0.5..=3; values must be finite")?;
        policy = policy.with_hlg_rendering(rendering);
    }
    let row_plan = RowPlan::build(from, to.clone(), &policy, hdr_peak)
        .map_err(|e| format!("{:?}", e.error()))?;
    let plan = format!("{row_plan:#?}");
    let mut output =
        PixelBuf::new(width, rows, to.clone()).map_err(|e| format!("{:?}", e.error()))?;
    for y in 0..rows {
        row_plan
            .convert_row_at(
                y,
                input.as_view().row(y),
                output.as_view_mut().row_mut(y),
                width,
            )
            .map_err(|e| format!("{:?}", e.error()))?;
    }
    let out_stride = width as usize * to.layout().bytes_per_pixel();
    let mut out_bytes = Vec::with_capacity(out_stride * rows as usize);
    for y in 0..rows {
        out_bytes.extend_from_slice(output.as_view().row(y));
    }
    Ok(json!({
        "bytes": out_bytes,
        "plan": plan,
        "stride": out_stride
    }))
}

/// Browser-only JSON boundary for the unpublished explorer tool.
#[wasm_bindgen]
pub fn convert(request: &str) -> String {
    let result = serde_json::from_str(request)
        .map_err(|e| e.to_string())
        .and_then(|v| run(&v));
    match result {
        Ok(value) => value.to_string(),
        Err(error) => json!({"error": error}).to_string(),
    }
}

/// Browser-only live storage witnesses for the current crate APIs.
#[wasm_bindgen]
pub fn inspect_storage(request: &str) -> String {
    match serde_json::from_str(request)
        .map_err(|e| e.to_string())
        .and_then(|v| storage::inspect(&v))
    {
        Ok(value) => value.to_string(),
        Err(error) => json!({"error":error}).to_string(),
    }
}

/// Source-derived format facts used to check the teaching model for drift.
#[wasm_bindgen]
pub fn format_catalog() -> String {
    let mut entries = Vec::new();
    let named_specs: &[(&str, SampleLayout, &str)] = &[
        ("Rgb8", SampleLayout::RGB8, "Rgb"),
        ("Rgba8", SampleLayout::RGBA8, "Rgba"),
        ("Gray8", SampleLayout::GRAY8, "Gray"),
        ("GrayA8", SampleLayout::GRAYA8, "GrayAlpha"),
        ("Bgr8", SampleLayout::BGR8, "Bgr"),
        ("Bgra8", SampleLayout::BGRA8, "Bgra"),
        ("Rgbx8", SampleLayout::RGBX8, "Rgba"),
        ("Bgrx8", SampleLayout::BGRX8, "Bgra"),
        ("Rgb16", SampleLayout::RGB16, "Rgb"),
        ("Rgba16", SampleLayout::RGBA16, "Rgba"),
        ("Gray16", SampleLayout::GRAY16, "Gray"),
        ("GrayA16", SampleLayout::GRAYA16, "GrayAlpha"),
        ("RgbF16", SampleLayout::RGBF16, "Rgb"),
        ("RgbaF16", SampleLayout::RGBAF16, "Rgba"),
        ("GrayF16", SampleLayout::GRAYF16, "Gray"),
        ("GrayAF16", SampleLayout::GRAYAF16, "GrayAlpha"),
        ("RgbF32", SampleLayout::RGBF32, "Rgb"),
        ("RgbaF32", SampleLayout::RGBAF32, "Rgba"),
        ("GrayF32", SampleLayout::GRAYF32, "Gray"),
        ("GrayAF32", SampleLayout::GRAYAF32, "GrayAlpha"),
        ("OklabF32", SampleLayout::OKLABF32, "Oklab"),
        ("OklabaF32", SampleLayout::OKLABAF32, "OklabA"),
        ("Cmyk8", SampleLayout::CMYK8, "Cmyk"),
        (
            "Cmyk8Inverted",
            SampleLayout::new(SampleType::U8, ChannelOrder::CmykInverted),
            "CmykInverted",
        ),
        ("Cmyk16", SampleLayout::CMYK16, "Cmyk"),
        (
            "Cmyk16Inverted",
            SampleLayout::new(SampleType::U16, ChannelOrder::CmykInverted),
            "CmykInverted",
        ),
        ("CmykF32", SampleLayout::CMYKF32, "Cmyk"),
        (
            "CmykF32Inverted",
            SampleLayout::new(SampleType::F32, ChannelOrder::CmykInverted),
            "CmykInverted",
        ),
    ];
    for &(id, l, layout_name) in named_specs {
        entries.push(json!({
            "id": id,
            "ct": format!("{:?}", l.sample()),
            "layout": layout_name,
            "bytes": l.bytes_per_pixel(),
            "generic": false
        }));
    }
    for st in [
        SampleType::I8,
        SampleType::I16,
        SampleType::U32,
        SampleType::I32,
        SampleType::U64,
        SampleType::I64,
        SampleType::F64,
    ] {
        for (ord, prefix) in [
            (ChannelOrder::Gray, "Gray"),
            (ChannelOrder::GrayAlpha, "GrayA"),
            (ChannelOrder::Rgb, "Rgb"),
            (ChannelOrder::Rgba, "Rgba"),
        ] {
            let l = SampleLayout::new(st, ord);
            entries.push(json!({
                "id": format!("{prefix}{st:?}"),
                "ct": format!("{st:?}"),
                "layout": format!("{ord:?}"),
                "bytes": l.bytes_per_pixel(),
                "generic": true
            }));
        }
    }
    json!(entries).to_string()
}
