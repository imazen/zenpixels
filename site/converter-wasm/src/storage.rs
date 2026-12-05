//! Executable 0.6 Grid layout proofs and typed component views.
use serde_json::{Value, json};
use zenpixels::{
    CodePlane, InterleavedCodeLayout, PixelViewMut, SampleEncoding, SampleType, SignalRange,
};

pub(crate) fn inspect(v: &Value) -> Result<Value, String> {
    let case = v["case"].as_str().ok_or("Choose a storage example")?;
    if case == "rgb565" {
        return rgb565();
    }
    let padding = v["padding"].as_bool().unwrap_or(true);
    let (components, bits, shifts, role) = match case {
        "p010" => (2, vec![10, 10], vec![6, 6], "CbCr"),
        "crcb" => (2, vec![10, 10], vec![6, 6], "CrCb"),
        "rgba10a1" => (4, vec![10, 10, 10, 1], vec![0; 4], "RGBA"),
        _ => return Err("Unknown storage example".into()),
    };
    let enc: Vec<_> = bits
        .iter()
        .zip(&shifts)
        .map(|(&b, &s)| SampleEncoding::new(SampleType::U16, b, s).unwrap())
        .collect();
    let width = 2;
    let rows = 2;
    let stride = width * components + 2;
    let mut words = vec![0xA5A5u16; stride + width * components];
    for y in 0..rows {
        for x in 0..width {
            for c in 0..components {
                let mask = (1u16 << bits[c]) - 1;
                let code = if x == 0 {
                    mask
                } else {
                    (y as u16 + c as u16) & mask
                };
                let outside = if padding { !(mask << shifts[c]) } else { 0 };
                words[y * stride + x * components + c] = (code << shifts[c]) | outside;
            }
        }
    }
    let readers: Vec<_> = enc
        .iter()
        .enumerate()
        .map(|(c, &e)| {
            CodePlane::component_from_u16(
                &words,
                InterleavedCodeLayout {
                    width_words: width * components,
                    height: rows,
                    stride_words: stride,
                    component_count: components,
                    component_index: c,
                },
                e,
            )
            .unwrap()
        })
        .collect();
    let mut plane_codes = Vec::new();
    for y in 0..rows {
        for x in 0..width {
            plane_codes.push(
                readers
                    .iter()
                    .map(|p| p.code(x, y).unwrap().to_string())
                    .collect::<Vec<_>>(),
            );
        }
    }
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
    Ok(json!({
        "case": case,
        "role": role,
        "bytes": bytes,
        "width": width,
        "rows": rows,
        "stride": stride * 2,
        "planeCodes": plane_codes,
        "planeStatus": "CodePlane::component_from_u16 reads interleaved components with a different SampleEncoding for each. The storage is an aligned typed U16 plane."
    }))
}

fn rgb565() -> Result<Value, String> {
    use zenpixels_convert::codes::unpack_code_planes_into;

    let words = [0xffffu16, 0x8410, 0xa5a5, 0, 0x1234];
    let readers = [(5, 11), (6, 5), (5, 0)].map(|(bits, shift)| {
        CodePlane::from_u16(
            &words,
            2,
            2,
            3,
            SampleEncoding::new(SampleType::U16, bits, shift).unwrap(),
        )
        .unwrap()
    });
    let mut plane_codes = Vec::new();
    for y in 0..2 {
        for x in 0..2 {
            plane_codes.push(
                readers
                    .iter()
                    .map(|p| p.code(x, y).unwrap().to_string())
                    .collect::<Vec<_>>(),
            );
        }
    }
    let mut canonical = [0u8; 12];
    let mut dst = PixelViewMut::new(&mut canonical, 2, 2, 6, &zenpixels::formats::RGB8_SRGB)
        .map_err(|e| e.to_string())?;
    unpack_code_planes_into(&readers, SignalRange::Full, (0, 0), &mut dst)
        .map_err(|e| e.to_string())?;
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
    // Narrow once at the boundary; the typed Grid itself is Copy and row access
    // carries no repeated runtime layout check.
    let grid = zenpixels::Grid::from_vec(
        vec![[0.25f32, 0.5, 0.75, 1.0]; 4],
        2,
        2,
        zenpixels::SampleLayout::RGBAF32,
    )
    .map_err(|e| e.to_string())?;
    let typed = grid
        .as_view()
        .try_typed::<[f32; 4]>()
        .map_err(|e| e.to_string())?;
    let copy = typed;
    Ok(json!({
        "typedGridBytes": core::mem::size_of_val(&typed),
        "typedGridWords": core::mem::size_of_val(&typed) / core::mem::size_of::<usize>(),
        "typedGridFirst": copy.row(0)[0],
        "case": "rgb565",
        "role": "RGB565",
        "bytes": bytes,
        "width": 2,
        "rows": 2,
        "stride": 6,
        "planeCodes": plane_codes,
        "canonicalBytes": canonical,
        "allBitsUsed": true,
        "planeStatus": "Three CodePlane::from_u16 views read (5 bits, shift 11), (6, 5) and (5, 0) from the same U16 words. unpack_code_planes_into extracts and widens directly into RGB8; no intermediate unpacked plane is needed."
    }))
}
