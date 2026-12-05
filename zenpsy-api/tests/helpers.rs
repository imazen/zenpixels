#![cfg(feature = "implementer-helpers")]
use zenpsy_api::{helpers::*, *};
fn spec(key: &'static str) -> ScoreSpec {
    ScoreSpec::new(key, Direction::Higher).with_perfect(37.0)
}
fn kind<T>(r: MetricResult<T>) -> ErrorKind {
    match r {
        Err(e) => e.error().kind(),
        Ok(_) => panic!("expected refusal"),
    }
}
#[test]
fn checked_assessment_cardinality_keys_values_and_explicit_semantics() {
    assert_eq!(
        kind(Assessment::new(&[spec("q")], vec![], vec![])),
        ErrorKind::Internal
    );
    assert_eq!(
        kind(Assessment::new(&[], vec![1.0], vec![])),
        ErrorKind::Internal
    );
    assert_eq!(
        kind(Assessment::new(
            &[spec("q"), spec("q")],
            vec![1.0, 2.0],
            vec![]
        )),
        ErrorKind::Internal
    );
    assert_eq!(
        kind(Assessment::new(&[spec("")], vec![1.0], vec![])),
        ErrorKind::Internal
    );
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            kind(Assessment::new(&[spec("q")], vec![value], vec![])),
            ErrorKind::Internal
        );
    }
    let out = Assessment::new(&[spec("q")], vec![35.0], vec![]).unwrap();
    assert_eq!(out.primary_score().unwrap().spec.perfect(), Some(37.0));
    assert_eq!(out.primary_score().unwrap().spec.loss(35.0), Some(2.0));
    let out = Assessment::new(
        &[ScoreSpec::new("feature", Direction::Unordered)],
        vec![7.0],
        vec![],
    )
    .unwrap();
    assert_eq!(out.primary_score().unwrap().spec.perfect(), None);
    Assessment::new(
        &[spec("q").with_positive_infinity(true)],
        vec![f64::INFINITY],
        vec![],
    )
    .unwrap();
}
fn map(
    key: &'static str,
    size: (usize, usize),
    stride: usize,
    values: Vec<f32>,
) -> MetricResult<MapData> {
    MapData::new(spec(key), values, size, stride, MapGrid::new(2, 2)?)
}
#[test]
fn checked_maps_refuse_bad_geometry_and_preserve_native_storage() {
    for (size, stride, values) in [
        ((0, 2), 2, vec![0.0; 4]),
        ((2, 2), 1, vec![0.0; 4]),
        ((2, 2), 2, vec![0.0; 3]),
        ((2, 2), usize::MAX, vec![0.0; 4]),
    ] {
        assert!(map("m", size, stride, values).is_err());
    }
    if usize::BITS > 32 {
        assert!(map("m", (u32::MAX as usize + 1, 1), 1, vec![0.0]).is_err());
    }
    assert!(map("", (2, 2), 2, vec![0.0; 4]).is_err());
    let values = vec![1.0, 2.0, f32::NAN, 3.0, 4.0];
    let ptr = values.as_ptr();
    let m = map("m", (2, 2), 3, values).unwrap();
    let v = m.view();
    assert_eq!(v.f32_row(0).unwrap().as_ptr(), ptr);
    assert_eq!(v.sample_f64(1, 1), Some(4.0));
    assert!(
        Assessment::new(
            &[spec("q")],
            vec![1.0],
            vec![m, map("m", (2, 2), 2, vec![0.0; 4]).unwrap()]
        )
        .is_err()
    );
    let m1 = map("m", (2, 2), 2, vec![0.0; 4]).unwrap();
    let m2 = MapData::new(
        spec("m2"),
        vec![0.0; 4],
        (2, 2),
        2,
        MapGrid::new(3, 3).unwrap(),
    )
    .unwrap();
    assert!(Assessment::new(&[spec("q")], vec![1.0], vec![m1, m2]).is_err());
}
#[test]
fn map_admission_has_no_name_policy_and_allocation_failure_is_classified() {
    validate_map_request(EvalOpts::new().with_map("arbitrary"), ["arbitrary"]).unwrap();
    assert_eq!(
        kind(validate_map_request(
            EvalOpts::new().with_map("scalegarbage"),
            ["diffmap"]
        )),
        ErrorKind::NoMap
    );
    assert_eq!(kind(reserved::<u64>(usize::MAX)), ErrorKind::Resource);
}
#[test]
fn context_preserves_kind_family_detail_and_original_trace() {
    let original =
        fail::<()>(MetricError::new(ErrorKind::Resource).with_message("original")).unwrap_err();
    let origin = original
        .frames()
        .find_map(|f| f.location().map(|v| (v.file().to_owned(), v.line())))
        .unwrap();
    let e = context(original, "first");
    let e = context(e, "second");
    assert_eq!(e.error().kind(), ErrorKind::Resource);
    assert_eq!(e.error().metric(), Some("first"));
    assert_eq!(e.error().message(), Some("original"));
    assert!(e.frames().any(|f| {
        f.location()
            .is_some_and(|v| v.file() == origin.0 && v.line() == origin.1)
    }));
    assert!(e.frames().count() >= 3);
}

#[test]
fn borrowed_admission_and_fallible_extraction_preserve_rows_and_refuse_orientation() {
    use zenpixels::{
        ColorSpace, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType, formats,
    };
    let data = [1u8, 2, 3, 4, 5, 6, 255, 7, 8, 9, 10, 11, 12];
    let packed = FrameView::Packed(PixelView::new(&data, 2, 2, 7, &formats::RGB8_SRGB).unwrap());
    let RgbInput::Srgb(p) = validate_rgb(&packed, EvalOpts::new(), (1, 1)).unwrap() else {
        panic!("wrong borrowed domain")
    };
    assert_eq!(p.row(0).as_ptr(), data.as_ptr());
    assert_eq!(
        kind(extract_rgb(&packed, EvalOpts::new(), (3, 1))),
        ErrorKind::TooSmall
    );
    let owned = extract_rgb(&packed, EvalOpts::new(), (1, 1)).unwrap();
    let RgbData::Srgb(b) = owned.data else {
        panic!("wrong owned domain")
    };
    assert_eq!(b, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let floats = [
        [1.0f32, 2.0, f32::NAN, 3.0, 4.0],
        [5.0, 6.0, f32::NAN, 7.0, 8.0],
        [9.0, 10.0, f32::NAN, 11.0, 12.0],
    ];
    let planes: Vec<_> = [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            PlaneView::from_samples_strided(
                &floats[i],
                2,
                2,
                zenpixels::SampleStride(3),
                PlaneFormat::new(r, SampleType::F32),
            )
            .unwrap()
        })
        .collect();
    let planar = FrameView::Planar(
        PlanarView::new(2, 2, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    let owned = extract_rgb(&planar, EvalOpts::new(), (1, 1)).unwrap();
    let RgbData::Linear(b) = owned.data else {
        panic!("wrong owned domain")
    };
    assert_eq!(
        b,
        [
            1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0
        ]
    );
    for normal in [packed, planar] {
        for orientation in zenpixels::Orientation::ALL.into_iter().skip(1) {
            let bad = match &normal {
                FrameView::Packed(p) => FrameView::Packed(p.clone().with_orientation(orientation)),
                FrameView::Planar(p) => FrameView::Planar(p.clone().with_orientation(orientation)),
                _ => unreachable!(),
            };
            assert_eq!(
                kind(validate_rgb(&bad, EvalOpts::new(), (1, 1))),
                ErrorKind::UnsupportedInput
            );
            assert_eq!(
                kind(extract_rgb(&bad, EvalOpts::new(), (1, 1))),
                ErrorKind::UnsupportedInput
            );
        }
    }
    let nan = [f32::NAN, 0.0, 0.0];
    let bad = FrameView::Packed(
        PixelView::new(
            bytemuck::cast_slice(&nan),
            1,
            1,
            12,
            &formats::RGBF32_LINEAR,
        )
        .unwrap(),
    );
    assert_eq!(
        kind(extract_rgb(&bad, EvalOpts::new(), (1, 1))),
        ErrorKind::InvalidInput
    );
}
