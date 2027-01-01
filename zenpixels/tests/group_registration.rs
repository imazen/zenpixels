use zenpixels::*;
fn raw(w: u32, h: u32) -> PixelBuf {
    PixelBuf::new(
        w,
        h,
        PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn group_constructors_agree_with_the_dual_layer_view() {
    use GridRegistration::*;
    for (w, h) in [(8, 6), (4, 3)] {
        for registration in [CoSited, Proportional, Unregistered] {
            let base = PixelBuf::new(8, 6, PixelFormat::RGB8_SRGB).unwrap();
            let map = raw(w, h);
            let metadata = GainMapMetadata::sdr_to_hdr_stops(2.).unwrap();
            let expected = GainMapView::new(base.as_view(), map.as_view(), metadata.clone(), None)
                .unwrap()
                .registration();
            let role = GroupRole::gain_map(metadata, None);
            let groups = [PlaneGroupView::new(
                role.clone(),
                registration,
                map.as_view(),
            )];
            let borrowed = ImageView::with_groups(base.as_view(), &groups);
            if registration == expected {
                assert_eq!(
                    borrowed.unwrap().gain_map().unwrap().registration(),
                    expected
                );
            } else {
                assert!(matches!(
                    borrowed.unwrap_err().error(),
                    BufferError::IncompatibleLayout
                ));
            }
            let mut owned = ImageBuf::from_primary(base);
            assert!(owned.single_signal().is_some());
            assert!(owned.as_view().single_signal().is_some());
            let result = owned.add_group(role, registration, map);
            if registration == expected {
                result.unwrap();
                assert!(owned.single_signal().is_none());
                assert!(owned.as_view().single_signal().is_none());
                assert_eq!(owned.gain_map().unwrap().registration(), expected);
            } else {
                assert!(matches!(
                    result.unwrap_err().error(),
                    BufferError::IncompatibleLayout
                ));
                assert_eq!(owned.group_count(), 0);
            }
        }
    }
}

#[test]
fn reconstruction_rejects_an_unregistered_gain_map() {
    let base = PixelBuf::new(8, 6, PixelFormat::RGB8_SRGB).unwrap();
    let role = GroupRole::gain_map(GainMapMetadata::sdr_to_hdr_stops(2.).unwrap(), None);
    let group = PlaneGroupBuf::new(role, GridRegistration::Unregistered, raw(4, 3));
    assert!(matches!(
        ImageBuf::from_parts(base.into(), vec![group])
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    ));
}
