use zenpixels::*;

#[test]
fn component_roles_are_independent_of_storage_order() {
    let rgb = SampleLayout::RGB565;
    assert_eq!(rgb.max_component_bits(), 6);
    assert_eq!(rgb.effective_bits(), 6);
    assert_eq!(
        [0, 1, 2, 3].map(|i| rgb.color_component_bits(i)),
        [Some(5), Some(6), Some(5), None]
    );
    assert_eq!(rgb.alpha_bits(), None);
    assert_eq!(SampleLayout::BGRX8.alpha_bits(), None);
    assert_eq!(SampleLayout::RGB10A2.alpha_bits(), Some(2));
    assert_eq!(SampleLayout::RGB10A2.color_component_bits(3), None);
    let bgr = SampleLayout::new(SampleType::U16, ChannelOrder::Bgr)
        .try_with_packing(BitPacking::Bitfields {
            bits: [4, 5, 7, 0],
            shifts: [0, 4, 9, 0],
        })
        .unwrap();
    assert_eq!(
        [0, 1, 2, usize::MAX].map(|i| bgr.color_component_bits(i)),
        [Some(7), Some(5), Some(4), None]
    );
    let generic = SampleLayout::new(SampleType::F32, ChannelOrder::Generic(8));
    assert_eq!(generic.color_component_bits(7), Some(32));
    assert_eq!(generic.color_component_bits(8), None);
}

#[test]
fn relabeling_preserves_bytes_and_only_color_relabel_preserves_layout_by_construction() {
    let mut p = PixelBuf::from_bytes(vec![255, 0, 0, 255], 1, 1, PixelFormat::RGBA8_SRGB).unwrap();
    let claims = SampleClaims::NONE.with_all_opaque(true);
    let view = p
        .as_view()
        .with_assumed_claims(claims)
        .relabel_format(PixelFormat::BGRA8_SRGB)
        .unwrap();
    assert_eq!(view.row(0), &[255, 0, 0, 255]);
    assert_eq!(view.attached_claims(), SampleClaims::NONE);
    let color = PixelFormat::RGBA8_SRGB.color().clone();
    assert_eq!(
        view.relabel_color(color.clone()).unwrap().format().layout(),
        SampleLayout::BGRA8
    );
    let view = p
        .as_view_mut()
        .relabel_color(color)
        .unwrap()
        .relabel_format(PixelFormat::BGRA8_SRGB)
        .unwrap();
    assert_eq!(view.as_view().row(0), &[255, 0, 0, 255]);
    assert!(p.as_view().relabel_format(PixelFormat::RGB8_SRGB).is_err());
}

#[test]
fn corrected_color_clears_origin_and_retains_sample_metadata() {
    let p = PixelBuf::new(1, 1, PixelFormat::RGB16_BT2100_PQ).unwrap();
    let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
    let before = p
        .as_view()
        .with_hdr(hdr.clone())
        .with_origin_owned(ColorOrigin::from_cicp(Cicp::BT2100_PQ_RGB));
    assert!(before.origin().is_some());
    let corrected = before
        .relabel_color(PixelFormat::RGB16_SRGB.color().clone())
        .unwrap();
    assert!(corrected.origin().is_none());
    assert_eq!(corrected.hdr(), hdr);
    assert!(
        corrected
            .relabel_color(PixelFormat::RGBA8_SRGB.color().clone())
            .is_err()
    );
}

#[test]
fn reinterpreting_padding_does_not_initialize_alpha() {
    let p = PixelBuf::from_bytes(vec![255, 0, 0, 37], 1, 1, PixelFormat::RGBX8_SRGB).unwrap();
    let v = p.as_view().relabel_format(PixelFormat::RGBA8_SRGB).unwrap();
    assert_eq!(v.row(0)[3], 37);
}

#[test]
fn alpha_is_separate_from_color_components() {
    for (order, n, alpha) in [
        (ChannelOrder::Gray, 1, None),
        (ChannelOrder::GrayAlpha, 1, Some(8)),
        (ChannelOrder::Cmyk, 4, None),
        (ChannelOrder::OklabA, 3, Some(8)),
    ] {
        let layout = SampleLayout::new(SampleType::U8, order);
        assert_eq!(layout.color_component_bits(n - 1), Some(8));
        assert_eq!(layout.color_component_bits(n), None);
        assert_eq!(layout.alpha_bits(), alpha);
    }
}

#[test]
fn mutable_view_compatibility_alias_reinterprets_but_color_cannot_change_layout() {
    let mut p = PixelBuf::from_bytes(vec![7, 8, 9], 1, 1, PixelFormat::RGB8_SRGB).unwrap();
    assert!(
        p.as_view_mut()
            .relabel_color(PixelFormat::RGBA8_SRGB.color().clone())
            .is_err()
    );
    let bgr = p.as_view_mut().with_format(PixelFormat::BGR8_SRGB).unwrap();
    assert_eq!(bgr.as_view().row(0), &[7, 8, 9]);
}
