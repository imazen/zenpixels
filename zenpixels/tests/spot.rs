use std::sync::Arc;
use zenpixels::{
    AlphaMode, ChannelKind,
    ColorContribution::{Applied, Separate},
    ColorCoordinates, ColorSample, ColorSpace, GridRegistration, GroupRole, ImageBuf, PixelBuf,
    PixelFormat, SampleLayout, SpotColor, SpotInterpretation, WhitePoint,
};

#[test]
fn source_rgb_is_unbounded_but_solidity_is_not_alpha() {
    let rgb = [-0.25, 0.5, 1.25];
    let spot = SpotColor::source_rgb(rgb, 0.75, Applied).unwrap();
    assert_eq!(spot.contribution(), Applied);
    assert!(
        matches!(spot.interpretation(), SpotInterpretation::CodecRgb {rgb: v, solidity: 0.75,..} if *v==rgb)
    );
    for bad in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        assert!(SpotColor::source_rgb(rgb, bad, Separate).is_none());
    }
    assert!(SpotColor::source_rgb([f32::INFINITY; 3], 1., Separate).is_none());
}

#[test]
fn alternate_interpretation_is_checked_before_attachment() {
    let none = AlphaMode::None;
    let valid = [
        (ColorSpace::SRGB, 3),
        (ColorSpace::xyz(WhitePoint::D50, none, None), 3),
        (ColorSpace::cmyk(true, none, None), 4),
        (PixelFormat::GRAY8_SRGB.color().clone(), 1),
    ];
    for (space, n) in valid {
        for len in 0..=5 {
            assert_eq!(
                ColorSample::new(space.clone(), &[0.5; 5][..len]).is_some(),
                len == n
            );
        }
        assert!(ColorSample::new(space.with_alpha(AlphaMode::Straight), &[0.5; 4][..n]).is_none());
    }
    assert!(ColorSample::new(ColorSpace::SRGB, &[0., 0., f32::NAN]).is_none());
    assert!(ColorSample::new(ColorSpace::untagged(3, none), &[1.; 3]).is_none());
    assert!(
        ColorSample::new(
            ColorSpace::cmyk(false, none, Some(Arc::from([0; 20]))),
            &[0.; 4]
        )
        .is_none()
    );
    assert!(ColorSample::new(ColorSpace::cmyk(false, none, None), &[0., 0., 0., 1.1]).is_none());
    assert!(ColorSample::lab_d50([100.1, 0., 0.]).is_none());
    assert!(ColorSample::lab_d50([50., f32::NAN, 0.]).is_none());
}

#[test]
fn duplicate_names_and_unpreviewable_plates_survive_borrowing() {
    let mut image = ImageBuf::from_primary(PixelBuf::new(2, 1, PixelFormat::RGB8_SRGB).unwrap());
    let format = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let color = Arc::new(ColorSample::lab_d50([68., -4., 114.]).unwrap());
    for (index, preview) in [(9, Some(color.clone())), (11, None)] {
        let mut plane = PixelBuf::new(2, 1, format.clone()).unwrap();
        plane.row_mut(0).copy_from_slice(&[index, 255]);
        let ink = SpotColor::plate(true, preview, Separate);
        let role = GroupRole::channel(
            u32::from(index),
            ChannelKind::SpotColor(ink),
            Some("Ink".into()),
        );
        image
            .add_group(role, GridRegistration::CoSited, plane)
            .unwrap();
    }
    for (g, i) in image.as_view().groups_iter().zip([9, 11]) {
        let GroupRole::Channel {
            index,
            kind: ChannelKind::SpotColor(ink),
            name,
            ..
        } = g.role()
        else {
            panic!()
        };
        assert_eq!(*index, i);
        assert_eq!(name.as_deref(), Some("Ink"));
        assert_eq!(ink.contribution(), Separate);
        let SpotInterpretation::Plate {
            inverted: true,
            alternate,
            ..
        } = ink.interpretation()
        else {
            panic!()
        };
        if i == 9 {
            let c = alternate.as_ref().unwrap();
            assert!(Arc::ptr_eq(c, &color));
            assert!(
                matches!(c.coordinates(), ColorCoordinates::LabD50{lab,..} if *lab==[68.,-4.,114.])
            );
        } else {
            assert!(alternate.is_none());
        }
        assert_eq!(g.signal().as_packed().unwrap().row(0), &[i as u8, 255]);
    }
}
