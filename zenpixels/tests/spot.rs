use core::mem::{align_of, size_of};
use zenpixels::{
    AlphaMode, ChannelKind,
    ColorContribution::{self, Applied, Separate},
    ColorSpace, GridRegistration, GroupRole, ImageBuf, ImageView, Orientation, PixelBuf,
    PixelFormat, PixelRect, PlaneGroupView, SampleLayout, SpotColor,
};

const fn assert_copy<T: Copy>() {}
const _: () = {
    assert_copy::<ColorContribution>();
    assert_copy::<SpotColor>();
    assert_copy::<ChannelKind>();
};

#[test]
fn codec_rgb_and_solidity_preserve_finite_values_without_clipping_and_reject_nonfinite() {
    assert_eq!(size_of::<SpotColor>(), 20);
    assert_eq!(align_of::<SpotColor>(), 4);
    assert_eq!(size_of::<ChannelKind>(), 20);

    // Negative, extended, signed-zero, and outside-unit-interval finite values (e.g. JXL F16)
    // must survive bit-identically without clamping.
    let rgb = [-0.25_f32, -0.0, 1.75];
    for solidity in [0.0_f32, -0.0, 0.75, 1.0, -0.5, 1.5, 65_504.0] {
        let spot = SpotColor::codec_rgb(rgb, solidity, Separate).unwrap();
        assert_eq!(spot.rgb().map(f32::to_bits), rgb.map(f32::to_bits));
        assert_eq!(spot.solidity().to_bits(), solidity.to_bits());
        assert_eq!(spot.contribution(), Separate);

        let applied = spot.with_contribution(Applied);
        assert_eq!(applied.rgb().map(f32::to_bits), rgb.map(f32::to_bits));
        assert_eq!(applied.solidity().to_bits(), solidity.to_bits());
        assert_eq!(applied.contribution(), Applied);
        assert_ne!(applied, spot);
    }

    for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(SpotColor::codec_rgb([nonfinite, 0.5, 0.5], 1.0, Separate).is_none());
        assert!(SpotColor::codec_rgb([0.5, nonfinite, 0.5], 1.0, Separate).is_none());
        assert!(SpotColor::codec_rgb([0.5, 0.5, nonfinite], 1.0, Separate).is_none());
        assert!(SpotColor::codec_rgb([0.25, 0.5, 0.75], nonfinite, Applied).is_none());
    }
}

#[test]
fn indexed_spot_channels_keep_duplicate_names_and_survive_borrowing_and_crop() {
    let mut image = ImageBuf::from_primary(PixelBuf::new(3, 1, PixelFormat::RGB8_SRGB).unwrap());
    let format = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let specs = [
        (
            9_u32,
            SpotColor::codec_rgb([0.9, 0.1, 0.2], 1.0, Separate).unwrap(),
            [9_u8, 128, 255],
        ),
        (
            11_u32,
            SpotColor::codec_rgb([-0.1, 0.5, 1.2], 1.25, Applied).unwrap(),
            [11_u8, 64, 200],
        ),
    ];
    for (index, ink, row) in specs {
        let mut plane = PixelBuf::new(3, 1, format.clone()).unwrap();
        plane.row_mut(0).copy_from_slice(&row);
        let role = GroupRole::spot_color(index, ink, Some("Ink".into()));
        assert_eq!(
            role,
            GroupRole::channel(index, ChannelKind::SpotColor(ink), Some("Ink".into()))
        );
        image
            .add_group(role, GridRegistration::CoSited, plane)
            .unwrap();
    }

    // Duplicate channel index is rejected even if SpotColor differs.
    let dup_plane = PixelBuf::new(3, 1, format).unwrap();
    assert!(
        image
            .add_group(
                GroupRole::spot_color(9, specs[1].1, Some("Other".into())),
                GridRegistration::CoSited,
                dup_plane,
            )
            .is_err()
    );

    let borrowed: Vec<PlaneGroupView<'_>> = image.groups().iter().map(|g| g.as_view()).collect();
    let stack = ImageView::with_groups(image.primary().as_view(), &borrowed).unwrap();
    for view in [image.as_view(), stack] {
        let cropped = view
            .with_orientation(Orientation::Rotate90)
            .crop(PixelRect::new(1, 0, 2, 1))
            .unwrap();
        for (g, (expected_idx, expected_ink, expected_row)) in cropped.groups_iter().zip(specs) {
            let GroupRole::Channel {
                index,
                kind: ChannelKind::SpotColor(ink),
                name,
                ..
            } = g.role()
            else {
                panic!("expected spot channel group");
            };
            assert_eq!(*index, expected_idx);
            assert_eq!(*ink, expected_ink);
            assert_eq!(name.as_deref(), Some("Ink"));
            assert_eq!(g.signal().orientation(), Orientation::Rotate90);
            assert_eq!(g.signal().as_packed().unwrap().row(0), &expected_row[1..]);
        }
    }
}
