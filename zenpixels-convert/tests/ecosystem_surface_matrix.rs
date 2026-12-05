//! Ecosystem surface matrix for zenpixels 0.5 ownership, lifetimes, planar/banded
//! streaming, HDR gain maps, and conversion entry points used by downstream codec,
//! pipeline, resize, metrics, and server branches.

use std::sync::Arc;

#[cfg(feature = "gainmap")]
use zenpixels_convert::BufFill;
#[cfg(feature = "gainmap")]
use zenpixels_convert::gainmap::{
    GainMapApplyConfig, GainMapExtractConfig, apply_gain_map_with, extract_gain_map,
    extract_gain_map_only,
};
use zenpixels_convert::{
    Accelerators, AlphaMode, BandMut, BandSizing, BandedBuf, Bgrx, BitPacking, BitPackingAccess,
    BitPackingRead, BitPackingTransform, CaptureScratch, ChannelOrder, ChromaDownsample,
    ChromaSiting, ChromaUpsample, Cicp, CicpTag, ColorOrigin, ColorSpace, ContentLightLevel,
    ConvertPolicy, CustomPrimaries, FormatCow, GainMapMetadata, HdrMetadata, ImageBuf, ImagePlan,
    ImageView, MatrixCoefficients, Orientation, OutputPlan, OutputSignaling, PeakSource,
    PerceptualSpace, PixelBuf, PixelConvertExt, PixelCow, PixelFormat, PixelRect, PixelSink,
    PixelSource, PixelView, PixelViewMut, PlanarBuf, PlanarCapturePlan, PlanarCaptureSpec,
    PlanarConvertExt, PlanarReconstructionOptions, PlanarView, PlanarViewMut, PlaneBuf,
    PlaneFormat, PlaneRole, PlaneView, PlaneViewMut, Primaries, RenderingIntent, RowAlign, RowPlan,
    SampleClaims, SampleEncoding, SampleLayout, SampleStride, SampleType, SignalRange, Transfer,
    formats,
};

fn minimal_icc_with_cicp(tag: CicpTag) -> Vec<u8> {
    let tag_bytes = tag
        .to_extended_tag_bytes()
        .map_or_else(|| tag.to_base_tag_bytes().to_vec(), |bytes| bytes.to_vec());
    let total = 132 + 12 + tag_bytes.len();
    let mut icc = vec![0u8; total];
    icc[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    icc[8..12].copy_from_slice(&0x0440_0000u32.to_be_bytes());
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[36..40].copy_from_slice(b"acsp");
    icc[128..132].copy_from_slice(&1u32.to_be_bytes());
    icc[132..136].copy_from_slice(b"cicp");
    icc[136..140].copy_from_slice(&144u32.to_be_bytes());
    icc[140..144].copy_from_slice(&(tag_bytes.len() as u32).to_be_bytes());
    icc[144..].copy_from_slice(&tag_bytes);
    icc
}

fn gray_gain_format() -> PixelFormat {
    PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::Untagged {
            total_channels: 1,
            alpha: AlphaMode::None,
        },
    )
    .unwrap()
}

fn make_dual(width: u32, height: u32) -> ImageBuf {
    let mut base = PixelBuf::new(width, height, PixelFormat::RGB8_SRGB).unwrap();
    for y in 0..height {
        let row = base.row_mut(y);
        for x in 0..width as usize {
            row[x * 3] = (24 + x * 3) as u8;
            row[x * 3 + 1] = (32 + y * 5) as u8;
            row[x * 3 + 2] = 160;
        }
    }
    let mut gain =
        PixelBuf::new(width.div_ceil(2), height.div_ceil(2), gray_gain_format()).unwrap();
    for y in 0..gain.height() {
        gain.row_mut(y).fill(112);
    }
    ImageBuf::with_gain_map(
        base,
        gain,
        GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
        None,
    )
    .unwrap()
}

#[test]
fn packed_buffer_view_ownership_typed_rows_bitpacking_and_external_cow() {
    let owned = PixelBuf::new(3, 2, PixelFormat::RGB8_SRGB).unwrap();
    assert_eq!(owned.width(), 3);
    let aligned =
        PixelBuf::new_aligned(4, 2, PixelFormat::RGBAF32_LINEAR, RowAlign::Cache64).unwrap();
    assert_eq!(aligned.stride_bytes() % 64, 0);
    let raw = PixelBuf::new_raw_zeroed(2, 1, PixelFormat::RGBA8_SRGB).unwrap();
    assert_eq!(raw.row(0), &[0; 8]);

    let typed =
        PixelBuf::from_typed(vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB).unwrap();
    assert_eq!(typed.row_as::<[u8; 3]>(0).unwrap()[0], [255, 0, 0]);
    let cloned = typed.try_clone().unwrap();
    let parts = typed.into_parts();
    let restored = PixelBuf::from_parts(parts).unwrap();
    assert_eq!(restored.row(0), cloned.row(0));

    let mut strided = vec![0u8; 2 * 10];
    strided[0..6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    strided[10..16].copy_from_slice(&[7, 8, 9, 10, 11, 12]);
    let view = PixelView::new(&strided, 2, 2, 10, &formats::RGB8_SRGB).unwrap();
    assert_eq!(view.row(1), &[7, 8, 9, 10, 11, 12]);
    assert_eq!(
        view.crop(PixelRect::new(1, 1, 1, 1)).unwrap().row(0),
        &[10, 11, 12]
    );
    let mutable = PixelViewMut::new(&mut strided, 2, 2, 10, &formats::RGB8_SRGB).unwrap();
    assert_eq!(mutable.stride_bytes(), 10);
    drop(mutable);

    let rgb16 =
        PixelBuf::from_typed(vec![1u16, 2, 3, 4, 5, 6], 1, 2, PixelFormat::RGB16_SRGB).unwrap();
    assert_eq!(rgb16.row_as::<u16>(0).unwrap(), &[1, 2, 3]);
    assert_eq!(rgb16.row_as::<[u16; 3]>(1).unwrap()[0], [4, 5, 6]);
    assert_eq!(rgb16.row_transmute::<u8>(0).unwrap().len(), 6);
    let f32buf =
        PixelBuf::from_typed(vec![0.25f32, 0.5, 0.75], 1, 1, PixelFormat::RGBF32_LINEAR).unwrap();
    assert_eq!(f32buf.row_as::<f32>(0).unwrap()[2], 0.75);

    let rgbx = PixelBuf::from_typed(
        vec![zenpixels_convert::Rgbx {
            r: 1,
            g: 2,
            b: 3,
            x: 0,
        }],
        1,
        1,
        PixelFormat::RGBX8_SRGB,
    )
    .unwrap();
    assert_eq!(rgbx.row_as::<zenpixels_convert::Rgbx>(0).unwrap()[0].b, 3);
    let bgrx = PixelBuf::from_typed(
        vec![Bgrx {
            b: 3,
            g: 2,
            r: 1,
            x: 0,
        }],
        1,
        1,
        PixelFormat::BGRX8_SRGB,
    )
    .unwrap();
    assert_eq!(bgrx.row_as::<Bgrx>(0).unwrap()[0].r, 1);
    #[cfg(feature = "rgb")]
    {
        let rgb_row = PixelBuf::from_typed(
            vec![rgb::Rgb { r: 9u8, g: 8, b: 7 }],
            1,
            1,
            PixelFormat::RGB8_SRGB,
        )
        .unwrap();
        assert_eq!(rgb_row.row_as::<rgb::Rgb<u8>>(0).unwrap()[0].r, 9);
        let rgba16 = PixelBuf::from_typed(
            vec![rgb::Rgba {
                r: 1u16,
                g: 2,
                b: 3,
                a: 4,
            }],
            1,
            1,
            PixelFormat::RGBA16_SRGB,
        )
        .unwrap();
        assert_eq!(rgba16.row_as::<rgb::Rgba<u16>>(0).unwrap()[0].a, 4);
    }

    let p010_fmt = PixelFormat::new(
        SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::SRGB,
    )
    .unwrap();
    let mut p010 =
        PixelBuf::from_samples(vec![100u16 << 6, 200 << 6, 300 << 6], 1, 1, p010_fmt).unwrap();
    assert!(p010.row_as::<[u16; 3]>(0).is_err());
    assert_eq!(
        p010.row_samples_with::<u16>(0, BitPackingAccess::PassThrough)
            .unwrap(),
        &[100 << 6, 200 << 6, 300 << 6]
    );
    let mut normalized = Vec::new();
    p010.visit_rows_with_packing::<u16, _, _>(
        BitPackingRead::norm(|packing, row: &mut [u16]| {
            assert_eq!(packing, BitPacking::P010);
            for sample in row {
                *sample >>= 6;
            }
        }),
        |_, row| {
            normalized.extend_from_slice(row);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(normalized, vec![100, 200, 300]);
    p010.mutate_rows_with_packing::<u16, _, _, _>(
        BitPackingTransform::pre_post(
            |_, row: &mut [u16]| row.iter_mut().for_each(|s| *s >>= 6),
            |_, row: &mut [u16]| row.iter_mut().for_each(|s| *s <<= 6),
        ),
        |_, row| {
            row[0] += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        p010.row_samples_with::<u16>(0, BitPackingAccess::PassThrough)
            .unwrap()[0],
        101 << 6
    );

    let backing: Arc<[u8]> = Arc::from(vec![1u8, 2, 3, 4, 5, 6]);
    let backing_ptr = backing.as_ptr();
    let mut external =
        PixelBuf::from_external(Arc::clone(&backing), 2, 1, 6, PixelFormat::RGB8_SRGB).unwrap();
    assert!(external.is_external());
    assert_eq!(external.as_view().as_strided_bytes().as_ptr(), backing_ptr);
    external.row_mut(0)[0] = 99;
    assert!(!external.is_external());
    assert_eq!(backing[0], 1);
    let recovered = PixelBuf::from_external(backing, 2, 1, 6, PixelFormat::RGB8_SRGB)
        .unwrap()
        .into_external::<Arc<[u8]>>()
        .unwrap();
    assert_eq!(recovered.as_ptr(), backing_ptr);

    let custom_format = PixelFormat::RGB8_SRGB
        .with_range(SignalRange::Narrow)
        .unwrap();
    let arc_format = Arc::new(custom_format.clone());
    let bytes = [1u8, 2, 3];
    let cow_view =
        PixelView::new_with_format_cow(&bytes, 1, 1, 3, FormatCow::from_arc(arc_format)).unwrap();
    assert!(matches!(cow_view.format(), f if f == &custom_format));
    let borrowed_cow = PixelCow::Borrowed(cow_view);
    let owned_cow = borrowed_cow.into_owned().unwrap();
    assert_eq!(owned_cow.row(0), &[1, 2, 3]);
    let static_view = PixelView::new_with_format_cow(
        &bytes,
        1,
        1,
        3,
        FormatCow::from_owned(PixelFormat::RGB8_SRGB),
    )
    .unwrap();
    assert_eq!(static_view.format(), &PixelFormat::RGB8_SRGB);
}

#[test]
fn color_metadata_provenance_custom_primaries_cicp_hdr_and_orientation() {
    const ACES: CustomPrimaries = CustomPrimaries::ACES_AP0;
    const STANDARD_P: Primaries = Primaries::DisplayP3;
    const ACES_CICP: CicpTag = CicpTag::with_custom_primaries(ACES, 13, 0, true);
    let copied_primaries = STANDARD_P;
    let copied_tag = ACES_CICP;
    assert_eq!(copied_primaries, STANDARD_P);
    assert_eq!(copied_tag.encoded_len(), CicpTag::EXTENDED_TAG_LEN);
    assert_eq!(copied_tag.cicp().color_primaries, 2);
    assert_eq!(copied_tag.custom_primaries(), Some(ACES));
    assert_eq!(copied_tag.to_extended_tag_bytes().unwrap()[0..4], *b"cicp");

    for (layout, color) in [
        (SampleLayout::RGB8, ColorSpace::SRGB),
        (SampleLayout::RGB8, ColorSpace::DISPLAY_P3),
        (SampleLayout::RGB16, ColorSpace::BT2100_PQ),
        (SampleLayout::RGB16, ColorSpace::BT2100_HLG_SCENE),
        (SampleLayout::RGBF32, ColorSpace::LINEAR_SRGB),
        (SampleLayout::GRAY8, ColorSpace::GRAY_SRGB),
        (SampleLayout::OKLABF32, ColorSpace::OKLAB),
        (
            SampleLayout::CMYK8,
            ColorSpace::Cmyk {
                inverted: false,
                alpha: AlphaMode::None,
                icc: None,
            },
        ),
        (
            SampleLayout::GRAY8,
            ColorSpace::Untagged {
                total_channels: 1,
                alpha: AlphaMode::None,
            },
        ),
        (
            SampleLayout::new(SampleType::F32, ChannelOrder::Perceptual3),
            ColorSpace::Perceptual {
                space: PerceptualSpace::Oklch,
                alpha: AlphaMode::None,
            },
        ),
    ] {
        PixelFormat::new(layout, color).unwrap().validate().unwrap();
    }
    assert_ne!(Transfer::Srgb, Transfer::Linear);

    let profile: Arc<[u8]> = Arc::from(minimal_icc_with_cicp(ACES_CICP));
    let icc_color = ColorSpace::Icc {
        profile: Arc::clone(&profile),
        color_channels: 3,
        alpha: AlphaMode::None,
        intent: RenderingIntent::RelativeColorimetric,
    };
    assert!(matches!(icc_color, ColorSpace::Icc { .. }));
    let roundtrip_custom = CicpTag::from_icc(&profile)
        .unwrap()
        .custom_primaries()
        .unwrap();
    for (actual, expected) in [
        (roundtrip_custom.red(), ACES.red()),
        (roundtrip_custom.green(), ACES.green()),
        (roundtrip_custom.blue(), ACES.blue()),
        (roundtrip_custom.white_point(), ACES.white_point()),
    ] {
        assert!((actual.x() - expected.x()).abs() < 0.00001);
        assert!((actual.y() - expected.y()).abs() < 0.00001);
    }
    let custom_rgb = ColorSpace::SRGB.with_custom_primaries(ACES);
    assert!(matches!(custom_rgb, ColorSpace::RgbCustom { .. }));
    assert_eq!(custom_rgb.custom_primaries(), Some(&ACES));

    let cicp = Cicp::new(9, 16, 0, true);
    let o_cicp = ColorOrigin::from_cicp(cicp);
    let o_icc = ColorOrigin::from_icc(Arc::clone(&profile));
    let o_both = ColorOrigin::from_icc_and_cicp(Arc::clone(&profile), cicp);
    assert_eq!(o_cicp.cicp(), Some(cicp));
    assert!(o_icc.icc().is_some());
    assert_eq!(o_both.cicp(), Some(cicp));

    let hdr = HdrMetadata::new(
        Some(ContentLightLevel::new(1000, 400)),
        Some(zenpixels_convert::MasteringDisplay::HDR10_REFERENCE),
    );
    let data = [1u8, 2, 3];
    let view = PixelView::from_bytes(&data, 1, 1, &formats::RGB8_SRGB)
        .unwrap()
        .with_hdr_ref(&hdr)
        .with_origin(&o_both);
    assert!(std::ptr::eq(view.hdr_ref().unwrap(), &hdr));
    assert!(std::ptr::eq(view.origin().unwrap(), &o_both));
    assert_eq!(view.orientation(), Orientation::Identity);
    let rotated = view
        .compose_orientation(Orientation::Rotate90)
        .compose_orientation(Orientation::FlipH);
    assert_eq!(
        rotated.orientation(),
        Orientation::Rotate90.then(Orientation::FlipH)
    );
    assert_eq!(rotated.display_dimensions(), (1, 1));
    let _web_hdr_simd_was_already_installed = Accelerators::WEB_HDR.install_global();
}

#[test]
fn planar_semiplanar_auxiliary_crop_and_parallel_plane_mutation() {
    let yuv420 = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];
    let mut planar = PlanarBuf::new(5, 3, &yuv420)
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT709)
        .with_range_override(SignalRange::Full);
    assert_eq!(planar.planes()[1].width(), 3);
    assert_eq!(planar.planes()[1].height(), 2);
    {
        let mut view = planar.try_cow_view_mut().unwrap();
        assert_eq!(view.width(), 5);
        assert_eq!(view.height(), 3);
        let planes = view.planes_mut();
        let (y_part, chroma_part) = planes.split_at_mut(1);
        let (cb_part, cr_part) = chroma_part.split_at_mut(1);
        std::thread::scope(|scope| {
            let y_plane = &mut y_part[0];
            let cb_plane = &mut cb_part[0];
            let cr_plane = &mut cr_part[0];
            scope.spawn(move || y_plane.row_mut(0).fill(101));
            scope.spawn(move || cb_plane.row_mut(0).fill(128));
            scope.spawn(move || cr_plane.row_mut(0).fill(129));
        });
    }
    assert_eq!(planar.planes()[0].row(0)[0], 101);
    assert_eq!(planar.planes()[1].row(0)[0], 128);
    assert_eq!(planar.planes()[2].row(0)[0], 129);

    let cropped = planar.crop_view(PixelRect::new(1, 1, 3, 2)).unwrap();
    assert_eq!(cropped.crop_origin(), (1, 1));
    assert_eq!(cropped.chroma_siting(), ChromaSiting::Left);
    assert_eq!(cropped.planes()[1].width(), 2);
    assert_eq!(cropped.planes()[1].height(), 2);
    assert_eq!(cropped.width(), 3);
    assert_eq!(cropped.height(), 2);

    let owned_plane = PlaneBuf::from_samples(
        vec![0u8; 6],
        3,
        2,
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    assert_eq!(owned_plane.width(), 3);
    let u10 = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::U10_LSB)
        .unwrap();
    let p010 = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap()
        .with_subsampling_420();
    let nv12 = PlanarBuf::new(
        5,
        3,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::CbCr, SampleType::U8).with_subsampling_420(),
        ],
    )
    .unwrap();
    let nv21 = PlanarBuf::new(
        5,
        3,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::CrCb, SampleType::U8).with_subsampling_420(),
        ],
    )
    .unwrap();
    assert_eq!(nv12.plane_by_role(PlaneRole::CbCr).unwrap().width(), 3);
    assert_eq!(nv21.plane_by_role(PlaneRole::CrCb).unwrap().height(), 2);
    let highbit = PlanarBuf::new(5, 3, &[u10, p010]).unwrap();
    assert_eq!(highbit.planes()[0].format().packing(), BitPacking::U10_LSB);
    assert_eq!(highbit.planes()[1].format().packing(), BitPacking::P010);

    let planar_rgb = PlanarBuf::new(
        3,
        2,
        &[
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
            PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
        ],
    )
    .unwrap();
    assert_eq!(planar_rgb.planes().len(), 4);
    let planar_cmyk = PlanarBuf::new(
        2,
        2,
        &[
            PlaneFormat::new(PlaneRole::Cyan, SampleType::U8),
            PlaneFormat::new(PlaneRole::Magenta, SampleType::U8),
            PlaneFormat::new(PlaneRole::Yellow, SampleType::U8),
            PlaneFormat::new(PlaneRole::Key, SampleType::U8),
        ],
    )
    .unwrap();
    assert_eq!(planar_cmyk.planes().len(), 4);
    // Auxiliary roles now live in independently registered rasters, never primary planes.
    let mut aux =
        ImageBuf::from_primary(PixelBuf::new(2, 2, PixelFormat::RGB8_SRGB).unwrap().into());
    let gain = PixelBuf::new(
        2,
        2,
        PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::Untagged {
                total_channels: 1,
                alpha: AlphaMode::None,
            },
        )
        .unwrap(),
    )
    .unwrap();
    aux.add_group(
        zenpixels_convert::GroupRole::GainMap {
            metadata: GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            alternate_color: None,
        },
        zenpixels_convert::GridRegistration::CoSited,
        gain.into(),
    )
    .unwrap();
    aux.add_group(
        zenpixels_convert::GroupRole::Data { id: 7, name: None },
        zenpixels_convert::GridRegistration::CoSited,
        PixelBuf::new(2, 2, PixelFormat::GRAY8_SRGB).unwrap().into(),
    )
    .unwrap();
    assert!(aux.gain_map_raster().is_some());
    assert!(
        aux.groups()
            .iter()
            .any(|g| matches!(g.role(), zenpixels_convert::GroupRole::Data { id: 7, .. }))
    );

    let y_samples = [0u8; 12];
    let uv_samples = [128u8; 12];
    let y_view = PlaneView::from_samples_strided(
        &y_samples,
        3,
        2,
        SampleStride(6),
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let uv_view = PlaneView::from_samples(
        &uv_samples,
        2,
        1,
        2usize
            * usize::from(
                (PlaneFormat::new(PlaneRole::CbCr, SampleType::U8).with_subsampling_420())
                    .components(),
            ),
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U8).with_subsampling_420(),
    )
    .unwrap();
    let borrowed_planar = PlanarView::new(3, 2, &[y_view, uv_view]).unwrap();
    assert_eq!(borrowed_planar.planes()[0].stride_bytes(), 6);
    let code_plane = borrowed_planar.planes()[0]
        .as_code_plane_with(0, SampleEncoding::new(SampleType::U8, 8, 0).unwrap())
        .unwrap();
    assert_eq!(code_plane.code(0, 0), Some(0));

    let mut y_mut = [0u8; 12];
    let mut uv_mut = [128u8; 8];
    let ym = PlaneViewMut::from_samples_strided(
        &mut y_mut,
        3,
        2,
        SampleStride(6),
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    )
    .unwrap();
    let uvm = PlaneViewMut::from_samples(
        &mut uv_mut,
        2,
        2,
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U8).with_subsampling_420(),
    )
    .unwrap();
    let mut pvm =
        PlanarViewMut::from_array_with_crop_origin(3, 2, (1, 1), ChromaSiting::Center, [ym, uvm])
            .unwrap();
    assert_eq!(pvm.crop_origin(), (1, 1));
    pvm.planes_mut()[0].row_mut(0)[0] = 77;
    assert_eq!(y_mut[0], 77);
}

#[test]
fn planar_capture_reconstruction_and_streaming_conversion_surfaces() {
    let src = PixelBuf::from_typed(
        vec![
            255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 20, 40, 60, 80, 100, 120, 140, 160,
            180, 200, 220, 240,
        ],
        4,
        2,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    let plane_formats = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    ];
    let capture_spec = PlanarCaptureSpec::full_frame(
        4,
        2,
        plane_formats,
        ChromaSiting::Left,
        Cicp::new(1, 13, 1, true),
    );
    let capture =
        PlanarCapturePlan::build(src.format(), capture_spec, &ConvertPolicy::permissive()).unwrap();
    let mut scratch = CaptureScratch::owned();
    assert!(capture.required_scratch_f64s() >= 4 * 3);
    let planar = capture.capture_to_buf(src.as_view(), &mut scratch).unwrap();
    let planar_view = planar.as_view();
    assert_eq!(planar_view.planes().len(), 3);

    let reconstructed = planar_view
        .reconstruct_to_buf(SampleLayout::RGB8, &PlanarReconstructionOptions::nearest())
        .unwrap();
    assert_eq!((reconstructed.width(), reconstructed.height()), (4, 2));
    let mut into = PixelBuf::new(4, 2, PixelFormat::RGB8_SRGB).unwrap();
    {
        let mut into_view = into.as_view_mut();
        planar_view
            .reconstruct_into(&mut into_view, &PlanarReconstructionOptions::nearest())
            .unwrap();
    }
    assert_eq!(into.row(0).len(), 12);

    let nearest = PlanarCapturePlan::build(
        src.format(),
        PlanarCaptureSpec::full_frame(
            4,
            2,
            plane_formats,
            ChromaSiting::Center,
            Cicp::new(1, 13, 1, true),
        ),
        &ConvertPolicy::permissive(),
    )
    .unwrap();
    assert_eq!(nearest.options().downsample, ChromaDownsample::SitingAware);
    assert_eq!(
        PlanarReconstructionOptions::bilinear().upsample,
        ChromaUpsample::Bilinear
    );
}

#[test]
fn bandedbuf_external_band_parallel_facts_and_pixel_source_sink() {
    let mut banded =
        BandedBuf::new(4, 5, PixelFormat::RGB8_SRGB, BandSizing::RowsPerBand(2)).unwrap();
    assert_eq!(banded.band_count(), 3);
    assert!(banded.band_claims(0).is_some());
    assert_eq!(banded.band_views().count(), 3);

    banded
        .mutate_band_with_claims(1, |mut view, starting| {
            view.row_mut(0)[0] = 42;
            Ok(starting.with_all_opaque(true))
        })
        .unwrap();
    assert!(banded.band_claims(1).unwrap().all_opaque);

    banded
        .with_bands_mut(|bands: &mut [BandMut<'_>]| {
            std::thread::scope(|scope| {
                for band in bands.iter_mut() {
                    scope.spawn(move || {
                        let start = band.start_y();
                        band.view_mut().row_mut(0)[0] = start as u8;
                        band.keep_starting_claims();
                    });
                }
            });
        })
        .unwrap();
    assert_eq!(banded.row(2)[0], 2);
    assert_eq!(banded.source_width(), 4);
    assert_eq!(banded.sink_height(), 5);

    let contiguous = PixelBuf::new(4, 5, PixelFormat::RGB8_SRGB).unwrap();
    let one_band = BandedBuf::from_buf(contiguous, BandSizing::RowsPerBand(8)).unwrap();
    assert_eq!(one_band.band_count(), 1);
    let roundtrip = one_band.into_buf().unwrap();
    assert_eq!(roundtrip.height(), 5);

    let raw: Arc<[u8]> = Arc::from(vec![0u8; 4 * 3]);
    let ext = PixelBuf::from_external(raw, 4, 1, 12, PixelFormat::RGB8_SRGB).unwrap();
    let mut ext_band = BandedBuf::from_buf(ext, BandSizing::RowsPerBand(1)).unwrap();
    ext_band.row_mut(0)[0] = 77;
    assert_eq!(ext_band.row(0)[0], 77);
}

#[test]
fn dual_layer_hdr_borrowed_owned_and_concurrent() {
    let dual = make_dual(8, 6);
    let view = dual.as_view();
    let mut stripe_sums = Vec::new();
    std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for stripe in 0..3 {
            let shared = &view;
            joins.push(scope.spawn(move || {
                let mut sum = 0usize;
                for y in stripe * 2..(stripe * 2 + 2) {
                    sum += shared
                        .primary()
                        .into_pixel_view()
                        .unwrap()
                        .row(y)
                        .iter()
                        .map(|v| *v as usize)
                        .sum::<usize>();
                    sum += shared
                        .gain_map_raster()
                        .unwrap()
                        .into_pixel_view()
                        .unwrap()
                        .row(
                            (y / 2).min(
                                shared
                                    .gain_map_raster()
                                    .unwrap()
                                    .into_pixel_view()
                                    .unwrap()
                                    .height()
                                    - 1,
                            ),
                        )[0] as usize;
                }
                sum
            }));
        }
        for join in joins {
            stripe_sums.push(join.join().unwrap());
        }
    });
    assert_eq!(stripe_sums.len(), 3);

    let metadata = dual.gain_map_metadata().unwrap();
    let copied = metadata;
    assert_eq!(metadata, copied);
    drop(view);
    let (mut base, mut groups) = dual.into_parts();
    std::thread::scope(|scope| {
        let base = base.interleaved_mut().unwrap();
        let gain = groups.as_mut_slice()[0]
            .raster_mut()
            .interleaved_mut()
            .unwrap();
        scope.spawn(move || {
            let value = base.row_bytes_slice(0)[0].saturating_add(1);
            base.try_row_mut(0).unwrap()[0] = value;
        });
        scope.spawn(move || {
            let value = gain.row_bytes_slice(0)[0].saturating_add(1);
            gain.try_row_mut(0).unwrap()[0] = value;
        });
    });
    let reassembled = ImageBuf::from_parts(base, groups).unwrap();
    assert_eq!(reassembled.gain_map_metadata().unwrap(), metadata);
}

#[cfg(feature = "gainmap")]
#[test]
fn dual_layer_hdr_gainmap_roundtrip() {
    let sdr = PixelBuf::new_with_fill(
        4,
        4,
        PixelFormat::RGB8_SRGB,
        RowAlign::Tight,
        BufFill::SignalWhite,
    )
    .unwrap();
    let hdr_lin = PixelBuf::new_with_fill(
        4,
        4,
        PixelFormat::RGBF32_LINEAR,
        RowAlign::Tight,
        BufFill::SignalWhite,
    )
    .unwrap();
    let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    let extracted = extract_gain_map(&sdr.as_view(), &hdr_lin.as_view(), meta).unwrap();
    let reconstructed = apply_gain_map_with(
        &extracted.as_view(),
        &GainMapApplyConfig::alternate_rendition(),
        None,
    )
    .unwrap();
    assert_eq!((reconstructed.width(), reconstructed.height()), (4, 4));

    let config = GainMapExtractConfig::ultrahdr();
    let (gm_only, gm_meta) =
        extract_gain_map_only(&sdr.as_view(), &hdr_lin.as_view(), &config, None).unwrap();
    let stack_meta = gm_meta;
    let alt_color = ColorSpace::LINEAR_SRGB;
    let borrowed = ImageView::with_gain_map(
        sdr.as_view(),
        gm_only.as_view(),
        stack_meta,
        Some(std::sync::Arc::new(zenpixels::ColorSpace::clone(
            &alt_color,
        ))),
    )
    .unwrap();
    assert_eq!(borrowed.gain_map_metadata().unwrap(), stack_meta);
    assert!(borrowed.alternate_color_space().is_some());

    let alt_dual = ImageBuf::with_gain_map(
        sdr.try_clone().unwrap(),
        gm_only.try_clone().unwrap(),
        gm_meta,
        Some(std::sync::Arc::new(ColorSpace::LINEAR_SRGB)),
    )
    .unwrap();
    assert_eq!(
        alt_dual
            .compose_orientation(Orientation::Rotate90)
            .orientation(),
        Orientation::Rotate90
    );
}

#[test]
fn conversion_plans_streaming_output_negotiation_and_hdr_web_pipeline() {
    let src =
        PixelBuf::from_typed(vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB).unwrap();
    let policy = ConvertPolicy::permissive();
    let via_ext: PixelBuf = src.convert_to(&formats::RGBF32_LINEAR, &policy).unwrap();
    assert_eq!(via_ext.format(), &formats::RGBF32_LINEAR);
    let via_free = ImagePlan::convert(
        &src.as_view(),
        &formats::RGB8_SRGB,
        &ConvertPolicy::lossless(),
    )
    .unwrap();
    assert_eq!(via_free.row(0), src.row(0));
    let mut dst = PixelBuf::new(2, 1, PixelFormat::RGB8_SRGB).unwrap();
    ImagePlan::convert_into(&src, &mut dst, &ConvertPolicy::lossless()).unwrap();
    assert_eq!(dst.row(0), src.row(0));

    let row_plan = RowPlan::build(
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBF32_LINEAR,
        &policy,
        None,
    )
    .unwrap();
    let mut row_out = [0u8; 24];
    row_plan.convert_row(src.row(0), &mut row_out, 2).unwrap();
    assert!(row_plan.output_claims().all_opaque);

    let image_plan = ImagePlan::build(
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGB8_SRGB,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
    )
    .unwrap();
    let image_out = image_plan.execute(&src).unwrap();
    assert_eq!(image_out.row(0), src.row(0));

    let origin = ColorOrigin::from_cicp(Cicp::SRGB);
    let output = OutputPlan::build(
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGB8_SRGB,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::CicpOnly,
    )
    .unwrap();
    let signaling = output.resolve_signaling(&origin).unwrap();
    assert_eq!(signaling.cicp(), Some(Cicp::SRGB));
    let streaming_rows = output.build_row_plan(None).unwrap();
    let mut one_row = vec![0u8; 6];
    streaming_rows
        .convert_row(src.row(0), &mut one_row, 2)
        .unwrap();
    assert_eq!(one_row, src.row(0));
    let ready = output.execute_view(src.as_view(), &origin).unwrap();
    assert!(matches!(ready.pixels(), PixelCow::Borrowed(_)));
    let supported = [PixelFormat::RGB8_SRGB, PixelFormat::RGBA8_SRGB];
    let (_choice, adapted) = OutputPlan::adapt_for_encode(
        src.as_view(),
        &origin,
        &supported,
        &ConvertPolicy::lossless(),
        PeakSource::Measured,
        OutputSignaling::Auto,
    )
    .unwrap();
    assert_eq!(adapted.cicp(), Some(Cicp::SRGB));

    let rgb8 = src.to_rgb8_if_opaque().unwrap();
    assert_eq!(rgb8.row(0), src.row(0));
    let rgba8 = src.to_rgba8().unwrap();
    assert_eq!(rgba8.format(), &PixelFormat::RGBA8_SRGB);
    let bgra8 = src.to_bgra8().unwrap();
    assert_eq!(bgra8.format(), &PixelFormat::BGRA8_SRGB);

    #[cfg(feature = "hdr-transfers")]
    {
        let white = zenpixels_convert::DiffuseWhite::new(203.0).unwrap();
        let pq = PixelBuf::new(2, 1, PixelFormat::RGB16_BT2100_PQ).unwrap();
        let sdr_policy = ConvertPolicy::display_sdr(
            white,
            zenpixels_convert::Nits::new_positive(203.0).unwrap(),
        );
        let tonemapped = pq.convert_to(&formats::RGB8_SRGB, &sdr_policy);
        #[cfg(feature = "bt2446a")]
        assert_eq!(tonemapped.unwrap().format(), &formats::RGB8_SRGB);
        #[cfg(not(feature = "bt2446a"))]
        assert!(matches!(
            tonemapped.unwrap_err().error(),
            zenpixels_convert::ConvertError::FeatureRequired("bt2446a"),
        ));
        let hlg = PixelBuf::new(2, 1, PixelFormat::RGB16_BT2100_HLG_SCENE).unwrap();
        let hdr_policy = ConvertPolicy::permissive()
            .with_diffuse_white(white)
            .with_hlg_rendering(zenpixels_convert::HlgRendering::REFERENCE_1000_NIT);
        let web_hdr = hlg
            .convert_to(&formats::RGB16_BT2100_PQ, &hdr_policy)
            .unwrap();
        assert_eq!(web_hdr.format(), &formats::RGB16_BT2100_PQ);
    }
}

#[test]
fn concurrency_send_sync_static_assertions_and_streaming_traits() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    assert_send_sync::<RowPlan>();
    assert_send_sync::<PixelView<'static>>();
    assert_send_sync::<PlanarView<'static>>();
    assert_send_sync::<ImageView<'static>>();
    assert_send::<BandMut<'static>>();
    assert_send::<PixelViewMut<'static>>();
    assert_send::<PlaneViewMut<'static>>();
    assert_send::<PlanarViewMut<'static>>();

    let buf = PixelBuf::new(1, 1, PixelFormat::RGB8_SRGB).unwrap();
    let view = buf.as_view();
    assert_eq!(view.source_row(0), &[0, 0, 0]);
    let mut sink = PixelBuf::new(1, 1, PixelFormat::RGB8_SRGB).unwrap();
    sink.sink_row_mut(0).unwrap().copy_from_slice(&[1, 2, 3]);
    sink.sink_finish(SampleClaims::NONE, HdrMetadata::default());
    assert_eq!(sink.row(0), &[1, 2, 3]);
}
