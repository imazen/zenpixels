use std::sync::Arc;
use zenpixels::{
    AlphaMode, BandSizing, BitPacking, ChannelOrder, ColorSpace, DiffuseWhite, MatrixCoefficients,
    PixelBuf, PixelFormat, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole, PlaneView, Primaries,
    RenderingIntent, RowAlign, SampleLayout, SampleType, SignalRange, Transfer,
};

#[test]
fn layout_and_format_getters() {
    assert_eq!(ChannelOrder::Rgb.color_channels(), 3);
    assert_eq!(ChannelOrder::Rgba.color_channels(), 3);
    assert_eq!(ChannelOrder::Rgbx.color_channels(), 3);
    assert_eq!(ChannelOrder::Bgra.color_channels(), 3);
    assert_eq!(ChannelOrder::Gray.color_channels(), 1);
    assert_eq!(ChannelOrder::GrayAlpha.color_channels(), 1);
    assert_eq!(ChannelOrder::Cmyk.color_channels(), 4);

    assert_eq!(BitPacking::Full.code_bits(SampleType::U8), 8);
    assert_eq!(BitPacking::Full.code_bits(SampleType::U16), 16);
    assert_eq!(BitPacking::Full.code_bits(SampleType::F32), 32);
    assert_eq!(BitPacking::lsb(10).unwrap().code_bits(SampleType::U16), 10);
    assert_eq!(BitPacking::msb(12).unwrap().code_bits(SampleType::U16), 12);

    assert_eq!(SampleLayout::RGB8.effective_bits(), 8);
    assert_eq!(SampleLayout::RGBA16.effective_bits(), 16);
    assert_eq!(SampleLayout::RGBF32.effective_bits(), 32);
    assert_eq!(SampleLayout::RGB10A2.effective_bits(), 10);

    let srgb_rgba = PixelFormat::new(SampleLayout::RGBA8, ColorSpace::SRGB_ALPHA).unwrap();
    assert_eq!(srgb_rgba.sample(), SampleType::U8);
    assert_eq!(srgb_rgba.order(), ChannelOrder::Rgba);
    assert_eq!(srgb_rgba.packing(), BitPacking::Full);
    assert_eq!(srgb_rgba.channels(), 4);
    assert_eq!(srgb_rgba.bytes_per_pixel(), 4);
    assert_eq!(srgb_rgba.effective_bits(), 8);
    assert_eq!(srgb_rgba.alpha(), AlphaMode::Straight);
    assert!(srgb_rgba.has_alpha());
    assert_eq!(srgb_rgba.primaries(), Some(Primaries::Bt709));
    assert_eq!(srgb_rgba.transfer(), Some(Transfer::Srgb));
    assert_eq!(srgb_rgba.range(), Some(SignalRange::Full));
    assert_eq!(srgb_rgba.diffuse_white(), None);
    assert!(!srgb_rgba.is_hdr());
    assert!(srgb_rgba.is_rgb());
    assert!(!srgb_rgba.is_gray());

    let dw = DiffuseWhite::new(203.0).unwrap();
    let pq = PixelFormat::new(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Narrow,
            AlphaMode::None,
            Some(dw),
        ),
    )
    .unwrap();
    assert!(pq.is_hdr());
    assert!(pq.is_rgb());
    assert!(!pq.has_alpha());
    assert_eq!(pq.primaries(), Some(Primaries::Bt2020));
    assert_eq!(pq.transfer(), Some(Transfer::Pq));
    assert_eq!(pq.range(), Some(SignalRange::Narrow));
    assert_eq!(pq.diffuse_white(), Some(dw));

    let gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::gray(Transfer::Srgb, SignalRange::Full, AlphaMode::None, None),
    )
    .unwrap();
    assert!(gray.is_gray());
    assert!(!gray.is_rgb());
    assert_eq!(gray.primaries(), None);
    assert_eq!(gray.transfer(), Some(Transfer::Srgb));

    let untagged =
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None)).unwrap();
    assert_eq!(untagged.transfer(), None);
    assert_eq!(untagged.primaries(), None);
    assert_eq!(untagged.range(), None);
    assert!(!untagged.is_rgb());
    assert!(!untagged.is_gray());
}

#[test]
fn format_with_layout_adapting_alpha_and_icc() {
    let rgb = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB).unwrap();
    let bgr = rgb.clone().with_layout(SampleLayout::BGR8).unwrap();
    assert_eq!(bgr.order(), ChannelOrder::Bgr);
    assert_eq!(bgr.alpha(), AlphaMode::None);
    assert!(rgb.clone().with_layout(SampleLayout::RGBA8).is_err());

    let rgba = rgb
        .with_layout_adapting_alpha(SampleLayout::RGBA8, AlphaMode::Straight)
        .unwrap();
    assert_eq!(rgba.alpha(), AlphaMode::Straight);
    let premul = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let premul_16 = premul
        .with_layout_adapting_alpha(SampleLayout::RGBA16, AlphaMode::Straight)
        .unwrap();
    assert_eq!(premul_16.alpha(), AlphaMode::Premultiplied);

    let rgbx = premul
        .with_layout_adapting_alpha(SampleLayout::RGBX8, AlphaMode::Straight)
        .unwrap();
    assert_eq!(rgbx.alpha(), AlphaMode::Undefined);

    let back_rgb = rgbx
        .with_layout_adapting_alpha(SampleLayout::RGB8, AlphaMode::Straight)
        .unwrap();
    assert_eq!(back_rgb.alpha(), AlphaMode::None);

    // Invalid ICC profile is refused; valid 128-byte RGB ICC header succeeds.
    assert!(
        rgb.clone()
            .with_icc(Arc::from([1u8, 2, 3, 4]), RenderingIntent::Perceptual)
            .is_err()
    );
    let mut header = [0u8; 132];
    header[0..4].copy_from_slice(&132u32.to_be_bytes());
    header[12..16].copy_from_slice(b"mntr");
    header[16..20].copy_from_slice(b"RGB ");
    header[20..24].copy_from_slice(b"XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    let icc_bytes: Arc<[u8]> = Arc::from(header);
    let with_icc = rgb
        .with_icc(Arc::clone(&icc_bytes), RenderingIntent::Perceptual)
        .unwrap();
    assert!(matches!(with_icc.color(), ColorSpace::Icc { .. }));
    assert_eq!(with_icc.alpha(), AlphaMode::None);
}

#[test]
fn pixel_copy_from_equality_and_strided_bytes() {
    let w = 13u32;
    let h = 9u32;
    let rgb_fmt = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB).unwrap();
    let mut a = PixelBuf::new_aligned(w, h, rgb_fmt.clone(), RowAlign::Cache64).unwrap();
    assert_eq!(a.tight_byte_len(), (w * h * 3) as usize);
    assert_eq!(a.as_view().tight_byte_len(), (w * h * 3) as usize);
    assert_eq!(a.as_view_mut().tight_byte_len(), (w * h * 3) as usize);

    for y in 0..h {
        let row = a.row_mut(y);
        for (x, byte) in row.iter_mut().enumerate() {
            *byte = ((y as usize * 31 + x * 7) & 0xFF) as u8;
        }
    }

    let mut b = PixelBuf::new_banded(w, h, rgb_fmt, BandSizing::RowsPerBand(3)).unwrap();
    b.copy_from(a.as_view()).unwrap();
    assert!(a.as_view().pixels_eq(&b.as_view()));
    let tight_a = a.as_view().to_contiguous_bytes().unwrap();
    assert!(b.as_view().tight_bytes_eq(&tight_a));

    let band_sum: usize = b.as_view().bands().map(|bv| bv.tight_byte_len()).sum();
    assert_eq!(band_sum, b.tight_byte_len());

    let (bytes, stride) = b.as_view().to_strided_bytes().unwrap();
    assert!(stride >= (w * 3) as usize);
    for y in 0..h {
        let off = y as usize * stride;
        assert_eq!(&bytes[off..off + (w * 3) as usize], a.row(y));
    }

    b.row_mut(4)[5] ^= 1;
    assert!(!a.as_view().pixels_eq(&b.as_view()));
    assert!(!b.as_view().tight_bytes_eq(&tight_a));
}

#[test]
fn plane_strided_samples_copy_eq_and_planar_helpers() {
    let w = 11u32;
    let h = 7u32;
    let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16);

    let padded_stride = 28usize; // > w * 2 = 22, 2-byte aligned
    let mut raw_u16 = vec![0xA5A5u16; (padded_stride / 2) * h as usize];
    let mut expected_u16 = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = ((y * 100 + x * 13 + 7) & 0xFFFF) as u16;
            expected_u16.push(v);
            raw_u16[y as usize * (padded_stride / 2) + x as usize] = v;
        }
    }
    let odd_view =
        PlaneView::new(bytemuck::cast_slice(&raw_u16), w, h, padded_stride, fmt).unwrap();
    assert_eq!(odd_view.tight_byte_len(), (w * h * 2) as usize);
    let (samples, sample_stride) = odd_view.to_strided_samples::<u16>().unwrap();
    assert_eq!(sample_stride, padded_stride / 2);
    for y in 0..h {
        let row = &samples[y as usize * sample_stride..y as usize * sample_stride + w as usize];
        assert_eq!(
            row,
            &expected_u16[y as usize * w as usize..(y as usize + 1) * w as usize]
        );
    }

    let mut aligned = PlaneBuf::new_aligned(w, h, fmt, RowAlign::Cache64).unwrap();
    assert_eq!(aligned.tight_byte_len(), (w * h * 2) as usize);
    aligned.as_view_mut().copy_from(odd_view).unwrap();
    assert!(aligned.as_view().plane_eq(&odd_view));
    let tight_odd = odd_view.to_contiguous_bytes().unwrap();
    assert!(aligned.as_view().tight_bytes_eq(&tight_odd));
    let (s_ref, s_stride) = aligned
        .as_view()
        .as_strided_samples::<u16>()
        .unwrap()
        .unwrap();
    assert_eq!(s_stride, aligned.as_view().as_strided().unwrap().1 / 2);
    assert_eq!(&s_ref[..w as usize], &expected_u16[..w as usize]);

    let y_p = PlaneBuf::new(8, 8, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
    let cb_p = PlaneBuf::new(
        4,
        4,
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
    )
    .unwrap();
    let cr_p = PlaneBuf::new(
        4,
        4,
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
    )
    .unwrap();
    let a_p = PlaneBuf::new(8, 8, PlaneFormat::new(PlaneRole::Alpha, SampleType::U8)).unwrap();

    let yuv = PlanarBuf::new(
        8,
        8,
        vec![
            y_p.try_clone().unwrap(),
            cb_p.try_clone().unwrap(),
            cr_p.try_clone().unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709);
    assert_eq!(yuv.tight_byte_len(), 64 + 16 + 16);
    assert_eq!(yuv.as_view().tight_byte_len(), 96);
    assert!(yuv.as_view().ycbcr_planes().is_some());
    assert!(matches!(
        yuv.as_view().ycbcra_planes(),
        Some((_, _, _, None))
    ));

    let yuva = PlanarBuf::new(8, 8, vec![y_p, cb_p, cr_p, a_p])
        .unwrap()
        .with_color(ColorSpace::SRGB)
        .with_matrix_coefficients(MatrixCoefficients::BT709);
    assert_eq!(yuva.tight_byte_len(), 64 + 16 + 16 + 64);
    assert!(yuva.as_view().ycbcr_planes().is_none());
    assert!(matches!(
        yuva.as_view().ycbcra_planes(),
        Some((_, _, _, Some(_)))
    ));
}

#[test]
fn color_space_rgb_full_and_gray_full_const_constructors() {
    use zenpixels::{AlphaMode, Primaries, SignalRange, Transfer};

    const SRGB_FULL: ColorSpace = ColorSpace::rgb_full(Primaries::Bt709, Transfer::Srgb);
    const GRAY_FULL: ColorSpace = ColorSpace::gray_full(Transfer::Srgb);

    assert_eq!(SRGB_FULL, ColorSpace::SRGB);
    assert_eq!(GRAY_FULL, ColorSpace::GRAY_SRGB);
    assert_eq!(
        ColorSpace::rgb_full(Primaries::DisplayP3, Transfer::Srgb).with_alpha(AlphaMode::Straight),
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        )
    );
    assert_eq!(
        ColorSpace::gray_full(Transfer::Linear).with_alpha(AlphaMode::Straight),
        ColorSpace::gray(
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        )
    );
}

#[test]
fn same_storage_and_color_and_untagged_layout_adaptation() {
    let rgba_straight = PixelFormat::new(SampleLayout::RGBA8, ColorSpace::SRGB_ALPHA).unwrap();
    let rgba_opaque = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let rgba_premul = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let rgbx = PixelFormat::new(
        SampleLayout::RGBX8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Undefined),
    )
    .unwrap();
    let rgba_p3 = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb_full(Primaries::DisplayP3, Transfer::Srgb).with_alpha(AlphaMode::Straight),
    )
    .unwrap();

    assert!(rgba_straight.same_storage_and_color(&rgba_straight));
    assert!(rgba_straight.same_storage_and_color(&rgba_opaque));
    assert!(rgba_opaque.same_storage_and_color(&rgba_premul));
    assert!(!rgba_opaque.same_storage_and_color(&rgbx));
    assert!(!rgba_straight.same_storage_and_color(&rgba_p3));

    // ICC profiles with identical bytes in distinct Arcs match ignoring alpha; distinct bytes do not.
    let mut hdr_a = [0u8; 132];
    hdr_a[0..4].copy_from_slice(&132u32.to_be_bytes());
    hdr_a[12..16].copy_from_slice(b"mntr");
    hdr_a[16..20].copy_from_slice(b"RGB ");
    hdr_a[20..24].copy_from_slice(b"XYZ ");
    hdr_a[36..40].copy_from_slice(b"acsp");
    let mut hdr_b = hdr_a;
    hdr_b[44] = 1;
    let icc_straight = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::icc(
            Arc::from(hdr_a),
            3,
            AlphaMode::Straight,
            RenderingIntent::Perceptual,
        ),
    )
    .unwrap();
    let icc_opaque = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::icc(
            Arc::from(hdr_a),
            3,
            AlphaMode::Opaque,
            RenderingIntent::Perceptual,
        ),
    )
    .unwrap();
    let icc_other = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::icc(
            Arc::from(hdr_b),
            3,
            AlphaMode::Opaque,
            RenderingIntent::Perceptual,
        ),
    )
    .unwrap();
    assert!(icc_straight.same_storage_and_color(&icc_opaque));
    assert!(!icc_straight.same_storage_and_color(&icc_other));

    // Untagged same-storage comparison and layout adaptation across compatible channel families.
    let u_rgb =
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None)).unwrap();
    let u_bgra = u_rgb
        .with_layout_adapting_alpha(SampleLayout::BGRA8, AlphaMode::Opaque)
        .unwrap();
    assert_eq!(u_bgra.layout(), SampleLayout::BGRA8);
    assert_eq!(u_bgra.color(), &ColorSpace::untagged(4, AlphaMode::Opaque));

    let u_bgra_straight = PixelFormat::new(
        SampleLayout::BGRA8,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    assert!(u_bgra.same_storage_and_color(&u_bgra_straight));
    assert!(!u_rgb.same_storage_and_color(&u_bgra));

    let u_bgrx = u_rgb
        .with_layout_adapting_alpha(SampleLayout::BGRX8, AlphaMode::Opaque)
        .unwrap();
    assert_eq!(
        u_bgrx.color(),
        &ColorSpace::untagged(4, AlphaMode::Undefined)
    );

    let u_gray = PixelFormat::new(
        SampleLayout::GRAY8,
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    let u_gray_to_bgra = u_gray
        .with_layout_adapting_alpha(SampleLayout::BGRA8, AlphaMode::Opaque)
        .unwrap();
    assert_eq!(
        u_gray_to_bgra.color(),
        &ColorSpace::untagged(4, AlphaMode::Opaque)
    );

    // Incompatible untagged families are refused.
    assert!(
        u_rgb
            .with_layout_adapting_alpha(SampleLayout::GRAY8, AlphaMode::Opaque)
            .is_err()
    );
    let u_generic = PixelFormat::new(
        SampleLayout::new(SampleType::U8, ChannelOrder::Generic(1)),
        ColorSpace::untagged(1, AlphaMode::None),
    )
    .unwrap();
    assert!(
        u_generic
            .with_layout_adapting_alpha(SampleLayout::RGB8, AlphaMode::Opaque)
            .is_err()
    );
}
