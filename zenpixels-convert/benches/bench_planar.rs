use std::hint::black_box;
use std::time::Duration;
use zenbench::{Suite, Throughput};
use zenpixels::{
    BitPacking, ChromaSiting, ColorSpace, MatrixCoefficients, PlanarBuf, PlaneBuf, PlaneFormat,
    PlaneRole, SampleLayout, SampleType, SignalRange,
};
use zenpixels_convert::{PlanarReconstructionOptions, reconstruct_planar_to_buf};

fn make_i420_u8(w: u32, h: u32) -> PlanarBuf {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut y = vec![0u8; (w * h) as usize];
    let mut s = 0x1234_5678u32;
    for p in &mut y {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *p = (16 + ((s >> 24) % 220)) as u8;
    }
    let mut cb = vec![0u8; (cw * ch) as usize];
    let mut cr = vec![0u8; (cw * ch) as usize];
    for (b, r) in cb.iter_mut().zip(cr.iter_mut()) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (16 + ((s >> 24) % 225)) as u8;
        *r = (16 + ((s >> 16) % 225)) as u8;
    }
    PlanarBuf::new(
        w,
        h,
        vec![
            PlaneBuf::from_samples(y, w, h, PlaneFormat::new(PlaneRole::Y, SampleType::U8))
                .unwrap(),
            PlaneBuf::from_samples(
                cb,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cr,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow)
    .with_chroma_siting(ChromaSiting::Left)
}

fn make_i420_10bit(w: u32, h: u32) -> PlanarBuf {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let p10 = BitPacking::lsb(10).unwrap();
    let mut y = vec![0u16; (w * h) as usize];
    let mut s = 0x9876_5432u32;
    for p in &mut y {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *p = (64 + ((s >> 22) % 877)) as u16;
    }
    let mut cb = vec![0u16; (cw * ch) as usize];
    let mut cr = vec![0u16; (cw * ch) as usize];
    for (b, r) in cb.iter_mut().zip(cr.iter_mut()) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (64 + ((s >> 22) % 897)) as u16;
        *r = (64 + ((s >> 12) % 897)) as u16;
    }
    PlanarBuf::new(
        w,
        h,
        vec![
            PlaneBuf::from_samples(
                y,
                w,
                h,
                PlaneFormat::new(PlaneRole::Y, SampleType::U16)
                    .try_with_packing(p10)
                    .unwrap(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cb,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cb, SampleType::U16)
                    .try_with_packing(p10)
                    .unwrap()
                    .with_subsampling_420(),
            )
            .unwrap(),
            PlaneBuf::from_samples(
                cr,
                cw,
                ch,
                PlaneFormat::new(PlaneRole::Cr, SampleType::U16)
                    .try_with_packing(p10)
                    .unwrap()
                    .with_subsampling_420(),
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow)
    .with_chroma_siting(ChromaSiting::Left)
}

fn make_i444_u8(w: u32, h: u32) -> PlanarBuf {
    let mut y = vec![0u8; (w * h) as usize];
    let mut cb = vec![0u8; (w * h) as usize];
    let mut cr = vec![0u8; (w * h) as usize];
    let mut s = 0x55aa_1357u32;
    for ((py, pb), pr) in y.iter_mut().zip(cb.iter_mut()).zip(cr.iter_mut()) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *py = (16 + ((s >> 24) % 220)) as u8;
        *pb = (16 + ((s >> 16) % 225)) as u8;
        *pr = (16 + ((s >> 8) % 225)) as u8;
    }
    PlanarBuf::new(
        w,
        h,
        vec![
            PlaneBuf::from_samples(y, w, h, PlaneFormat::new(PlaneRole::Y, SampleType::U8))
                .unwrap(),
            PlaneBuf::from_samples(cb, w, h, PlaneFormat::new(PlaneRole::Cb, SampleType::U8))
                .unwrap(),
            PlaneBuf::from_samples(cr, w, h, PlaneFormat::new(PlaneRole::Cr, SampleType::U8))
                .unwrap(),
        ],
    )
    .unwrap()
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow)
}

fn add_group(suite: &mut Suite, name: &str, buf: &PlanarBuf, w: u32, h: u32) {
    let buf: &'static PlanarBuf = Box::leak(Box::new(buf.clone()));
    let px = (w as u64) * (h as u64);
    suite.group(name, |g| {
        g.throughput(Throughput::Elements(px));
        g.config()
            .auto_rounds(false)
            .min_rounds(6)
            .max_rounds(10)
            .max_time(Duration::from_millis(800));
        g.bench("rgb8_bilinear", move |b| {
            let opt = PlanarReconstructionOptions::bilinear();
            b.iter(|| {
                black_box(
                    reconstruct_planar_to_buf(&buf.as_view(), SampleLayout::RGB8, &opt).unwrap(),
                )
            })
        });
        g.bench("rgba8_bilinear", move |b| {
            let opt = PlanarReconstructionOptions::bilinear();
            b.iter(|| {
                black_box(
                    reconstruct_planar_to_buf(&buf.as_view(), SampleLayout::RGBA8, &opt).unwrap(),
                )
            })
        });
        g.bench("rgb8_nearest", move |b| {
            let opt = PlanarReconstructionOptions::nearest();
            b.iter(|| {
                black_box(
                    reconstruct_planar_to_buf(&buf.as_view(), SampleLayout::RGB8, &opt).unwrap(),
                )
            })
        });
        g.bench("rgba8_nearest", move |b| {
            let opt = PlanarReconstructionOptions::nearest();
            b.iter(|| {
                black_box(
                    reconstruct_planar_to_buf(&buf.as_view(), SampleLayout::RGBA8, &opt).unwrap(),
                )
            })
        });
    });
}

fn add_convert_to_group(suite: &mut Suite, name: &str, buf: &PlanarBuf, w: u32, h: u32) {
    use zenpixels_convert::{
        ConvertExt, ConvertPolicy, PixelPlan, formats, reconstruct_planar_f32,
    };
    let buf: &'static PlanarBuf = Box::leak(Box::new(buf.clone()));
    let px = (w as u64) * (h as u64);
    suite.group(name, |g| {
        g.throughput(Throughput::Elements(px));
        g.config()
            .auto_rounds(false)
            .min_rounds(6)
            .max_rounds(10)
            .max_time(Duration::from_millis(800));
        g.bench("two_pass_f32_rgba8", move |b| {
            let opt = PlanarReconstructionOptions::default();
            let policy = ConvertPolicy::permissive();
            b.iter(|| {
                let f32_buf = reconstruct_planar_f32(&buf.as_view(), &opt).unwrap();
                black_box(PixelPlan::convert(&f32_buf, &formats::RGBA8_SRGB, &policy).unwrap())
            })
        });
        g.bench("convert_to_rgba8_1pass", move |b| {
            let policy = ConvertPolicy::permissive();
            b.iter(|| {
                black_box(
                    buf.as_view()
                        .convert_to(&formats::RGBA8_SRGB, &policy)
                        .unwrap(),
                )
            })
        });
    });
}

fn main() {
    zenbench::run(|suite| {
        for (label, w, h) in [("1024", 1024u32, 1024u32), ("4096", 4096u32, 4096u32)] {
            let i420_u8 = make_i420_u8(w, h);
            add_group(suite, &format!("planar/i420_u8_{label}"), &i420_u8, w, h);
            if label == "4096" {
                add_convert_to_group(suite, "planar/i420_u8_4096_convert_to", &i420_u8, w, h);
            }
            let i420_10 = make_i420_10bit(w, h);
            add_group(suite, &format!("planar/i420_10bit_{label}"), &i420_10, w, h);
            let i444_u8 = make_i444_u8(w, h);
            add_group(suite, &format!("planar/i444_u8_{label}"), &i444_u8, w, h);
        }
    });
}
