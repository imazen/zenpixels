use std::{hint::black_box, sync::Arc, time::Duration};
use zenbench::Suite;
use zenpixels_convert::{
    AlphaMode, PixelBuf, PixelFormat, PixelScanExt as _, SampleBounds, SampleClaims,
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const PIXELS: usize = (WIDTH * HEIGHT) as usize;

fn bench<R: 'static>(
    suite: &mut Suite,
    name: String,
    mut check: impl FnMut() -> R + Send + 'static,
) {
    suite.group(name, |group| {
        group
            .config()
            .auto_rounds(false)
            .min_rounds(6)
            .max_rounds(6)
            .max_time(Duration::from_millis(600));
        group.bench("per_image", move |b| b.iter(&mut check));
    });
}

fn main() {
    let rgb = PixelBuf::from_typed(
        vec![[17u8, 85, 153]; PIXELS],
        WIDTH,
        HEIGHT,
        PixelFormat::RGB8_SRGB,
    )
    .unwrap();
    let rgba = PixelBuf::from_typed(
        vec![[17u8, 85, 153, 255]; PIXELS],
        WIDTH,
        HEIGHT,
        PixelFormat::RGBA8_SRGB
            .with_alpha(AlphaMode::Opaque)
            .unwrap(),
    )
    .unwrap();
    let linear = PixelBuf::from_typed(
        vec![[0.0625f32, 0.25, 0.5]; PIXELS],
        WIDTH,
        HEIGHT,
        PixelFormat::RGBF32_LINEAR,
    )
    .unwrap();

    zenbench::run(|suite| {
        let expand_10 = |code: u32| ((code * 65535 + 511) / 1023) as u16;
        let ramp16 = PixelBuf::from_typed(
            (0..PIXELS)
                .map(|i| {
                    let code = (i % 1024) as u32;
                    [
                        expand_10(code),
                        expand_10(1023 - code),
                        expand_10((code + 512) % 1024),
                        u16::MAX,
                    ]
                })
                .collect::<Vec<_>>(),
            WIDTH,
            HEIGHT,
            PixelFormat::RGBA16_SRGB,
        )
        .unwrap();
        assert_eq!(ramp16.measure_claims().depth.unwrap().color_bits(), 10);
        bench(
            suite,
            "1080p_10bit_rgba16/measure_claims".into(),
            move || black_box(&ramp16).measure_claims(),
        );

        let gray = Arc::new(
            PixelBuf::from_typed(
                vec![[85u8, 85, 85, 255]; PIXELS],
                WIDTH,
                HEIGHT,
                PixelFormat::RGBA8_SRGB,
            )
            .unwrap(),
        );
        for (operation, expected) in [
            ("verify_opaque", SampleClaims::NONE.with_all_opaque(true)),
            (
                "verify_grayscale",
                SampleClaims::NONE.with_all_grayscale(true),
            ),
        ] {
            let gray = gray.clone();
            bench(suite, format!("1080p_gray_rgba8/{operation}"), move || {
                black_box(black_box(gray.as_ref()).verify_claims(expected)).unwrap()
            });
        }
        bench(suite, "1080p_gray_rgba8/measure_claims".into(), move || {
            black_box(gray.as_ref()).measure_claims()
        });

        for (name, pixels) in [
            ("1080p_rgb8", rgb),
            ("1080p_opaque_rgba8", rgba),
            ("1080p_rgbf32", linear),
        ] {
            let pixels = Arc::new(pixels);
            let cached = pixels.clone();
            bench(suite, format!("{name}/cached_facts"), move || {
                black_box(cached.as_ref()).attached_claims()
            });
            let measured = pixels.clone();
            bench(suite, format!("{name}/measure_claims"), move || {
                black_box(measured.as_ref()).measure_claims()
            });
            for (operation, bounds) in [
                ("validate_format", SampleBounds::Format),
                ("validate_nominal", SampleBounds::Nominal),
            ] {
                let pixels = pixels.clone();
                bench(suite, format!("{name}/{operation}"), move || {
                    black_box(black_box(pixels.as_ref()).check_samples(bounds)).unwrap()
                });
            }
            bench(suite, format!("{name}/check_nominal_samples"), move || {
                black_box(black_box(pixels.as_ref()).check_nominal_samples()).unwrap()
            });
        }
    });
}
