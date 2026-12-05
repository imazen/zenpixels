use zenpixels::{
    BandSizing, BufferError, ChannelOrder, F16Sample, PixelRect, PlaneFormat, SampleLayout,
    SampleType, storage::Slab,
};

fn roundtrip<T: bytemuck::Pod + Send + Sync + core::fmt::Debug + PartialEq + 'static>(
    values: [T; 5],
) {
    let mut v = Vec::with_capacity(13);
    v.extend_from_slice(&values);
    let ptr = v.as_ptr();
    let cap = v.capacity();
    let slab = Slab::adopt_vec(v, core::mem::align_of::<T>()).unwrap();
    let v = slab.into_vec_zero_copy::<T>().unwrap();
    assert_eq!(v.as_ptr(), ptr);
    assert_eq!(v.capacity(), cap);
    assert_eq!(v, values);
}
#[test]
fn word_class_prime_capacity_roundtrips() {
    roundtrip([1.25f32; 5]);
    roundtrip([-3i16; 5]);
    roundtrip([F16Sample::ONE; 5]);
    roundtrip([1.125f64; 5]);
}
#[test]
fn indivisible_capacity_is_returned_unchanged() {
    let mut v = Vec::with_capacity(10);
    v.extend_from_slice(&[1u8, 2, 3, 4, 5, 6]);
    let ptr = v.as_ptr();
    let slab = Slab::adopt_vec(v, 1).unwrap();
    let slab = slab.into_vec_zero_copy::<[u8; 3]>().unwrap_err();
    let v = slab.into_vec_zero_copy::<u8>().unwrap();
    assert_eq!(v.as_ptr(), ptr);
    assert_eq!(v.capacity(), 10);
    assert_eq!(v, [1, 2, 3, 4, 5, 6]);
}
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(16))]
struct Wide([u32; 4]);
#[test]
fn over_aligned_owner_keeps_exact_drop_and_capacity() {
    let mut v = Vec::with_capacity(13);
    v.extend_from_slice(&[Wide([1, 2, 3, 4]); 5]);
    let ptr = v.as_ptr();
    let slab = Slab::adopt_vec(v, 16).unwrap();
    assert!(matches!(slab, Slab::ExternalMut(_)));
    let v = slab.into_vec_zero_copy::<Wide>().unwrap();
    assert_eq!(v.as_ptr(), ptr);
    assert_eq!(v.capacity(), 13);
    assert_eq!(v, [Wide([1, 2, 3, 4]); 5]);
}

#[test]
fn typed_grid_has_exact_size_and_borrowed_row_lifetime() {
    use zenpixels::grid::{Grid, GridView, Slice, Typed};
    const _: () = assert!(
        core::mem::size_of::<Grid<Slice<'_>, Typed<[f32; 4]>>>()
            == 4 * core::mem::size_of::<usize>()
    );
    fn copy<T: Copy>(v: T) -> (T, T) {
        (v, v)
    }
    let pixels = [[1.0f32, 2.0, 3.0, 4.0]; 6];
    let g = GridView::new(
        bytemuck::cast_slice(&pixels),
        3,
        2,
        48,
        zenpixels::SampleLayout::RGBAF32,
    )
    .unwrap()
    .try_typed::<[f32; 4]>()
    .unwrap();
    let (a, b) = copy(g);
    let row: &[[f32; 4]] = {
        let view = a.as_view();
        view.row(1)
    };
    assert_eq!(row, &pixels[3..]);
    assert!(core::ptr::eq(row.as_ptr(), pixels[3..].as_ptr()));
    assert_eq!(b.size(), (3, 2));
}
#[test]
fn sample_and_raw_word_proofs_reject_p010_typed_access() {
    use zenpixels::grid::GridView;
    use zenpixels::{BitPacking, BufferError, SampleLayout};
    let words = [64u16, 128, 192, 256];
    let layout = SampleLayout::GRAY16
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let g = GridView::new(bytemuck::cast_slice(&words), 2, 2, 4, layout).unwrap();
    assert_eq!(
        *g.try_typed::<u16>().unwrap_err().error(),
        BufferError::IncompatibleLayout
    );
    assert_eq!(
        *g.try_samples::<u16>().unwrap_err().error(),
        BufferError::IncompatibleLayout
    );
    let raw = g.try_raw_words::<u16>().unwrap();
    let row: &[u16] = raw.row(1);
    assert_eq!(row, &[192, 256]);
    let samples = GridView::new(bytemuck::cast_slice(&words), 2, 2, 4, SampleLayout::GRAY16)
        .unwrap()
        .try_samples::<u16>()
        .unwrap();
    let row: &[u16] = samples.row(0);
    assert_eq!(row, &[64, 128]);
}
#[test]
fn grid_band_seams_and_typed_owned_crops_preserve_samples() {
    use zenpixels::grid::{BandSizing, BandedGridBuf, GridBuf, GridView};
    use zenpixels::{PixelRect, SampleLayout};
    let values: Vec<u16> = (0..63).collect();
    let resident = GridView::new(
        bytemuck::cast_slice(&values),
        7,
        9,
        14,
        SampleLayout::GRAY16,
    )
    .unwrap();
    let bands = BandedGridBuf::from_view(&resident, BandSizing::RowsPerBand(3)).unwrap();
    let crop = bands.crop(PixelRect::new(1, 2, 5, 6)).unwrap();
    let typed = crop.try_typed::<u16>().unwrap();
    for y in 0..6 {
        assert_eq!(
            typed.row(y),
            &values[((y + 2) * 7 + 1) as usize..((y + 2) * 7 + 6) as usize]
        );
    }
    assert_eq!(
        typed.band_views().map(|b| b.height()).collect::<Vec<_>>(),
        [1, 3, 2]
    );
    let owned = GridBuf::from_vec(values, 7, 9, SampleLayout::GRAY16)
        .unwrap()
        .into_crop(PixelRect::new(1, 2, 5, 6))
        .unwrap();
    let copied = owned.into_vec::<u16>().unwrap();
    for y in 0..6 {
        assert_eq!(&copied[y * 5..(y + 1) * 5], typed.row(y as u32));
    }
}

use zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, DepthKind, GridRegistration, GroupRole, ImageBuf,
    PixelBuf, PixelFormat, PlanarBuf, PlaneRole, RasterBuf, RasterInfo, RasterView, StreamError,
    StripEntry, StripSource, Windowed, WindowedConfig, WindowedStrip,
};
fn fixture(sample: SampleType, planar: u8) -> RasterBuf {
    let (w, h) = (11, 19);
    if planar == 0 {
        let layout = SampleLayout::new(sample, ChannelOrder::Rgb);
        let format = PixelFormat::new(layout, ColorSpace::SRGB).unwrap();
        let mut b = PixelBuf::new(w, h, format).unwrap();
        for y in 0..h {
            for (x, p) in b
                .row_mut(y)
                .chunks_exact_mut(sample.byte_size())
                .enumerate()
            {
                let v = ((x as u32 * 17 + y * 31) % 251) as u16;
                match sample {
                    SampleType::U8 => p[0] = v as u8,
                    SampleType::U16 => p.copy_from_slice(&v.to_ne_bytes()),
                    SampleType::F32 => p.copy_from_slice(&(v as f32).to_ne_bytes()),
                    _ => unreachable!(),
                }
            }
        }
        b.into()
    } else {
        let roles = if planar == 1 {
            [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        } else {
            [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr]
        };
        let formats = roles.map(|r| {
            let f = PlaneFormat::new(r, sample);
            if planar == 2 && r.is_chroma() {
                f.with_subsampling_420()
            } else {
                f
            }
        });
        let mut b = PlanarBuf::new(w, h, &formats)
            .unwrap()
            .with_chroma_siting(ChromaSiting::Center);
        for i in 0..3 {
            let mut p = b.plane_view_mut(i).unwrap();
            for y in 0..p.height() {
                for (x, p) in p
                    .row_mut(y)
                    .chunks_exact_mut(sample.byte_size())
                    .enumerate()
                {
                    let v = ((x as u32 * 17 + y * 31 + i as u32 * 47) % 251) as u16;
                    match sample {
                        SampleType::U8 => p[0] = v as u8,
                        SampleType::U16 => p.copy_from_slice(&v.to_ne_bytes()),
                        SampleType::F32 => p.copy_from_slice(&(v as f32).to_ne_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
        }
        b.into()
    }
}
fn value(sample: SampleType, row: &[u8], word: usize) -> u64 {
    let n = sample.byte_size();
    let p = &row[word * n..(word + 1) * n];
    match sample {
        SampleType::U8 => u64::from(p[0]),
        SampleType::U16 => u64::from(u16::from_ne_bytes(p.try_into().unwrap())),
        SampleType::F32 => f32::from_ne_bytes(p.try_into().unwrap()) as u64,
        _ => unreachable!(),
    }
}
// Independent application stencil in logical luma coordinates. It reads native values,
// clips only at the actual image edge, and explicitly uses absolute 4:2:0 phase.
fn stencil(
    window: &RasterView<'_>,
    frame: &RasterView<'_>,
    window_y: u32,
    core_y: u32,
    core_h: u32,
    r: u32,
) -> Vec<u64> {
    let mut out = Vec::new();
    for y in core_y..core_y + core_h {
        for x in 0..frame.width() {
            let mut sum = 0u64;
            for yy in y.saturating_sub(r)..=y.saturating_add(r).min(frame.height() - 1) {
                for xx in x.saturating_sub(r)..=x.saturating_add(r).min(frame.width() - 1) {
                    if let Some(g) = window.interleaved() {
                        let l = g.layout();
                        for c in 0..l.order().channels() {
                            sum += value(
                                l.sample(),
                                g.row(yy - window_y),
                                xx as usize * l.order().channels() + c,
                            );
                        }
                    } else {
                        let o = frame.crop_origin();
                        let wo = window.crop_origin();
                        for g in window.planes().unwrap() {
                            let (sx, sy) = g.layout().subsampling_divisors();
                            let px = (o.0 + xx) / u32::from(sx) - wo.0 / u32::from(sx);
                            let py = (o.1 + yy) / u32::from(sy) - wo.1 / u32::from(sy);
                            sum += value(g.layout().sample(), g.row(py), px as usize);
                        }
                    }
                }
            }
            out.push(sum);
        }
    }
    out
}
fn check_windows(
    mut next: impl FnMut() -> Option<(RasterBuf, u32, u32, u32, u32)>,
    frame: &RasterView<'_>,
    r: u32,
) {
    let expected = stencil(frame, frame, 0, 0, frame.height(), r);
    let mut output = Vec::new();
    let mut next_core = 0;
    while let Some((window, start, core_y, core_h, core_offset)) = next() {
        assert_eq!(core_y, next_core);
        assert_eq!(start, core_y.saturating_sub(r));
        assert_eq!(core_offset, core_y - start);
        let end = (core_y + core_h).saturating_add(r).min(frame.height());
        assert_eq!(window.height(), end - start);
        let actual = window.as_view();
        let reference = frame.sub_rows(start, end - start).unwrap();
        // Compare every active byte as well as the stencil output, so even a low
        // mantissa-bit change in F32 cannot hide behind integer fixture values.
        if let Some(g) = actual.interleaved() {
            let expected = reference.interleaved().unwrap();
            assert_eq!(g.layout(), expected.layout());
            for y in 0..g.height() {
                assert_eq!(g.row(y), expected.row(y));
            }
        } else {
            let planes = actual.planes().unwrap();
            let expected = reference.planes().unwrap();
            assert_eq!(planes.len(), expected.len());
            assert_eq!(actual.crop_origin(), reference.crop_origin());
            for (g, e) in planes.iter().zip(expected) {
                assert_eq!(g.size(), e.size());
                assert_eq!(g.layout(), e.layout());
                for y in 0..g.height() {
                    assert_eq!(g.row(y), e.row(y));
                }
            }
        }
        output.extend(stencil(&actual, frame, start, core_y, core_h, r));
        next_core += core_h;
    }
    assert_eq!(next_core, frame.height());
    assert_eq!(output, expected);
}
fn owned_window(w: WindowedStrip<'_>) -> (RasterBuf, u32, u32, u32, u32) {
    (
        w.window.as_view().to_owned().unwrap(),
        w.window_start_y,
        w.core_start_y,
        w.core.height,
        w.core.y,
    )
}
struct Chunks {
    frame: RasterBuf,
    chunks: Vec<RasterBuf>,
    next: usize,
    truncate: bool,
    excess: bool,
    error: bool,
}
impl Chunks {
    fn new(frame: RasterBuf, chunk: u32) -> Self {
        let mut chunks = Vec::new();
        let mut y = 0;
        while y < frame.height() {
            let h = chunk.min(frame.height() - y);
            chunks.push(frame.sub_rows(y, h).unwrap().to_owned().unwrap());
            y += h;
        }
        Self {
            frame,
            chunks,
            next: 0,
            truncate: false,
            excess: false,
            error: false,
        }
    }
}
impl StripSource for Chunks {
    type Error = &'static str;
    fn info(&self) -> RasterInfo<'_> {
        self.frame.info()
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let limit = self.chunks.len() - usize::from(self.truncate);
        if self.next >= limit {
            if self.error {
                return Err("EOF source failure");
            }
            if self.excess {
                self.excess = false;
                return Ok(Some(StripEntry {
                    start_y: self.frame.height(),
                    strip: self.chunks[0].as_view().into_strip().unwrap(),
                }));
            }
            return Ok(None);
        }
        let i = self.next;
        self.next += 1;
        let y = self.chunks[..i].iter().map(RasterBuf::height).sum();
        Ok(Some(StripEntry {
            start_y: y,
            strip: self.chunks[i].as_view().into_strip().unwrap(),
        }))
    }
}
#[test]
fn universal_stencil_contiguous_banded_cropped_and_lazy_bit_exact() {
    for sample in [SampleType::U8, SampleType::U16, SampleType::F32] {
        for planar in 0..=2 {
            let frame = fixture(sample, planar);
            for crop in [false, true] {
                let view = if crop {
                    frame.crop(PixelRect::new(1, 1, 9, 17)).unwrap()
                } else {
                    frame.as_view()
                };
                for halo in [0, 3, 7] {
                    let cfg = WindowedConfig::new(4, halo).unwrap();
                    let mut windows = view.windows(cfg).unwrap();
                    check_windows(
                        || windows.next_window().unwrap().map(owned_window),
                        &view,
                        halo,
                    );
                    for rows in [5, 7, 13] {
                        // Build native co-bands before odd cropping, as required by the phase contract.
                        let banded = if planar == 0 {
                            let format = frame.format().unwrap().clone();
                            let mut p =
                                PixelBuf::new(frame.width(), frame.height(), format).unwrap();
                            for y in 0..p.height() {
                                p.row_mut(y)
                                    .copy_from_slice(frame.as_view().interleaved().unwrap().row(y));
                            }
                            zenpixels::BandedBuf::from_buf(p, BandSizing::RowsPerBand(rows))
                                .unwrap()
                                .into()
                        } else {
                            let full = frame.as_view();
                            let formats: Vec<_> =
                                full.planes().unwrap().iter().map(|g| g.layout()).collect();
                            let mut p = PlanarBuf::new(frame.width(), frame.height(), &formats)
                                .unwrap()
                                .with_chroma_siting(ChromaSiting::Center);
                            for (i, g) in full.planes().unwrap().iter().enumerate() {
                                let mut dst = p.plane_view_mut(i).unwrap();
                                for y in 0..g.height() {
                                    dst.row_mut(y).copy_from_slice(g.row(y));
                                }
                            }
                            RasterBuf::from(
                                zenpixels::BandedPlanarBuf::from_view(
                                    &p.as_view(),
                                    BandSizing::RowsPerBand(rows),
                                )
                                .unwrap(),
                            )
                        };
                        let bview = if crop {
                            banded.crop(PixelRect::new(1, 1, 9, 17)).unwrap()
                        } else {
                            banded.as_view()
                        };
                        let mut windows = bview.windows(cfg).unwrap();
                        check_windows(
                            || windows.next_window().unwrap().map(owned_window),
                            &view,
                            halo,
                        );
                    }
                    for chunk in [1, 3, 11, 256] {
                        let source = Chunks::new(view.to_owned().unwrap(), chunk);
                        let mut windows = Windowed::new(source, cfg).unwrap();
                        check_windows(
                            || windows.next_window().unwrap().map(owned_window),
                            &view,
                            halo,
                        );
                    }
                }
            }
        }
    }
}
#[test]
fn lazy_rejects_truncated_excess_and_source_error_after_height() {
    for fault in 0..3 {
        let mut source = Chunks::new(fixture(SampleType::U8, 2), 3);
        source.truncate = fault == 0;
        source.excess = fault == 1;
        source.error = fault == 2;
        let mut w = Windowed::new(source, WindowedConfig::new(4, 3).unwrap()).unwrap();
        let error = loop {
            match w.next_window() {
                Ok(Some(_)) => (),
                Ok(None) => panic!("silently accepted faulty EOF"),
                Err(e) => break e,
            }
        };
        if fault == 2 {
            assert!(matches!(error, StreamError::Source("EOF source failure")));
        } else {
            assert!(matches!(error, StreamError::Buffer(_)));
        }
    }
}
#[test]
fn borrowed_primary_crop_and_window_are_zero_copy() {
    let frame = fixture(SampleType::U16, 2);
    let v = frame.as_view();
    let p = v.planes().unwrap();
    let c = v.crop(PixelRect::new(1, 1, 9, 17)).unwrap();
    assert!(core::ptr::eq(
        c.planes().unwrap()[0].row(0).as_ptr(),
        p[0].row(1)[2..].as_ptr()
    ));
    let mut windows = v.windows(WindowedConfig::new(4, 3).unwrap()).unwrap();
    let w = windows.next_window().unwrap().unwrap();
    let wv = w.window.as_view();
    assert!(core::ptr::eq(
        wv.planes().unwrap()[0].row(0).as_ptr(),
        p[0].row(0).as_ptr()
    ));
}
#[test]
fn co_bands_reject_new_odd_origin_but_parent_odd_crop_is_zero_copy() {
    let full = fixture(SampleType::U8, 2);
    let v = full.as_view();
    let formats: Vec<_> = v.planes().unwrap().iter().map(|p| p.layout()).collect();
    let b = PlanarBuf::new(11, 19, &formats).unwrap();
    let odd = b.crop_view(PixelRect::new(1, 1, 9, 17)).unwrap();
    assert_eq!(
        *zenpixels::BandedPlanarBuf::from_view(&odd, BandSizing::RowsPerBand(5))
            .unwrap_err()
            .error(),
        BufferError::IncompatibleLayout
    );
    let banded =
        zenpixels::BandedPlanarBuf::from_view(&b.as_view(), BandSizing::RowsPerBand(5)).unwrap();
    let crop = banded.crop(PixelRect::new(1, 1, 9, 17)).unwrap();
    assert_eq!(crop.crop_origin(), (1, 1));
    assert!(core::ptr::eq(
        crop.planes()[0].row(0).as_ptr(),
        banded.planes()[0].row(1)[1..].as_ptr()
    ));
}
#[test]
fn lazy_rejects_contradictory_shared_420_boundary_row() {
    let frame = fixture(SampleType::U8, 2);
    let odd = frame
        .crop(PixelRect::new(1, 1, 9, 17))
        .unwrap()
        .to_owned()
        .unwrap();
    let mut source = Chunks::new(odd, 1);
    source.chunks[2].planes_mut().unwrap()[1]
        .try_row_mut(0)
        .unwrap()[0] ^= 1;
    let mut w = Windowed::new(source, WindowedConfig::new(4, 3).unwrap()).unwrap();
    let e = w.next_window().unwrap_err();
    assert!(matches!(e,StreamError::Buffer(e) if *e.error()==BufferError::IncompatibleLayout));
}
#[cfg(feature = "rgb")]
#[test]
fn rgb_vec_prime_slack_and_pixel_buf_exact_capacity_extract_without_copy() {
    for wide in [false, true] {
        if wide {
            let mut v = Vec::with_capacity(13);
            v.extend_from_slice(&[rgb::Rgb::new(1u16, 2, 3); 5]);
            let ptr = v.as_ptr();
            let slab = Slab::adopt_vec(v, 2).unwrap();
            let v = slab.into_vec_zero_copy::<rgb::Rgb<u16>>().unwrap();
            assert_eq!(v.as_ptr(), ptr);
            assert_eq!(v.capacity(), 13);
        } else {
            let mut v = Vec::with_capacity(13);
            v.extend_from_slice(&[rgb::Rgb::new(1u8, 2, 3); 5]);
            let ptr = v.as_ptr();
            let slab = Slab::adopt_vec(v, 1).unwrap();
            let v = slab.into_vec_zero_copy::<rgb::Rgb<u8>>().unwrap();
            assert_eq!(v.as_ptr(), ptr);
            assert_eq!(v.capacity(), 13);
        }
    }
    let b = PixelBuf::new(2, 1, PixelFormat::RGB8_SRGB).unwrap();
    let ptr = b.row(0).as_ptr();
    let v = b.into_vec_zero_copy::<rgb::Rgb<u8>>().unwrap();
    assert_eq!(v.as_ptr().cast::<u8>(), ptr);
    assert_eq!(v, [rgb::Rgb::new(0u8, 0, 0); 2]);
    let mut bytes = Vec::with_capacity(10);
    bytes.extend_from_slice(&[1u8, 2, 3, 4, 5, 6]);
    let ptr = bytes.as_ptr();
    let b = PixelBuf::from_bytes(bytes, 2, 1, PixelFormat::RGB8_SRGB).unwrap();
    let b = b.into_vec_zero_copy::<rgb::Rgb<u8>>().unwrap_err();
    assert_eq!(b.row(0).as_ptr(), ptr);
    assert_eq!(b.storage().byte_capacity(), 10);
    let v = b.into_vec::<rgb::Rgb<u8>>().unwrap();
    assert!(v.capacity() >= 2);
    assert_eq!(v, [rgb::Rgb::new(1u8, 2, 3), rgb::Rgb::new(4, 5, 6)]);
}
fn raw_group(w: u32, h: u32) -> RasterBuf {
    zenpixels::Raster::<_, zenpixels::Interleaved<_, zenpixels::RawSignal>>::from_raw_grid(
        zenpixels::GridBuf::new_zeroed(w, h, SampleLayout::GRAY16).unwrap(),
    )
    .into()
}
#[test]
fn gain_maps_planar_rgb_and_raw_groups_keep_semantics_and_lockstep_orientation() {
    for channels in [1, 3, 4] {
        let base = fixture(SampleType::U8, if channels == 4 { 2 } else { 0 });
        let map = if channels == 4 {
            fixture(SampleType::U8, 2)
        } else {
            PixelBuf::new(
                11,
                19,
                PixelFormat::new(
                    SampleLayout::new(
                        SampleType::U8,
                        if channels == 1 {
                            ChannelOrder::Gray
                        } else {
                            ChannelOrder::Rgb
                        },
                    ),
                    ColorSpace::Untagged {
                        total_channels: channels,
                        alpha: AlphaMode::None,
                    },
                )
                .unwrap(),
            )
            .unwrap()
            .into()
        };
        let mut image = ImageBuf::with_gain_map(
            base,
            map,
            zenpixels::GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            None,
        )
        .unwrap();
        image
            .add_group(
                GroupRole::Depth {
                    kind: DepthKind::Linear,
                },
                GridRegistration::CoSited,
                raw_group(11, 19),
            )
            .unwrap();
        image
            .add_group(
                GroupRole::SpotColor {
                    linear_rgba: [0.25, 0.5, 0.75, 1.0],
                    applied: false,
                },
                GridRegistration::CoSited,
                raw_group(11, 19),
            )
            .unwrap();
        image
            .add_group(
                GroupRole::Data { id: 17, name: None },
                GridRegistration::CoSited,
                raw_group(11, 19),
            )
            .unwrap();
        assert_eq!(image.groups().len(), 4);
        assert!(image.groups()[3].raster().color().is_none());
        let image = image.with_orientation(zenpixels::Orientation::Rotate90);
        assert!(
            image
                .groups()
                .iter()
                .all(|g| g.raster().orientation() == image.orientation())
        );
        let view = image.as_view().unwrap();
        let crop = view.crop(PixelRect::new(1, 1, 9, 17)).unwrap();
        assert_eq!(crop.groups()[0].raster().size(), (9, 17));
        assert!(core::ptr::eq(
            crop.primary()
                .interleaved()
                .map(|g| g.row(0).as_ptr())
                .unwrap_or_else(|| crop.primary().planes().unwrap()[0].row(0).as_ptr()),
            view.primary()
                .interleaved()
                .map(|g| g.row(1)[3..].as_ptr())
                .unwrap_or_else(|| view.primary().planes().unwrap()[0].row(1)[1..].as_ptr())
        ));
    }
}
fn bilinear(window: &RasterView<'_>, frame: &RasterView<'_>, start: u32, height: u32) -> Vec<u64> {
    let f = frame.planes().unwrap()[1];
    let p = window.planes().unwrap()[1];
    let o = frame.crop_origin();
    let wo = window.crop_origin();
    let mut out = Vec::new();
    for y in start..start + height {
        for x in 0..frame.width() {
            let ax = o.0 + x;
            let ay = o.1 + y;
            let fx = 2 * ax as i64 - 1;
            let fy = 2 * ay as i64 - 1;
            let x0 = fx.div_euclid(4);
            let y0 = fy.div_euclid(4);
            let tx = fx.rem_euclid(4) as u64;
            let ty = fy.rem_euclid(4) as u64;
            let get = |xx: i64, yy: i64| {
                let cx = xx.clamp((o.0 / 2) as i64, (o.0 / 2 + f.width() - 1) as i64) as u32;
                let cy = yy.clamp((o.1 / 2) as i64, (o.1 / 2 + f.height() - 1) as i64) as u32;
                u64::from(p.row(cy - wo.1 / 2)[(cx - wo.0 / 2) as usize])
            };
            let a = get(x0, y0) * (4 - tx) + get(x0 + 1, y0) * tx;
            let b = get(x0, y0 + 1) * (4 - tx) + get(x0 + 1, y0 + 1) * tx;
            out.push((a * (4 - ty) + b * ty + 8) / 16);
        }
    }
    out
}
#[test]
fn centered_420_bilinear_upsampling_has_no_lazy_chunk_seams() {
    let frame = fixture(SampleType::U8, 2);
    let view = frame.crop(PixelRect::new(1, 1, 9, 17)).unwrap();
    let expected = bilinear(&view, &view, 0, view.height());
    let nearest: Vec<_> = (0..view.height())
        .flat_map(|y| {
            let v = &view;
            (0..v.width()).map(move |x| {
                u64::from(v.planes().unwrap()[1].row(y.div_ceil(2))[x.div_ceil(2) as usize])
            })
        })
        .collect();
    assert_ne!(expected, nearest);
    for chunk in [1, 3, 11, 256] {
        let mut w = Windowed::new(
            Chunks::new(view.to_owned().unwrap(), chunk),
            WindowedConfig::new(4, 3).unwrap(),
        )
        .unwrap();
        let mut actual = Vec::new();
        while let Some(w) = w.next_window().unwrap() {
            actual.extend(bilinear(
                &w.window.as_view(),
                &view,
                w.core_start_y,
                w.core.height,
            ));
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn compact_owned_carriers() {
    assert!(core::mem::size_of::<RasterBuf>() <= 160);
    assert!(core::mem::size_of::<ImageBuf>() <= 184);
    assert_eq!(core::mem::size_of::<zenpixels::NoGroups>(), 0);
}

#[test]
fn typed_raster_dials_static_color_and_native_code_plane() {
    struct Srgb;
    impl zenpixels::StaticColorTag for Srgb {
        const COLOR: ColorSpace = ColorSpace::SRGB;
    }
    assert_eq!(core::mem::size_of::<zenpixels::StaticColor<Srgb>>(), 0);
    let grid = zenpixels::GridBuf::new_zeroed(2, 3, SampleLayout::RGB8).unwrap();
    let raster=zenpixels::Raster::<_,zenpixels::Interleaved<_,zenpixels::StaticColor<Srgb>>>::from_static_grid(grid).unwrap();
    assert_eq!(raster.size(), (2, 3));
    let typed = PixelBuf::new(2, 3, PixelFormat::RGB16_SRGB)
        .unwrap()
        .try_typed::<[u16; 3]>()
        .unwrap();
    assert_eq!(typed.row(1), &[[0u16; 3]; 2]);
    assert_eq!(typed.as_view().row(2), &[[0u16; 3]; 2]);
    let layout = SampleLayout::GRAY16
        .try_with_packing(zenpixels::BitPacking::P010)
        .unwrap();
    let mut bytes = Vec::from(bytemuck::cast_slice::<u16, u8>(&[64, 128, 192, 256]));
    bytes.push(0xCC);
    let mut grid = zenpixels::GridBuf::from_slab(Slab::W1(bytes), 0, 2, 2, 4, layout).unwrap();
    assert_eq!(grid.code_plane(0).unwrap().code(1, 1), Some(4));
    grid.code_plane_mut(0).unwrap().set_code(0, 1, 9).unwrap();
    assert_eq!(grid.row_raw_words::<u16>(1).unwrap(), &[9 * 64, 256]);
}

#[test]
fn raw_runtime_owner_borrows_without_color_or_pixel_copy() {
    let layout = zenpixels::SampleLayout::new(
        zenpixels::SampleType::F32,
        zenpixels::ChannelOrder::Generic(1),
    );
    let grid = zenpixels::Grid::from_vec(
        vec![f32::from_bits(0x7fc00042), -3.0, 2.0, 4.0],
        2,
        2,
        layout,
    )
    .unwrap();
    let raw = zenpixels::Raster::from_raw_grid(grid);
    let borrowed: zenpixels::RasterView<'_> = raw.as_view().into();
    assert!(borrowed.color().is_none());
    assert!(borrowed.format().is_none());
    assert!(core::ptr::eq(
        borrowed.interleaved().unwrap().row_bytes_slice(0).as_ptr(),
        raw.grid().row_bytes_slice(0).as_ptr()
    ));
    assert_eq!(
        borrowed.interleaved().unwrap().row_bytes_slice(0),
        raw.grid().row_bytes_slice(0)
    );
}
