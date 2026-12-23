use alloc::borrow::Cow;
extern crate alloc;

#[cfg(feature = "imgref-1")]
use imgref_1 as imgref;
#[cfg(feature = "rgb-08")]
use rgb_08 as rgb;
use zenpixels::{
    AlphaMode, At, BandSizing, BitPacking, BufferError, ChannelOrder, ChromaSiting, ColorSpace,
    DepthKind, F16Sample, FrameInfo, GainMapMetadata, GridRegistration, GroupRole, ImageBuf,
    ImageSignal, ImageSignalView, IntoStripSource, Orientation, PixelBuf, PixelFormat, PixelRect,
    PixelStorage, PixelView, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole, PlaneView, PlaneViewMut,
    RewindStripSource, RowAlign, SampleLayout, SampleStride, SampleType, SignalInfo, StreamError,
    Strip, StripEntry, StripSource, TypedGridView, Windowed, WindowedConfig, WindowedStrip,
};
#[cfg(feature = "imgref-1")]
use zenpixels::{TypedGridBuf, TypedGridViewMut};

fn roundtrip<T: bytemuck::Pod + Send + Sync + core::fmt::Debug + PartialEq + 'static>(
    values: [T; 5],
) {
    let mut v = Vec::with_capacity(13);
    v.extend_from_slice(&values);
    let ptr = v.as_ptr();
    let cap = v.capacity();
    let storage = PixelStorage::adopt_vec(v, core::mem::align_of::<T>()).unwrap();
    let v = storage.into_vec_zero_copy::<T>().unwrap();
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
    let storage = PixelStorage::adopt_vec(v, 1).unwrap();
    let storage = storage.into_vec_zero_copy::<[u8; 3]>().unwrap_err();
    let v = storage.into_vec_zero_copy::<u8>().unwrap();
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
    let storage = PixelStorage::adopt_vec(v, 16).unwrap();
    let v = storage.into_vec_zero_copy::<Wide>().unwrap();
    assert_eq!(v.as_ptr(), ptr);
    assert_eq!(v.capacity(), 13);
    assert_eq!(v, [Wide([1, 2, 3, 4]); 5]);
}

#[test]
fn typed_grid_has_exact_size_and_borrowed_row_lifetime() {
    const _: () = assert!(
        core::mem::size_of::<TypedGridView<'_, [f32; 4]>>()
            == 3 * core::mem::size_of::<usize>() + 2 * core::mem::size_of::<u32>()
    );
    fn copy<T: Copy>(v: T) -> (T, T) {
        (v, v)
    }
    let pixels = [[1.0f32, 2.0, 3.0, 4.0]; 6];
    let g = TypedGridView::<[f32; 4]>::from_slice(&pixels, 3, 2).unwrap();
    let (a, b) = copy(g);
    let row: &[[f32; 4]] = a.row(1);
    assert_eq!(row, &pixels[3..]);
    assert!(core::ptr::eq(row.as_ptr(), pixels[3..].as_ptr()));
    assert_eq!(b.size(), (3, 2));
}

#[test]
fn p010_rejects_full_typed_access_and_allows_raw_code_plane() {
    let words = [64u16, 128, 192, 256];
    let layout = SampleLayout::GRAY16
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let fmt = PixelFormat::new(layout, ColorSpace::GRAY_SRGB).unwrap();
    let pv = PixelView::new(bytemuck::cast_slice(&words), 2, 2, 4, fmt).unwrap();
    assert_eq!(
        *pv.try_typed_grid::<u16>().unwrap_err().error(),
        BufferError::IncompatibleLayout
    );
    assert_eq!(
        *pv.row_as::<u16>(0).unwrap_err().error(),
        BufferError::IncompatibleLayout
    );
    let raw: &[u16] = pv.row_transmute::<u16>(1).unwrap();
    assert_eq!(raw, &[192, 256]);

    let full = PixelView::from_bytes(bytemuck::cast_slice(&words), 2, 2, PixelFormat::GRAY16_SRGB)
        .unwrap();
    assert_eq!(full.row_as::<u16>(0).unwrap(), &[64, 128]);
}

#[test]
fn banded_plane_seams_and_owned_crops_preserve_samples() {
    let values: Vec<u16> = (0..63).collect();
    let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let mut bands = PlaneBuf::new_banded(7, 9, fmt, BandSizing::RowsPerBand(3)).unwrap();
    for (y, row) in bands.rows_mut().enumerate() {
        row.copy_from_slice(bytemuck::cast_slice(&values[y * 7..(y + 1) * 7]));
    }
    let crop = bands.crop_view(PixelRect::new(1, 2, 5, 6)).unwrap();
    for y in 0..6 {
        assert_eq!(
            crop.row_as::<u16>(y).unwrap(),
            &values[((y + 2) * 7 + 1) as usize..((y + 2) * 7 + 6) as usize]
        );
    }
    assert_eq!(
        crop.bands().map(|b| b.height()).collect::<Vec<_>>(),
        [1, 3, 2]
    );
    let owned = PlaneBuf::from_samples(values, 7, 9, fmt)
        .unwrap()
        .into_crop(PixelRect::new(1, 2, 5, 6))
        .unwrap();
    for y in 0..6u32 {
        assert_eq!(
            owned.as_view().row_as::<u16>(y).unwrap(),
            crop.row_as::<u16>(y).unwrap()
        );
    }
}

fn fixture(sample: SampleType, planar: u8) -> ImageSignal {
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
        let mut b = PlanarBuf::new_zeroed(w, h, &formats, RowAlign::Tight)
            .unwrap()
            .with_chroma_siting(ChromaSiting::Center);
        let mut vm = b.as_view_mut();
        for (i, p) in vm.planes_mut().iter_mut().enumerate() {
            for y in 0..p.height() {
                for (x, px) in p
                    .row_mut(y)
                    .chunks_exact_mut(sample.byte_size())
                    .enumerate()
                {
                    let v = ((x as u32 * 17 + y * 31 + i as u32 * 47) % 251) as u16;
                    match sample {
                        SampleType::U8 => px[0] = v as u8,
                        SampleType::U16 => px.copy_from_slice(&v.to_ne_bytes()),
                        SampleType::F32 => px.copy_from_slice(&(v as f32).to_ne_bytes()),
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

fn clone_signal(view: &ImageSignalView<'_>) -> ImageSignal {
    match view {
        ImageSignalView::Packed(p) => ImageSignal::Packed(p.to_tight_buf().unwrap()),
        ImageSignalView::Planar(p) => {
            let planes: Vec<PlaneBuf> = p
                .planes()
                .iter()
                .map(|pl| pl.to_tight_buf().unwrap())
                .collect();
            let mut pb = PlanarBuf::new_with_crop_origin(
                p.width(),
                p.height(),
                p.crop_origin(),
                p.chroma_siting(),
                planes,
            )
            .unwrap()
            .with_orientation(p.orientation())
            .with_hdr(p.hdr());
            if let Some(c) = p.color() {
                pb = pb.with_color(c.clone());
            }
            if let Some(m) = p.matrix_coefficients() {
                pb = pb.with_matrix_coefficients(m);
            }
            ImageSignal::Planar(pb)
        }
    }
}

fn strip_to_signal(strip: Strip<'_>) -> ImageSignal {
    match strip {
        Strip::Packed(b) => ImageSignal::Packed(b.into_pixel_view().to_tight_buf().unwrap()),
        Strip::Planar(p) => clone_signal(&ImageSignalView::Planar(p)),
    }
}

fn signal_sub_rows<'a>(view: &ImageSignalView<'a>, start: u32, h: u32) -> ImageSignalView<'a> {
    view.crop(PixelRect::new(0, start, view.width(), h))
        .unwrap()
}

fn stencil(
    window: &ImageSignalView<'_>,
    frame: &ImageSignalView<'_>,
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
                    match window {
                        ImageSignalView::Packed(g) => {
                            let l = g.format().layout();
                            for c in 0..l.order().channels() {
                                sum += value(
                                    l.sample(),
                                    g.row(yy - window_y),
                                    xx as usize * l.order().channels() + c,
                                );
                            }
                        }
                        ImageSignalView::Planar(pw) => {
                            let o = frame.as_planar().unwrap().crop_origin();
                            let wo = pw.crop_origin();
                            for g in pw.planes() {
                                let (sx, sy) = g.format().subsampling_divisors();
                                let px = (o.0 + xx) / u32::from(sx) - wo.0 / u32::from(sx);
                                let py = (o.1 + yy) / u32::from(sy) - wo.1 / u32::from(sy);
                                sum += value(g.format().sample(), g.row(py), px as usize);
                            }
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
    mut next: impl FnMut() -> Option<(ImageSignal, u32, u32, u32, u32)>,
    frame: &ImageSignalView<'_>,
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
        let reference = signal_sub_rows(frame, start, end - start);
        match (&actual, &reference) {
            (ImageSignalView::Packed(g), ImageSignalView::Packed(e)) => {
                assert_eq!(g.format().layout(), e.format().layout());
                for y in 0..g.height() {
                    assert_eq!(g.row(y), e.row(y));
                }
            }
            (ImageSignalView::Planar(ap), ImageSignalView::Planar(ep)) => {
                let planes = ap.planes();
                let exp = ep.planes();
                assert_eq!(planes.len(), exp.len());
                assert_eq!(ap.crop_origin(), ep.crop_origin());
                for (g, e) in planes.iter().zip(exp) {
                    assert_eq!(g.size(), e.size());
                    assert_eq!(g.format(), e.format());
                    for y in 0..g.height() {
                        assert_eq!(g.row(y), e.row(y));
                    }
                }
            }
            _ => panic!("signal kind mismatch"),
        }
        output.extend(stencil(&actual, frame, start, core_y, core_h, r));
        next_core += core_h;
    }
    assert_eq!(next_core, frame.height());
    assert_eq!(output, expected);
}

fn owned_window(w: WindowedStrip<'_>) -> (ImageSignal, u32, u32, u32, u32) {
    (
        strip_to_signal(w.window),
        w.window_start_y,
        w.core_start_y,
        w.core.height,
        w.core.y,
    )
}

struct Chunks {
    frame: ImageSignal,
    chunks: Vec<ImageSignal>,
    next: usize,
    truncate: bool,
    excess: bool,
    error: bool,
}
impl Chunks {
    fn new(frame: ImageSignal, chunk: u32) -> Self {
        let mut chunks = Vec::new();
        let mut y = 0;
        let fv = frame.as_view();
        while y < frame.height() {
            let h = chunk.min(frame.height() - y);
            chunks.push(clone_signal(&signal_sub_rows(&fv, y, h)));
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
    fn info(&self) -> FrameInfo<'_> {
        match &self.frame {
            ImageSignal::Packed(p) => FrameInfo::new(
                p.width(),
                p.height(),
                SignalInfo::Packed(Cow::Borrowed(p.format())),
            )
            .with_orientation(p.orientation())
            .with_claims(p.attached_claims())
            .with_hdr(p.hdr())
            .with_origin(Some(Cow::Borrowed(p.origin()))),
            ImageSignal::Planar(p) => FrameInfo::new(
                p.width(),
                p.height(),
                SignalInfo::Planar(
                    zenpixels::PlanarInfo::new(Cow::Owned(
                        p.planes().iter().map(|pl| pl.format()).collect(),
                    ))
                    .with_crop_origin(p.crop_origin())
                    .with_chroma_siting(p.chroma_siting())
                    .with_color(p.color().map(Cow::Borrowed))
                    .with_matrix_coefficients(p.matrix_coefficients())
                    .with_range_override(p.effective_range())
                    .with_alpha_override(p.effective_alpha()),
                ),
            )
            .with_orientation(p.orientation())
            .with_claims(p.attached_claims())
            .with_hdr(p.hdr())
            .with_origin(p.origin().map(Cow::Borrowed)),
        }
    }
    fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
        let limit = self.chunks.len() - usize::from(self.truncate);
        if self.next >= limit {
            if self.error {
                return Err("EOF source failure");
            }
            if self.excess {
                self.excess = false;
                let strip = match self.chunks[0].as_view() {
                    ImageSignalView::Packed(p) => Strip::Packed(p.bands().next().unwrap()),
                    ImageSignalView::Planar(p) => Strip::Planar(p),
                };
                return Ok(Some(StripEntry {
                    start_y: self.frame.height(),
                    strip,
                }));
            }
            return Ok(None);
        }
        let i = self.next;
        self.next += 1;
        let y = self.chunks[..i].iter().map(ImageSignal::height).sum();
        let strip = match self.chunks[i].as_view() {
            ImageSignalView::Packed(p) => Strip::Packed(p.bands().next().unwrap()),
            ImageSignalView::Planar(p) => Strip::Planar(p),
        };
        Ok(Some(StripEntry { start_y: y, strip }))
    }
}

#[test]
fn universal_stencil_contiguous_banded_cropped_and_lazy_bit_exact() {
    for sample in [SampleType::U8, SampleType::U16, SampleType::F32] {
        for planar in 0..=2 {
            let frame = fixture(sample, planar);
            for crop in [false, true] {
                let view = if crop {
                    frame.as_view().crop(PixelRect::new(1, 1, 9, 17)).unwrap()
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
                        let banded: ImageSignal = match &frame {
                            ImageSignal::Packed(src) => {
                                let mut pb = PixelBuf::new_banded(
                                    src.width(),
                                    src.height(),
                                    src.format().clone(),
                                    BandSizing::RowsPerBand(rows),
                                )
                                .unwrap();
                                for (d, s) in pb.rows_mut().zip(src.rows()) {
                                    d.copy_from_slice(s);
                                }
                                pb.into()
                            }
                            ImageSignal::Planar(src) => {
                                let formats: Vec<_> =
                                    src.planes().iter().map(|p| p.format()).collect();
                                let mut pb = PlanarBuf::new_banded(
                                    src.width(),
                                    src.height(),
                                    &formats,
                                    BandSizing::RowsPerBand(rows),
                                )
                                .unwrap()
                                .with_chroma_siting(ChromaSiting::Center);
                                let mut vm = pb.as_view_mut();
                                for (dst, src_p) in vm.planes_mut().iter_mut().zip(src.planes()) {
                                    for (d, s) in dst.rows_mut().zip(src_p.rows()) {
                                        d.copy_from_slice(s);
                                    }
                                }
                                pb.into()
                            }
                        };
                        let bview = if crop {
                            banded.as_view().crop(PixelRect::new(1, 1, 9, 17)).unwrap()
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
                        let source = Chunks::new(clone_signal(&view), chunk);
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
    let p = v.as_planar().unwrap().planes();
    let c = v.crop(PixelRect::new(1, 1, 9, 17)).unwrap();
    assert!(core::ptr::eq(
        c.as_planar().unwrap().planes()[0].row(0).as_ptr(),
        p[0].row(1)[2..].as_ptr()
    ));
    let mut windows = v.windows(WindowedConfig::new(4, 3).unwrap()).unwrap();
    let w = windows.next_window().unwrap().unwrap();
    let wv = w.window.as_planar().unwrap();
    assert!(core::ptr::eq(
        wv.planes()[0].row(0).as_ptr(),
        p[0].row(0).as_ptr()
    ));
}

#[test]
fn banded_planar_odd_crop_is_zero_copy_and_preserves_phase() {
    let full = fixture(SampleType::U8, 2);
    let formats: Vec<_> = full
        .as_planar()
        .unwrap()
        .planes()
        .iter()
        .map(|p| p.format())
        .collect();
    let banded = PlanarBuf::new_banded(11, 19, &formats, BandSizing::RowsPerBand(6)).unwrap();
    let crop = banded.crop_view(PixelRect::new(1, 1, 9, 17)).unwrap();
    assert_eq!(crop.crop_origin(), (1, 1));
    assert!(core::ptr::eq(
        crop.planes()[0].row(0).as_ptr(),
        banded.planes()[0].row(1)[1..].as_ptr()
    ));
}

#[test]
fn lazy_rejects_contradictory_shared_420_boundary_row() {
    let frame = fixture(SampleType::U8, 2);
    let odd = clone_signal(&frame.as_view().crop(PixelRect::new(1, 1, 9, 17)).unwrap());
    let mut source = Chunks::new(odd, 1);
    if let ImageSignal::Planar(ref mut p) = source.chunks[2] {
        p.as_view_mut().planes_mut()[1].row_mut(0)[0] ^= 1;
    }
    let mut w = Windowed::new(source, WindowedConfig::new(4, 3).unwrap()).unwrap();
    let e = w.next_window().unwrap_err();
    assert!(matches!(e, StreamError::Buffer(e) if *e.error() == BufferError::IncompatibleLayout));
}

#[cfg(feature = "rgb-08")]
#[test]
fn rgb_vec_prime_slack_and_pixel_buf_exact_capacity_extract_without_copy() {
    for wide in [false, true] {
        if wide {
            let mut v = Vec::with_capacity(13);
            v.extend_from_slice(&[rgb::Rgb::new(1u16, 2, 3); 5]);
            let ptr = v.as_ptr();
            let s = PixelStorage::adopt_vec(v, 2).unwrap();
            let v = s.into_vec_zero_copy::<rgb::Rgb<u16>>().unwrap();
            assert_eq!(v.as_ptr(), ptr);
            assert_eq!(v.capacity(), 13);
        } else {
            let mut v = Vec::with_capacity(13);
            v.extend_from_slice(&[rgb::Rgb::new(1u8, 2, 3); 5]);
            let ptr = v.as_ptr();
            let s = PixelStorage::adopt_vec(v, 1).unwrap();
            let v = s.into_vec_zero_copy::<rgb::Rgb<u8>>().unwrap();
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
    assert_eq!(b.storage().unwrap().byte_capacity(), 10);
    let v = b.into_vec::<rgb::Rgb<u8>>().unwrap();
    assert!(v.capacity() >= 2);
    assert_eq!(v, [rgb::Rgb::new(1u8, 2, 3), rgb::Rgb::new(4, 5, 6)]);
}

fn raw_group(w: u32, h: u32) -> ImageSignal {
    PixelBuf::new(
        w,
        h,
        PixelFormat::new(
            SampleLayout::GRAY16,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .unwrap(),
    )
    .unwrap()
    .into()
}

#[test]
fn gain_maps_planar_rgb_and_raw_groups_keep_semantics_and_lockstep_orientation() {
    for channels in [1, 3, 4] {
        let base = fixture(SampleType::U8, if channels == 4 { 2 } else { 0 });
        let map: ImageSignal = if channels == 4 {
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
                    ColorSpace::untagged(channels, AlphaMode::None),
                )
                .unwrap(),
            )
            .unwrap()
            .into()
        };
        let mut image = ImageBuf::with_gain_map(
            base,
            map,
            GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(),
            None,
        )
        .unwrap();
        image
            .add_group(
                GroupRole::depth(DepthKind::Linear),
                GridRegistration::CoSited,
                raw_group(11, 19),
            )
            .unwrap();
        image
            .add_group(
                GroupRole::spot_color(
                    0,
                    zenpixels::SpotColor::codec_rgb(
                        [0.25, 0.5, 0.75],
                        1.0,
                        zenpixels::ColorContribution::Separate,
                    )
                    .unwrap(),
                    None,
                ),
                GridRegistration::CoSited,
                raw_group(11, 19),
            )
            .unwrap();
        image
            .add_group(
                GroupRole::data(17, None),
                GridRegistration::CoSited,
                raw_group(11, 19),
            )
            .unwrap();
        assert_eq!(image.groups().len(), 4);
        let image = image.with_orientation(Orientation::Rotate90);
        assert!(
            image
                .groups()
                .iter()
                .all(|g| g.signal().orientation() == image.orientation())
        );
        let view = image.as_view();
        let crop = view.crop(PixelRect::new(1, 1, 9, 17)).unwrap();
        assert_eq!(crop.group(0).unwrap().signal().size(), (9, 17));
        assert!(core::ptr::eq(
            crop.primary()
                .as_packed()
                .map(|g| g.row(0).as_ptr())
                .unwrap_or_else(|| crop.primary().as_planar().unwrap().planes()[0]
                    .row(0)
                    .as_ptr()),
            view.primary()
                .as_packed()
                .map(|g| g.row(1)[3..].as_ptr())
                .unwrap_or_else(
                    || view.primary().as_planar().unwrap().planes()[0].row(1)[1..].as_ptr()
                )
        ));
    }
}

fn bilinear(
    window: &ImageSignalView<'_>,
    frame: &ImageSignalView<'_>,
    start: u32,
    height: u32,
) -> Vec<u64> {
    let fp = frame.as_planar().unwrap();
    let wp = window.as_planar().unwrap();
    let f = fp.planes()[1];
    let p = wp.planes()[1];
    let o = fp.crop_origin();
    let wo = wp.crop_origin();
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
    let view = frame.as_view().crop(PixelRect::new(1, 1, 9, 17)).unwrap();
    let expected = bilinear(&view, &view, 0, view.height());
    let nearest: Vec<_> = (0..view.height())
        .flat_map(|y| {
            let v = view.as_planar().unwrap();
            (0..v.width())
                .map(move |x| u64::from(v.planes()[1].row(y.div_ceil(2))[x.div_ceil(2) as usize]))
        })
        .collect();
    assert_ne!(expected, nearest);
    for chunk in [1, 3, 11, 256] {
        let mut w = Windowed::new(
            Chunks::new(clone_signal(&view), chunk),
            WindowedConfig::new(4, 3).unwrap(),
        )
        .unwrap();
        let mut actual = Vec::new();
        while let Some(w) = w.next_window().unwrap() {
            let sig = ImageSignalView::Planar(w.window.into_planar_view().unwrap());
            actual.extend(bilinear(&sig, &view, w.core_start_y, w.core.height));
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn cold_plane_samples_accept_strided_p010_words_and_refuse_mismatches() {
    let fmt = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
        .try_with_packing(BitPacking::P010)
        .unwrap();
    let mut words = [64u16, 128, 192, 256, 999, 999, 320, 384, 448, 512];
    let p = PlaneView::from_samples_strided(&words, 2, 2, SampleStride::new(6), fmt).unwrap();
    assert_eq!(p.as_strided().unwrap().1, 12);
    assert_eq!(p.row_as::<u16>(1).unwrap(), &[320, 384, 448, 512]);
    assert_eq!(p.as_strided().unwrap().0.as_ptr(), words.as_ptr().cast());
    assert!(PlaneView::from_samples_strided(&[0u8; 20], 2, 2, SampleStride::new(6), fmt).is_err());
    assert!(
        PlaneView::from_samples_strided(&words, 2, 2, SampleStride::new(usize::MAX), fmt).is_err()
    );
    assert!(
        PlaneViewMut::from_samples_strided(&mut words, 2, 2, SampleStride::new(6), fmt).is_ok()
    );
    let mut p =
        PlaneViewMut::from_samples_strided(&mut words, 2, 2, SampleStride::new(6), fmt).unwrap();
    p.row_as_mut::<u16>(1).unwrap()[2] = 576;
    assert_eq!(words[8], 576);
}

#[test]
fn cold_typed_grid_fast_path_and_banded_refusal() {
    fn kernel(g: TypedGridView<'_, [f32; 4]>) -> f32 {
        g.row(1)[0][0]
    }
    let mut image = PixelBuf::from_typed(
        vec![[0.25f32, 0.5, 0.75, 1.0]; 8],
        4,
        2,
        PixelFormat::RGBAF32_LINEAR,
    )
    .unwrap();
    let view = image.as_view();
    assert_eq!(kernel(view.try_typed_grid().unwrap()), 0.25);
    assert_eq!(
        view.try_typed_grid::<[f32; 4]>()
            .unwrap()
            .row(0)
            .as_ptr()
            .cast::<u8>(),
        image.row(0).as_ptr()
    );
    assert!(view.try_typed_grid::<[u16; 4]>().is_err());
    image
        .as_view_mut()
        .try_typed_grid_mut::<[f32; 4]>()
        .unwrap()
        .row_mut(1)[0][0] = 0.875;
    assert_eq!(kernel(image.as_view().try_typed_grid().unwrap()), 0.875);

    let mut bands = PixelBuf::new_banded(
        4,
        2,
        PixelFormat::RGBAF32_LINEAR,
        BandSizing::RowsPerBand(1),
    )
    .unwrap();
    for (d, s) in bands.rows_mut().zip(image.rows()) {
        d.copy_from_slice(s);
    }
    assert!(bands.as_view().try_typed_grid::<[f32; 4]>().is_err());
    let mut strips = bands.strips(1).unwrap();
    let row = strips.next_strip().unwrap().unwrap();
    assert_eq!(
        row.strip
            .as_packed()
            .unwrap()
            .try_typed_grid::<[f32; 4]>()
            .unwrap()
            .row(0)[0][0],
        0.25
    );
}

#[cfg(feature = "imgref-1")]
#[test]
fn cold_grid_imgref_roundtrip_preserves_stride_capacity_and_mutability() {
    let mut values = Vec::with_capacity(13);
    values.extend_from_slice(&[[1u16, 2, 3]; 11]);
    let ptr = values.as_ptr();
    let img = imgref::ImgVec::new_stride(values, 2, 3, 4);
    let view = TypedGridView::from_imgref(img.as_ref()).unwrap();
    let via_try_from = TypedGridView::try_from(img.as_ref()).unwrap();
    assert_eq!(via_try_from.row(2), view.row(2));
    assert_eq!(view.row(2), &[[1, 2, 3]; 2]);
    let back_img = view.try_as_imgref().unwrap();
    assert_eq!(back_img.stride(), 4);
    assert_eq!(back_img.buf().as_ptr(), ptr);

    let one_row = [[0u16; 3]; 2];
    let one =
        TypedGridView::from_imgref(imgref::ImgRef::new_stride(&one_row[..], 2, 1, 4)).unwrap();
    assert_eq!(one.try_as_imgref().unwrap().stride(), 4);

    // Byte-strided TypedGridView with stride=7 (not divisible by 3): valid for 3-channel RGB!
    let bytes = [0u8; 13];
    let g = TypedGridView::<[u8; 3]>::from_bytes_strided(&bytes, 2, 2, 7).unwrap();
    assert!(g.try_as_imgref().is_none()); // imgref requires stride_bytes % 3 == 0!
    assert_eq!(g.row(0).len(), 2);

    let aligned = TypedGridBuf::<[u8; 3]>::new_aligned(2, 2, RowAlign::PixelCache64).unwrap();
    assert_eq!(aligned.as_view().try_as_imgref().unwrap().stride(), 64);

    let mut data = [[0u8; 3]; 7];
    let mut grid =
        TypedGridViewMut::from_imgref_mut(imgref::ImgRefMut::new_stride(&mut data[..], 2, 2, 4))
            .unwrap();
    grid.try_as_imgref_mut().unwrap().buf_mut()[4] = [5, 6, 7];
    assert_eq!(data[4], [5, 6, 7]);
}

#[test]
fn cold_resident_carriers_have_uniform_strip_and_rewind_factories() {
    fn replay<T: IntoStripSource>(source: T)
    where
        T::Source: RewindStripSource<Error = At<BufferError>>,
    {
        let mut cursor = source.into_strip_source(2).unwrap();
        for _ in 0..2 {
            let first = cursor.next_strip().unwrap().unwrap();
            assert_eq!(first.strip.height(), 2);
            cursor.rewind().unwrap();
        }
    }
    let pixel = PixelBuf::new(4, 4, PixelFormat::RGB8_SRGB).unwrap();
    let planar = PlanarBuf::new_zeroed(
        4,
        4,
        &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
        RowAlign::Tight,
    )
    .unwrap();
    let banded =
        PixelBuf::new_banded(4, 4, PixelFormat::RGB8_SRGB, BandSizing::RowsPerBand(2)).unwrap();
    let banded_planar = PlanarBuf::new_banded(
        4,
        4,
        &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
        BandSizing::RowsPerBand(2),
    )
    .unwrap();
    let signal: ImageSignal = pixel.clone().into();
    let image = ImageBuf::from_primary(pixel.clone());

    assert!(pixel.strips(0).is_err());
    replay(&pixel);
    replay(&planar);
    replay(&banded);
    replay(&banded_planar);
    replay(&signal);
    replay(&image);
    replay(pixel.as_view());
    replay(planar.as_view());
    replay(banded.as_view());
    replay(banded_planar.as_view());
    replay(signal.as_view());
    replay(image.as_view());
}

#[test]
fn audit_windowed_accepts_frame_larger_than_32_bit_allocation_space() {
    const WIDTH: u32 = 1024;
    const HEIGHT: u32 = 1_048_576;
    assert!(u64::from(WIDTH) * u64::from(HEIGHT) * 3 > i32::MAX as u64);
    struct HugeSource {
        row: [u8; 3072],
        next: u32,
        format: PixelFormat,
    }
    impl StripSource for HugeSource {
        type Error = At<BufferError>;
        fn info(&self) -> FrameInfo<'_> {
            FrameInfo::new(
                WIDTH,
                HEIGHT,
                SignalInfo::Packed(Cow::Borrowed(&self.format)),
            )
        }
        fn next_strip(&mut self) -> Result<Option<StripEntry<'_>>, Self::Error> {
            if self.next == HEIGHT {
                return Ok(None);
            }
            let start_y = self.next;
            self.row.fill(start_y as u8);
            self.next += 1;
            let view = PixelView::from_bytes(&self.row, WIDTH, 1, &self.format)?;
            Ok(Some(StripEntry {
                start_y,
                strip: Strip::Packed(view.bands().next().unwrap()),
            }))
        }
    }
    let source = HugeSource {
        row: [0; 3072],
        next: 0,
        format: PixelFormat::RGB8_SRGB,
    };
    let mut windows = Windowed::new(source, WindowedConfig::new(1, 1).unwrap()).unwrap();
    {
        let first = windows.next_window().unwrap().unwrap();
        assert_eq!(first.core.height, 1);
        let view = first.window.into_pixel_view().unwrap();
        assert_eq!(view.size(), (WIDTH, 2));
        assert_eq!(view.row(0), &[0; 3072]);
        assert_eq!(view.row(1), &[1; 3072]);
    }
    let second = windows.next_window().unwrap().unwrap();
    assert_eq!(second.core_start_y, 1);
    let view = second.window.into_pixel_view().unwrap();
    assert_eq!(view.size(), (WIDTH, 3));
    assert_eq!(view.as_strided().unwrap().0.len(), 9216);
    assert_eq!(view.row(2), &[2; 3072]);
}

#[test]
fn scalar_channels_survive_reordering_borrowing_and_crop() {
    use zenpixels::{ChannelKind, ImageView, PlaneGroupView};
    let mut image = ImageBuf::from_primary(PixelBuf::new(3, 1, PixelFormat::RGB8_SRGB).unwrap());
    let depth = ChannelKind::Depth(DepthKind::Unspecified);
    for (index, value) in [(70000, 0x1234_u16), (4, 0xabcd)] {
        let mut samples = raw_group(3, 1);
        samples.as_packed_mut().unwrap().row_mut(0)[2..4].copy_from_slice(&value.to_ne_bytes());
        image
            .add_group(
                GroupRole::channel(index, depth, Some("Z".into())),
                GridRegistration::CoSited,
                samples,
            )
            .unwrap();
    }
    let (primary, mut groups) = image.into_parts();
    groups.reverse();
    let image = ImageBuf::from_parts(primary, groups).unwrap();
    let borrowed: Vec<_> = image.groups().iter().map(|g| g.as_view()).collect();
    let stack = ImageView::with_groups(image.primary().as_view(), &borrowed).unwrap();
    for view in [image.as_view(), stack] {
        let view = view
            .with_orientation(Orientation::Rotate180)
            .crop(PixelRect::new(1, 0, 1, 1))
            .unwrap();
        assert_eq!(view.group_count(), 2);
        for (g, (index, value)) in view.groups_iter().zip([(4, 0xabcd_u16), (70000, 0x1234)]) {
            assert_eq!(
                g.role(),
                &GroupRole::channel(index, depth, Some("Z".into()))
            );
            assert_eq!(g.signal().orientation(), Orientation::Rotate180);
            assert_eq!(g.signal().as_packed().unwrap().row(0), value.to_ne_bytes());
        }
    }
    let same_index = PlaneGroupView::new(
        GroupRole::channel(4, ChannelKind::Thermal, None),
        GridRegistration::CoSited,
        borrowed[0].signal().clone(),
    );
    assert!(
        ImageView::with_groups(
            image.primary().as_view(),
            &[borrowed[0].clone(), same_index]
        )
        .is_err()
    );
}

#[test]
fn channel_identity_is_distinct_from_kind_and_application_data() {
    use zenpixels::{ChannelKind, MatteKind};
    let mut image = ImageBuf::from_primary(PixelBuf::new(3, 1, PixelFormat::RGB8_SRGB).unwrap());
    let grid = GridRegistration::CoSited;
    let spot = ChannelKind::SpotColor(
        zenpixels::SpotColor::codec_rgb(
            [0.2, 0.5, 1.0],
            0.9,
            zenpixels::ColorContribution::Applied,
        )
        .unwrap(),
    );
    let kinds = [
        ChannelKind::Alpha(AlphaMode::Straight),
        ChannelKind::Alpha(AlphaMode::Premultiplied),
        ChannelKind::Matte(MatteKind::Selection),
        ChannelKind::Black { inverted: true },
        ChannelKind::Cfa { channel: 37 },
        ChannelKind::Thermal,
        ChannelKind::Thermal,
        ChannelKind::Unknown,
        spot,
        spot,
    ];
    for (i, kind) in kinds.into_iter().enumerate() {
        image
            .add_group(
                GroupRole::channel(i as u32, kind, None),
                grid,
                raw_group(3, 1),
            )
            .unwrap();
    }
    image
        .add_group(GroupRole::data(0, None), grid, raw_group(3, 1))
        .unwrap();
    image
        .add_group(GroupRole::Thermal, grid, raw_group(3, 1))
        .unwrap();
    assert!(
        image
            .add_group(GroupRole::Thermal, grid, raw_group(3, 1))
            .is_err()
    );
    assert!(
        image
            .add_group(
                GroupRole::channel(0, ChannelKind::Unknown, Some("other".into())),
                grid,
                raw_group(3, 1)
            )
            .is_err()
    );
    assert_eq!(image.group_count(), kinds.len() + 2);
    for (g, expected) in image.groups().iter().zip(kinds) {
        assert!(matches!(g.role(), GroupRole::Channel { kind, .. } if *kind == expected));
    }
}

#[test]
fn scalar_channels_require_unambiguous_numeric_samples_and_registration() {
    use zenpixels::{ChannelKind, ImageView, PlaneGroupView};
    let mut image = ImageBuf::from_primary(PixelBuf::new(5, 3, PixelFormat::RGB8_SRGB).unwrap());
    let grid = GridRegistration::CoSited;
    let thermal = ChannelKind::Thermal;
    // Invalid coordinates now fail before either group constructor can receive them.
    assert!(
        zenpixels::SpotColor::codec_rgb(
            [f32::NAN; 3],
            f32::NAN,
            zenpixels::ColorContribution::Separate
        )
        .is_none()
    );
    for (kind, signal) in [
        (ChannelKind::Alpha(AlphaMode::None), raw_group(5, 3)),
        (ChannelKind::Alpha(AlphaMode::Undefined), raw_group(5, 3)),
        (
            ChannelKind::SpotColor(
                zenpixels::SpotColor::codec_rgb(
                    [0.1, 0.2, 0.3],
                    1.0,
                    zenpixels::ColorContribution::Separate,
                )
                .unwrap(),
            ),
            PixelBuf::new(5, 3, PixelFormat::RGB8_SRGB).unwrap().into(),
        ),
        (
            thermal,
            PixelBuf::new(5, 3, PixelFormat::GRAY8_SRGB).unwrap().into(),
        ),
        (
            thermal,
            PixelBuf::new(5, 3, PixelFormat::RGB8_SRGB).unwrap().into(),
        ),
        (thermal, raw_group(3, 2)),
    ] {
        let role = GroupRole::channel(0, kind, None);
        let group = PlaneGroupView::new(role.clone(), grid, signal.as_view());
        assert!(ImageView::with_groups(image.primary().as_view(), &[group]).is_err());
        assert!(image.add_group(role, grid, signal).is_err());
    }
    assert_eq!(image.group_count(), 0);
    let plane = PlaneFormat::new(PlaneRole::Generic(0), SampleType::F32);
    // Even at 1x1, a subsampled descriptor is not a full-grid channel.
    let reduced = plane.with_subsampling(2, 2);
    assert!(PlanarBuf::new_zeroed(1, 1, &[reduced], RowAlign::Tight).is_err());
    let anchor = PlaneFormat::new(PlaneRole::Generic(1), SampleType::F32);
    let tiny = PlanarBuf::new_zeroed(1, 1, &[anchor, reduced], RowAlign::Tight).unwrap();
    assert!(
        image
            .add_group(
                GroupRole::channel(0, thermal, None),
                GridRegistration::Unregistered,
                tiny
            )
            .is_err()
    );
    let samples = PlanarBuf::new_zeroed(3, 2, &[plane], RowAlign::Cache64).unwrap();
    image
        .add_group(
            GroupRole::channel(0, thermal, None),
            GridRegistration::Unregistered,
            samples,
        )
        .unwrap();
    assert_eq!(image.groups()[0].signal().size(), (3, 2));
    assert!(image.as_view().crop(PixelRect::new(0, 0, 3, 2)).is_err());
}
