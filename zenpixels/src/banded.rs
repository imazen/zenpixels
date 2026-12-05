//! Packed semantic rasters over bounded physical bands.
use crate::ByteStorageMut;
use crate::grid::*;
use crate::pixel_ops::*;
use crate::raster::*;
use crate::{
    AlphaMode, At, BufferError, ColorOrigin, HdrMetadata, Orientation, PixelFormat, PixelRect,
    PixelSink, PixelSource, RowAlign, SampleClaims,
};
use alloc::vec::Vec;
use core::num::NonZeroU32;
#[derive(Clone, Debug)]
pub struct BandViews<'a> {
    buf: &'a BandedBuf,
    range: core::ops::Range<usize>,
}

impl<'a> Iterator for BandViews<'a> {
    type Item = PixelView<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.range.next()?;
        self.buf.band_view(idx)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}

impl DoubleEndedIterator for BandViews<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let idx = self.range.next_back()?;
        self.buf.band_view(idx)
    }
}

impl ExactSizeIterator for BandViews<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.range.len()
    }
}

impl core::iter::FusedIterator for BandViews<'_> {}

/// Disjoint mutable handle to one horizontal band inside [`BandedBuf`], passed to the closure
/// in [`BandedBuf::with_bands_mut`].
///
/// `BandMut` is `Send`, so `&mut [BandMut<'_>]` can be mutated in parallel across worker threads
/// (e.g. via `rayon::par_iter_mut`) with zero locks or atomic metadata contention. Each band
/// starts with its previous [`SampleClaims`] available via [`starting_claims`](Self::starting_claims);
/// call [`commit_claims`](Self::commit_claims) (or [`keep_starting_claims`](Self::keep_starting_claims))
/// to record the band's post-mutation claims. Any band that is not explicitly committed (or that
/// panics mid-mutation) remains conservatively at [`SampleClaims::NONE`].
#[derive(Debug)]
pub struct BandMut<'a> {
    index: usize,
    start_y: u32,
    view: PixelViewMut<'a>,
    starting_claims: SampleClaims,
    claims_slot: &'a mut SampleClaims,
}

impl<'a> BandMut<'a> {
    /// Zero-based index of this band inside the parent [`BandedBuf`].
    #[inline]
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Global starting row coordinate (`y`) of this band inside the parent [`BandedBuf`].
    #[inline]
    #[must_use]
    pub const fn start_y(&self) -> u32 {
        self.start_y
    }

    /// Attached [`SampleClaims`] that held on this band before [`BandedBuf::with_bands_mut`] began.
    #[inline]
    #[must_use]
    pub const fn starting_claims(&self) -> SampleClaims {
        self.starting_claims
    }

    /// Borrow this band immutably as a [`PixelView`] (zero `Arc` refcount bump).
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PixelView<'_> {
        self.view.as_view()
    }

    /// Mutable [`PixelViewMut`] over this band's pixels.
    #[inline]
    pub fn view_mut(&mut self) -> &mut PixelViewMut<'a> {
        &mut self.view
    }

    /// Commit post-mutation [`SampleClaims`] for this band.
    ///
    /// When [`BandedBuf::with_bands_mut`] returns, whole-image [`BandedBuf::attached_claims`] is
    /// automatically recomputed as the disjoint-region union across all bands.
    #[inline]
    pub fn commit_claims(&mut self, claims: SampleClaims) {
        *self.claims_slot = claims;
    }

    /// Preserve [`starting_claims`](Self::starting_claims) for a band whose pixels were left unchanged.
    #[inline]
    pub fn keep_starting_claims(&mut self) {
        *self.claims_slot = self.starting_claims;
    }
}

impl BandedBuf {
    /// Allocate black-filled physical bands, with canonical opaque alpha when declared.
    #[inline]
    pub fn new(
        w: u32,
        h: u32,
        f: impl Into<PixelFormat>,
        s: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        raw_new_banded_pixels(w, h, f.into(), s, RowAlign::Tight)
    }
    /// Allocate with explicit per-band row alignment.
    #[inline]
    pub fn new_aligned(
        w: u32,
        h: u32,
        f: impl Into<PixelFormat>,
        s: BandSizing,
        a: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        raw_new_banded_pixels(w, h, f.into(), s, a)
    }
    /// Adopt a single fitting allocation; otherwise gather active rows into bands.
    #[inline]
    pub fn from_buf(p: PixelBuf, s: BandSizing) -> Result<Self, At<BufferError>> {
        raw_band_from_buf(p, s)
    }
    /// Copy borrowed active rows into physical bands.
    #[inline]
    pub fn from_view(p: &PixelView<'_>, s: BandSizing) -> Result<Self, At<BufferError>> {
        raw_band_from_view(p, s)
    }
    /// Materialize active rows, recovering a single-band allocation without a copy.
    #[inline]
    pub fn into_buf(self) -> Result<PixelBuf, At<BufferError>> {
        raw_band_into_buf(self)
    }
    /// Fallibly clone physical bands and metadata.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        Ok(Self {
            signal: InterleavedData {
                grid: self.signal.grid.try_clone()?,
                color: self.signal.color.clone(),
            },
            metadata: self.metadata.clone(),
            groups: NoGroups,
        })
    }

    /// Current pixel interpretation.
    #[inline]
    pub fn format(&self) -> &PixelFormat {
        &self.signal.color
    }
    /// Nominal number of rows in each band.
    #[inline]
    pub fn rows_per_band(&self) -> u32 {
        self.signal.grid.rows_per_band()
    }
    /// Number of physical bands.
    #[inline]
    pub fn band_count(&self) -> usize {
        self.signal.grid.band_count()
    }
    /// Locate a stored row.
    #[inline]
    pub fn locate_row(&self, y: u32) -> Option<BandRowLocation> {
        self.signal.grid.locate_row(y)
    }
    /// Read active row bytes.
    #[inline]
    pub fn row(&self, y: u32) -> &[u8] {
        self.signal.grid.row(y)
    }
    /// Mutate active row bytes, invalidating the selected band's evidence.
    #[inline]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        self.metadata.claims = SampleClaims::NONE;
        self.signal
            .grid
            .try_row_mut(y)
            .expect("band copy-on-write failed")
    }
    /// Borrow physical topology without refcount operations.
    #[inline]
    pub fn as_view(&self) -> BandedView<'_> {
        Raster {
            signal: InterleavedData {
                grid: self.signal.grid.as_view(),
                color: &self.signal.color,
            },
            metadata: crate::planar::borrowed_metadata(&self.metadata),
            groups: NoGroups,
        }
    }
    /// Borrow a zero-copy rectangular crop.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<BandedView<'_>, At<BufferError>> {
        self.as_view().crop(r)
    }
    /// Borrow consecutive rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<BandedView<'_>, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
    /// Borrow one physical band, carrying only that band's sample evidence.
    #[inline]
    pub fn band_view(&self, i: usize) -> Option<PixelView<'_>> {
        raw_band_view(self, i)
    }
    /// Iterate physical band views without allocating.
    #[inline]
    pub fn band_views(&self) -> BandViews<'_> {
        BandViews {
            buf: self,
            range: 0..self.band_count(),
        }
    }
    /// Physical band height.
    #[inline]
    pub fn band_height(&self, i: usize) -> Option<u32> {
        self.signal.grid.backing.bands.get(i).map(|b| b.height)
    }
    /// Physical band row stride.
    #[inline]
    pub fn band_stride_bytes(&self, i: usize) -> Option<usize> {
        self.signal
            .grid
            .backing
            .bands
            .get(i)
            .map(|b| b.storage.stride_bytes)
    }
    /// Evidence attached to one physical band.
    #[inline]
    pub fn band_claims(&self, i: usize) -> Option<SampleClaims> {
        self.signal.grid.backing.bands.get(i).map(|b| b.claims)
    }
    /// Borrow a row range split at physical seams.
    #[inline]
    pub fn sub_row_views(&self, y: u32, h: u32) -> Result<Vec<PixelView<'_>>, At<BufferError>> {
        raw_sub_band_views(self, y, h)
    }
    /// Exclusive band borrow with fallible external-storage promotion.
    #[inline]
    pub fn try_cow_band_view_mut(&mut self, i: usize) -> Result<PixelViewMut<'_>, At<BufferError>> {
        raw_band_view_mut(self, i)
    }
    /// Exclusive band borrow, invalidating selected-band and whole-image evidence.
    #[inline]
    pub fn band_view_mut(&mut self, i: usize) -> Option<PixelViewMut<'_>> {
        if i >= self.band_count() {
            None
        } else {
            Some(
                self.try_cow_band_view_mut(i)
                    .expect("band copy-on-write failed"),
            )
        }
    }
    /// Conservative evidence for the whole raster.
    #[inline]
    pub fn attached_claims(&self) -> SampleClaims {
        self.metadata.claims
    }
    /// Attach caller-proven evidence to every band.
    #[inline]
    pub fn assume_claims(&mut self, c: SampleClaims) {
        raw_assume_band_claims(self, c);
    }
    /// Attach caller-proven evidence to one band and recompute the summary.
    #[inline]
    pub fn assume_band_claims(&mut self, i: usize, c: SampleClaims) -> Result<(), At<BufferError>> {
        self.signal
            .grid
            .backing
            .bands
            .get_mut(i)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?
            .claims = c;
        raw_recompute_band_claims(self);
        Ok(())
    }
    /// Optional borrowed HDR metadata.
    #[inline]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.metadata.hdr.as_deref()
    }
    /// HDR metadata by value.
    #[inline]
    pub fn hdr(&self) -> HdrMetadata {
        self.hdr_ref().copied().unwrap_or_default()
    }
    /// Attach HDR metadata.
    #[inline]
    pub fn with_hdr(mut self, h: HdrMetadata) -> Self {
        self.metadata.hdr = box_hdr(h);
        self
    }
    /// Original container declarations.
    #[inline]
    pub fn origin(&self) -> &ColorOrigin {
        origin_ref(&self.metadata.origin)
    }
    /// Attach original container declarations.
    #[inline]
    pub fn with_origin(mut self, o: ColorOrigin) -> Self {
        self.metadata.origin = box_origin(o);
        self
    }
    /// Pending display orientation.
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }
    /// Display dimensions after pending orientation.
    #[inline]
    pub fn display_dimensions(&self) -> (u32, u32) {
        self.orientation()
            .output_dimensions(self.width(), self.height())
    }
    /// Attach pending orientation.
    #[inline]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.metadata.orientation = o;
        self
    }
    /// Change pending orientation.
    #[inline]
    pub fn set_orientation(&mut self, o: Orientation) {
        self.metadata.orientation = o;
    }
    /// Compose pending orientation.
    #[inline]
    pub fn compose_orientation(self, o: Orientation) -> Self {
        let next = self.orientation().then(o);
        self.with_orientation(next)
    }
    /// Mutate one band with error- and unwind-safe evidence invalidation.
    #[inline]
    pub fn mutate_band_with_claims<F>(&mut self, i: usize, f: F) -> Result<(), At<BufferError>>
    where
        F: FnOnce(PixelViewMut<'_>, SampleClaims) -> Result<SampleClaims, At<BufferError>>,
    {
        let old = self
            .band_claims(i)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let c = f(self.try_cow_band_view_mut(i)?, old)?;
        self.assume_band_claims(i, c)
    }
    /// Mutate disjoint physical bands, committing evidence independently.
    #[inline]
    pub fn with_bands_mut<R, F>(&mut self, f: F) -> Result<R, At<BufferError>>
    where
        F: FnOnce(&mut [BandMut<'_>]) -> R,
    {
        let result = f(&mut raw_band_handles(self)?);
        raw_recompute_band_claims(self);
        Ok(result)
    }
}
#[inline(never)]
fn raw_new_banded_pixels(
    w: u32,
    h: u32,
    f: PixelFormat,
    s: BandSizing,
    a: RowAlign,
) -> Result<BandedBuf, At<BufferError>> {
    let mut grid = Grid::<BandedOwned>::new_aligned(w, h, f.layout(), s, a)?;
    let claims = SampleClaims::for_black_format(&f);
    for b in &mut grid.backing.bands {
        if f.color().alpha() == AlphaMode::Opaque {
            fill_opaque_alpha(
                b.storage.slab.as_bytes_mut(),
                w,
                b.height,
                b.storage.stride_bytes,
                &f,
            );
        }
        b.claims = claims;
    }
    Ok(Raster {
        signal: InterleavedData { grid, color: f },
        metadata: OwnedMetadata {
            claims,
            ..Default::default()
        },
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_band_from_view(p: &PixelView<'_>, s: BandSizing) -> Result<BandedBuf, At<BufferError>> {
    let mut grid = Grid::<BandedOwned>::from_view(&p.signal.grid, s)?;
    for b in &mut grid.backing.bands {
        b.claims = p.attached_claims();
    }
    Ok(Raster {
        signal: InterleavedData {
            grid,
            color: p.format().clone(),
        },
        metadata: OwnedMetadata {
            claims: p.attached_claims(),
            hdr: p.metadata.hdr.to_arc(),
            origin: p.origin().cloned().and_then(box_origin),
            orientation: p.orientation(),
        },
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_band_from_buf(p: PixelBuf, s: BandSizing) -> Result<BandedBuf, At<BufferError>> {
    let (w, h) = (p.width(), p.height());
    let rows = crate::grid::raw_resolve_rows(s, p.row_bytes(), h)?;
    if rows < h {
        return raw_band_from_view(&p.as_view(), s);
    }
    let mut bands = Vec::new();
    bands
        .try_reserve_exact(1)
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    let layout = p.signal.grid.layout;
    bands.push(BandChunk {
        storage: p.signal.grid.backing,
        height: h,
        claims: p.metadata.claims,
    });
    Ok(Raster {
        signal: InterleavedData {
            grid: Grid {
                backing: BandedOwned {
                    bands,
                    band_rows: NonZeroU32::new(h).expect("positive height"),
                    rect: PixelRect::new(0, 0, w, h),
                    bpe: u32::try_from(layout.bytes_per_pixel())
                        .map_err(|_| err_at(BufferError::InvalidDimensions))?,
                },
                width: w as usize,
                height: h,
                layout,
            },
            color: p.signal.color,
        },
        metadata: p.metadata,
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_band_into_buf(mut p: BandedBuf) -> Result<PixelBuf, At<BufferError>> {
    let (w, h) = p.size();
    let layout = p.signal.grid.layout;
    let backing = if p.band_count() == 1 {
        p.signal.grid.backing.bands.pop().expect("one band").storage
    } else {
        let bytes = p
            .row_bytes()
            .checked_mul(h as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let slab = crate::Slab::from_rows(layout.min_alignment(), bytes, (0..h).map(|y| p.row(y)))
            .map_err(|e| err_at(e.into()))?;
        Owned {
            slab,
            byte_offset: 0,
            stride_bytes: p.row_bytes(),
        }
    };
    Ok(Raster {
        signal: InterleavedData {
            grid: Grid {
                backing,
                width: w as usize,
                height: h,
                layout,
            },
            color: p.signal.color,
        },
        metadata: p.metadata,
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_band_view(p: &BandedBuf, i: usize) -> Option<PixelView<'_>> {
    let b = p.signal.grid.backing.bands.get(i)?;
    let data = &b.storage.slab.as_bytes()[b.storage.byte_offset..];
    Some(
        PixelView::new(
            data,
            p.width(),
            b.height,
            b.storage.stride_bytes,
            p.format(),
        )
        .expect("validated band")
        .with_assumed_claims(b.claims)
        .with_orientation(p.orientation())
        .with_origin(p.origin())
        .with_hdr_ref(p.hdr_ref().unwrap_or(&EMPTY_HDR)),
    )
}
#[inline(never)]
fn raw_sub_band_views(
    p: &BandedBuf,
    y: u32,
    h: u32,
) -> Result<Vec<PixelView<'_>>, At<BufferError>> {
    crate::grid::raw_check_crop(p.size(), PixelRect::new(0, y, p.width(), h))?;
    let mut out = Vec::new();
    out.try_reserve_exact((h.div_ceil(p.rows_per_band()) as usize) + 1)
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    let mut row = y;
    while row < y + h {
        let loc = p.locate_row(row).expect("checked row");
        let take =
            (y + h - row).min(p.band_height(loc.band_index).expect("checked band") - loc.local_y);
        out.push(
            p.band_view(loc.band_index)
                .expect("checked band")
                .sub_rows(loc.local_y, take)?,
        );
        row += take;
    }
    Ok(out)
}
#[inline(never)]
fn raw_band_view_mut(p: &mut BandedBuf, i: usize) -> Result<PixelViewMut<'_>, At<BufferError>> {
    let w = p.width();
    let b = p
        .signal
        .grid
        .backing
        .bands
        .get_mut(i)
        .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
    b.storage
        .slab
        .try_cow_bytes_mut()
        .map_err(|e| err_at(e.into()))?;
    b.claims = SampleClaims::NONE;
    p.metadata.claims = SampleClaims::NONE;
    let mut view = PixelViewMut::new(
        &mut b.storage.slab.as_bytes_mut()[b.storage.byte_offset..],
        w,
        b.height,
        b.storage.stride_bytes,
        &p.signal.color,
    )?
    .with_orientation(p.metadata.orientation);
    if let Some(h) = p.metadata.hdr.as_deref() {
        view = view.with_hdr_ref(h);
    }
    Ok(view)
}
#[inline(never)]
fn raw_assume_band_claims(p: &mut BandedBuf, c: SampleClaims) {
    for b in &mut p.signal.grid.backing.bands {
        b.claims = c;
    }
    p.metadata.claims = c;
}
#[inline(never)]
fn raw_recompute_band_claims(p: &mut BandedBuf) {
    p.metadata.claims = p
        .signal
        .grid
        .backing
        .bands
        .iter()
        .map(|b| b.claims)
        .reduce(SampleClaims::union_disjoint_regions)
        .unwrap_or(SampleClaims::NONE);
}
#[inline(never)]
fn raw_band_handles(p: &mut BandedBuf) -> Result<Vec<BandMut<'_>>, At<BufferError>> {
    for b in &mut p.signal.grid.backing.bands {
        b.storage
            .slab
            .try_cow_bytes_mut()
            .map_err(|e| err_at(e.into()))?;
    }
    let mut handles = Vec::new();
    handles
        .try_reserve_exact(p.band_count())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    p.metadata.claims = SampleClaims::NONE;
    let mut y = 0;
    for (index, b) in p.signal.grid.backing.bands.iter_mut().enumerate() {
        let starting_claims = core::mem::replace(&mut b.claims, SampleClaims::NONE);
        let mut view = PixelViewMut::new(
            &mut b.storage.slab.as_bytes_mut()[b.storage.byte_offset..],
            p.signal.grid.width as u32,
            b.height,
            b.storage.stride_bytes,
            &p.signal.color,
        )?
        .with_orientation(p.metadata.orientation);
        if let Some(h) = p.metadata.hdr.as_deref() {
            view = view.with_hdr_ref(h);
        }
        handles.push(BandMut {
            index,
            start_y: y,
            view,
            starting_claims,
            claims_slot: &mut b.claims,
        });
        y += b.height;
    }
    Ok(handles)
}
impl<'a> BandedView<'a> {
    /// Current pixel interpretation.
    #[inline]
    pub fn format(&self) -> &PixelFormat {
        self.signal.color
    }
    /// Read a row from its resident band.
    #[inline]
    pub fn row(&self, y: u32) -> &'a [u8] {
        self.signal.grid.row(y)
    }
    /// Borrow a crop retaining resident storage.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<Self, At<BufferError>> {
        Ok(Self {
            signal: InterleavedData {
                grid: self.signal.grid.crop(r)?,
                color: self.signal.color,
            },
            metadata: self.metadata.clone(),
            groups: NoGroups,
        })
    }
    /// Borrow full-width consecutive rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
}
impl PixelSource for BandedBuf {
    fn source_width(&self) -> u32 {
        self.width()
    }
    fn source_height(&self) -> u32 {
        self.height()
    }
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    fn source_claims(&self) -> SampleClaims {
        self.attached_claims()
    }
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    fn source_origin(&self) -> Option<&ColorOrigin> {
        Some(self.origin())
    }
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}
impl PixelSink for BandedBuf {
    fn sink_width(&self) -> u32 {
        self.width()
    }
    fn sink_height(&self) -> u32 {
        self.height()
    }
    fn sink_format(&self) -> &PixelFormat {
        self.format()
    }
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        let loc = self.locate_row(y).expect("sink row out of bounds");
        self.try_cow_band_view_mut(loc.band_index)?
            .into_sub_rows(loc.local_y, 1)
            .map(|v| v.into_strided_bytes_mut())
    }
    fn sink_finish(&mut self, c: SampleClaims, h: HdrMetadata) {
        self.assume_claims(c);
        self.metadata.hdr = box_hdr(h);
    }
    fn sink_set_origin(&mut self, o: ColorOrigin) {
        self.metadata.origin = box_origin(o);
    }
    fn sink_set_orientation(&mut self, o: Orientation) {
        self.set_orientation(o);
    }
}

static EMPTY_HDR: HdrMetadata = HdrMetadata::new(None, None);
