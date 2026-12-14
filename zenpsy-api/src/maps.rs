//! Borrowed spatial error maps (heatmaps) and their coordinate grids.
use crate::{Direction, ErrorKind, MapNormalization, MetricError, MetricResult, ScoreSpec, fail};
use zenpixels::{
    F16Sample, PixelRect, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
};

/// Maps each cell of a [`MapView`] back to pixel coordinates in the input image.
///
/// Use [`MapGrid::new`] for 1:1 per-pixel maps, or chain [`Self::with_cells`]
/// for downsampled/block-grid or cropped-interior maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MapGrid {
    /// Input image width, not the number of map cells.
    input_width: u32,
    /// Input image height.
    input_height: u32,
    /// Left edge of cell column zero, possibly negative.
    origin_x: i64,
    /// Top edge of cell row zero, possibly negative.
    origin_y: i64,
    /// Cell width and horizontal step in input pixels; positive.
    cell_width: u32,
    /// Cell height and vertical step in input pixels; positive.
    cell_height: u32,
}
impl MapGrid {
    /// One cell per input pixel; empty input geometry is refused.
    pub fn new(input_width: u32, input_height: u32) -> MetricResult<Self> {
        if input_width == 0 || input_height == 0 {
            return fail(
                MetricError::new(ErrorKind::InvalidConfig).with_message("empty map geometry"),
            );
        }
        Ok(Self {
            input_width,
            input_height,
            origin_x: 0,
            origin_y: 0,
            cell_width: 1,
            cell_height: 1,
        })
    }
    /// Set native cell placement without resizing, padding or resampling values.
    pub fn with_cells(mut self, x: i64, y: i64, width: u32, height: u32) -> MetricResult<Self> {
        if width == 0 || height == 0 {
            return fail(
                MetricError::new(ErrorKind::InvalidConfig).with_message("zero map cell step"),
            );
        }
        self.origin_x = x;
        self.origin_y = y;
        self.cell_width = width;
        self.cell_height = height;
        Ok(self)
    }
    /// Input image width.
    pub const fn input_width(self) -> u32 {
        self.input_width
    }
    /// Input image height.
    pub const fn input_height(self) -> u32 {
        self.input_height
    }
    /// Left edge of the first cell.
    pub const fn origin_x(self) -> i64 {
        self.origin_x
    }
    /// Top edge of the first cell.
    pub const fn origin_y(self) -> i64 {
        self.origin_y
    }
    /// Positive cell width and horizontal step.
    pub const fn cell_width(self) -> u32 {
        self.cell_width
    }
    /// Positive cell height and vertical step.
    pub const fn cell_height(self) -> u32 {
        self.cell_height
    }
    /// Whether this grid is 1:1 aligned with input pixels starting at `(0, 0)`.
    pub const fn is_pixel_aligned(self) -> bool {
        self.origin_x == 0 && self.origin_y == 0 && self.cell_width == 1 && self.cell_height == 1
    }
    /// Half-open input-pixel rectangle `(x0, y0, x1, y1)` covered by map cell `(cell_x, cell_y)`.
    pub const fn cell_bounds(self, cell_x: u32, cell_y: u32) -> (i64, i64, i64, i64) {
        let cw = self.cell_width as i64;
        let ch = self.cell_height as i64;
        let x0 = self
            .origin_x
            .saturating_add((cell_x as i64).saturating_mul(cw));
        let y0 = self
            .origin_y
            .saturating_add((cell_y as i64).saturating_mul(ch));
        (x0, y0, x0.saturating_add(cw), y0.saturating_add(ch))
    }
    /// Area in active input pixels covered by map cell `(cell_x, cell_y)` after
    /// clipping to `[0, input_width) × [0, input_height)`. Returns `0` if the
    /// cell lies entirely outside the active input frame.
    pub const fn clipped_cell_area(self, cell_x: u32, cell_y: u32) -> u64 {
        let (x0, y0, x1, y1) = self.cell_bounds(cell_x, cell_y);
        let iw = self.input_width as i64;
        let ih = self.input_height as i64;
        let cx0 = if x0 < 0 {
            0
        } else if x0 > iw {
            iw
        } else {
            x0
        };
        let cx1 = if x1 < 0 {
            0
        } else if x1 > iw {
            iw
        } else {
            x1
        };
        let cy0 = if y0 < 0 {
            0
        } else if y0 > ih {
            ih
        } else {
            y0
        };
        let cy1 = if y1 < 0 {
            0
        } else if y1 > ih {
            ih
        } else {
            y1
        };
        if cx1 <= cx0 || cy1 <= cy0 {
            0
        } else {
            ((cx1 - cx0) as u64).saturating_mul((cy1 - cy0) as u64)
        }
    }
}

/// Borrowed 2D spatial error map (heatmap) returned alongside scalar scores
/// when requested via [`crate::EvalOpts::with_native_map`] or
/// [`crate::EvalOpts::with_map`].
///
/// Read individual values with [`Self::sample_f64`] or [`Self::loss_at`], or
/// borrow zero-copy `f32` rows/grids with [`Self::f32_row`] / [`Self::f32_grid`].
/// Implementers can construct one from an `f32` slice via [`Self::from_f32`] or
/// [`Self::from_f32_strided`].
///
/// Unlike scalar scores, map cells preserve undefined native samples (such as
/// `NaN`) verbatim.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct MapView<'a> {
    /// Stable map key, ordering and native unit. Unordered diagnostic features
    /// need no quality direction or perfect value.
    pub spec: &'a ScoreSpec,
    /// Original samples, with active width, height and byte stride.
    pub values: PlaneView<'a>,
    /// Cell placement in the input image, independent of filter support.
    pub grid: MapGrid,
}
impl<'a> MapView<'a> {
    /// Borrow an existing map without copying its samples or metadata.
    pub const fn new(spec: &'a ScoreSpec, values: PlaneView<'a>, grid: MapGrid) -> Self {
        Self { spec, values, grid }
    }
    /// Borrow a tightly packed single-channel `f32` map without copying, placed
    /// 1:1 on input pixels (`MapGrid::new(width, height)`).
    ///
    /// For reduced or offset cell grids, chain [`Self::with_grid`].
    #[track_caller]
    pub fn from_f32(
        spec: &'a ScoreSpec,
        values: &'a [f32],
        width: u32,
        height: u32,
    ) -> MetricResult<Self> {
        let grid = MapGrid::new(width, height)?;
        let plane = PlaneView::from_samples(
            values,
            width,
            height,
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e))?;
        Ok(Self::new(spec, plane, grid))
    }
    /// Borrow a strided single-channel `f32` map without copying, where
    /// `stride_samples` is the row stride measured in `f32` elements, placed
    /// 1:1 on input pixels (`MapGrid::new(width, height)`).
    ///
    /// For reduced or offset cell grids, chain [`Self::with_grid`].
    #[track_caller]
    pub fn from_f32_strided(
        spec: &'a ScoreSpec,
        values: &'a [f32],
        width: u32,
        height: u32,
        stride_samples: usize,
    ) -> MetricResult<Self> {
        let grid = MapGrid::new(width, height)?;
        let plane = PlaneView::from_samples_strided(
            values,
            width,
            height,
            SampleStride(stride_samples),
            PlaneFormat::new(PlaneRole::Y, SampleType::F32),
        )
        .map_err(|e| MetricError::from_located(ErrorKind::InvalidInput, e))?;
        Ok(Self::new(spec, plane, grid))
    }
    /// Replace cell placement without modifying the underlying sample view.
    #[must_use]
    pub const fn with_grid(mut self, grid: MapGrid) -> Self {
        self.grid = grid;
        self
    }
    /// Map width in cells.
    pub const fn width(&self) -> u32 {
        self.values.width()
    }
    /// Map height in cells.
    pub const fn height(&self) -> u32 {
        self.values.height()
    }
    /// Zero-copy `&[f32]` view of map row `y` when this map is a single-channel
    /// aligned `f32` plane. Returns `None` for other sample formats, multi-component
    /// planes, unaligned backing storage, or out-of-bounds `y`.
    pub fn f32_row(&self, y: u32) -> Option<&'a [f32]> {
        if self.values.format().components() != 1 {
            return None;
        }
        self.values.row_as::<f32>(y).ok()
    }
    /// Zero-copy typed SIMD grid view when this map is a single-channel
    /// contiguous/strided aligned `f32` plane. Returns `None` for banded storage,
    /// other sample formats, multi-component planes, or unaligned rows.
    pub fn f32_grid(&self) -> Option<zenpixels::TypedGridView<'a, f32>> {
        if self.values.format().components() != 1 {
            return None;
        }
        self.values.try_sample_grid::<f32>().ok()
    }
    /// Read scalar sample `(x, y)` as `f64` across single-channel unpacked numeric
    /// plane formats (`f32`, `f64`, `f16`, `u8`, `i8`, `u16`, `i16`, `u32`, `i32`,
    /// `u64`, `i64`). Returns `None` if out of bounds, multi-component, or bit-packed.
    pub fn sample_f64(&self, x: u32, y: u32) -> Option<f64> {
        read_plane_sample_f64(self.values, x, y)
    }
    /// Read cell `(x, y)` and convert it into non-negative lower-is-better loss
    /// using [`ScoreSpec::loss`].
    pub fn loss_at(&self, x: u32, y: u32) -> Option<f64> {
        self.spec.loss(self.sample_f64(x, y)?)
    }
    /// Read cell `(x, y)` as an **intensive per-pixel loss density** (`O(1)`
    /// independent of total image area `W × H`).
    ///
    /// - For [`MapNormalization::Density`], [`MapNormalization::Unspecified`],
    ///   and [`MapNormalization::DiagnosticField`], returns [`Self::loss_at`]
    ///   unchanged.
    /// - For [`MapNormalization::AdditiveShare`], multiplies the cell's share
    ///   by `(input_width * input_height) / clipped_cell_area(x, y)` so the
    ///   area-weighted mean across the frame equals the sum of all shares.
    ///   Returns `None` if the cell lies outside the active input frame or the
    ///   scaled density overflows.
    pub fn density_loss_at(&self, x: u32, y: u32) -> Option<f64> {
        let loss = self.loss_at(x, y)?;
        if self.spec.map_normalization() != MapNormalization::AdditiveShare {
            return Some(loss);
        }
        let area = self.grid.clipped_cell_area(x, y);
        if area == 0 {
            return None;
        }
        let frame_area = f64::from(self.grid.input_width()) * f64::from(self.grid.input_height());
        let density = loss * (frame_area / area as f64);
        density.is_finite().then_some(density)
    }
    /// Conservatively visit every map cell intersecting `rect` (in input pixels),
    /// invoking `visitor(overlap_pixels, intensive_density_loss)` without heap
    /// allocation, and return total covered pixel area.
    ///
    /// This primitive handles arbitrary [`MapGrid`] placements (1:1 pixel maps,
    /// downsampled block/octave grids, or cropped/negative-origin maps) and
    /// converts [`MapNormalization::AdditiveShare`] maps into crop- and
    /// resolution-invariant intensive densities automatically. Callers can fold
    /// `L1`, `L2`, `L4`, `L16`, or custom power-law pools in `no_std` or `std`
    /// without re-implementing grid clipping.
    ///
    /// Returns [`ErrorKind::InvalidInput`] if `rect` is empty, out of bounds of
    /// `grid.input_width() × grid.input_height()`, or hits a non-finite sample;
    /// returns [`ErrorKind::UnsupportedRequest`] if `spec` lacks finite ordered
    /// loss semantics.
    #[track_caller]
    pub fn visit_rect_densities(
        &self,
        rect: PixelRect,
        mut visitor: impl FnMut(u64, f64),
    ) -> MetricResult<u64> {
        if rect.width == 0 || rect.height == 0 {
            return fail(MetricError::new(ErrorKind::InvalidInput).with_message("empty map rect"));
        }
        let rx1 = rect.x.checked_add(rect.width).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("map rect overflow"))
        })?;
        let ry1 = rect.y.checked_add(rect.height).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("map rect overflow"))
        })?;
        if rx1 > self.grid.input_width() || ry1 > self.grid.input_height() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("map rect out of bounds"),
            );
        }
        if self.spec.direction() == Direction::Unordered
            || !self.spec.perfect().is_some_and(f64::is_finite)
        {
            return fail(
                MetricError::new(ErrorKind::UnsupportedRequest)
                    .with_message("map spec lacks finite ordered loss semantics"),
            );
        }

        // Fast path: 1:1 pixel-aligned single-channel f32 map covering the input.
        if self.grid.is_pixel_aligned()
            && self.width() >= self.grid.input_width()
            && self.height() >= self.grid.input_height()
            && self.f32_row(0).is_some()
        {
            let gain = if self.spec.map_normalization() == MapNormalization::AdditiveShare {
                f64::from(self.grid.input_width()) * f64::from(self.grid.input_height())
            } else {
                1.0
            };
            let x0 = rect.x as usize;
            let x1 = rx1 as usize;
            for py in rect.y..ry1 {
                let row = self.f32_row(py).ok_or_else(|| {
                    whereat::at(
                        MetricError::new(ErrorKind::Internal)
                            .with_message("map f32 row unavailable"),
                    )
                })?;
                for &raw in &row[x0..x1] {
                    let loss = self.spec.loss(f64::from(raw)).ok_or_else(|| {
                        whereat::at(
                            MetricError::new(ErrorKind::InvalidInput)
                                .with_message("non-finite map sample"),
                        )
                    })?;
                    let d = loss * gain;
                    if !d.is_finite() {
                        return fail(
                            MetricError::new(ErrorKind::InvalidInput)
                                .with_message("non-finite density sample"),
                        );
                    }
                    visitor(1, d);
                }
            }
            return Ok(u64::from(rect.width).saturating_mul(u64::from(rect.height)));
        }

        // General O(intersecting cells) path for arbitrary subsampled/offset grids.
        let rx0 = i64::from(rect.x);
        let ry0 = i64::from(rect.y);
        let rx1_i = i64::from(rx1);
        let ry1_i = i64::from(ry1);
        let ox = self.grid.origin_x();
        let oy = self.grid.origin_y();
        let cw = i64::from(self.grid.cell_width());
        let ch = i64::from(self.grid.cell_height());
        if rx1_i <= ox || ry1_i <= oy {
            return Ok(0);
        }
        let cx_start = (rx0 - ox).div_euclid(cw).max(0);
        let cy_start = (ry0 - oy).div_euclid(ch).max(0);
        let cx_end = ((rx1_i - 1 - ox).div_euclid(cw) + 1)
            .max(0)
            .min(i64::from(self.width()));
        let cy_end = ((ry1_i - 1 - oy).div_euclid(ch) + 1)
            .max(0)
            .min(i64::from(self.height()));
        if cx_start >= cx_end || cy_start >= cy_end {
            return Ok(0);
        }

        let mut covered = 0u64;
        for cy in (cy_start as u32)..(cy_end as u32) {
            for cx in (cx_start as u32)..(cx_end as u32) {
                let (x0, y0, x1, y1) = self.grid.cell_bounds(cx, cy);
                let ox0 = x0.max(rx0);
                let ox1 = x1.min(rx1_i);
                let oy0 = y0.max(ry0);
                let oy1 = y1.min(ry1_i);
                if ox1 <= ox0 || oy1 <= oy0 {
                    continue;
                }
                let area = ((ox1 - ox0) as u64).saturating_mul((oy1 - oy0) as u64);
                let d = self.density_loss_at(cx, cy).ok_or_else(|| {
                    whereat::at(
                        MetricError::new(ErrorKind::InvalidInput)
                            .with_message("unreadable or non-finite map cell"),
                    )
                })?;
                visitor(area, d);
                covered = covered.saturating_add(area);
            }
        }
        Ok(covered)
    }
    /// Conservative area-weighted mean intensive density over `rect`.
    ///
    /// Returns [`ErrorKind::Degenerate`] if no map cells overlap `rect`.
    #[track_caller]
    pub fn mean_rect_density(&self, rect: PixelRect) -> MetricResult<f64> {
        let mut sum = 0.0f64;
        let covered = self.visit_rect_densities(rect, |area, d| {
            sum += d * (area as f64);
        })?;
        if covered == 0 {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("map does not cover requested rect"),
            );
        }
        Ok(sum / (covered as f64))
    }
    /// Maximum intensive density across all map cells overlapping `rect`.
    ///
    /// Returns [`ErrorKind::Degenerate`] if no map cells overlap `rect`.
    #[track_caller]
    pub fn max_rect_density(&self, rect: PixelRect) -> MetricResult<f64> {
        let mut peak = 0.0f64;
        let covered = self.visit_rect_densities(rect, |_, d| {
            if d > peak {
                peak = d;
            }
        })?;
        if covered == 0 {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("map does not cover requested rect"),
            );
        }
        Ok(peak)
    }
    /// Conservative cue-weighted area mean intensive density over `rect`.
    ///
    /// Integrates the exact pixel-overlap joint field
    /// `d(x, y) * ((1 - s) + s * c(x, y))` over all active pixels covered by
    /// both this error map (`d`, intensive loss density) and `cue` (`c`,
    /// normalized per [`crate::cues::CueScale`]), where
    /// `s = strength.clamp(0.0, 1.0)`:
    ///
    /// - `s == 0.0` reduces to the unweighted mean intensive density on jointly
    ///   covered pixels.
    /// - `s == 1.0` weights local distortion density directly by `c(x, y)`.
    /// - When `cue` is uniform with value `C` across `rect`, this equals
    ///   `((1.0 - s) + s * C) * mean_rect_density(rect)`.
    /// - Exact pixel-overlap integration preserves tile-partition conservation
    ///   across both matching and mismatched [`MapGrid`] geometries (for
    ///   example 1:1 IQA maps paired with `14×14` ViT patch tokens or
    ///   letterboxed segmentation mattes).
    ///
    /// Returns [`ErrorKind::InvalidConfig`] if `strength` is non-finite,
    /// [`ErrorKind::DimensionMismatch`] if `self.grid` and `cue.grid()` have
    /// different input frame sizes, [`ErrorKind::InvalidInput`] for invalid
    /// rectangles or non-finite samples, [`ErrorKind::UnsupportedRequest`] if
    /// `self.spec` lacks finite ordered loss semantics, and
    /// [`ErrorKind::Degenerate`] if no active pixels are jointly covered.
    #[track_caller]
    pub fn cue_weighted_mean_rect_density(
        &self,
        cue: &crate::cues::CueView<'_>,
        rect: PixelRect,
        strength: f64,
    ) -> MetricResult<f64> {
        if !strength.is_finite() {
            return fail(
                MetricError::new(ErrorKind::InvalidConfig)
                    .with_message("non-finite cue weighting strength"),
            );
        }
        let s = strength.clamp(0.0, 1.0);
        if (self.grid.input_width(), self.grid.input_height())
            != (cue.grid().input_width(), cue.grid().input_height())
        {
            return fail(
                MetricError::new(ErrorKind::DimensionMismatch)
                    .with_message("map and cue input dimensions disagree"),
            );
        }
        if rect.width == 0 || rect.height == 0 {
            return fail(MetricError::new(ErrorKind::InvalidInput).with_message("empty map rect"));
        }
        let rx1 = rect.x.checked_add(rect.width).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("map rect overflow"))
        })?;
        let ry1 = rect.y.checked_add(rect.height).ok_or_else(|| {
            whereat::at(MetricError::new(ErrorKind::InvalidInput).with_message("map rect overflow"))
        })?;
        if rx1 > self.grid.input_width() || ry1 > self.grid.input_height() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput).with_message("map rect out of bounds"),
            );
        }
        if self.spec.direction() == Direction::Unordered
            || !self.spec.perfect().is_some_and(f64::is_finite)
        {
            return fail(
                MetricError::new(ErrorKind::UnsupportedRequest)
                    .with_message("map spec lacks finite ordered loss semantics"),
            );
        }

        let cue_ctx = cue.prepare_scale_context()?;
        let rx0 = i64::from(rect.x);
        let ry0 = i64::from(rect.y);
        let rx1_i = i64::from(rx1);
        let ry1_i = i64::from(ry1);
        let ox = self.grid.origin_x();
        let oy = self.grid.origin_y();
        let cw = i64::from(self.grid.cell_width());
        let ch = i64::from(self.grid.cell_height());
        if rx1_i <= ox || ry1_i <= oy {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("map does not cover requested rect"),
            );
        }
        let cx_start = (rx0 - ox).div_euclid(cw).max(0);
        let cy_start = (ry0 - oy).div_euclid(ch).max(0);
        let cx_end = ((rx1_i - 1 - ox).div_euclid(cw) + 1)
            .max(0)
            .min(i64::from(self.width()));
        let cy_end = ((ry1_i - 1 - oy).div_euclid(ch) + 1)
            .max(0)
            .min(i64::from(self.height()));
        if cx_start >= cx_end || cy_start >= cy_end {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("map does not cover requested rect"),
            );
        }

        let mut weighted_sum = 0.0f64;
        let mut covered = 0u64;
        let same_grid =
            self.grid == cue.grid() && self.width() == cue.width() && self.height() == cue.height();

        if same_grid {
            for cy in (cy_start as u32)..(cy_end as u32) {
                for cx in (cx_start as u32)..(cx_end as u32) {
                    let (x0, y0, x1, y1) = self.grid.cell_bounds(cx, cy);
                    let ox0 = x0.max(rx0);
                    let ox1 = x1.min(rx1_i);
                    let oy0 = y0.max(ry0);
                    let oy1 = y1.min(ry1_i);
                    if ox1 <= ox0 || oy1 <= oy0 {
                        continue;
                    }
                    let area = ((ox1 - ox0) as u64).saturating_mul((oy1 - oy0) as u64);
                    let d = self.density_loss_at(cx, cy).ok_or_else(|| {
                        whereat::at(
                            MetricError::new(ErrorKind::InvalidInput)
                                .with_message("unreadable or non-finite map cell"),
                        )
                    })?;
                    let c = cue.normalized_cell_with_ctx(cx, cy, &cue_ctx)?;
                    weighted_sum += (area as f64) * d * ((1.0 - s) + s * c);
                    covered = covered.saturating_add(area);
                }
            }
        } else {
            for cy in (cy_start as u32)..(cy_end as u32) {
                for cx in (cx_start as u32)..(cx_end as u32) {
                    let (x0, y0, x1, y1) = self.grid.cell_bounds(cx, cy);
                    let ox0 = x0.max(rx0);
                    let ox1 = x1.min(rx1_i);
                    let oy0 = y0.max(ry0);
                    let oy1 = y1.min(ry1_i);
                    if ox1 <= ox0 || oy1 <= oy0 {
                        continue;
                    }
                    let d = self.density_loss_at(cx, cy).ok_or_else(|| {
                        whereat::at(
                            MetricError::new(ErrorKind::InvalidInput)
                                .with_message("unreadable or non-finite map cell"),
                        )
                    })?;
                    let sub = PixelRect::new(
                        ox0 as u32,
                        oy0 as u32,
                        (ox1 - ox0) as u32,
                        (oy1 - oy0) as u32,
                    );
                    cue.visit_rect_with_ctx(sub, &cue_ctx, |overlap, c| {
                        weighted_sum += (overlap as f64) * d * ((1.0 - s) + s * c);
                        covered = covered.saturating_add(overlap);
                    })?;
                }
            }
        }

        if covered == 0 {
            return fail(
                MetricError::new(ErrorKind::Degenerate)
                    .with_message("map and cue do not jointly cover requested rect"),
            );
        }
        let mean = weighted_sum / (covered as f64);
        if !mean.is_finite() {
            return fail(
                MetricError::new(ErrorKind::InvalidInput)
                    .with_message("non-finite cue-weighted density"),
            );
        }
        Ok(mean)
    }
}

pub(crate) fn read_plane_sample_f64(values: PlaneView<'_>, x: u32, y: u32) -> Option<f64> {
    let fmt = values.format();
    if x >= values.width()
        || y >= values.height()
        || fmt.components() != 1
        || !fmt.packing().is_full()
    {
        return None;
    }
    let row = values.row(y);
    let sz = fmt.sample().byte_size();
    let start = (x as usize).checked_mul(sz)?;
    let bytes = row.get(start..start + sz)?;
    Some(match fmt.sample() {
        SampleType::U8 => f64::from(bytes[0]),
        SampleType::I8 => f64::from(bytes[0] as i8),
        SampleType::U16 => f64::from(u16::from_ne_bytes([bytes[0], bytes[1]])),
        SampleType::I16 => f64::from(i16::from_ne_bytes([bytes[0], bytes[1]])),
        SampleType::F16 => {
            f64::from(F16Sample::from_bits(u16::from_ne_bytes([bytes[0], bytes[1]])).to_f32())
        }
        SampleType::U32 => f64::from(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        SampleType::I32 => f64::from(i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        SampleType::F32 => f64::from(f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        SampleType::U64 => u64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as f64,
        SampleType::I64 => i64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as f64,
        SampleType::F64 => f64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        _ => return None,
    })
}
