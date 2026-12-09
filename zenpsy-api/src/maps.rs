//! Borrowed spatial error maps (heatmaps) and their coordinate grids.
use crate::{ErrorKind, MetricError, MetricResult, ScoreSpec, fail};
use zenpixels::{F16Sample, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType};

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
        let fmt = self.values.format();
        if x >= self.values.width()
            || y >= self.values.height()
            || fmt.components() != 1
            || !fmt.packing().is_full()
        {
            return None;
        }
        let row = self.values.row(y);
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
            SampleType::U32 => {
                f64::from(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
            SampleType::I32 => {
                f64::from(i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
            SampleType::F32 => {
                f64::from(f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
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
    /// Read cell `(x, y)` and convert it into non-negative lower-is-better loss
    /// using [`ScoreSpec::loss`].
    pub fn loss_at(&self, x: u32, y: u32) -> Option<f64> {
        self.spec.loss(self.sample_f64(x, y)?)
    }
}
