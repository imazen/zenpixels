//! Borrowed native maps; placement does not imply local causal attribution.
use crate::{ErrorKind, MetricError, MetricResult, ScoreSpec, fail};
use zenpixels::{BitPacking, F16Sample, PixelRect, PlaneView, SampleType, StorageSample};

/// Input-pixel half-open bounds `[x0, x1) × [y0, y1)` covered by a map cell.
///
/// Coordinates may be negative or extend past the input image when a metric's
/// native grid overhangs or pads borders. Use [`MapGrid::clipped_cell_bounds`]
/// or [`CellBounds::clip_to`] to intersect with the active input image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct CellBounds {
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}
impl CellBounds {
    /// Left edge (inclusive) in input-pixel coordinates.
    pub const fn x0(self) -> i64 {
        self.x0
    }
    /// Top edge (inclusive) in input-pixel coordinates.
    pub const fn y0(self) -> i64 {
        self.y0
    }
    /// Right edge (exclusive) in input-pixel coordinates.
    pub const fn x1(self) -> i64 {
        self.x1
    }
    /// Bottom edge (exclusive) in input-pixel coordinates.
    pub const fn y1(self) -> i64 {
        self.y1
    }
    /// Width of the cell in input pixels (`x1 - x0`).
    pub const fn width(self) -> u64 {
        self.x1.abs_diff(self.x0)
    }
    /// Height of the cell in input pixels (`y1 - y0`).
    pub const fn height(self) -> u64 {
        self.y1.abs_diff(self.y0)
    }
    /// Intersect these bounds with `[0, width) × [0, height)`, returning `None`
    /// when the cell does not overlap the rectangle.
    pub const fn clip_to(self, width: u32, height: u32) -> Option<PixelRect> {
        let cx0 = if self.x0 < 0 { 0 } else { self.x0 };
        let cy0 = if self.y0 < 0 { 0 } else { self.y0 };
        let max_x = width as i64;
        let max_y = height as i64;
        let cx1 = if self.x1 > max_x { max_x } else { self.x1 };
        let cy1 = if self.y1 > max_y { max_y } else { self.y1 };
        if cx0 >= cx1 || cy0 >= cy1 {
            return None;
        }
        Some(PixelRect::new(
            cx0 as u32,
            cy0 as u32,
            (cx1 - cx0) as u32,
            (cy1 - cy0) as u32,
        ))
    }
}

/// Placement of a regular native map grid in input-pixel coordinates.
/// Cells may cover only a cropped interior or extend beyond the image.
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
    /// Whether the grid has unit `1×1` cells anchored at `(0, 0)`.
    pub const fn is_unit_grid(self) -> bool {
        self.origin_x == 0 && self.origin_y == 0 && self.cell_width == 1 && self.cell_height == 1
    }
    /// Whether a map of `map_width × map_height` cells has one cell per input
    /// pixel starting at `(0, 0)`.
    pub const fn is_pixel_aligned(self, map_width: u32, map_height: u32) -> bool {
        self.is_unit_grid() && map_width == self.input_width && map_height == self.input_height
    }
    /// Exact input-pixel half-open bounds covered by cell `(col, row)`, or
    /// `None` if the result does not fit in `i64`.
    pub const fn cell_bounds(self, col: u32, row: u32) -> Option<CellBounds> {
        let x0 = (self.origin_x as i128) + (col as i128) * (self.cell_width as i128);
        let y0 = (self.origin_y as i128) + (row as i128) * (self.cell_height as i128);
        let x1 = x0 + (self.cell_width as i128);
        let y1 = y0 + (self.cell_height as i128);
        if x0 < i64::MIN as i128
            || x1 > i64::MAX as i128
            || y0 < i64::MIN as i128
            || y1 > i64::MAX as i128
        {
            return None;
        }
        Some(CellBounds {
            x0: x0 as i64,
            y0: y0 as i64,
            x1: x1 as i64,
            y1: y1 as i64,
        })
    }
    /// Input-pixel rectangle covered by cell `(col, row)` clipped to
    /// `[0, input_width) × [0, input_height)`, or `None` if the cell lies
    /// completely outside the input image.
    pub const fn clipped_cell_bounds(self, col: u32, row: u32) -> Option<PixelRect> {
        let x0 = (self.origin_x as i128) + (col as i128) * (self.cell_width as i128);
        let y0 = (self.origin_y as i128) + (row as i128) * (self.cell_height as i128);
        let x1 = x0 + (self.cell_width as i128);
        let y1 = y0 + (self.cell_height as i128);
        let cx0 = if x0 < 0 { 0 } else { x0 };
        let cy0 = if y0 < 0 { 0 } else { y0 };
        let max_x = self.input_width as i128;
        let max_y = self.input_height as i128;
        let cx1 = if x1 > max_x { max_x } else { x1 };
        let cy1 = if y1 > max_y { max_y } else { y1 };
        if cx0 >= cx1 || cy0 >= cy1 {
            return None;
        }
        Some(PixelRect::new(
            cx0 as u32,
            cy0 as u32,
            (cx1 - cx0) as u32,
            (cy1 - cy0) as u32,
        ))
    }
}

/// A borrowed native numeric map, including reduced grids and strided rows.
/// The assessment owns its storage and descriptors. Undefined native samples
/// (including NaN) are preserved; scalar validity rules do not apply to samples.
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
    /// Map width in cells.
    pub const fn width(&self) -> u32 {
        self.values.width()
    }
    /// Map height in cells.
    pub const fn height(&self) -> u32 {
        self.values.height()
    }
    /// Whether this map has one cell per input pixel anchored at `(0, 0)`.
    pub const fn is_pixel_aligned(&self) -> bool {
        self.grid
            .is_pixel_aligned(self.values.width(), self.values.height())
    }
    /// Borrow row `row` as a typed slice when the plane is single-component,
    /// unshifted ([`BitPacking::Full`]), and stored as `S`.
    pub fn row_as<S: StorageSample>(&self, row: u32) -> Option<&'a [S]> {
        let fmt = self.values.format();
        if fmt.components() != 1 || fmt.packing() != BitPacking::Full {
            return None;
        }
        self.values.row_as::<S>(row).ok()
    }
    /// Borrow row `row` directly as `&[f32]` for single-component `f32` maps.
    pub fn row_f32(&self, row: u32) -> Option<&'a [f32]> {
        self.row_as::<f32>(row)
    }
    /// Iterate over all rows as typed slices with a single upfront format check.
    ///
    /// Returns `None` unless the plane is single-component, unshifted
    /// ([`BitPacking::Full`]), and stored as `S`.
    pub fn rows_as<S: StorageSample>(
        &self,
    ) -> Option<impl ExactSizeIterator<Item = &'a [S]> + DoubleEndedIterator + 'a> {
        let fmt = self.values.format();
        if fmt.components() != 1
            || fmt.packing() != BitPacking::Full
            || fmt.sample() != S::SAMPLE_TYPE
        {
            return None;
        }
        // Validate row 0 once upfront; PlaneView guarantees aligned stride for every row.
        self.values.row_as::<S>(0).ok()?;
        let values = self.values;
        Some((0..values.height()).map(move |y| {
            values
                .row_as::<S>(y)
                .expect("validated single-component plane row")
        }))
    }
    /// Iterate over all rows as `&[f32]` with a single upfront format check.
    pub fn rows_f32(
        &self,
    ) -> Option<impl ExactSizeIterator<Item = &'a [f32]> + DoubleEndedIterator + 'a> {
        self.rows_as::<f32>()
    }
    /// Read a single cell `(col, row)` exactly as `f64`.
    ///
    /// Supports single-component `f32`, `f64`, `f16`, `u8`, `i8`, `u16`, `i16`,
    /// `u32`, `i32`, and bit-packed unsigned integer planes. Returns `None` for
    /// out-of-bounds coordinates, multi-component planes, or 64-bit integers
    /// (`U64`/`I64`) that cannot convert losslessly to `f64`.
    ///
    /// Hot loops should prefer [`Self::rows_f32`] or [`Self::rows_as`] over
    /// per-cell dispatch.
    pub fn sample_f64(&self, col: u32, row: u32) -> Option<f64> {
        let fmt = self.values.format();
        if fmt.components() != 1 || col >= self.values.width() || row >= self.values.height() {
            return None;
        }
        if fmt.packing() != BitPacking::Full {
            return self.values.code_u32(col, row, 0).map(f64::from);
        }
        let c = col as usize;
        match fmt.sample() {
            SampleType::F32 => self
                .values
                .row_as::<f32>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            SampleType::F64 => self.values.row_as::<f64>(row).ok()?.get(c).copied(),
            SampleType::F16 => self
                .values
                .row_as::<F16Sample>(row)
                .ok()?
                .get(c)
                .map(|v| f64::from(v.to_f32())),
            SampleType::U8 => self
                .values
                .row_as::<u8>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            SampleType::I8 => self
                .values
                .row_as::<i8>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            SampleType::U16 => self
                .values
                .row_as::<u16>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            SampleType::I16 => self
                .values
                .row_as::<i16>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            SampleType::U32 => self
                .values
                .row_as::<u32>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            SampleType::I32 => self
                .values
                .row_as::<i32>(row)
                .ok()?
                .get(c)
                .map(|&v| f64::from(v)),
            _ => None,
        }
    }
    /// Read a single cell `(col, row)` as a nonnegative lower-is-better
    /// distortion in native units via [`Self::sample_f64`] and
    /// [`ScoreSpec::loss`].
    pub fn sample_loss_f64(&self, col: u32, row: u32) -> Option<f64> {
        self.sample_f64(col, row)
            .and_then(|value| self.spec.loss(value))
    }
}
