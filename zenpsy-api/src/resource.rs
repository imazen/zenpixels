//! Pre-allocation resource planning and algebraic memory cost models for
//! `zenpsy-api` metrics.
//!
//! Callers describe inputs with [`FrameSpec`] (no pixel buffers required) and
//! request a [`ResourcePlan`] via [`crate::plan_score`], [`crate::plan_prepare`],
//! [`crate::PreparedReference::plan_score`], or [`MetricCostProfile::plan`].
//! All reported memory figures are **metric-owned** allocations (excluding
//! caller-owned decoded input buffers).

use crate::zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, MatrixCoefficients, Orientation, PixelFormat, PixelRect,
    PlaneFormat, PlaneRole, SampleLayout, SampleType, SignalRange,
};
use crate::{ErrorKind, FrameView, MapRequest, MetricError, MetricResult, ReferenceMemory, fail};
use alloc::vec::Vec;
use core::num::NonZeroUsize;

/// Storage contiguity hint for planning unpack / copy scratch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StorageKind {
    /// Tightly packed rows with no extra row padding.
    Contiguous,
    /// Single-slab strided rows (row pitch may exceed active width).
    #[default]
    Strided,
    /// Non-contiguous banded planes requiring temporary repacking.
    Banded,
}

/// Planar descriptor carried by [`FrameLayoutSpec::Planar`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarLayoutSpec {
    inline: [PlaneFormat; 4],
    inline_len: u8,
    spilled: Option<Vec<PlaneFormat>>,
    chroma_siting: ChromaSiting,
    crop_origin: (u32, u32),
    color: Option<ColorSpace>,
    matrix: Option<MatrixCoefficients>,
    range: Option<SignalRange>,
    alpha: Option<AlphaMode>,
}

impl PlanarLayoutSpec {
    /// Construct a planar layout descriptor (up to 4 planes inline without heap allocation).
    pub fn new(planes: &[PlaneFormat]) -> Self {
        let placeholder = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
        let (mut inline, inline_len, spilled) = if planes.len() <= 4 {
            let mut arr = [placeholder; 4];
            arr[..planes.len()].copy_from_slice(planes);
            (arr, planes.len() as u8, None)
        } else {
            ([placeholder; 4], 0, Some(planes.to_vec()))
        };
        let _ = &mut inline;
        Self {
            inline,
            inline_len,
            spilled,
            chroma_siting: ChromaSiting::default(),
            crop_origin: (0, 0),
            color: None,
            matrix: None,
            range: None,
            alpha: None,
        }
    }
    /// Declared plane formats in plane index order.
    pub fn planes(&self) -> &[PlaneFormat] {
        self.spilled
            .as_deref()
            .unwrap_or(&self.inline[..usize::from(self.inline_len)])
    }
    /// Chroma siting metadata.
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }
    /// Subsampling crop origin `(x, y)`.
    pub const fn crop_origin(&self) -> (u32, u32) {
        self.crop_origin
    }
    /// Declared RGB/gray color space, if attached.
    pub fn color(&self) -> Option<&ColorSpace> {
        self.color.as_ref()
    }
    /// Declared YCbCr matrix coefficients, if attached.
    pub const fn matrix_coefficients(&self) -> Option<MatrixCoefficients> {
        self.matrix
    }
    /// Declared signal range, if attached.
    pub const fn signal_range(&self) -> Option<SignalRange> {
        self.range
    }
    /// Declared alpha mode, if attached.
    pub const fn alpha_mode(&self) -> Option<AlphaMode> {
        self.alpha
    }
}

/// Packed or planar sample layout carried by [`FrameSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant)]
pub enum FrameLayoutSpec {
    /// Interleaved packed pixels.
    Packed(PixelFormat),
    /// Separate sample planes.
    Planar(PlanarLayoutSpec),
}

/// Lightweight, allocation-free frame descriptor for pre-allocation planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameSpec {
    width: u32,
    height: u32,
    layout: FrameLayoutSpec,
    orientation: Orientation,
    storage: StorageKind,
    has_hdr: bool,
}

impl FrameSpec {
    /// Describe a packed frame.
    pub const fn packed(width: u32, height: u32, format: PixelFormat) -> Self {
        Self {
            width,
            height,
            layout: FrameLayoutSpec::Packed(format),
            orientation: Orientation::Identity,
            storage: StorageKind::Strided,
            has_hdr: false,
        }
    }
    /// Describe a planar frame.
    pub fn planar(width: u32, height: u32, planes: &[PlaneFormat]) -> Self {
        Self {
            width,
            height,
            layout: FrameLayoutSpec::Planar(PlanarLayoutSpec::new(planes)),
            orientation: Orientation::Identity,
            storage: StorageKind::Strided,
            has_hdr: false,
        }
    }
    /// Extract a planning descriptor from a live [`FrameView`] without copying pixels.
    pub fn from_frame(frame: &FrameView<'_>) -> Self {
        let has_hdr = !frame.hdr().is_empty();
        match frame {
            FrameView::Packed(p) => Self {
                width: p.width(),
                height: p.height(),
                layout: FrameLayoutSpec::Packed(p.format().clone()),
                orientation: p.orientation(),
                storage: if p.is_contiguous() {
                    StorageKind::Contiguous
                } else if p.as_strided().is_some() {
                    StorageKind::Strided
                } else {
                    StorageKind::Banded
                },
                has_hdr,
            },
            FrameView::Planar(p) => {
                let mut fmts = [PlaneFormat::new(PlaneRole::Y, SampleType::U8); 4];
                let mut spec = if p.planes().len() <= 4 {
                    for (i, pl) in p.planes().iter().enumerate() {
                        fmts[i] = pl.format();
                    }
                    Self::planar(p.width(), p.height(), &fmts[..p.planes().len()])
                } else {
                    let v: Vec<PlaneFormat> = p.planes().iter().map(|pl| pl.format()).collect();
                    Self::planar(p.width(), p.height(), &v)
                };
                let all_strided = p.planes().iter().all(|pl| pl.as_strided().is_some());
                let all_contiguous = p.planes().iter().all(|pl| {
                    pl.as_strided().is_some_and(|(_, stride)| {
                        stride == pl.width() as usize * pl.format().sample().byte_size()
                    })
                });
                spec.storage = if !all_strided {
                    StorageKind::Banded
                } else if all_contiguous {
                    StorageKind::Contiguous
                } else {
                    StorageKind::Strided
                };
                spec.orientation = p.orientation();
                spec.has_hdr = has_hdr;
                spec = spec
                    .with_chroma_siting(p.chroma_siting())
                    .with_crop_origin(p.crop_origin());
                if let Some(c) = p.color() {
                    spec = spec.with_color(c.clone());
                }
                if let Some(m) = p.matrix_coefficients() {
                    spec = spec.with_matrix(m);
                }
                if let Some(r) = p.effective_range() {
                    spec = spec.with_range(r);
                }
                if let Some(a) = p.effective_alpha() {
                    spec = spec.with_alpha(a);
                }
                spec
            }
        }
    }
    /// Storage width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }
    /// Storage height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }
    /// Storage `(width, height)` in pixels.
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
    /// Checked total pixel count `width * height`.
    pub const fn pixels(&self) -> Option<u64> {
        (self.width as u64).checked_mul(self.height as u64)
    }
    /// Packed or planar layout details.
    pub const fn layout(&self) -> &FrameLayoutSpec {
        &self.layout
    }
    /// Pending orientation tag.
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }
    /// Storage contiguity hint.
    pub const fn storage(&self) -> StorageKind {
        self.storage
    }
    /// Whether HDR mastering/content-light metadata is attached.
    pub const fn has_hdr(&self) -> bool {
        self.has_hdr
    }
    /// True if this descriptor is 3-plane full-resolution linear BT.709 `f32` R/G/B.
    pub fn is_linear_srgb_f32_planar(&self) -> bool {
        let FrameLayoutSpec::Planar(p) = &self.layout else {
            return false;
        };
        p.color() == Some(&ColorSpace::LINEAR_SRGB)
            && p.planes().len() == 3
            && p.matrix_coefficients().is_none()
            && p.signal_range().is_none_or(|r| r == SignalRange::Full)
            && p.alpha_mode().is_none_or(|a| a == AlphaMode::None)
            && p.planes()[0] == PlaneFormat::new(PlaneRole::R, SampleType::F32)
            && p.planes()[1] == PlaneFormat::new(PlaneRole::G, SampleType::F32)
            && p.planes()[2] == PlaneFormat::new(PlaneRole::B, SampleType::F32)
    }
    /// Return a copy with updated `(width, height)`.
    pub const fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }
    /// Return a copy with updated pending orientation.
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }
    /// Return a copy with updated storage contiguity hint.
    pub const fn with_storage(mut self, storage: StorageKind) -> Self {
        self.storage = storage;
        self
    }
    /// Mark whether HDR mastering/content-light metadata is attached.
    pub const fn with_hdr(mut self, has_hdr: bool) -> Self {
        self.has_hdr = has_hdr;
        self
    }
    /// Attach a planar color space (no-op on packed descriptors).
    pub fn with_color(mut self, color: ColorSpace) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.color = Some(color);
        }
        self
    }
    /// Attach planar matrix coefficients (no-op on packed descriptors).
    pub const fn with_matrix(mut self, matrix: MatrixCoefficients) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.matrix = Some(matrix);
        }
        self
    }
    /// Attach planar signal range (no-op on packed descriptors).
    pub const fn with_range(mut self, range: SignalRange) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.range = Some(range);
        }
        self
    }
    /// Attach planar alpha mode (no-op on packed descriptors).
    pub const fn with_alpha(mut self, alpha: AlphaMode) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.alpha = Some(alpha);
        }
        self
    }
    /// Attach planar chroma siting (no-op on packed descriptors).
    pub const fn with_chroma_siting(mut self, siting: ChromaSiting) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.chroma_siting = siting;
        }
        self
    }
    /// Attach planar subsampling crop origin (no-op on packed descriptors).
    pub const fn with_crop_origin(mut self, origin: (u32, u32)) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.crop_origin = origin;
        }
        self
    }
}

/// Metric operation described by a [`ResourcePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OperationKind {
    /// One-shot cold evaluation.
    Evaluate,
    /// Reusable reference preparation.
    PrepareReference,
    /// Candidate evaluation against a prepared reference.
    WarmEvaluate,
    /// Sub-region preparation borrowing a prepared reference.
    PrepareRegion {
        /// Target rectangle within the parent reference.
        region: PixelRect,
    },
    /// Candidate evaluation against a prepared region.
    WarmRegionEvaluate {
        /// Region rectangle within the parent reference.
        region: PixelRect,
    },
    /// Incremental full-frame patch session setup.
    PreparePatchSession,
    /// Dirty-rectangle probe/apply against a live patch session.
    PatchProbe {
        /// Dirty rectangle within the full frame.
        region: PixelRect,
    },
    /// Single-frame visual-importance / semantic cue extraction ([`crate::cues::CueModel`]).
    AnalyzeCues,
}

/// Whether caller expects owned output buffers or borrowed lending callbacks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputDelivery {
    /// Owned `Evaluation` (allocates owned map copies when maps are requested).
    #[default]
    Owned,
    /// Callback lending (`with_evaluation`, avoids owned map copies).
    Lending,
}

/// Pre-allocation planning request describing inputs, maps, delivery, and
/// threading/concurrency constraints.
#[derive(Clone, Debug)]
pub struct ResourceQuery<'a> {
    reference: FrameSpec,
    candidate: Option<FrameSpec>,
    map_request: MapRequest<'a>,
    delivery: OutputDelivery,
    max_pixels: Option<u64>,
    max_threads: Option<NonZeroUsize>,
    concurrency: NonZeroUsize,
}

impl<'a> ResourceQuery<'a> {
    /// Create a default score-only, owned-delivery, single-lane planning query.
    pub const fn new(reference: FrameSpec) -> Self {
        Self {
            reference,
            candidate: None,
            map_request: MapRequest::None,
            delivery: OutputDelivery::Owned,
            max_pixels: None,
            max_threads: None,
            concurrency: NonZeroUsize::MIN,
        }
    }
    /// Specify a candidate descriptor distinct from `reference`.
    pub fn with_candidate(mut self, candidate: FrameSpec) -> Self {
        self.candidate = Some(candidate);
        self
    }
    /// Clone this query with a replacement reference descriptor (dropping `candidate`).
    pub fn with_reference_spec(&self, reference: FrameSpec) -> Self {
        Self {
            reference,
            candidate: None,
            map_request: self.map_request,
            delivery: self.delivery,
            max_pixels: self.max_pixels,
            max_threads: self.max_threads,
            concurrency: self.concurrency,
        }
    }
    /// Request the metric's native diagnostic map.
    pub const fn with_native_map(mut self) -> Self {
        self.map_request = MapRequest::Native;
        self
    }
    /// Request a specific diagnostic map key.
    pub fn with_map<'b>(self, key: &'b str) -> ResourceQuery<'b>
    where
        'a: 'b,
    {
        self.with_map_request(MapRequest::Named(key))
    }
    /// Request multiple diagnostic map keys in one pass.
    pub fn with_maps<'b>(self, keys: &'b [&'b str]) -> ResourceQuery<'b>
    where
        'a: 'b,
    {
        self.with_map_request(MapRequest::NamedSet(keys))
    }
    /// Set an explicit [`MapRequest`].
    pub fn with_map_request<'b>(self, map_request: MapRequest<'b>) -> ResourceQuery<'b> {
        ResourceQuery {
            reference: self.reference,
            candidate: self.candidate,
            map_request,
            delivery: self.delivery,
            max_pixels: self.max_pixels,
            max_threads: self.max_threads,
            concurrency: self.concurrency,
        }
    }
    /// Choose owned vs lending output delivery.
    pub const fn with_delivery(mut self, delivery: OutputDelivery) -> Self {
        self.delivery = delivery;
        self
    }
    /// Apply an active-pixel limit matching [`crate::EvalOpts::with_max_pixels`].
    pub const fn with_max_pixels(mut self, limit: u64) -> Self {
        self.max_pixels = Some(limit);
        self
    }
    /// Apply an advisory worker-thread ceiling matching [`crate::EvalOpts::with_max_threads`].
    pub const fn with_max_threads(mut self, threads: NonZeroUsize) -> Self {
        self.max_threads = Some(threads);
        self
    }
    /// Number of simultaneous warm evaluations expected to share one prepared reference.
    pub const fn with_concurrency(mut self, lanes: NonZeroUsize) -> Self {
        self.concurrency = lanes;
        self
    }
    /// Reference frame descriptor.
    pub const fn reference(&self) -> &FrameSpec {
        &self.reference
    }
    /// Explicit candidate frame descriptor, if provided.
    pub const fn candidate(&self) -> Option<&FrameSpec> {
        self.candidate.as_ref()
    }
    /// Candidate descriptor, defaulting to `reference` when omitted.
    pub const fn effective_candidate(&self) -> &FrameSpec {
        match &self.candidate {
            Some(c) => c,
            None => &self.reference,
        }
    }
    /// Requested diagnostic map mode.
    pub const fn map_request(&self) -> MapRequest<'a> {
        self.map_request
    }
    /// Requested output delivery mode.
    pub const fn delivery(&self) -> OutputDelivery {
        self.delivery
    }
    /// Configured active-pixel limit, if any.
    pub const fn max_pixels(&self) -> Option<u64> {
        self.max_pixels
    }
    /// Configured worker-thread ceiling, if any.
    pub const fn max_threads(&self) -> Option<NonZeroUsize> {
        self.max_threads
    }
    /// Configured concurrent warm-eval lane count.
    pub const fn concurrency(&self) -> NonZeroUsize {
        self.concurrency
    }
}

/// Memory quantity distinguishing unknown, exact, and conservatively bounded bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryAmount {
    /// Not modeled; callers must not treat unknown as zero.
    #[default]
    Unknown,
    /// Exact known byte count (for example `0` for zero-copy operations).
    Exact(u64),
    /// Typical estimate paired with a conservative upper bound (`upper_bound >= estimate`).
    Bounded {
        /// Expected typical byte count.
        estimate: u64,
        /// Conservative upper bound (`>= estimate`).
        upper_bound: u64,
    },
}

impl MemoryAmount {
    /// Exact zero bytes.
    pub const ZERO: Self = Self::Exact(0);
    /// Construct an exact byte count.
    pub const fn exact(bytes: u64) -> Self {
        Self::Exact(bytes)
    }
    /// Construct a bounded byte estimate, clamping `upper_bound >= estimate`.
    pub const fn bounded(estimate: u64, upper_bound: u64) -> Self {
        Self::Bounded {
            estimate,
            upper_bound: if upper_bound < estimate {
                estimate
            } else {
                upper_bound
            },
        }
    }
    /// True if this quantity is [`Self::Unknown`].
    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }
    /// Typical estimate in bytes, or `None` when unknown.
    pub const fn estimate_bytes(self) -> Option<u64> {
        match self {
            Self::Unknown => None,
            Self::Exact(n) => Some(n),
            Self::Bounded { estimate, .. } => Some(estimate),
        }
    }
    /// Conservative upper bound in bytes, or `None` when unknown.
    pub const fn upper_bound_bytes(self) -> Option<u64> {
        match self {
            Self::Unknown => None,
            Self::Exact(n) => Some(n),
            Self::Bounded { upper_bound, .. } => Some(upper_bound),
        }
    }
    /// Saturating addition; propagates [`Self::Unknown`].
    pub const fn saturating_add(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Exact(a), Self::Exact(b)) => Self::Exact(a.saturating_add(b)),
            (a, b) => match (
                a.estimate_bytes(),
                b.estimate_bytes(),
                a.upper_bound_bytes(),
                b.upper_bound_bytes(),
            ) {
                (Some(ea), Some(eb), Some(ua), Some(ub)) => {
                    Self::bounded(ea.saturating_add(eb), ua.saturating_add(ub))
                }
                _ => Self::Unknown,
            },
        }
    }
    /// Elementwise maximum envelope; propagates [`Self::Unknown`].
    pub const fn max_envelope(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Exact(a), Self::Exact(b)) => Self::Exact(if a > b { a } else { b }),
            (a, b) => match (
                a.estimate_bytes(),
                b.estimate_bytes(),
                a.upper_bound_bytes(),
                b.upper_bound_bytes(),
            ) {
                (Some(ea), Some(eb), Some(ua), Some(ub)) => {
                    Self::bounded(if ea > eb { ea } else { eb }, if ua > ub { ua } else { ub })
                }
                _ => Self::Unknown,
            },
        }
    }
    /// Saturating integer multiplication (`0 * Unknown == Exact(0)`).
    pub const fn saturating_mul(self, factor: u64) -> Self {
        if factor == 0 {
            return Self::ZERO;
        }
        match self {
            Self::Unknown => Self::Unknown,
            Self::Exact(n) => Self::Exact(n.saturating_mul(factor)),
            Self::Bounded {
                estimate,
                upper_bound,
            } => Self::bounded(
                estimate.saturating_mul(factor),
                upper_bound.saturating_mul(factor),
            ),
        }
    }
}

/// Host RAM and device (VRAM) memory pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryFootprint {
    host: MemoryAmount,
    device: MemoryAmount,
}

impl MemoryFootprint {
    /// Exact zero host and device bytes.
    pub const ZERO: Self = Self::new(MemoryAmount::ZERO, MemoryAmount::ZERO);
    /// Unknown host and device bytes.
    pub const UNKNOWN: Self = Self::new(MemoryAmount::Unknown, MemoryAmount::Unknown);
    /// Construct a host-only footprint (`device = Exact(0)`).
    pub const fn host_only(host: MemoryAmount) -> Self {
        Self::new(host, MemoryAmount::ZERO)
    }
    /// Construct a footprint with both host and device amounts.
    pub const fn new(host: MemoryAmount, device: MemoryAmount) -> Self {
        Self { host, device }
    }
    /// Host RAM quantity.
    pub const fn host(self) -> MemoryAmount {
        self.host
    }
    /// Device (VRAM) quantity.
    pub const fn device(self) -> MemoryAmount {
        self.device
    }
    /// Saturating sum across host and device independently.
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self::new(
            self.host.saturating_add(rhs.host),
            self.device.saturating_add(rhs.device),
        )
    }
    /// Componentwise maximum envelope.
    pub const fn max_envelope(self, rhs: Self) -> Self {
        Self::new(
            self.host.max_envelope(rhs.host),
            self.device.max_envelope(rhs.device),
        )
    }
}

/// Phase-separated, metric-owned pre-allocation resource plan.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourcePlan {
    operation: OperationKind,
    context_init: MemoryFootprint,
    prepare_peak: MemoryFootprint,
    retained: MemoryFootprint,
    eval_scratch: MemoryFootprint,
    output: MemoryFootprint,
    wall_ms: Option<u64>,
    concurrency: u32,
    max_scaling_threads: u16,
}

impl ResourcePlan {
    /// Construct an unmodeled plan (all memory fields unknown).
    pub const fn unknown(operation: OperationKind) -> Self {
        Self {
            operation,
            context_init: MemoryFootprint::ZERO,
            prepare_peak: MemoryFootprint::UNKNOWN,
            retained: MemoryFootprint::UNKNOWN,
            eval_scratch: MemoryFootprint::UNKNOWN,
            output: MemoryFootprint::UNKNOWN,
            wall_ms: None,
            concurrency: 1,
            max_scaling_threads: 1,
        }
    }
    /// Construct a modeled plan with zeroed phases.
    pub const fn modeled(operation: OperationKind) -> Self {
        Self {
            operation,
            context_init: MemoryFootprint::ZERO,
            prepare_peak: MemoryFootprint::ZERO,
            retained: MemoryFootprint::ZERO,
            eval_scratch: MemoryFootprint::ZERO,
            output: MemoryFootprint::ZERO,
            wall_ms: None,
            concurrency: 1,
            max_scaling_threads: 1,
        }
    }
    /// Planned operation kind.
    pub const fn operation(&self) -> OperationKind {
        self.operation
    }
    /// One-time process/context initialization memory (charged once per process).
    pub const fn context_init(&self) -> MemoryFootprint {
        self.context_init
    }
    /// Peak working memory during preparation (inclusive of [`Self::retained`]).
    pub const fn prepare_peak(&self) -> MemoryFootprint {
        self.prepare_peak
    }
    /// Persistent reference/session cache retained after preparation.
    pub const fn retained(&self) -> MemoryFootprint {
        self.retained
    }
    /// Per-lane transient working memory for one evaluation or patch probe.
    pub const fn eval_scratch(&self) -> MemoryFootprint {
        self.eval_scratch
    }
    /// Per-lane owned output memory (`ZERO` for score-only or lending delivery).
    pub const fn output(&self) -> MemoryFootprint {
        self.output
    }
    /// Advisory reference wall time in milliseconds, if modeled.
    pub const fn wall_ms(&self) -> Option<u64> {
        self.wall_ms
    }
    /// Concurrency lane count reflected in this plan.
    pub const fn concurrency(&self) -> u32 {
        self.concurrency
    }
    /// Threading scaling knee (`1` = serial, `>1` = parallel worker cap).
    pub const fn max_scaling_threads(&self) -> u16 {
        self.max_scaling_threads
    }
    /// Set one-time process/context initialization memory.
    pub const fn with_context_init(mut self, bytes: MemoryFootprint) -> Self {
        self.context_init = bytes;
        self
    }
    /// Set peak preparation memory (inclusive of `retained`).
    pub const fn with_prepare_peak(mut self, bytes: MemoryFootprint) -> Self {
        self.prepare_peak = bytes;
        self
    }
    /// Set persistent retained cache memory.
    pub const fn with_retained(mut self, bytes: MemoryFootprint) -> Self {
        self.retained = bytes;
        self
    }
    /// Set per-lane transient evaluation scratch memory.
    pub const fn with_eval_scratch(mut self, bytes: MemoryFootprint) -> Self {
        self.eval_scratch = bytes;
        self
    }
    /// Set per-lane owned output memory.
    pub const fn with_output(mut self, bytes: MemoryFootprint) -> Self {
        self.output = bytes;
        self
    }
    /// Set advisory wall time in milliseconds.
    pub const fn with_wall_ms(mut self, ms: u64) -> Self {
        self.wall_ms = Some(ms);
        self
    }
    /// Set concurrency lane count.
    pub const fn with_concurrency(mut self, lanes: u32) -> Self {
        self.concurrency = if lanes == 0 { 1 } else { lanes };
        self
    }
    /// Set parallel worker scaling knee (`1` = serial).
    pub const fn with_max_scaling_threads(mut self, threads: u16) -> Self {
        self.max_scaling_threads = if threads == 0 { 1 } else { threads };
        self
    }
    /// Combined host bytes for `lanes` simultaneous evaluations.
    pub const fn total_host_bytes_for_concurrency(&self, lanes: u32) -> MemoryAmount {
        let per_lane = self.eval_scratch.host.saturating_add(self.output.host);
        let eval_total = self
            .retained
            .host
            .saturating_add(per_lane.saturating_mul(lanes as u64));
        self.prepare_peak.host.max_envelope(eval_total)
    }
    /// Combined device bytes for `lanes` simultaneous evaluations.
    pub const fn total_device_bytes_for_concurrency(&self, lanes: u32) -> MemoryAmount {
        let per_lane = self.eval_scratch.device.saturating_add(self.output.device);
        let eval_total = self
            .retained
            .device
            .saturating_add(per_lane.saturating_mul(lanes as u64));
        self.prepare_peak.device.max_envelope(eval_total)
    }
    /// Combined peak host bytes for preparing one reference and running `lanes`
    /// simultaneous warm evaluations against it.
    pub const fn combined_prepare_and_eval_host(
        prep: &Self,
        eval: &Self,
        lanes: u32,
    ) -> MemoryAmount {
        let per_lane = eval.eval_scratch.host.saturating_add(eval.output.host);
        let warm_peak = prep
            .retained
            .host
            .saturating_add(per_lane.saturating_mul(lanes as u64));
        prep.prepare_peak.host.max_envelope(warm_peak)
    }
}

/// Adaptive multiscale pyramid geometry shared across all phases of a metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScaleLayout {
    /// Maximum pyramid levels (`1..=16`).
    pub max_scales: u8,
    /// Adaptive cutoff: stop adding scale `k >= 1` once `min(w_{k-1}, h_{k-1}) < min_scale_dim` (`0` = fixed).
    pub min_scale_dim: u16,
    /// Minimum input clamp applied to `(w, h)` before scale 0 (`0` = none).
    pub min_input_dim: u16,
    /// Per-scale row alignment in pixels (`1`, `16` SIMD, `64` GPU 256B f32 pitch).
    pub row_align_px: u16,
}

impl ScaleLayout {
    /// Single-scale unaligned layout.
    pub const SINGLE: Self = Self::new(1, 0, 0, 1);

    /// Construct a validated pyramid geometry descriptor.
    pub const fn new(
        max_scales: u8,
        min_scale_dim: u16,
        min_input_dim: u16,
        row_align_px: u16,
    ) -> Self {
        Self {
            max_scales: if max_scales == 0 {
                1
            } else if max_scales > 16 {
                16
            } else {
                max_scales
            },
            min_scale_dim,
            min_input_dim,
            row_align_px: if row_align_px == 0 { 1 } else { row_align_px },
        }
    }

    #[inline]
    const fn align(v: u64, align: u64) -> Option<u64> {
        if align <= 1 {
            return Some(v);
        }
        match v.checked_add(align - 1) {
            Some(rem) => Some((rem / align) * align),
            None => None,
        }
    }

    /// Evaluate active-scale pixel areas and capped strip/tile areas for `(w, h)`.
    pub const fn geometry(
        self,
        w: u64,
        h: u64,
        strip_rows: u16,
        tile_cols: u16,
    ) -> Option<ScaleGeometry> {
        let floor = self.min_input_dim as u64;
        let (mut cw, mut ch) = (
            if w < floor { floor } else { w },
            if h < floor { floor } else { h },
        );
        let align = self.row_align_px as u64;
        let Some(scale0_w) = Self::align(cw, align) else {
            return None;
        };
        let scale0_h = ch;
        let (mut scale_px, mut strip0_px, mut strip_all_px, mut active, mut k) =
            ([0u64; 4], 0u64, 0u64, 0u8, 0u8);
        while k < self.max_scales {
            let (Some(aw), true) = (Self::align(cw, align), true) else {
                return None;
            };
            let Some(px) = aw.checked_mul(ch) else {
                return None;
            };
            let bucket = if k < 3 { k as usize } else { 3 };
            let Some(sum) = scale_px[bucket].checked_add(px) else {
                return None;
            };
            scale_px[bucket] = sum;
            if strip_rows > 0 {
                let sh = if ch < strip_rows as u64 {
                    ch
                } else {
                    strip_rows as u64
                };
                let sw = if tile_cols > 0 {
                    let tw = if cw < tile_cols as u64 {
                        cw
                    } else {
                        tile_cols as u64
                    };
                    let Some(atw) = Self::align(tw, align) else {
                        return None;
                    };
                    atw
                } else {
                    aw
                };
                let Some(spx) = sw.checked_mul(sh) else {
                    return None;
                };
                if k == 0 {
                    strip0_px = spx;
                }
                let Some(sa) = strip_all_px.checked_add(spx) else {
                    return None;
                };
                strip_all_px = sa;
            }
            active += 1;
            let min_dim = if cw < ch { cw } else { ch };
            if self.min_scale_dim > 0 && min_dim < self.min_scale_dim as u64 {
                break;
            }
            cw = cw.div_ceil(2);
            ch = ch.div_ceil(2);
            k += 1;
        }
        Some(ScaleGeometry {
            scale0_w,
            scale0_h,
            scale_px,
            strip0_px,
            strip_all_px,
            active_scales: active,
        })
    }
}

/// Evaluated adaptive pyramid & strip geometry for one `(width, height)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleGeometry {
    /// Aligned scale-0 width in pixels.
    pub scale0_w: u64,
    /// Scale-0 height in pixels.
    pub scale0_h: u64,
    /// Active pixel areas `[scale0, scale1, scale2, sum(scale 3..)]`.
    pub scale_px: [u64; 4],
    /// Capped strip/tile pixel area at scale 0 (`0` if `strip_rows == 0`).
    pub strip0_px: u64,
    /// Capped strip/tile pixel area summed across all active scales.
    pub strip_all_px: u64,
    /// Number of active pyramid levels.
    pub active_scales: u8,
}

impl ScaleGeometry {
    /// Total aligned pixels across all active scales.
    pub const fn total_pyramid_px(self) -> Option<u64> {
        let Some(a) = self.scale_px[0].checked_add(self.scale_px[1]) else {
            return None;
        };
        let Some(b) = a.checked_add(self.scale_px[2]) else {
            return None;
        };
        b.checked_add(self.scale_px[3])
    }
}

/// Non-negative algebraic memory law supporting adaptive multiscale pyramids,
/// nonsymmetric per-scale plane counts (`[scale0, scale1, scale2, tail_3+]`),
/// 1D row/column rings, capped strips/2D tiles, and parallel worker scaling.
///
/// Pixel byte rates use `q8` fixed point (`bytes_per_pixel * 256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryFormula {
    /// Constant overhead in bytes.
    pub fixed_bytes: u64,
    /// `O(w_0)` row-streaming ring / fixed-height strip bytes per column.
    pub per_col_bytes: u32,
    /// `O(h_0)` column/vertical ring bytes per row.
    pub per_row_bytes: u32,
    /// Nonsymmetric per-scale `q8` bytes/pixel `[scale0, scale1, scale2, tail_3+]`.
    pub scale_bpp_q8: [u32; 4],
    /// Capped strip height in rows (`0` = unused).
    pub strip_rows: u16,
    /// Capped 2D tile width in columns (`0` = full-width row strip).
    pub tile_cols: u16,
    /// Scale-0 capped strip/tile `q8` bytes/pixel.
    pub strip_scale0_bpp_q8: u32,
    /// All-active-scales capped strip/tile `q8` bytes/pixel.
    pub strip_all_bpp_q8: u32,
    /// Per-extra-worker constant bytes (`threads > 1`).
    pub worker_fixed_bytes: u64,
    /// Per-extra-worker `O(w_0)` bytes (`threads > 1`).
    pub worker_per_col_bytes: u32,
    /// Per-extra-worker strip/tile `q8` bytes/pixel (`threads > 1`).
    pub worker_strip_bpp_q8: u32,
    /// Per-extra-worker active-pyramid `q8` bytes/pixel (`threads > 1`).
    pub worker_px_bpp_q8: u32,
    /// Minimum frame pixel count (`w * h`) before parallel worker scaling activates (`0` = always).
    pub parallel_min_pixels: u64,
    /// Hard cap on total extra-worker bytes (`0` = uncapped; e.g. bounded strip job queue).
    pub worker_cap_bytes: u64,
    /// Conservative upper-bound percentage margin (`upper = est * (100 + pct)/100 + slack`).
    pub bound_margin_pct: u16,
    /// Conservative additive slack floor in bytes.
    pub bound_slack_bytes: u64,
}

impl MemoryFormula {
    /// Exact zero-byte formula.
    pub const ZERO: Self = Self {
        fixed_bytes: 0,
        per_col_bytes: 0,
        per_row_bytes: 0,
        scale_bpp_q8: [0; 4],
        strip_rows: 0,
        tile_cols: 0,
        strip_scale0_bpp_q8: 0,
        strip_all_bpp_q8: 0,
        worker_fixed_bytes: 0,
        worker_per_col_bytes: 0,
        worker_strip_bpp_q8: 0,
        worker_px_bpp_q8: 0,
        parallel_min_pixels: 0,
        worker_cap_bytes: 0,
        bound_margin_pct: 0,
        bound_slack_bytes: 0,
    };
    /// Convert whole bytes/pixel to `q8` fixed point (`bpp * 256`).
    pub const fn bpp(bytes_per_pixel: u32) -> u32 {
        bytes_per_pixel.saturating_mul(256)
    }
    /// True if every coefficient and slack is zero.
    pub const fn is_zero(&self) -> bool {
        self.fixed_bytes == 0
            && self.per_col_bytes == 0
            && self.per_row_bytes == 0
            && self.scale_bpp_q8[0] == 0
            && self.scale_bpp_q8[1] == 0
            && self.scale_bpp_q8[2] == 0
            && self.scale_bpp_q8[3] == 0
            && self.strip_scale0_bpp_q8 == 0
            && self.strip_all_bpp_q8 == 0
            && self.worker_fixed_bytes == 0
            && self.worker_per_col_bytes == 0
            && self.worker_strip_bpp_q8 == 0
            && self.worker_px_bpp_q8 == 0
            && self.bound_slack_bytes == 0
    }
    /// Set constant fixed bytes.
    pub const fn with_fixed(mut self, bytes: u64) -> Self {
        self.fixed_bytes = bytes;
        self
    }
    /// Set 1D row (`O(w)`) and column (`O(h)`) byte rates.
    pub const fn with_linear(mut self, per_col_bytes: u32, per_row_bytes: u32) -> Self {
        self.per_col_bytes = per_col_bytes;
        self.per_row_bytes = per_row_bytes;
        self
    }
    /// Set scale-0 `q8` bytes/pixel.
    pub const fn with_scale0_q8(mut self, bpp_q8: u32) -> Self {
        self.scale_bpp_q8 = [bpp_q8, 0, 0, 0];
        self
    }
    /// Set uniform `q8` bytes/pixel across all active pyramid scales.
    pub const fn with_all_scales_q8(mut self, bpp_q8: u32) -> Self {
        self.scale_bpp_q8 = [bpp_q8; 4];
        self
    }
    /// Set nonsymmetric per-scale `q8` bytes/pixel `[scale0, scale1, scale2, tail_3+]`.
    pub const fn with_scales_q8(mut self, scale_bpp_q8: [u32; 4]) -> Self {
        self.scale_bpp_q8 = scale_bpp_q8;
        self
    }
    /// Set capped strip/2D-tile geometry and `q8` byte rates.
    pub const fn with_strip(
        mut self,
        strip_rows: u16,
        tile_cols: u16,
        strip_scale0_bpp_q8: u32,
        strip_all_bpp_q8: u32,
    ) -> Self {
        self.strip_rows = strip_rows;
        self.tile_cols = tile_cols;
        self.strip_scale0_bpp_q8 = strip_scale0_bpp_q8;
        self.strip_all_bpp_q8 = strip_all_bpp_q8;
        self
    }
    /// Set per-extra-worker scaling terms for parallel thread execution (`threads > 1`).
    pub const fn with_worker_scaling(
        mut self,
        fixed_bytes: u64,
        per_col_bytes: u32,
        strip_bpp_q8: u32,
        px_bpp_q8: u32,
    ) -> Self {
        self.worker_fixed_bytes = fixed_bytes;
        self.worker_per_col_bytes = per_col_bytes;
        self.worker_strip_bpp_q8 = strip_bpp_q8;
        self.worker_px_bpp_q8 = px_bpp_q8;
        self
    }
    /// Set parallel activation threshold (`parallel_min_pixels`) and hard cap
    /// on total extra-worker memory (`worker_cap_bytes`, `0` = uncapped).
    pub const fn with_worker_limits(
        mut self,
        parallel_min_pixels: u64,
        worker_cap_bytes: u64,
    ) -> Self {
        self.parallel_min_pixels = parallel_min_pixels;
        self.worker_cap_bytes = worker_cap_bytes;
        self
    }
    /// Set conservative upper-bound percentage margin and additive slack floor.
    pub const fn with_bound(mut self, margin_pct: u16, slack_bytes: u64) -> Self {
        self.bound_margin_pct = margin_pct;
        self.bound_slack_bytes = slack_bytes;
        self
    }

    #[inline]
    const fn mul_q8(px: u64, bpp_q8: u32) -> Option<u64> {
        let Some(prod) = (px as u128).checked_mul(bpp_q8 as u128) else {
            return None;
        };
        let bytes = prod.div_ceil(256);
        if bytes > u64::MAX as u128 {
            None
        } else {
            Some(bytes as u64)
        }
    }

    #[inline]
    const fn add_q8(total: u64, px: u64, bpp_q8: u32) -> Option<u64> {
        if bpp_q8 == 0 || px == 0 {
            return Some(total);
        }
        match Self::mul_q8(px, bpp_q8) {
            Some(s) => total.checked_add(s),
            None => None,
        }
    }

    /// Evaluate exact point estimate in bytes for `(w, h)` at `threads` (`>= 1`).
    pub const fn eval_bytes(
        &self,
        layout: ScaleLayout,
        w: u64,
        h: u64,
        threads: u16,
    ) -> Option<u64> {
        if self.is_zero() {
            return Some(0);
        }
        let Some(g) = layout.geometry(w, h, self.strip_rows, self.tile_cols) else {
            return None;
        };
        let (Some(c), Some(r)) = (
            g.scale0_w.checked_mul(self.per_col_bytes as u64),
            g.scale0_h.checked_mul(self.per_row_bytes as u64),
        ) else {
            return None;
        };
        let Some(t0) = self.fixed_bytes.checked_add(c) else {
            return None;
        };
        let Some(mut total) = t0.checked_add(r) else {
            return None;
        };
        let mut i = 0;
        while i < 4 {
            let Some(t) = Self::add_q8(total, g.scale_px[i], self.scale_bpp_q8[i]) else {
                return None;
            };
            total = t;
            i += 1;
        }
        let Some(t) = Self::add_q8(total, g.strip0_px, self.strip_scale0_bpp_q8) else {
            return None;
        };
        let Some(t) = Self::add_q8(t, g.strip_all_px, self.strip_all_bpp_q8) else {
            return None;
        };
        total = t;
        let extra =
            if self.parallel_min_pixels > 0 && w.saturating_mul(h) < self.parallel_min_pixels {
                0
            } else {
                threads.saturating_sub(1) as u64
            };
        if extra > 0 {
            let Some(wc) = g.scale0_w.checked_mul(self.worker_per_col_bytes as u64) else {
                return None;
            };
            let Some(mut pw) = self.worker_fixed_bytes.checked_add(wc) else {
                return None;
            };
            let strip_area = if g.strip_all_px > 0 {
                g.strip_all_px
            } else {
                g.scale_px[0]
            };
            let Some(p) = Self::add_q8(pw, strip_area, self.worker_strip_bpp_q8) else {
                return None;
            };
            pw = p;
            if self.worker_px_bpp_q8 > 0 {
                let Some(pyr) = g.total_pyramid_px() else {
                    return None;
                };
                let Some(p) = Self::add_q8(pw, pyr, self.worker_px_bpp_q8) else {
                    return None;
                };
                pw = p;
            }
            let Some(raw_w_total) = pw.checked_mul(extra) else {
                return None;
            };
            let w_total = if self.worker_cap_bytes > 0 && raw_w_total > self.worker_cap_bytes {
                self.worker_cap_bytes
            } else {
                raw_w_total
            };
            let Some(t) = total.checked_add(w_total) else {
                return None;
            };
            total = t;
        }
        Some(total)
    }

    /// Evaluate typical estimate (at `est_threads`) and conservative upper bound
    /// (at `bound_threads`).
    pub const fn eval(
        &self,
        layout: ScaleLayout,
        w: u64,
        h: u64,
        est_threads: u16,
        bound_threads: u16,
    ) -> Option<MemoryAmount> {
        if self.is_zero() {
            return Some(MemoryAmount::ZERO);
        }
        let (Some(est), Some(bnd_base)) = (
            self.eval_bytes(layout, w, h, est_threads),
            self.eval_bytes(layout, w, h, bound_threads),
        ) else {
            return None;
        };
        let margin = ((bnd_base as u128) * (self.bound_margin_pct as u128)).div_ceil(100);
        let upper = (bnd_base as u128)
            .saturating_add(margin)
            .saturating_add(self.bound_slack_bytes as u128);
        let upper_u64 = if upper > u64::MAX as u128 {
            u64::MAX
        } else {
            upper as u64
        };
        if self.bound_margin_pct == 0 && self.bound_slack_bytes == 0 && est == upper_u64 {
            Some(MemoryAmount::Exact(est))
        } else {
            Some(MemoryAmount::bounded(est, upper_u64))
        }
    }
}

/// Complete, `const`-constructible cost profile for one discrete metric configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MetricCostProfile {
    scale_layout: ScaleLayout,
    min_size: (u32, u32),
    max_dim: u32,
    supports_thread_limit: bool,
    max_scaling_threads: u16,
    region_retains_parent_cache: bool,
    patch_halo_px: u16,
    context_init: MemoryFootprint,
    prepare_peak_host: MemoryFormula,
    retained_host: MemoryFormula,
    eval_scratch_host: MemoryFormula,
    prepare_peak_device: MemoryFormula,
    retained_device: MemoryFormula,
    eval_scratch_device: MemoryFormula,
    cold_eval_host: MemoryFormula,
    cold_eval_device: MemoryFormula,
    cold_eval_ns_per_px: u32,
    packed_rgb8_delta: MemoryFormula,
    packed_rgbf32_delta: MemoryFormula,
    banded_planar_delta: MemoryFormula,
    map_scratch_delta_host: MemoryFormula,
    map_scratch_delta_device: MemoryFormula,
    map_owned_output_bpp_q8: u32,
    patch_session_prepare_peak_host: MemoryFormula,
    patch_session_retained_host: MemoryFormula,
    patch_scratch_host: MemoryFormula,
    prepare_ns_per_px: u32,
    eval_ns_per_px: u32,
}

impl MetricCostProfile {
    /// Start a new zeroed cost profile for `scale_layout` and `min_size`.
    pub const fn new(scale_layout: ScaleLayout, min_size: (u32, u32)) -> Self {
        Self {
            scale_layout,
            min_size,
            max_dim: 0,
            supports_thread_limit: true,
            max_scaling_threads: 1,
            region_retains_parent_cache: false,
            patch_halo_px: 0,
            context_init: MemoryFootprint::ZERO,
            prepare_peak_host: MemoryFormula::ZERO,
            retained_host: MemoryFormula::ZERO,
            eval_scratch_host: MemoryFormula::ZERO,
            prepare_peak_device: MemoryFormula::ZERO,
            retained_device: MemoryFormula::ZERO,
            eval_scratch_device: MemoryFormula::ZERO,
            cold_eval_host: MemoryFormula::ZERO,
            cold_eval_device: MemoryFormula::ZERO,
            cold_eval_ns_per_px: 0,
            packed_rgb8_delta: MemoryFormula::ZERO,
            packed_rgbf32_delta: MemoryFormula::ZERO,
            banded_planar_delta: MemoryFormula::ZERO,
            map_scratch_delta_host: MemoryFormula::ZERO,
            map_scratch_delta_device: MemoryFormula::ZERO,
            map_owned_output_bpp_q8: 0,
            patch_session_prepare_peak_host: MemoryFormula::ZERO,
            patch_session_retained_host: MemoryFormula::ZERO,
            patch_scratch_host: MemoryFormula::ZERO,
            prepare_ns_per_px: 0,
            eval_ns_per_px: 0,
        }
    }
    /// Maximum supported dimension (`0` = overflow-checked only).
    pub const fn with_max_dim(mut self, max_dim: u32) -> Self {
        self.max_dim = max_dim;
        self
    }
    /// Configure parallel worker scaling knee and whether `max_threads` caps are supported.
    pub const fn with_threading(
        mut self,
        max_scaling_threads: u16,
        supports_thread_limit: bool,
    ) -> Self {
        self.max_scaling_threads = if max_scaling_threads == 0 {
            1
        } else {
            max_scaling_threads
        };
        self.supports_thread_limit = supports_thread_limit;
        self
    }
    /// Configure one-time process/context initialization memory.
    pub const fn with_context_init(mut self, init: MemoryFootprint) -> Self {
        self.context_init = init;
        self
    }
    /// Configure core host prepare-peak, retained, and warm-eval-scratch formulas.
    pub const fn with_host_formulas(
        mut self,
        prepare_peak: MemoryFormula,
        retained: MemoryFormula,
        eval_scratch: MemoryFormula,
    ) -> Self {
        self.prepare_peak_host = prepare_peak;
        self.retained_host = retained;
        self.eval_scratch_host = eval_scratch;
        self
    }
    /// Configure optional GPU device prepare-peak, retained, and warm-eval-scratch formulas.
    pub const fn with_device_formulas(
        mut self,
        prepare_peak: MemoryFormula,
        retained: MemoryFormula,
        eval_scratch: MemoryFormula,
    ) -> Self {
        self.prepare_peak_device = prepare_peak;
        self.retained_device = retained;
        self.eval_scratch_device = eval_scratch;
        self
    }
    /// Configure dedicated cold one-shot score-only evaluation formulas for
    /// metrics whose one-shot `evaluate()` streams without retaining a
    /// prepared reference cache. When zero (default), cold `Evaluate` falls
    /// back to `max(prepare_peak, retained + eval_scratch)`.
    pub const fn with_cold_eval(
        mut self,
        host: MemoryFormula,
        device: MemoryFormula,
        ns_per_px: u32,
    ) -> Self {
        self.cold_eval_host = host;
        self.cold_eval_device = device;
        self.cold_eval_ns_per_px = ns_per_px;
        self
    }
    /// Configure unpack deltas added on non-native input layouts.
    pub const fn with_layout_deltas(
        mut self,
        packed_rgb8: MemoryFormula,
        packed_rgbf32: MemoryFormula,
        banded_planar: MemoryFormula,
    ) -> Self {
        self.packed_rgb8_delta = packed_rgb8;
        self.packed_rgbf32_delta = packed_rgbf32;
        self.banded_planar_delta = banded_planar;
        self
    }
    /// Configure diagnostic map scratch deltas and owned output byte rate (`q8`).
    pub const fn with_map_deltas(
        mut self,
        scratch_host: MemoryFormula,
        scratch_device: MemoryFormula,
        owned_output_bpp_q8: u32,
    ) -> Self {
        self.map_scratch_delta_host = scratch_host;
        self.map_scratch_delta_device = scratch_device;
        self.map_owned_output_bpp_q8 = owned_output_bpp_q8;
        self
    }
    /// Configure incremental patch-session halo and host formulas.
    pub const fn with_patch_formulas(
        mut self,
        halo_px: u16,
        session_prepare_peak: MemoryFormula,
        session_retained: MemoryFormula,
        patch_scratch: MemoryFormula,
    ) -> Self {
        self.patch_halo_px = halo_px;
        self.patch_session_prepare_peak_host = session_prepare_peak;
        self.patch_session_retained_host = session_retained;
        self.patch_scratch_host = patch_scratch;
        self
    }
    /// Configure advisory wall-time rates in nanoseconds per pixel.
    pub const fn with_wall_ns_per_px(mut self, prepare_ns: u32, eval_ns: u32) -> Self {
        self.prepare_ns_per_px = prepare_ns;
        self.eval_ns_per_px = eval_ns;
        self
    }
    /// Pyramid geometry of this profile.
    pub const fn scale_layout(&self) -> ScaleLayout {
        self.scale_layout
    }
    /// Minimum `(width, height)` of this profile.
    pub const fn min_size(&self) -> (u32, u32) {
        self.min_size
    }
    /// Maximum dimension cap (`0` = unbounded).
    pub const fn max_dim(&self) -> u32 {
        self.max_dim
    }
    /// Threading config `(max_scaling_threads, supports_thread_limit)`.
    pub const fn threading(&self) -> (u16, bool) {
        (self.max_scaling_threads, self.supports_thread_limit)
    }
    /// One-time process/context initialization footprint.
    pub const fn context_init(&self) -> MemoryFootprint {
        self.context_init
    }
    /// Host formulas `(prepare_peak, retained, eval_scratch)`.
    pub const fn host_formulas(&self) -> (MemoryFormula, MemoryFormula, MemoryFormula) {
        (
            self.prepare_peak_host,
            self.retained_host,
            self.eval_scratch_host,
        )
    }
    /// Dedicated cold one-shot evaluation formulas `(host, device, ns_per_px)`.
    pub const fn cold_eval_formulas(&self) -> (MemoryFormula, MemoryFormula, u32) {
        (
            self.cold_eval_host,
            self.cold_eval_device,
            self.cold_eval_ns_per_px,
        )
    }
    /// Layout unpack deltas `(packed_rgb8, packed_rgbf32, banded_planar)`.
    pub const fn layout_deltas(&self) -> (MemoryFormula, MemoryFormula, MemoryFormula) {
        (
            self.packed_rgb8_delta,
            self.packed_rgbf32_delta,
            self.banded_planar_delta,
        )
    }
    /// Map deltas `(scratch_host, scratch_device, owned_output_bpp_q8)`.
    pub const fn map_deltas(&self) -> (MemoryFormula, MemoryFormula, u32) {
        (
            self.map_scratch_delta_host,
            self.map_scratch_delta_device,
            self.map_owned_output_bpp_q8,
        )
    }
    /// Advisory wall-time rates `(prepare_ns_per_px, eval_ns_per_px)`.
    pub const fn wall_ns_per_px(&self) -> (u32, u32) {
        (self.prepare_ns_per_px, self.eval_ns_per_px)
    }
    /// Derive a [`ReferenceMemory`] summary directly from this profile.
    pub const fn reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        if width < self.min_size.0
            || height < self.min_size.1
            || (self.max_dim > 0 && (width > self.max_dim || height > self.max_dim))
        {
            return None;
        }
        let Some(ret) =
            self.retained_host
                .eval_bytes(self.scale_layout, width as u64, height as u64, 1)
        else {
            return None;
        };
        let scratch = self.eval_scratch_host.eval_bytes(
            self.scale_layout,
            width as u64,
            height as u64,
            self.max_scaling_threads,
        );
        Some(ReferenceMemory::new(ret, scratch))
    }

    fn layout_delta(&self, spec: &FrameSpec) -> &MemoryFormula {
        if spec.is_linear_srgb_f32_planar() {
            if spec.storage() == StorageKind::Banded {
                &self.banded_planar_delta
            } else {
                &MemoryFormula::ZERO
            }
        } else if matches!(spec.layout(), FrameLayoutSpec::Packed(f) if f.layout() == SampleLayout::RGB8)
        {
            &self.packed_rgb8_delta
        } else {
            &self.packed_rgbf32_delta
        }
    }

    fn effective_threads(&self, query: &ResourceQuery<'_>) -> MetricResult<(u16, u16)> {
        if let Some(cap) = query.max_threads() {
            if !self.supports_thread_limit && self.max_scaling_threads > 1 {
                return fail(MetricError::new(ErrorKind::UnsupportedRequest));
            }
            let t = cap.get().min(self.max_scaling_threads as usize).max(1) as u16;
            return Ok((t, t));
        }
        let bnd_t = self.max_scaling_threads.max(1);
        #[cfg(feature = "std")]
        let est_t = std::thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(bnd_t as usize)
            .max(1) as u16;
        #[cfg(not(feature = "std"))]
        let est_t = bnd_t;
        Ok((est_t, bnd_t))
    }

    fn eval_fp(
        &self,
        h: &MemoryFormula,
        d: &MemoryFormula,
        w: u64,
        ht: u64,
        est_t: u16,
        bnd_t: u16,
    ) -> MetricResult<MemoryFootprint> {
        let host = h
            .eval(self.scale_layout, w, ht, est_t, bnd_t)
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
        let dev = d
            .eval(self.scale_layout, w, ht, est_t, bnd_t)
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
        Ok(MemoryFootprint::new(host, dev))
    }

    fn check_dims(
        &self,
        w: u32,
        h: u32,
        query: &ResourceQuery<'_>,
        min: (u32, u32),
    ) -> MetricResult<u64> {
        if w == 0 || h == 0 {
            return fail(MetricError::new(ErrorKind::InvalidInput));
        }
        if w < min.0 || h < min.1 {
            return fail(MetricError::new(ErrorKind::TooSmall));
        }
        if self.max_dim > 0 && (w > self.max_dim || h > self.max_dim) {
            return fail(MetricError::new(ErrorKind::Resource));
        }
        let px = u64::from(w)
            .checked_mul(u64::from(h))
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
        if query.max_pixels().is_some_and(|cap| px > cap) {
            return fail(MetricError::new(ErrorKind::Resource));
        }
        Ok(px)
    }

    fn eval_layout_delta(
        &self,
        spec: &FrameSpec,
        w: u64,
        ht: u64,
    ) -> MetricResult<MemoryFootprint> {
        let host = self
            .layout_delta(spec)
            .eval(ScaleLayout::SINGLE, w, ht, 1, 1)
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
        Ok(MemoryFootprint::host_only(host))
    }

    fn eval_warm_scratch(
        &self,
        spec: &FrameSpec,
        want_map: bool,
        est_t: u16,
        bnd_t: u16,
    ) -> MetricResult<MemoryFootprint> {
        let (w, h) = (u64::from(spec.width()), u64::from(spec.height()));
        let unpack = self.eval_layout_delta(spec, w, h)?;
        let mut s = self
            .eval_fp(
                &self.eval_scratch_host,
                &self.eval_scratch_device,
                w,
                h,
                est_t,
                bnd_t,
            )?
            .saturating_add(unpack);
        if want_map {
            s = s.saturating_add(self.eval_fp(
                &self.map_scratch_delta_host,
                &self.map_scratch_delta_device,
                w,
                h,
                est_t,
                bnd_t,
            )?);
        }
        Ok(s)
    }

    fn owned_output(
        &self,
        px: u64,
        map_count: u64,
        delivery: OutputDelivery,
    ) -> MetricResult<MemoryFootprint> {
        if map_count > 0 && delivery == OutputDelivery::Owned && self.map_owned_output_bpp_q8 > 0 {
            let per_map = MemoryFormula::mul_q8(px, self.map_owned_output_bpp_q8)
                .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
            let bytes = per_map
                .checked_mul(map_count)
                .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
            Ok(MemoryFootprint::host_only(MemoryAmount::Exact(bytes)))
        } else {
            Ok(MemoryFootprint::ZERO)
        }
    }

    fn wall_ms(px: u64, ns_per_px: u32) -> Option<u64> {
        if ns_per_px == 0 {
            return None;
        }
        let ms = (px as u128)
            .saturating_mul(ns_per_px as u128)
            .div_ceil(1_000_000)
            .max(1);
        Some(if ms > u64::MAX as u128 {
            u64::MAX
        } else {
            ms as u64
        })
    }

    /// Evaluate a complete [`ResourcePlan`] for `op` against `query`.
    #[track_caller]
    pub fn plan(
        &self,
        op: OperationKind,
        query: &ResourceQuery<'_>,
        allowed_maps: &[&str],
        bound_size: Option<(u32, u32)>,
    ) -> MetricResult<ResourcePlan> {
        let map_count: u64 = match query.map_request() {
            MapRequest::None => 0,
            req if req.is_invalid() => return fail(MetricError::new(ErrorKind::InvalidConfig)),
            MapRequest::Native if !allowed_maps.is_empty() => 1,
            MapRequest::Named(k) if allowed_maps.contains(&k) => 1,
            MapRequest::NamedSet(ks) if ks.iter().all(|k| allowed_maps.contains(k)) => {
                let mut unique = 0u64;
                for (i, &k) in ks.iter().enumerate() {
                    if !ks[..i].contains(&k) {
                        unique += 1;
                    }
                }
                unique
            }
            _ => return fail(MetricError::new(ErrorKind::NoMap)),
        };
        let want_map = map_count > 0;
        let (est_t, bnd_t) = self.effective_threads(query)?;
        let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
        let with_wall = |p: ResourcePlan, px: u64, ns: u32| match Self::wall_ms(px, ns) {
            Some(ms) => p.with_wall_ms(ms),
            None => p,
        };

        match op {
            OperationKind::PrepareRegion { region } => {
                let (pw, ph) = bound_size.unwrap_or_else(|| query.reference().size());
                let px = self.check_dims(region.width, region.height, query, self.min_size)?;
                if region.x.checked_add(region.width).is_none_or(|e| e > pw)
                    || region.y.checked_add(region.height).is_none_or(|e| e > ph)
                {
                    return fail(MetricError::new(ErrorKind::DimensionMismatch));
                }
                if !self.region_retains_parent_cache {
                    return Ok(ResourcePlan::modeled(op));
                }
                let (w, h) = (u64::from(region.width), u64::from(region.height));
                let prep = self.eval_fp(
                    &self.prepare_peak_host,
                    &self.prepare_peak_device,
                    w,
                    h,
                    est_t,
                    bnd_t,
                )?;
                let ret = self.eval_fp(
                    &self.retained_host,
                    &self.retained_device,
                    w,
                    h,
                    est_t,
                    bnd_t,
                )?;
                Ok(with_wall(
                    ResourcePlan::modeled(op)
                        .with_prepare_peak(prep.max_envelope(ret))
                        .with_retained(ret)
                        .with_max_scaling_threads(bnd_t),
                    px,
                    self.prepare_ns_per_px,
                ))
            }
            OperationKind::PrepareReference => {
                let r = query.reference();
                let px = self.check_dims(r.width(), r.height(), query, self.min_size)?;
                let (w, h) = (u64::from(r.width()), u64::from(r.height()));
                let unpack = self.eval_layout_delta(r, w, h)?;
                let prep = self
                    .eval_fp(
                        &self.prepare_peak_host,
                        &self.prepare_peak_device,
                        w,
                        h,
                        est_t,
                        bnd_t,
                    )?
                    .saturating_add(unpack);
                let ret = self.eval_fp(
                    &self.retained_host,
                    &self.retained_device,
                    w,
                    h,
                    est_t,
                    bnd_t,
                )?;
                Ok(with_wall(
                    ResourcePlan::modeled(op)
                        .with_context_init(self.context_init)
                        .with_prepare_peak(prep.max_envelope(ret))
                        .with_retained(ret)
                        .with_max_scaling_threads(bnd_t),
                    px,
                    self.prepare_ns_per_px,
                ))
            }
            OperationKind::WarmEvaluate | OperationKind::WarmRegionEvaluate { .. } => {
                let c = query.effective_candidate();
                let px = self.check_dims(c.width(), c.height(), query, self.min_size)?;
                if bound_size.is_some_and(|bs| bs != c.size()) {
                    return fail(MetricError::new(ErrorKind::DimensionMismatch));
                }
                let scratch = self.eval_warm_scratch(c, want_map, est_t, bnd_t)?;
                let out = self.owned_output(px, map_count, query.delivery())?;
                Ok(with_wall(
                    ResourcePlan::modeled(op)
                        .with_eval_scratch(scratch)
                        .with_output(out)
                        .with_concurrency(lanes)
                        .with_max_scaling_threads(bnd_t),
                    px,
                    self.eval_ns_per_px,
                ))
            }
            OperationKind::Evaluate => {
                let (r, c) = (query.reference(), query.effective_candidate());
                let px = self.check_dims(r.width(), r.height(), query, self.min_size)?;
                if r.size() != c.size() {
                    return fail(MetricError::new(ErrorKind::DimensionMismatch));
                }
                let (w, h) = (u64::from(r.width()), u64::from(r.height()));
                let r_unpack = self.eval_layout_delta(r, w, h)?;
                let out = self.owned_output(px, map_count, query.delivery())?;
                if !want_map && (!self.cold_eval_host.is_zero() || !self.cold_eval_device.is_zero())
                {
                    let c_unpack = self.eval_layout_delta(c, w, h)?;
                    let cold = self
                        .eval_fp(
                            &self.cold_eval_host,
                            &self.cold_eval_device,
                            w,
                            h,
                            est_t,
                            bnd_t,
                        )?
                        .saturating_add(r_unpack)
                        .saturating_add(c_unpack);
                    let ns = if self.cold_eval_ns_per_px > 0 {
                        self.cold_eval_ns_per_px
                    } else {
                        self.eval_ns_per_px
                    };
                    return Ok(with_wall(
                        ResourcePlan::modeled(op)
                            .with_context_init(self.context_init)
                            .with_eval_scratch(cold)
                            .with_output(out)
                            .with_concurrency(lanes)
                            .with_max_scaling_threads(bnd_t),
                        px,
                        ns,
                    ));
                }
                let prep = self
                    .eval_fp(
                        &self.prepare_peak_host,
                        &self.prepare_peak_device,
                        w,
                        h,
                        est_t,
                        bnd_t,
                    )?
                    .saturating_add(r_unpack);
                let ret = self.eval_fp(
                    &self.retained_host,
                    &self.retained_device,
                    w,
                    h,
                    est_t,
                    bnd_t,
                )?;
                let eval_s = self.eval_warm_scratch(c, want_map, est_t, bnd_t)?;
                Ok(with_wall(
                    ResourcePlan::modeled(op)
                        .with_context_init(self.context_init)
                        .with_eval_scratch(prep.max_envelope(ret.saturating_add(eval_s)))
                        .with_output(out)
                        .with_concurrency(lanes)
                        .with_max_scaling_threads(bnd_t),
                    px,
                    self.prepare_ns_per_px.saturating_add(self.eval_ns_per_px),
                ))
            }
            OperationKind::PreparePatchSession => {
                let base = query.effective_candidate();
                let px = self.check_dims(base.width(), base.height(), query, self.min_size)?;
                if bound_size.is_some_and(|bs| bs != base.size()) {
                    return fail(MetricError::new(ErrorKind::DimensionMismatch));
                }
                let (w, h) = (u64::from(base.width()), u64::from(base.height()));
                let unpack = self.eval_layout_delta(base, w, h)?;
                let prep = self
                    .eval_fp(
                        &self.patch_session_prepare_peak_host,
                        &MemoryFormula::ZERO,
                        w,
                        h,
                        1,
                        1,
                    )?
                    .saturating_add(unpack);
                let ret = self.eval_fp(
                    &self.patch_session_retained_host,
                    &MemoryFormula::ZERO,
                    w,
                    h,
                    1,
                    1,
                )?;
                Ok(with_wall(
                    ResourcePlan::modeled(op)
                        .with_prepare_peak(prep.max_envelope(ret))
                        .with_retained(ret),
                    px,
                    self.prepare_ns_per_px,
                ))
            }
            OperationKind::PatchProbe { region } => {
                let patch = query.effective_candidate();
                let px = self.check_dims(region.width, region.height, query, (1, 1))?;
                let (fw, fh) = bound_size.unwrap_or_else(|| patch.size());
                if region.x.checked_add(region.width).is_none_or(|e| e > fw)
                    || region.y.checked_add(region.height).is_none_or(|e| e > fh)
                    || patch.size() != (region.width, region.height)
                {
                    return fail(MetricError::new(ErrorKind::DimensionMismatch));
                }
                let halo2 = u64::from(self.patch_halo_px) * 2;
                let hw = u64::from(region.width)
                    .saturating_add(halo2)
                    .min(u64::from(fw));
                let hh = u64::from(region.height)
                    .saturating_add(halo2)
                    .min(u64::from(fh));
                let unpack = self.eval_layout_delta(
                    patch,
                    u64::from(region.width),
                    u64::from(region.height),
                )?;
                let scratch = self
                    .eval_fp(&self.patch_scratch_host, &MemoryFormula::ZERO, hw, hh, 1, 1)?
                    .saturating_add(unpack);
                Ok(with_wall(
                    ResourcePlan::modeled(op).with_eval_scratch(scratch),
                    px.saturating_add(
                        u64::from(self.patch_halo_px) * u64::from(self.patch_halo_px),
                    ),
                    self.eval_ns_per_px,
                ))
            }
            OperationKind::AnalyzeCues => {
                let r = query.reference();
                let px = self.check_dims(r.width(), r.height(), query, self.min_size)?;
                let scratch = self.eval_warm_scratch(r, want_map, est_t, bnd_t)?;
                let out = self.owned_output(px, map_count, query.delivery())?;
                Ok(with_wall(
                    ResourcePlan::modeled(op)
                        .with_context_init(self.context_init)
                        .with_eval_scratch(scratch)
                        .with_output(out)
                        .with_concurrency(lanes)
                        .with_max_scaling_threads(bnd_t),
                    px,
                    self.eval_ns_per_px,
                ))
            }
        }
    }

    /// Validate standard SDR RGB descriptors (`RGB8_SRGB`, `RGBF32_LINEAR`, or
    /// 3-plane `LINEAR_SRGB` F32) and evaluate [`Self::plan`], tagging errors
    /// with `family`.
    #[track_caller]
    pub fn plan_standard_rgb(
        &self,
        op: OperationKind,
        query: &ResourceQuery<'_>,
        allowed_maps: &[&str],
        bound_size: Option<(u32, u32)>,
        family: &'static str,
    ) -> MetricResult<ResourcePlan> {
        let tag = |e: whereat::At<MetricError>| {
            e.map_error(|err| {
                if err.metric().is_some() {
                    err
                } else {
                    err.with_metric(family)
                }
            })
        };
        match op {
            OperationKind::Evaluate => {
                validate_standard_rgb_spec(query.reference(), self.min_size).map_err(tag)?;
                validate_standard_rgb_spec(query.effective_candidate(), self.min_size)
                    .map_err(tag)?;
            }
            OperationKind::PrepareReference | OperationKind::AnalyzeCues => {
                validate_standard_rgb_spec(query.reference(), self.min_size).map_err(tag)?;
            }
            OperationKind::WarmEvaluate
            | OperationKind::WarmRegionEvaluate { .. }
            | OperationKind::PreparePatchSession => {
                validate_standard_rgb_spec(query.effective_candidate(), self.min_size)
                    .map_err(tag)?;
            }
            OperationKind::PatchProbe { .. } => {
                validate_standard_rgb_spec(query.effective_candidate(), (1, 1)).map_err(tag)?;
            }
            OperationKind::PrepareRegion { .. } => {}
        }
        self.plan(op, query, allowed_maps, bound_size).map_err(tag)
    }
}

/// Validate that `spec` is one of the standard SDR RGB layouts accepted by most
/// ZenPsyAPI metrics (`RGB8_SRGB` packed, `RGBF32_LINEAR` packed, or 3-plane
/// full-resolution `LINEAR_SRGB` F32), with identity orientation, no HDR
/// metadata, and non-zero dimensions `>= min_size`.
#[track_caller]
pub fn validate_standard_rgb_spec(spec: &FrameSpec, min_size: (u32, u32)) -> MetricResult<()> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput));
    }
    if spec.orientation() != Orientation::Identity || spec.has_hdr() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    if w < min_size.0 || h < min_size.1 {
        return fail(MetricError::new(ErrorKind::TooSmall));
    }
    let supported = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            (fmt.layout() == SampleLayout::RGB8 && *fmt.color() == ColorSpace::SRGB)
                || (fmt.layout() == SampleLayout::RGBF32 && *fmt.color() == ColorSpace::LINEAR_SRGB)
        }
        FrameLayoutSpec::Planar(_) => spec.is_linear_srgb_f32_planar(),
    };
    if !supported {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    Ok(())
}
