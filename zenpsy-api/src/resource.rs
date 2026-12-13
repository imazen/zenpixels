//! Pre-allocation resource planning for image quality metrics.
//!
//! Callers and orchestrators query a metric **before** allocating pixel pyramids
//! or launching concurrent jobs to inspect predicted host RAM, device VRAM,
//! wall/CPU time, and thread scaling.
//!
//! # Alignment with `zencodec::estimate`
//!
//! [`SimdTier`], [`ComputeEnvironment`], and [`ThreadingInformation`] intentionally
//! mirror the vocabulary and sealing conventions of `zencodec::estimate` without
//! coupling `zenpsy-api` to `zencodec` at the Cargo dependency level.
//!
//! # Memory lifetimes, ownership, and no double counting
//!
//! Every [`ResourcePlan`] partitions metric-owned allocations into disjoint
//! buckets, split separately into host RAM and device VRAM ([`MemoryFootprint`]):
//!
//! - **`prepare_peak`**: *inclusive* peak memory live during preparation or
//!   session initialization (`prepare_peak >= retained` whenever both are known).
//!   Always [`MemoryFootprint::zero`] for non-preparing operations such as warm
//!   evaluations or patch probes.
//! - **`retained`**: persistent cache memory owned by the returned prepared
//!   object (`PreparedReference`, `PrepareRegion::Region`, or `PatchSession`)
//!   that stays resident after the call returns. Charged **once** by
//!   `plan_prepare` / `plan_region` / `plan_patch_session`, and **never**
//!   re-charged on subsequent `plan_eval` / `plan_patch` calls (`retained == 0`).
//!   Zero-copy parent-borrowing regions report `retained == 0`.
//! - **`eval_scratch`**: per-concurrent-call working memory (including lazily
//!   retained reusable scratch released by `release_scratch()`), exclusive of
//!   `retained`, `output`, and caller-owned input frames. Scales linearly with
//!   concurrent evaluators via [`ResourcePlan::peak_for_concurrency`] and
//!   [`ResourcePlan::combine_warm`].
//! - **`output`**: owned bytes returned to the caller per evaluation (such as an
//!   owned `Vec<f32>` heatmap when [`OutputDelivery::Owned`] is selected with
//!   maps enabled). Always [`MemoryFootprint::zero`] for zero-copy
//!   [`OutputDelivery::Lending`] callbacks when scores fit on the stack.
//! - **`context_init`**: optional one-time per-process or per-device runtime
//!   initialization (such as a GPU context), never multiplied by task count or
//!   concurrency.
//!
//! **Caller-owned input buffers** (`FrameView` pixel slabs) are excluded from
//! [`ResourcePlan`] so metrics and batch orchestrators never double-count input
//! queues. Callers that eagerly materialize batches (such as a sorting batch
//! queue) add [`FrameSpec::uncompressed_bytes`] explicitly on top of the plan.
//!
//! # Bounds, estimates, and unknowns
//!
//! Every byte slot is a [`MemoryAmount`] separating an empirical/typical
//! `estimate_bytes` from a conservative `upper_bound_bytes`. Unknown axes remain
//! `None` and propagate as unknown through arithmetic — they are never silently
//! promoted to zero.
//!
//! # Budget enforcement boundary
//!
//! `zenpsy-api` exposes pre-allocation [`BudgetCheck`] helpers rather than an
//! in-metric hard byte-ceiling option because most metrics rely on external
//! allocators, thread pools, and dependency scratch that cannot be intercepted
//! mid-call. Admission policy, queueing, reservations, device scheduling,
//! eviction, process ceilings, and empty-box overflow exceptions belong in the
//! caller or orchestrator.

use alloc::vec::Vec;
use core::num::NonZeroUsize;
use zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, HdrMetadata, MatrixCoefficients, Orientation, PixelFormat,
    PixelRect, PlaneFormat, PlaneRole, SampleType, SignalRange,
};

use crate::{Backend, EvalOpts, FrameView, MapRequest};

/// SIMD instruction tier hint for resource and timing plans.
///
/// Mirrors `zencodec::estimate::SimdTier` so callers sharing hardware detection
/// across codecs and metrics map 1-to-1 without coupling crate releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SimdTier {
    /// Unknown SIMD tier; plans assume a conservative cross-tier baseline.
    Unknown,
    /// Native SIMD tier of the running host.
    CurrentHost,
    /// Scalar WebAssembly without SIMD128.
    Wasm,
    /// WebAssembly SIMD128.
    Wasm128,
    /// AArch64 / ARM NEON.
    Neon,
    /// x86-64-v1 (SSE2 baseline).
    X86V1,
    /// x86-64-v2 (SSE4.2).
    X86V2,
    /// x86-64-v3 (AVX2 + FMA).
    X86V3,
    /// x86-64-v4 (AVX-512).
    X86V4,
}

impl SimdTier {
    /// Stable lowercase identifier for calibration logs and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::CurrentHost => "current_host",
            Self::Wasm => "wasm",
            Self::Wasm128 => "wasm128",
            Self::Neon => "neon",
            Self::X86V1 => "x86_v1",
            Self::X86V2 => "x86_v2",
            Self::X86V3 => "x86_v3",
            Self::X86V4 => "x86_v4",
        }
    }
}

/// Hardware and runtime environment passed into a [`ResourceQuery`].
///
/// Sealed and growable: construct via [`ComputeEnvironment::conservative`] (or
/// `ComputeEnvironment::host` with `std`) and refine with `with_*` builders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ComputeEnvironment {
    available_cores: usize,
    available_ram_bytes: Option<u64>,
    available_device_bytes: Option<u64>,
    simd_tier: Option<SimdTier>,
    backend: Option<Backend>,
}

impl ComputeEnvironment {
    /// Conservative baseline: 1 CPU core, unknown RAM/VRAM, unspecified SIMD
    /// tier and backend.
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            available_cores: 1,
            available_ram_bytes: None,
            available_device_bytes: None,
            simd_tier: None,
            backend: None,
        }
    }

    /// Detect the local host's logical CPU core count and set
    /// [`SimdTier::CurrentHost`]. Host RAM and device VRAM remain unknown
    /// unless supplied explicitly.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn host() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        Self::conservative()
            .with_cores(cores)
            .with_simd_tier(SimdTier::CurrentHost)
    }

    /// Set available CPU cores (clamped to `>= 1`).
    #[must_use]
    pub const fn with_cores(mut self, cores: usize) -> Self {
        self.available_cores = if cores == 0 { 1 } else { cores };
        self
    }

    /// Set available host RAM in bytes, if known.
    #[must_use]
    pub const fn with_available_ram_bytes(mut self, bytes: u64) -> Self {
        self.available_ram_bytes = Some(bytes);
        self
    }

    /// Set available device memory (VRAM) in bytes, if known.
    #[must_use]
    pub const fn with_available_device_bytes(mut self, bytes: u64) -> Self {
        self.available_device_bytes = Some(bytes);
        self
    }

    /// Set the expected SIMD tier hint.
    #[must_use]
    pub const fn with_simd_tier(mut self, tier: SimdTier) -> Self {
        self.simd_tier = Some(tier);
        self
    }

    /// Hint the target compute backend (`Cpu` or `Gpu`).
    #[must_use]
    pub const fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Available CPU cores (`>= 1`).
    #[must_use]
    pub const fn cores(&self) -> usize {
        self.available_cores
    }

    /// Available host RAM in bytes, if known.
    #[must_use]
    pub const fn available_ram_bytes(&self) -> Option<u64> {
        self.available_ram_bytes
    }

    /// Available device memory (VRAM) in bytes, if known.
    #[must_use]
    pub const fn available_device_bytes(&self) -> Option<u64> {
        self.available_device_bytes
    }

    /// SIMD tier hint, if specified.
    #[must_use]
    pub const fn simd_tier(&self) -> Option<SimdTier> {
        self.simd_tier
    }

    /// Target compute backend hint, if specified.
    #[must_use]
    pub const fn backend(&self) -> Option<Backend> {
        self.backend
    }
}

impl Default for ComputeEnvironment {
    fn default() -> Self {
        Self::conservative()
    }
}

/// How an operation scales across CPU cores.
///
/// Mirrors `zencodec::estimate::ThreadingInformation`: speedup scales roughly
/// linearly up to `max_efficient_threads` (the scaling knee), then saturates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ThreadingInformation {
    parallel: bool,
    max_efficient_threads: Option<u32>,
}

impl ThreadingInformation {
    /// Serial execution (no multi-core speedup).
    pub const SERIAL: Self = Self {
        parallel: false,
        max_efficient_threads: Some(1),
    };

    /// Parallel execution saturating at `max_efficient_threads` (clamped `>= 1`).
    #[must_use]
    pub const fn parallel(max_efficient_threads: u32) -> Self {
        Self {
            parallel: true,
            max_efficient_threads: Some(if max_efficient_threads == 0 {
                1
            } else {
                max_efficient_threads
            }),
        }
    }

    /// Parallel execution without a declared scaling knee.
    #[must_use]
    pub const fn parallel_unknown_knee() -> Self {
        Self {
            parallel: true,
            max_efficient_threads: None,
        }
    }

    /// Whether the operation can exploit more than one thread.
    #[must_use]
    pub const fn is_parallel(&self) -> bool {
        self.parallel
    }

    /// Scaling knee (`Some(1)` for serial, `None` for parallel with unknown knee).
    #[must_use]
    pub const fn max_efficient_threads(&self) -> Option<u32> {
        self.max_efficient_threads
    }

    /// Effective parallel worker count for `cores` available cores (`>= 1`).
    #[must_use]
    pub const fn effective_threads(&self, cores: usize) -> u64 {
        let cores = if cores == 0 { 1 } else { cores as u64 };
        match self.max_efficient_threads {
            Some(knee) => {
                let k = if knee == 0 { 1 } else { knee as u64 };
                if cores < k { cores } else { k }
            }
            None => cores,
        }
    }
}

/// Memory storage arrangement of a caller's input view.
///
/// Metrics that borrow contiguous or strided single-slab planes zero-copy may
/// require extra unpack/repack scratch for [`StorageKind::Banded`] inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StorageKind {
    /// Tightly packed rows (`stride == row_bytes`).
    #[default]
    Contiguous,
    /// Single-slab buffer with row stride padding (`stride > row_bytes`) or
    /// independent per-plane strides.
    Strided,
    /// Multi-allocation banded buffer that cannot be borrowed as one slab.
    Banded,
}

impl StorageKind {
    /// Stable lowercase label for logs and calibration samples.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::Strided => "strided",
            Self::Banded => "banded",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum InlinePlanes {
    Inline { planes: [PlaneFormat; 4], len: u8 },
    Spilled(Vec<PlaneFormat>),
}

impl InlinePlanes {
    const fn placeholder() -> PlaneFormat {
        PlaneFormat::new(PlaneRole::Y, SampleType::U8)
    }

    fn from_slice(src: &[PlaneFormat]) -> Self {
        if src.len() <= 4 {
            let mut planes = [Self::placeholder(); 4];
            let mut i = 0;
            while i < src.len() {
                planes[i] = src[i];
                i += 1;
            }
            Self::Inline {
                planes,
                len: src.len() as u8,
            }
        } else {
            Self::Spilled(src.to_vec())
        }
    }

    fn as_slice(&self) -> &[PlaneFormat] {
        match self {
            Self::Inline { planes, len } => &planes[..usize::from(*len)],
            Self::Spilled(v) => v.as_slice(),
        }
    }
}

/// Planar layout description without any pixel buffer allocation.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PlanarLayoutSpec {
    planes: InlinePlanes,
    color: Option<ColorSpace>,
    matrix: Option<MatrixCoefficients>,
    range: Option<SignalRange>,
    alpha: Option<AlphaMode>,
    chroma_siting: ChromaSiting,
    crop_origin: (u32, u32),
}

impl PlanarLayoutSpec {
    /// Create a planar layout descriptor from its plane formats.
    #[must_use]
    pub fn new(planes: &[PlaneFormat]) -> Self {
        Self {
            planes: InlinePlanes::from_slice(planes),
            color: None,
            matrix: None,
            range: None,
            alpha: None,
            chroma_siting: ChromaSiting::default(),
            crop_origin: (0, 0),
        }
    }

    /// Plane formats in plane order.
    #[must_use]
    pub fn planes(&self) -> &[PlaneFormat] {
        self.planes.as_slice()
    }

    /// Attached color space, if declared.
    #[must_use]
    pub fn color(&self) -> Option<&ColorSpace> {
        self.color.as_ref()
    }

    /// Matrix coefficients, if declared.
    #[must_use]
    pub const fn matrix_coefficients(&self) -> Option<MatrixCoefficients> {
        self.matrix
    }

    /// Signal range, if declared.
    #[must_use]
    pub const fn signal_range(&self) -> Option<SignalRange> {
        self.range
    }

    /// Alpha mode, if declared.
    #[must_use]
    pub const fn alpha_mode(&self) -> Option<AlphaMode> {
        self.alpha
    }

    /// Chroma siting for subsampled planes.
    #[must_use]
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }

    /// Subsampling crop origin `(x, y)` in full-resolution pixels.
    #[must_use]
    pub const fn crop_origin(&self) -> (u32, u32) {
        self.crop_origin
    }
}

/// Packed or planar layout descriptor for pre-allocation planning.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum FrameLayoutSpec {
    /// Interleaved packed pixels described by a [`PixelFormat`].
    Packed(PixelFormat),
    /// Separate planes described by a [`PlanarLayoutSpec`].
    Planar(PlanarLayoutSpec),
}

/// Lightweight, pre-allocation description of a [`FrameView`].
///
/// Carries dimensions, pixel/plane formats, color space, storage layout
/// (contiguous/strided/banded), HDR display metadata, and orientation without
/// borrowing or allocating any pixel buffers.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FrameSpec {
    width: u32,
    height: u32,
    layout: FrameLayoutSpec,
    storage: StorageKind,
    hdr: Option<HdrMetadata>,
    orientation: Orientation,
}

impl FrameSpec {
    /// Describe a packed image of `width` × `height` with `format`.
    #[must_use]
    pub fn packed(width: u32, height: u32, format: PixelFormat) -> Self {
        Self {
            width,
            height,
            layout: FrameLayoutSpec::Packed(format),
            storage: StorageKind::Contiguous,
            hdr: None,
            orientation: Orientation::Identity,
        }
    }

    /// Describe a 3-plane linear-sRGB `f32` RGB image (the hot encoder planar
    /// layout).
    #[must_use]
    pub fn planar_linear_rgb_f32(width: u32, height: u32) -> Self {
        const PLANES: [PlaneFormat; 3] = [
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        ];
        Self::planar(width, height, &PLANES).with_color(ColorSpace::LINEAR_SRGB)
    }

    /// Describe a planar image with explicit plane formats.
    #[must_use]
    pub fn planar(width: u32, height: u32, planes: &[PlaneFormat]) -> Self {
        Self {
            width,
            height,
            layout: FrameLayoutSpec::Planar(PlanarLayoutSpec::new(planes)),
            storage: StorageKind::Contiguous,
            hdr: None,
            orientation: Orientation::Identity,
        }
    }

    /// Extract an exact pre-allocation descriptor from an existing [`FrameView`].
    #[must_use]
    pub fn from_frame(frame: &FrameView<'_>) -> Self {
        match frame {
            FrameView::Packed(p) => {
                let storage = if p.is_banded() {
                    StorageKind::Banded
                } else {
                    let row_bytes = p
                        .width()
                        .checked_mul(p.format().layout().bytes_per_pixel() as u32)
                        .map(|v| v as usize);
                    match p.as_strided() {
                        Some((_, stride)) if Some(stride) == row_bytes => StorageKind::Contiguous,
                        Some(_) => StorageKind::Strided,
                        None => StorageKind::Banded,
                    }
                };
                Self {
                    width: p.width(),
                    height: p.height(),
                    layout: FrameLayoutSpec::Packed(p.format().clone()),
                    storage,
                    hdr: p.hdr_ref().cloned(),
                    orientation: p.orientation(),
                }
            }
            FrameView::Planar(p) => {
                let mut planes_inline = [InlinePlanes::placeholder(); 4];
                let planes = if p.planes().len() <= 4 {
                    for (i, pv) in p.planes().iter().enumerate() {
                        planes_inline[i] = pv.format();
                    }
                    InlinePlanes::Inline {
                        planes: planes_inline,
                        len: p.planes().len() as u8,
                    }
                } else {
                    InlinePlanes::Spilled(p.planes().iter().map(|pv| pv.format()).collect())
                };
                let mut any_banded = false;
                let mut any_strided = false;
                for pv in p.planes() {
                    match pv.as_strided() {
                        None => any_banded = true,
                        Some((_, stride)) => {
                            let row_bytes = (pv.width() as usize)
                                .saturating_mul(pv.format().sample().byte_size());
                            if stride != row_bytes {
                                any_strided = true;
                            }
                        }
                    }
                }
                let storage = if any_banded {
                    StorageKind::Banded
                } else if any_strided {
                    StorageKind::Strided
                } else {
                    StorageKind::Contiguous
                };
                Self {
                    width: p.width(),
                    height: p.height(),
                    layout: FrameLayoutSpec::Planar(PlanarLayoutSpec {
                        planes,
                        color: p.color().cloned(),
                        matrix: p.matrix_coefficients(),
                        range: p.effective_range(),
                        alpha: p.effective_alpha(),
                        chroma_siting: p.chroma_siting(),
                        crop_origin: p.crop_origin(),
                    }),
                    storage,
                    hdr: p.hdr_ref().cloned(),
                    orientation: p.orientation(),
                }
            }
        }
    }

    /// Set storage kind (contiguous, strided, or banded).
    #[must_use]
    pub const fn with_storage(mut self, storage: StorageKind) -> Self {
        self.storage = storage;
        self
    }

    /// Attach planar color space (no-op on packed layouts where color lives on [`PixelFormat`]).
    #[must_use]
    pub fn with_color(mut self, color: ColorSpace) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.color = Some(color);
        }
        self
    }

    /// Attach planar matrix coefficients.
    #[must_use]
    pub fn with_matrix(mut self, matrix: MatrixCoefficients) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.matrix = Some(matrix);
        }
        self
    }

    /// Attach planar signal range.
    #[must_use]
    pub fn with_range(mut self, range: SignalRange) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.range = Some(range);
        }
        self
    }

    /// Attach planar alpha mode.
    #[must_use]
    pub fn with_alpha(mut self, alpha: AlphaMode) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.alpha = Some(alpha);
        }
        self
    }

    /// Attach planar chroma siting.
    #[must_use]
    pub fn with_chroma_siting(mut self, siting: ChromaSiting) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.chroma_siting = siting;
        }
        self
    }

    /// Attach planar crop origin `(x, y)` in full-resolution pixels.
    #[must_use]
    pub fn with_crop_origin(mut self, origin: (u32, u32)) -> Self {
        if let FrameLayoutSpec::Planar(ref mut p) = self.layout {
            p.crop_origin = origin;
        }
        self
    }

    /// Attach HDR display metadata.
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = Some(hdr);
        self
    }

    /// Set pending orientation metadata.
    #[must_use]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Resize dimensions while preserving layout, color, storage, and metadata.
    #[must_use]
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Frame width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Frame dimensions `(width, height)`.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Active pixel count `width * height`, checked against `u64` overflow.
    #[must_use]
    pub const fn pixels(&self) -> Option<u64> {
        (self.width as u64).checked_mul(self.height as u64)
    }

    /// Layout descriptor (packed or planar).
    #[must_use]
    pub const fn layout(&self) -> &FrameLayoutSpec {
        &self.layout
    }

    /// Storage arrangement (contiguous, strided, or banded).
    #[must_use]
    pub const fn storage(&self) -> StorageKind {
        self.storage
    }

    /// Attached HDR display metadata, if any.
    #[must_use]
    pub const fn hdr(&self) -> Option<&HdrMetadata> {
        self.hdr.as_ref()
    }

    /// Pending orientation.
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Whether this frame is packed.
    #[must_use]
    pub const fn is_packed(&self) -> bool {
        matches!(self.layout, FrameLayoutSpec::Packed(_))
    }

    /// Whether this frame is planar.
    #[must_use]
    pub const fn is_planar(&self) -> bool {
        matches!(self.layout, FrameLayoutSpec::Planar(_))
    }

    /// Borrow packed [`PixelFormat`] when packed.
    #[must_use]
    pub const fn packed_format(&self) -> Option<&PixelFormat> {
        match &self.layout {
            FrameLayoutSpec::Packed(f) => Some(f),
            FrameLayoutSpec::Planar(_) => None,
        }
    }

    /// Borrow planar [`PlanarLayoutSpec`] when planar.
    #[must_use]
    pub const fn planar_layout(&self) -> Option<&PlanarLayoutSpec> {
        match &self.layout {
            FrameLayoutSpec::Planar(p) => Some(p),
            FrameLayoutSpec::Packed(_) => None,
        }
    }

    /// Effective color space when declared on packed or planar input.
    #[must_use]
    pub fn color(&self) -> Option<&ColorSpace> {
        match &self.layout {
            FrameLayoutSpec::Packed(f) => Some(f.color()),
            FrameLayoutSpec::Planar(p) => p.color(),
        }
    }

    /// Whether this frame is 3-plane linear-sRGB `f32` RGB (R, G, B in order,
    /// full range or unspecified, no alpha, identity orientation).
    #[must_use]
    pub fn is_linear_srgb_f32_planar(&self) -> bool {
        let FrameLayoutSpec::Planar(p) = &self.layout else {
            return false;
        };
        let planes = p.planes();
        if planes.len() != 3 {
            return false;
        }
        let roles_ok = planes[0].role() == PlaneRole::R
            && planes[1].role() == PlaneRole::G
            && planes[2].role() == PlaneRole::B
            && planes
                .iter()
                .all(|pl| pl.sample() == SampleType::F32 && pl.subsampling_divisors() == (1, 1));
        let color_ok = p.color().is_some_and(|c| *c == ColorSpace::LINEAR_SRGB);
        let range_ok = p.signal_range().is_none_or(|r| r == SignalRange::Full);
        let alpha_ok = p
            .alpha_mode()
            .is_none_or(|a| matches!(a, AlphaMode::None | AlphaMode::Opaque));
        roles_ok && color_ok && range_ok && alpha_ok
    }

    /// Tightly packed caller input size in bytes (excluding stride padding).
    ///
    /// Provided so callers and batch orchestrators (such as an eager sorting
    /// `run_all` queue) can account for caller-owned input buffers explicitly
    /// without double-counting inside metric [`ResourcePlan`]s.
    #[must_use]
    pub fn uncompressed_bytes(&self) -> Option<u64> {
        match &self.layout {
            FrameLayoutSpec::Packed(fmt) => self
                .pixels()?
                .checked_mul(fmt.layout().bytes_per_pixel() as u64),
            FrameLayoutSpec::Planar(p) => {
                let mut total = 0u64;
                for pl in p.planes() {
                    let (sx, sy) = pl.subsampling_divisors();
                    let pw = u64::from(self.width).div_ceil(u64::from(sx));
                    let ph = u64::from(self.height).div_ceil(u64::from(sy));
                    let bytes = pw
                        .checked_mul(ph)?
                        .checked_mul(pl.sample().byte_size() as u64)?;
                    total = total.checked_add(bytes)?;
                }
                Some(total)
            }
        }
    }
}

/// Whether evaluation outputs are returned as owned values or lent through a
/// callback (`with_evaluation` / `with_probe_patch` / `try_patch`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputDelivery {
    /// Owned return (`score`, `PreparedReference::score`, `probe_patch`).
    #[default]
    Owned,
    /// Borrowed callback (`with_evaluation`, `with_probe_patch`, `try_patch`).
    Lending,
}

impl OutputDelivery {
    /// Stable lowercase label for logs and calibration samples.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Owned => "owned",
            Self::Lending => "lending",
        }
    }
}

/// Specific metric lifecycle operation being planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OperationKind {
    /// Cold one-shot evaluation (`score` or `score_image`).
    Evaluate,
    /// Reference precomputation (`prepare_reference`).
    PrepareReference,
    /// Warm candidate evaluation against an already-prepared reference.
    WarmEvaluate,
    /// Preparing a sub-region borrowing an already-prepared parent reference.
    PrepareRegion {
        /// Target rectangle in parent coordinates.
        region: PixelRect,
    },
    /// Evaluating a candidate tile against an already-prepared region.
    WarmRegionEvaluate {
        /// Target rectangle in parent coordinates.
        region: PixelRect,
    },
    /// Initializing a full-frame incremental [`crate::PatchSession`].
    PreparePatchSession,
    /// Speculatively probing a dirty rectangle in a [`crate::PatchSession`].
    PatchProbe {
        /// Dirty rectangle in full-frame coordinates.
        region: PixelRect,
    },
    /// Committing a dirty rectangle in a [`crate::PatchSession`].
    PatchApply {
        /// Dirty rectangle in full-frame coordinates.
        region: PixelRect,
    },
    /// Resetting a [`crate::PatchSession`] to a new full-frame baseline.
    PatchReset,
}

impl OperationKind {
    /// Stable lowercase identifier for calibration logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Evaluate => "evaluate",
            Self::PrepareReference => "prepare_reference",
            Self::WarmEvaluate => "warm_evaluate",
            Self::PrepareRegion { .. } => "prepare_region",
            Self::WarmRegionEvaluate { .. } => "warm_region_evaluate",
            Self::PreparePatchSession => "prepare_patch_session",
            Self::PatchProbe { .. } => "patch_probe",
            Self::PatchApply { .. } => "patch_apply",
            Self::PatchReset => "patch_reset",
        }
    }
}

/// Pre-allocation resource query describing inputs, options, execution
/// environment, output delivery, and intended concurrency.
///
/// Maps default to [`MapRequest::None`] (score-only). Use [`Self::with_eval_opts`]
/// to mirror runtime [`EvalOpts`] controls into the query cleanly.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ResourceQuery<'a> {
    reference: FrameSpec,
    candidate: Option<FrameSpec>,
    maps: MapRequest<'a>,
    delivery: OutputDelivery,
    env: ComputeEnvironment,
    max_threads: Option<NonZeroUsize>,
    max_pixels: Option<u64>,
    concurrency: NonZeroUsize,
}

impl<'a> ResourceQuery<'a> {
    /// Build a score-only, owned-output, single-concurrency query for `reference`
    /// under [`ComputeEnvironment::conservative`].
    #[must_use]
    pub fn new(reference: FrameSpec) -> ResourceQuery<'static> {
        ResourceQuery {
            reference,
            candidate: None,
            maps: MapRequest::None,
            delivery: OutputDelivery::Owned,
            env: ComputeEnvironment::conservative(),
            max_threads: None,
            max_pixels: None,
            concurrency: NonZeroUsize::MIN,
        }
    }

    /// Build a query from an existing [`FrameView`].
    #[must_use]
    pub fn from_frame(frame: &FrameView<'_>) -> ResourceQuery<'static> {
        Self::new(FrameSpec::from_frame(frame))
    }

    /// Set a distinct candidate [`FrameSpec`] (for example when a reference is
    /// packed sRGB8 and candidates are linear planar F32).
    #[must_use]
    pub fn with_candidate(mut self, candidate: FrameSpec) -> Self {
        self.candidate = Some(candidate);
        self
    }

    /// Opt into native diagnostic maps (maps stay off by default).
    #[must_use]
    pub const fn with_native_map(mut self) -> Self {
        self.maps = MapRequest::Native;
        self
    }

    /// Request a specific named map key (maps stay off by default).
    #[must_use]
    pub fn with_map<'b>(self, key: &'b str) -> ResourceQuery<'b>
    where
        'a: 'b,
    {
        ResourceQuery {
            reference: self.reference,
            candidate: self.candidate,
            maps: MapRequest::Named(key),
            delivery: self.delivery,
            env: self.env,
            max_threads: self.max_threads,
            max_pixels: self.max_pixels,
            concurrency: self.concurrency,
        }
    }

    /// Set the map request explicitly.
    #[must_use]
    pub fn with_map_request<'b>(self, maps: MapRequest<'b>) -> ResourceQuery<'b>
    where
        'a: 'b,
    {
        ResourceQuery {
            reference: self.reference,
            candidate: self.candidate,
            maps,
            delivery: self.delivery,
            env: self.env,
            max_threads: self.max_threads,
            max_pixels: self.max_pixels,
            concurrency: self.concurrency,
        }
    }

    /// Set output delivery mode ([`OutputDelivery::Owned`] or [`OutputDelivery::Lending`]).
    #[must_use]
    pub const fn with_delivery(mut self, delivery: OutputDelivery) -> Self {
        self.delivery = delivery;
        self
    }

    /// Shorthand for `with_delivery(OutputDelivery::Lending)`.
    #[must_use]
    pub const fn with_lending(mut self) -> Self {
        self.delivery = OutputDelivery::Lending;
        self
    }

    /// Set the hardware/runtime [`ComputeEnvironment`].
    #[must_use]
    pub const fn with_environment(mut self, env: ComputeEnvironment) -> Self {
        self.env = env;
        self
    }

    /// Set an advisory per-call worker thread cap (mirrors [`EvalOpts::with_max_threads`]).
    #[must_use]
    pub const fn with_max_threads(mut self, max_threads: NonZeroUsize) -> Self {
        self.max_threads = Some(max_threads);
        self
    }

    /// Set an active-pixel ceiling (mirrors [`EvalOpts::with_max_pixels`]).
    #[must_use]
    pub const fn with_max_pixels(mut self, max_pixels: u64) -> Self {
        self.max_pixels = Some(max_pixels);
        self
    }

    /// Set the intended number of concurrent in-flight evaluations sharing the
    /// prepared cache (default `1`).
    #[must_use]
    pub const fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// Copy map selection, thread cap, and pixel ceiling from [`EvalOpts`].
    #[must_use]
    pub fn with_eval_opts<'b>(self, opts: EvalOpts<'b>) -> ResourceQuery<'b>
    where
        'a: 'b,
    {
        ResourceQuery {
            reference: self.reference,
            candidate: self.candidate,
            maps: opts.map_request(),
            delivery: self.delivery,
            env: self.env,
            max_threads: opts.max_threads(),
            max_pixels: opts.max_pixels(),
            concurrency: self.concurrency,
        }
    }

    /// Primary/reference frame descriptor.
    #[must_use]
    pub const fn reference(&self) -> &FrameSpec {
        &self.reference
    }

    /// Explicit candidate frame descriptor, if distinct from `reference`.
    #[must_use]
    pub const fn candidate(&self) -> Option<&FrameSpec> {
        self.candidate.as_ref()
    }

    /// Effective candidate frame descriptor (`candidate`, or `reference` if unset).
    #[must_use]
    pub fn effective_candidate(&self) -> &FrameSpec {
        self.candidate.as_ref().unwrap_or(&self.reference)
    }

    /// Requested diagnostic map mode.
    #[must_use]
    pub const fn map_request(&self) -> MapRequest<'a> {
        self.maps
    }

    /// Whether diagnostic maps were explicitly requested.
    #[must_use]
    pub const fn diagnostics(&self) -> bool {
        !matches!(self.maps, MapRequest::None)
    }

    /// Requested output delivery mode.
    #[must_use]
    pub const fn delivery(&self) -> OutputDelivery {
        self.delivery
    }

    /// Hardware/runtime environment.
    #[must_use]
    pub const fn environment(&self) -> ComputeEnvironment {
        self.env
    }

    /// Configured per-call thread cap, if any.
    #[must_use]
    pub const fn max_threads(&self) -> Option<NonZeroUsize> {
        self.max_threads
    }

    /// Active-pixel ceiling, if any.
    #[must_use]
    pub const fn max_pixels(&self) -> Option<u64> {
        self.max_pixels
    }

    /// Intended concurrent in-flight evaluation count (`>= 1`).
    #[must_use]
    pub const fn concurrency(&self) -> NonZeroUsize {
        self.concurrency
    }

    /// Effective per-call worker thread count (`min(env.cores(), max_threads)`).
    #[must_use]
    pub const fn effective_threads(&self) -> usize {
        let cores = self.env.cores();
        match self.max_threads {
            Some(cap) => {
                let c = cap.get();
                if cores < c { cores } else { c }
            }
            None => cores,
        }
    }

    /// Build a sibling query with `reference` replaced (preserving options,
    /// delivery, environment, and concurrency).
    #[must_use]
    pub fn with_reference_spec(&self, reference: FrameSpec) -> Self {
        Self {
            reference,
            candidate: self.candidate.clone(),
            maps: self.maps,
            delivery: self.delivery,
            env: self.env,
            max_threads: self.max_threads,
            max_pixels: self.max_pixels,
            concurrency: self.concurrency,
        }
    }
}

/// Outcome of checking a [`MemoryAmount`] or [`ResourcePlan`] against a byte
/// ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BudgetCheck {
    /// Conservative upper bound is known and `<= limit`.
    FitsBound,
    /// No conservative upper bound is known, but the empirical estimate is
    /// `<= limit` (advisory only — not a guarantee).
    FitsEstimateOnly,
    /// Empirical estimate is known and exceeds `limit`.
    ExceedsEstimate,
    /// Conservative upper bound exceeds `limit` (even if the typical estimate
    /// fits or is absent).
    ExceedsBound,
    /// Neither an estimate nor an upper bound is known.
    Unknown,
}

impl BudgetCheck {
    /// Whether the conservative upper bound guarantees fitting within `limit`.
    #[must_use]
    pub const fn fits_conservatively(self) -> bool {
        matches!(self, Self::FitsBound)
    }

    /// Whether the known estimate or bound clearly exceeds `limit`.
    #[must_use]
    pub const fn clearly_exceeds(self) -> bool {
        matches!(self, Self::ExceedsEstimate | Self::ExceedsBound)
    }
}

/// Memory quantity explicitly distinguishing empirical estimates, conservative
/// upper bounds, exact deterministic sizes, and unknown axes.
///
/// Whenever both `estimate_bytes` and `upper_bound_bytes` are present,
/// `estimate_bytes <= upper_bound_bytes` is guaranteed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryAmount {
    estimate_bytes: Option<u64>,
    upper_bound_bytes: Option<u64>,
}

impl MemoryAmount {
    /// Unknown memory quantity (`estimate = None`, `upper_bound = None`).
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            estimate_bytes: None,
            upper_bound_bytes: None,
        }
    }

    /// Exactly zero bytes (`estimate = Some(0)`, `upper_bound = Some(0)`).
    #[must_use]
    pub const fn zero() -> Self {
        Self::exact(0)
    }

    /// Exact deterministic byte count (`estimate == upper_bound == bytes`).
    #[must_use]
    pub const fn exact(bytes: u64) -> Self {
        Self {
            estimate_bytes: Some(bytes),
            upper_bound_bytes: Some(bytes),
        }
    }

    /// Empirical/typical estimate only (no conservative upper bound claimed).
    #[must_use]
    pub const fn estimate(bytes: u64) -> Self {
        Self {
            estimate_bytes: Some(bytes),
            upper_bound_bytes: None,
        }
    }

    /// Conservative upper bound only (typical estimate unspecified).
    #[must_use]
    pub const fn upper_bound(bytes: u64) -> Self {
        Self {
            estimate_bytes: None,
            upper_bound_bytes: Some(bytes),
        }
    }

    /// Both typical estimate and conservative upper bound. Clamps
    /// `upper_bound >= estimate` so the ordering invariant always holds.
    #[must_use]
    pub const fn bounded(estimate_bytes: u64, upper_bound_bytes: u64) -> Self {
        let max = if upper_bound_bytes < estimate_bytes {
            estimate_bytes
        } else {
            upper_bound_bytes
        };
        Self {
            estimate_bytes: Some(estimate_bytes),
            upper_bound_bytes: Some(max),
        }
    }

    /// Typical/expected bytes, if modeled.
    #[must_use]
    pub const fn estimate_bytes(self) -> Option<u64> {
        self.estimate_bytes
    }

    /// Conservative upper bound in bytes, if modeled.
    #[must_use]
    pub const fn upper_bound_bytes(self) -> Option<u64> {
        self.upper_bound_bytes
    }

    /// True when neither an estimate nor an upper bound is known.
    #[must_use]
    pub const fn is_unknown(self) -> bool {
        self.estimate_bytes.is_none() && self.upper_bound_bytes.is_none()
    }

    /// True only when both estimate and upper bound are known to be zero.
    #[must_use]
    pub const fn is_exact_zero(self) -> bool {
        matches!(self.estimate_bytes, Some(0)) && matches!(self.upper_bound_bytes, Some(0))
    }

    /// Whether a typical estimate is present.
    #[must_use]
    pub const fn has_estimate(self) -> bool {
        self.estimate_bytes.is_some()
    }

    /// Whether a conservative upper bound is present.
    #[must_use]
    pub const fn has_upper_bound(self) -> bool {
        self.upper_bound_bytes.is_some()
    }

    /// Combine two concurrent/co-resident quantities. Unknowns propagate as
    /// `None` rather than silently collapsing to zero.
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        let estimate_bytes = match (self.estimate_bytes, rhs.estimate_bytes) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            _ => None,
        };
        let upper_bound_bytes = match (self.upper_bound_bytes, rhs.upper_bound_bytes) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            _ => None,
        };
        Self {
            estimate_bytes,
            upper_bound_bytes,
        }
    }

    /// Peak envelope across two sequential (non-overlapping) phases. Unknowns
    /// propagate as `None`.
    #[must_use]
    pub const fn max_envelope(self, rhs: Self) -> Self {
        let estimate_bytes = match (self.estimate_bytes, rhs.estimate_bytes) {
            (Some(a), Some(b)) => Some(if a > b { a } else { b }),
            _ => None,
        };
        let upper_bound_bytes = match (self.upper_bound_bytes, rhs.upper_bound_bytes) {
            (Some(a), Some(b)) => Some(if a > b { a } else { b }),
            _ => None,
        };
        Self {
            estimate_bytes,
            upper_bound_bytes,
        }
    }

    /// Scale a per-lane quantity by `factor` concurrent lanes. Scaling by `0`
    /// yields [`Self::zero`]; scaling an unknown axis by `>= 1` stays unknown.
    #[must_use]
    pub const fn saturating_mul(self, factor: u64) -> Self {
        if factor == 0 {
            return Self::zero();
        }
        let estimate_bytes = match self.estimate_bytes {
            Some(a) => Some(a.saturating_mul(factor)),
            None => None,
        };
        let upper_bound_bytes = match self.upper_bound_bytes {
            Some(a) => Some(a.saturating_mul(factor)),
            None => None,
        };
        Self {
            estimate_bytes,
            upper_bound_bytes,
        }
    }

    /// Compare this amount against a byte ceiling `limit`.
    #[must_use]
    pub const fn fits(self, limit: u64) -> BudgetCheck {
        if let Some(est) = self.estimate_bytes
            && est > limit
        {
            return BudgetCheck::ExceedsEstimate;
        }
        if let Some(bound) = self.upper_bound_bytes {
            if bound <= limit {
                return BudgetCheck::FitsBound;
            }
            return BudgetCheck::ExceedsBound;
        }
        if self.estimate_bytes.is_some() {
            BudgetCheck::FitsEstimateOnly
        } else {
            BudgetCheck::Unknown
        }
    }
}

/// Host RAM and device VRAM memory pair.
///
/// Host and device memory are always tracked separately and never summed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryFootprint {
    host: MemoryAmount,
    device: MemoryAmount,
}

impl MemoryFootprint {
    /// Both host and device unknown.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            host: MemoryAmount::unknown(),
            device: MemoryAmount::unknown(),
        }
    }

    /// Exactly zero host RAM and zero device VRAM.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            host: MemoryAmount::zero(),
            device: MemoryAmount::zero(),
        }
    }

    /// Explicit host RAM and device VRAM quantities.
    #[must_use]
    pub const fn new(host: MemoryAmount, device: MemoryAmount) -> Self {
        Self { host, device }
    }

    /// Pure-CPU footprint: sets `host` and explicitly marks `device` as
    /// [`MemoryAmount::zero`].
    #[must_use]
    pub const fn host_only(host: MemoryAmount) -> Self {
        Self {
            host,
            device: MemoryAmount::zero(),
        }
    }

    /// Host RAM quantity.
    #[must_use]
    pub const fn host(self) -> MemoryAmount {
        self.host
    }

    /// Device memory (VRAM) quantity.
    #[must_use]
    pub const fn device(self) -> MemoryAmount {
        self.device
    }

    /// Replace host RAM quantity.
    #[must_use]
    pub const fn with_host(mut self, host: MemoryAmount) -> Self {
        self.host = host;
        self
    }

    /// Replace device VRAM quantity.
    #[must_use]
    pub const fn with_device(mut self, device: MemoryAmount) -> Self {
        self.device = device;
        self
    }

    /// True when both host and device axes are unknown.
    #[must_use]
    pub const fn is_unknown(self) -> bool {
        self.host.is_unknown() && self.device.is_unknown()
    }

    /// Co-resident sum across host and device independently.
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            host: self.host.saturating_add(rhs.host),
            device: self.device.saturating_add(rhs.device),
        }
    }

    /// Sequential phase peak envelope across host and device independently.
    #[must_use]
    pub const fn max_envelope(self, rhs: Self) -> Self {
        Self {
            host: self.host.max_envelope(rhs.host),
            device: self.device.max_envelope(rhs.device),
        }
    }

    /// Scale both axes by `factor` concurrent lanes.
    #[must_use]
    pub const fn saturating_mul(self, factor: u64) -> Self {
        Self {
            host: self.host.saturating_mul(factor),
            device: self.device.saturating_mul(factor),
        }
    }
}

/// What allocations a plan's `upper_bound_bytes` fields cover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BoundScope {
    /// No conservative upper bound is claimed (unknown or empirical estimate only).
    #[default]
    None,
    /// Upper bounds cover allocations owned directly by the metric crate
    /// (excluding allocator fragmentation, global thread pools, and opaque
    /// third-party dependency scratch).
    MetricOwned,
    /// Upper bounds cover metric-owned allocations plus all modeled dependency
    /// buffers for the operation (excluding OS page rounding, allocator arena
    /// retention, and global driver/runtime pools).
    AllKnownDependencies,
}

impl BoundScope {
    /// Stable lowercase identifier for calibration logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::MetricOwned => "metric_owned",
            Self::AllKnownDependencies => "all_known_dependencies",
        }
    }
}

/// Operation-specific, pre-allocation resource plan returned by `plan_*` APIs.
///
/// See the [module documentation](self) for the exact inclusive/exclusive
/// lifetime rules of `prepare_peak`, `retained`, `eval_scratch`, `output`, and
/// `context_init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourcePlan {
    operation: OperationKind,
    backend: Option<Backend>,
    bound_scope: BoundScope,
    prepare_peak: MemoryFootprint,
    retained: MemoryFootprint,
    eval_scratch: MemoryFootprint,
    output: MemoryFootprint,
    context_init: MemoryFootprint,
    wall_ms: Option<u64>,
    cpu_ms: Option<u64>,
    threading: Option<ThreadingInformation>,
    concurrency: u32,
}

impl ResourcePlan {
    /// Unknown plan for `operation` (zero heap allocations).
    #[must_use]
    pub const fn unknown(operation: OperationKind) -> Self {
        Self {
            operation,
            backend: None,
            bound_scope: BoundScope::None,
            prepare_peak: MemoryFootprint::unknown(),
            retained: MemoryFootprint::unknown(),
            eval_scratch: MemoryFootprint::unknown(),
            output: MemoryFootprint::unknown(),
            context_init: MemoryFootprint::unknown(),
            wall_ms: None,
            cpu_ms: None,
            threading: None,
            concurrency: 1,
        }
    }

    /// Start a pure-CPU plan for `operation` with explicit zero device VRAM and
    /// zero one-time context init across all buckets; refine modeled host
    /// buckets with `with_*` setters.
    #[must_use]
    pub const fn cpu(operation: OperationKind) -> Self {
        Self {
            operation,
            backend: Some(Backend::Cpu),
            bound_scope: BoundScope::None,
            prepare_peak: MemoryFootprint::zero(),
            retained: MemoryFootprint::zero(),
            eval_scratch: MemoryFootprint::zero(),
            output: MemoryFootprint::zero(),
            context_init: MemoryFootprint::zero(),
            wall_ms: None,
            cpu_ms: None,
            threading: None,
            concurrency: 1,
        }
    }

    /// Set the compute backend this plan describes.
    #[must_use]
    pub const fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Declare what allocations the plan's conservative upper bounds cover.
    #[must_use]
    pub const fn with_bound_scope(mut self, scope: BoundScope) -> Self {
        self.bound_scope = scope;
        self
    }

    /// Set inclusive peak memory live during preparation/initialization.
    #[must_use]
    pub const fn with_prepare_peak(mut self, footprint: MemoryFootprint) -> Self {
        self.prepare_peak = footprint;
        self
    }

    /// Set persistent cache memory retained after preparation/initialization returns.
    #[must_use]
    pub const fn with_retained(mut self, footprint: MemoryFootprint) -> Self {
        self.retained = footprint;
        self
    }

    /// Set per-concurrent-call working/scratch memory (exclusive of `retained`,
    /// `output`, and caller-owned input frames).
    #[must_use]
    pub const fn with_eval_scratch(mut self, footprint: MemoryFootprint) -> Self {
        self.eval_scratch = footprint;
        self
    }

    /// Set per-call owned output memory returned to the caller (`zero` for
    /// zero-copy lending callbacks).
    #[must_use]
    pub const fn with_output(mut self, footprint: MemoryFootprint) -> Self {
        self.output = footprint;
        self
    }

    /// Set optional one-time per-process/per-device runtime initialization memory.
    #[must_use]
    pub const fn with_context_init(mut self, footprint: MemoryFootprint) -> Self {
        self.context_init = footprint;
        self
    }

    /// Set single-thread predicted wall-clock time in milliseconds.
    #[must_use]
    pub const fn with_wall_ms(mut self, wall_ms: u64) -> Self {
        self.wall_ms = Some(wall_ms);
        self
    }

    /// Set total predicted CPU time summed across all threads in milliseconds.
    #[must_use]
    pub const fn with_cpu_ms(mut self, cpu_ms: u64) -> Self {
        self.cpu_ms = Some(cpu_ms);
        self
    }

    /// Set the core-scaling model.
    #[must_use]
    pub const fn with_threading(mut self, threading: ThreadingInformation) -> Self {
        self.threading = Some(threading);
        self
    }

    /// Record the intended concurrency count (`>= 1`) from [`ResourceQuery::concurrency`].
    #[must_use]
    pub const fn with_concurrency(mut self, concurrency: u32) -> Self {
        self.concurrency = if concurrency == 0 { 1 } else { concurrency };
        self
    }

    /// Operation kind this plan describes.
    #[must_use]
    pub const fn operation(&self) -> OperationKind {
        self.operation
    }

    /// Compute backend this plan describes, if known.
    #[must_use]
    pub const fn backend(&self) -> Option<Backend> {
        self.backend
    }

    /// Scope of conservative upper bounds claimed by this plan.
    #[must_use]
    pub const fn bound_scope(&self) -> BoundScope {
        self.bound_scope
    }

    /// Inclusive peak memory during preparation/initialization.
    #[must_use]
    pub const fn prepare_peak(&self) -> MemoryFootprint {
        self.prepare_peak
    }

    /// Persistent memory retained after preparation/initialization returns.
    #[must_use]
    pub const fn retained(&self) -> MemoryFootprint {
        self.retained
    }

    /// Per-call working/scratch memory (for 1 concurrent evaluation).
    #[must_use]
    pub const fn eval_scratch(&self) -> MemoryFootprint {
        self.eval_scratch
    }

    /// Per-call caller-returned owned output memory (for 1 evaluation).
    #[must_use]
    pub const fn output(&self) -> MemoryFootprint {
        self.output
    }

    /// One-time per-process or per-device initialization memory.
    #[must_use]
    pub const fn context_init(&self) -> MemoryFootprint {
        self.context_init
    }

    /// Predicted wall-clock time in milliseconds (single-thread unless produced
    /// by [`Self::at_cores`]).
    #[must_use]
    pub const fn wall_ms(&self) -> Option<u64> {
        self.wall_ms
    }

    /// Predicted total CPU time in milliseconds.
    #[must_use]
    pub const fn cpu_ms(&self) -> Option<u64> {
        self.cpu_ms
    }

    /// Core-scaling model, if known.
    #[must_use]
    pub const fn threading(&self) -> Option<ThreadingInformation> {
        self.threading
    }

    /// Intended concurrency count recorded on this plan (`>= 1`).
    #[must_use]
    pub const fn concurrency(&self) -> u32 {
        self.concurrency
    }

    /// Peak operation memory for `self.concurrency()` concurrent lanes:
    /// `max(prepare_peak, retained + concurrency * (eval_scratch + output))`.
    ///
    /// Does not include one-time `context_init` or caller-owned input buffers.
    #[must_use]
    pub const fn operation_peak(&self) -> MemoryFootprint {
        self.peak_for_concurrency(self.concurrency)
    }

    /// Peak operation memory for `concurrency` concurrent lanes sharing
    /// `retained` once: `max(prepare_peak, retained + concurrency * (eval_scratch + output))`.
    #[must_use]
    pub const fn peak_for_concurrency(&self, concurrency: u32) -> MemoryFootprint {
        let per_lane = self.eval_scratch.saturating_add(self.output);
        let active = self
            .retained
            .saturating_add(per_lane.saturating_mul(concurrency as u64));
        self.prepare_peak.max_envelope(active)
    }

    /// Combined peak memory for preparing **one** reference (`prepare`) and
    /// then running `concurrency` simultaneous warm evaluations (`eval`):
    ///
    /// `max(prepare.prepare_peak, prepare.retained + concurrency * (eval.eval_scratch + eval.output))`
    ///
    /// Charges `prepare.retained` once and never double-counts.
    #[must_use]
    pub const fn combine_warm(
        prepare: &ResourcePlan,
        eval: &ResourcePlan,
        concurrency: u32,
    ) -> MemoryFootprint {
        let per_lane = eval.eval_scratch.saturating_add(eval.output);
        let warm_peak = prepare
            .retained
            .saturating_add(per_lane.saturating_mul(concurrency as u64));
        prepare.prepare_peak.max_envelope(warm_peak)
    }

    /// Combined peak memory for **one** parent reference (`parent_prepare`)
    /// plus `concurrency` simultaneous prepared regions (`region_prepare`) and
    /// region evaluations (`region_eval`).
    #[must_use]
    pub const fn combine_region(
        parent_prepare: &ResourcePlan,
        region_prepare: &ResourcePlan,
        region_eval: &ResourcePlan,
        concurrency: u32,
    ) -> MemoryFootprint {
        let per_region_active = region_prepare
            .retained
            .saturating_add(region_eval.eval_scratch)
            .saturating_add(region_eval.output);
        let per_region_peak = region_prepare.prepare_peak.max_envelope(per_region_active);
        let with_regions = parent_prepare
            .retained
            .saturating_add(per_region_peak.saturating_mul(concurrency as u64));
        parent_prepare.prepare_peak.max_envelope(with_regions)
    }

    /// Combined peak memory for **one** parent reference (`parent_prepare`),
    /// **one** incremental patch session (`session_prepare`), and an active
    /// patch operation (`patch_op`).
    #[must_use]
    pub const fn combine_patch_session(
        parent_prepare: &ResourcePlan,
        session_prepare: &ResourcePlan,
        patch_op: &ResourcePlan,
    ) -> MemoryFootprint {
        let session_active = session_prepare
            .retained
            .saturating_add(patch_op.eval_scratch)
            .saturating_add(patch_op.output);
        let session_peak = session_prepare.prepare_peak.max_envelope(session_active);
        let with_session = parent_prepare.retained.saturating_add(session_peak);
        parent_prepare.prepare_peak.max_envelope(with_session)
    }

    /// Rescale single-thread `wall_ms` for `cores` available CPU cores using
    /// [`Self::threading`]. Mirrors `zencodec::estimate::ResourceEstimate::at_cores`.
    #[must_use]
    pub const fn at_cores(&self, cores: usize) -> Self {
        let mut out = *self;
        if let (Some(wall), Some(threading)) = (self.wall_ms, self.threading) {
            let n = threading.effective_threads(cores);
            let n = if n == 0 { 1 } else { n };
            out.wall_ms = Some(wall / n);
        }
        out
    }

    /// Check `operation_peak().host()` against a host RAM byte ceiling.
    #[must_use]
    pub const fn fits_host_budget(&self, limit_bytes: u64) -> BudgetCheck {
        self.operation_peak().host().fits(limit_bytes)
    }

    /// Check `operation_peak().device()` against a device VRAM byte ceiling.
    #[must_use]
    pub const fn fits_device_budget(&self, limit_bytes: u64) -> BudgetCheck {
        self.operation_peak().device().fits(limit_bytes)
    }

    /// Verify internal structural invariants of this plan.
    ///
    /// Checks:
    /// - Whenever both `prepare_peak` and `retained` are modeled on host or
    ///   device, `prepare_peak >= retained` (inclusive preparation lifetime).
    /// - Whenever `bound_scope != BoundScope::None`, at least one upper bound
    ///   is present on `prepare_peak`, `retained`, `eval_scratch`, or `output`.
    pub fn validate_invariants(&self) -> Result<(), &'static str> {
        for (prep, ret) in [
            (self.prepare_peak.host(), self.retained.host()),
            (self.prepare_peak.device(), self.retained.device()),
        ] {
            if let (Some(p), Some(r)) = (prep.estimate_bytes(), ret.estimate_bytes())
                && p < r
            {
                return Err("prepare_peak estimate must be >= retained estimate");
            }
            if let (Some(p), Some(r)) = (prep.upper_bound_bytes(), ret.upper_bound_bytes())
                && p < r
            {
                return Err("prepare_peak upper bound must be >= retained upper bound");
            }
        }
        if self.bound_scope != BoundScope::None {
            let any_bound = [
                self.prepare_peak,
                self.retained,
                self.eval_scratch,
                self.output,
            ]
            .iter()
            .any(|f| f.host().has_upper_bound() || f.device().has_upper_bound());
            if !any_bound {
                return Err("non-None bound_scope requires at least one upper bound");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::formats;

    #[test]
    fn memory_amount_propagates_unknowns_and_orders_bounds() {
        assert!(MemoryAmount::unknown().is_unknown());
        assert!(MemoryAmount::zero().is_exact_zero());
        assert_eq!(
            MemoryAmount::bounded(200, 100).upper_bound_bytes(),
            Some(200)
        );

        // Unknown + known stays unknown (never collapses to zero).
        let sum = MemoryAmount::exact(64).saturating_add(MemoryAmount::unknown());
        assert_eq!(sum.estimate_bytes(), None);
        assert_eq!(sum.upper_bound_bytes(), None);

        let est_plus_bound = MemoryAmount::estimate(64).saturating_add(MemoryAmount::exact(32));
        assert_eq!(est_plus_bound.estimate_bytes(), Some(96));
        assert_eq!(est_plus_bound.upper_bound_bytes(), None);

        assert_eq!(
            MemoryAmount::unknown().saturating_mul(0),
            MemoryAmount::zero()
        );
        assert!(MemoryAmount::unknown().saturating_mul(2).is_unknown());
    }

    #[test]
    fn budget_check_distinguishes_bound_estimate_and_unknown() {
        assert_eq!(MemoryAmount::unknown().fits(1000), BudgetCheck::Unknown);
        assert_eq!(
            MemoryAmount::estimate(500).fits(1000),
            BudgetCheck::FitsEstimateOnly
        );
        assert_eq!(
            MemoryAmount::estimate(1500).fits(1000),
            BudgetCheck::ExceedsEstimate
        );
        assert_eq!(
            MemoryAmount::bounded(500, 900).fits(1000),
            BudgetCheck::FitsBound
        );
        assert_eq!(
            MemoryAmount::bounded(500, 1200).fits(1000),
            BudgetCheck::ExceedsBound
        );
    }

    #[test]
    fn combine_warm_charges_cache_once_and_scales_scratch() {
        let prep = ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(150, 180)))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(100, 110)));
        let eval = ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(40, 50)))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(10)));

        prep.validate_invariants().unwrap();
        eval.validate_invariants().unwrap();

        // 1 concurrent eval: max(150, 100 + 1*50) = 150 est; max(180, 110 + 1*60) = 180 max
        let c1 = ResourcePlan::combine_warm(&prep, &eval, 1);
        assert_eq!(c1.host().estimate_bytes(), Some(150));
        assert_eq!(c1.host().upper_bound_bytes(), Some(180));
        assert!(c1.device().is_exact_zero());

        // 4 concurrent evals: 100 + 4*50 = 300 est; 110 + 4*60 = 350 max (cache charged ONCE!)
        let c4 = ResourcePlan::combine_warm(&prep, &eval, 4);
        assert_eq!(c4.host().estimate_bytes(), Some(300));
        assert_eq!(c4.host().upper_bound_bytes(), Some(350));
    }

    #[test]
    fn at_cores_matches_zencodec_scaling_semantics() {
        let plan = ResourcePlan::cpu(OperationKind::Evaluate)
            .with_wall_ms(1000)
            .with_cpu_ms(1000)
            .with_threading(ThreadingInformation::parallel(8));
        assert_eq!(plan.at_cores(4).wall_ms(), Some(250));
        assert_eq!(plan.at_cores(32).wall_ms(), Some(125));
        assert_eq!(plan.at_cores(4).cpu_ms(), Some(1000));
    }

    #[test]
    fn frame_spec_uncompressed_bytes_and_planar_detection() {
        let packed = FrameSpec::packed(64, 32, formats::RGB8_SRGB.clone());
        assert_eq!(packed.uncompressed_bytes(), Some(64 * 32 * 3));
        assert!(!packed.is_linear_srgb_f32_planar());

        let planar = FrameSpec::planar_linear_rgb_f32(64, 32);
        assert_eq!(planar.uncompressed_bytes(), Some(64 * 32 * 3 * 4));
        assert!(planar.is_linear_srgb_f32_planar());
    }

    #[test]
    fn unknown_plan_allocates_zero() {
        let info = allocation_counter::measure(|| {
            let p = ResourcePlan::unknown(OperationKind::Evaluate);
            assert!(p.operation_peak().is_unknown());
        });
        assert_eq!(info.count_total, 0);
    }
}
