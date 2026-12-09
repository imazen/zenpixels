#!/usr/bin/env python3
"""Extract the live 0.6 conversion kernel catalog from zenpixels-convert/src into site/dist/kernels-data.js."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "zenpixels-convert" / "src"

ALL_PRESETS = ["SCALAR", "LAYOUT", "WEB_SDR", "WEB_HDR", "HDR", "OKLAB", "GAINMAP", "ROW_PIPELINE", "ALL"]
P_LAYOUT = ["LAYOUT", "WEB_SDR", "WEB_HDR", "ROW_PIPELINE", "ALL"]
P_STRIP = ["WEB_SDR", "WEB_HDR", "HDR", "OKLAB", "ROW_PIPELINE", "ALL"]
P_SRGB = ["WEB_SDR", "WEB_HDR", "ROW_PIPELINE", "ALL"]
P_GAMUT = ["WEB_SDR", "WEB_HDR", "HDR", "ROW_PIPELINE", "ALL"]
P_HDR = ["WEB_HDR", "HDR", "ROW_PIPELINE", "ALL"]
P_OKLAB = ["OKLAB", "ROW_PIPELINE", "ALL"]
P_ROW_ONLY = ["ROW_PIPELINE", "ALL"]
P_GAMMA_POW = ["WEB_HDR", "GAINMAP", "ROW_PIPELINE", "ALL"]
P_GAINMAP = ["WEB_HDR", "GAINMAP", "ALL"]
P_ALWAYS = ["ALWAYS"]

# Exact ByteFastPath metadata matching zenpixels-convert/src/strip.rs::exec_garb_byte_fast_path
# and Accelerators::with_byte_layout().
BYTE_FAST_PATH_META = {
    "Memcpy": (
        "Universal Strip Core", "SCALAR", ALL_PRESETS, "scalar core", "default", "memcpy",
        "Zero-cost contiguous row copy when source and destination encodings already match.",
    ),
    "Rgb8ToGray8": (
        "Gray & Luma", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "strip_simd",
        "Fixed-point encoded Y' luma (BT.709/BT.601/BT.2020) — 0-bit identical between scalar and AVX2/NEON/WASM128.",
    ),
    "Rgb8ToRgba8": (
        "Alpha, Premul & Matte", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "Expands 3bpp RGB8 -> 4bpp RGBA8 filling opaque alpha 255 in one pass without float promotion.",
    ),
    "Rgb8ToBgra8": (
        "Layout & Swizzle", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "Fused 3bpp -> 4bpp R<->B channel swap + opaque alpha insertion in one RAM pass.",
    ),
    "Rgba8ToRgb8": (
        "Alpha, Premul & Matte", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "Packs 4bpp RGBA8 -> 3bpp RGB8 discarding alpha after AlphaPolicy authorizes removal.",
    ),
    "Bgra8ToRgb8": (
        "Layout & Swizzle", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "Fused 4bpp BGRA8 -> 3bpp RGB8 R<->B swap + alpha strip in one pass.",
    ),
    "SwapRb3U8": (
        "Layout & Swizzle", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "3-byte RGB8 <-> BGR8 swap using 12-byte/48-byte cross-lane SIMD shuffle masks.",
    ),
    "SwapRb4U8": (
        "Layout & Swizzle", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "4-byte RGBA8 <-> BGRA8 / RGBX8 <-> BGRX8 in-register byte swizzle.",
    ),
    "FillAlpha4U8": (
        "Alpha, Premul & Matte", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "Sets 4th byte to 255 (RGBX8 -> RGBA8, BGRX8 -> BGRA8) via SIMD mask.",
    ),
    "SwapRbFillAlpha4U8": (
        "Layout & Swizzle", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Swaps R<->B and sets 4th byte to 255 in one pass (RGBX8 -> BGRA8) without float promotion.",
    ),
    "Gray8ToRgb8": (
        "Gray & Luma", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Replicates 1-byte Gray8 -> 3-byte RGB8 directly on row bytes.",
    ),
    "Gray8ToRgba8": (
        "Gray & Luma", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "garb",
        "Replicates 1-byte Gray8 -> 4-byte RGBA8 with opaque 255 alpha in one SIMD pass.",
    ),
    "U8ToU16Exact": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Lossless exact integer widening via bit replication (v * 257 = (v << 8) | v).",
    ),
    "U16ToU8Round": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Exact round-to-nearest U16 -> U8 (((v * 255) + 32895) >> 16) with zero float conversion.",
    ),
    "U16ToU8Trunc": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Exact floor-truncation U16 -> U8 (((v * 255) + 255) >> 16) for DepthPolicy::Truncate.",
    ),
    "Rgba8StraightToPremul": (
        "Alpha, Premul & Matte", "LAYOUT", P_LAYOUT, "with_byte_layout()", "default", "strip_simd",
        "Exact integer RGBA8/BGRA8 straight -> premultiplied (round or truncate) matching scalar bit-for-bit.",
    ),
    "Rgba8PremulToStraight": (
        "Alpha, Premul & Matte", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar LUT",
        "Exact 256-entry fixed-point reciprocal LUT for RGBA8/BGRA8 premul -> straight (a==0 -> 0).",
    ),
    "RepackIntSameDepth": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Lossless integer bit-packing repacking at identical effective depth (e.g. U10_LSB <-> P010, Shifted U32).",
    ),
    "NarrowBitShift": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "scalar",
        "Exact ITU-R BT.2100-3 Table 9 narrow-range integer bit-shift preserving footroom & headroom.",
    ),
}

FAST_ROW_META = {
    "F16ToF32": (
        "Depth & Packing", "HDR", P_HDR, "with_f16()", "default", "f16_scalar / magetypes",
        "Contiguous row IEEE-754 binary16 -> F32 unpack (hardware F16C / NEON-fp16 / WASM SIMD; scalar fallback).",
    ),
    "F32ToF16": (
        "Depth & Packing", "HDR", P_HDR, "with_f16()", "default", "f16_scalar / magetypes",
        "Contiguous row F32 -> binary16 round-to-nearest-even pack without AoS<->SoA bounce.",
    ),
    "U8ToF32": (
        "Depth & Packing", "WEB_SDR / HDR / OKLAB", P_STRIP, "with_strip_simd()", "default", "strip_simd",
        "Direct contiguous row U8 -> F32 exact normalization (v / 255.0).",
    ),
    "F32ToU8": (
        "Depth & Packing", "WEB_SDR / HDR / OKLAB", P_STRIP, "with_strip_simd()", "default", "strip_simd",
        "Direct contiguous row F32 -> U8 quantization (round or truncate).",
    ),
    "U16ToF32": (
        "Depth & Packing", "WEB_SDR / HDR / OKLAB", P_STRIP, "with_strip_simd()", "default", "strip_simd",
        "Direct contiguous row U16 -> F32 exact normalization (v / 65535.0).",
    ),
    "F32ToU16": (
        "Depth & Packing", "WEB_SDR / HDR / OKLAB", P_STRIP, "with_strip_simd()", "default", "strip_simd",
        "Direct contiguous row F32 -> U16 quantization (round or truncate).",
    ),
    "SrgbU8ToLinF32": (
        "SDR Transfers", "WEB_SDR", P_SRGB, "with_srgb()", "default", "linear-srgb",
        "Direct sRGB U8 -> linear F32 LUT row decode skipping both /255 and powf.",
    ),
    "LinF32ToSrgbU8": (
        "SDR Transfers", "WEB_SDR", P_SRGB, "with_srgb()", "default", "strip_simd / linear-srgb",
        "Fused linear F32 -> sRGB U8 polynomial + quantization in one RAM pass (zero intermediate F32).",
    ),
    "TransferF32": (
        "SDR Transfers", "WEB_SDR / WEB_HDR / HDR / ROW_PIPELINE",
        ["WEB_SDR", "WEB_HDR", "HDR", "ROW_PIPELINE", "ALL"], "with_srgb() / with_bt709() / with_gamma22() / with_hdr_simd()",
        "default", "linear-srgb / transfers",
        "Direct contiguous F32 transfer EOTF/OETF row pass (sRGB, BT.709, Gamma 2.2/Adobe/DCI, PQ, HLG).",
    ),
    "Srgb8MatrixExact": (
        "Gamut & Fused TF+Matrix", "WEB_SDR", P_SRGB, "WEB_SDR fused matrix", "default", "strip_simd",
        "Fused 1-pass exact U8 sRGB-TRC -> 3x3 matrix -> sRGB-TRC U8 (0-bit scalar parity).",
    ),
    "Srgb8MatrixApproxQ14": (
        "Gamut & Fused TF+Matrix", "WEB_SDR", P_SRGB, "WEB_SDR fused matrix", "default", "strip_simd",
        "Opt-in fast Q14 fixed-point U8 sRGB-TRC -> 3x3 matrix -> sRGB-TRC U8 (allow_approximate, <=1 LSB).",
    ),
}

MICRO_OP_META = {
    "ExpandNarrow": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Expands narrow studio integer codes (8..=16 bit) to full [0.0, 1.0] in the 1 KiB stack StripBuf.",
    ),
    "CompressNarrow": (
        "Depth & Packing", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Compresses full [0.0, 1.0] color channels to narrow studio range (alpha untouched).",
    ),
    "ScaleLinear": (
        "HDR Transfers & Tone Map", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Rescales relative linear luminance when crossing diffuse-white anchors.",
    ),
    "Unpremul": (
        "Alpha, Premul & Matte", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Divides color lanes by alpha in the 64-pixel SoA StripBuf (alpha <= 0 -> 0).",
    ),
    "Premul": (
        "Alpha, Premul & Matte", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Multiplies color lanes by alpha in the 64-pixel SoA StripBuf.",
    ),
    "Eotf": (
        "SDR Transfers", "WEB_SDR / WEB_HDR / HDR / ROW_PIPELINE",
        ALL_PRESETS,
        "scalar core + optional transfer slots", "default", "linear-srgb / transfers",
        "Source transfer EOTF (sRGB, BT.709, Gamma 2.2/2.8, Adobe RGB, DCI, PQ, HLG scene/display) on SoA strips.",
    ),
    "Oetf": (
        "SDR Transfers", "WEB_SDR / WEB_HDR / HDR / ROW_PIPELINE",
        ALL_PRESETS,
        "scalar core + optional transfer slots", "default", "linear-srgb / transfers",
        "Destination transfer OETF on SoA strips (supports extended odd symmetry for PreserveExtended).",
    ),
    "Gamut3x3": (
        "Gamut & Fused TF+Matrix", "WEB_SDR / HDR", P_GAMUT, "with_gamut_3x3()", "default", "accelerators (attune)",
        "Linear-light 3x3 gamut matrix directly on SoA r/g/b 64-element slices (plain mul+add for 0-bit scalar parity).",
    ),
    "RgbToOklab": (
        "Oklab & Soft Compress", "OKLAB", P_OKLAB, "with_oklab()", "oklab", "accelerators / magemath",
        "SoA linear RGB -> LMS -> division-free magemath Cbrtf -> Oklab directly from source primaries.",
    ),
    "OklabToRgb": (
        "Oklab & Soft Compress", "OKLAB", P_OKLAB, "with_oklab()", "oklab", "accelerators (attune)",
        "SoA Oklab -> LMS^3 -> linear RGB directly into destination primaries (zero BT.709 bottleneck).",
    ),
    "RgbToPerceptual": (
        "Perceptual & Polar", "SCALAR", ALL_PRESETS, "scalar core", "perceptual", "perceptual",
        "Linear RGB -> CieLab, CieLch, Oklch, Jzazbz, Jzczhz, HSL, or HSV.",
    ),
    "PerceptualToRgb": (
        "Perceptual & Polar", "SCALAR", ALL_PRESETS, "scalar core", "perceptual", "perceptual",
        "Perceptual/cylindrical color space inverse -> linear RGB.",
    ),
    "ToneMap": (
        "HDR Transfers & Tone Map", "Always (bt2446a / ToneMapper)", P_ALWAYS, "feature: bt2446a", "bt2446a", "tonemap",
        "Pluggable two-phase HDR->SDR StripMapper (built-in ITU-R BT.2446A or custom ToneMapper).",
    ),
    "SoftCompress": (
        "Oklab & Soft Compress", "OKLAB", P_OKLAB, "with_oklab()", "oklab", "tonemap/gamut_compress",
        "Hue-preserving OKLch rational-knee chroma roll-off for GamutPolicy::SoftCompress.",
    ),
    "ClampUnit": (
        "Gamut & Fused TF+Matrix", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Clamps color lanes to [0.0, 1.0] flushing NaN to 0.0 for GamutPolicy::Clip.",
    ),
    "RgbToGray": (
        "Gray & Luma", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Computes linear or encoded luminance from RGB channels using LumaCoefficients.",
    ),
    "GrayToRgb": (
        "Gray & Luma", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Broadcasts single luma lane r -> (r, g, b) inside StripBuf.",
    ),
    "CompositeMatte": (
        "Alpha, Premul & Matte", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Linear-light Porter-Duff over solid matte Color and sets alpha = 1.0.",
    ),
    "FillOpaqueAlpha": (
        "Alpha, Premul & Matte", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Sets StripBuf alpha lane to 1.0 (e.g. RGBX -> RGBA or Opaque canonicalization).",
    ),
}


def classify_byte_fast_path(name: str):
    if name in BYTE_FAST_PATH_META:
        return BYTE_FAST_PATH_META[name]
    if "Alpha" in name:
        return (
            "Alpha, Premul & Matte", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
            f"Zero-float wide-width ({name}) alpha channel add/drop/fill directly on row bytes.",
        )
    if "SwapRb" in name:
        return (
            "Layout & Swizzle", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
            f"Zero-float wide-width ({name}) R<->B channel swap directly on row bytes.",
        )
    if "Gray" in name:
        return (
            "Gray & Luma", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
            f"Zero-float wide-width ({name}) grayscale broadcast directly on row bytes.",
        )
    return (
        "Layout & Swizzle", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip",
        "Zero-float byte/integer layout fast path.",
    )


def classify_simd_fn(rel: str, fn: str):
    if rel.startswith("orient/"):
        bpp = re.search(r"transpose(\d+)", fn)
        w = f"{bpp.group(1)}-byte pixel" if bpp else "tiled"
        return (
            "Orientation / Transpose", "Always (fast-transpose)", P_ALWAYS, "feature: fast-transpose",
            "fast-transpose", "archmage",
            f"8x8 / 16x16 in-register SIMD matrix transpose specialized for {w} stride (1/2/3/4/6/8/12/16 Bpp each need distinct shuffle graphs).",
        )
    if rel == "scan.rs":
        return (
            "Scan Predicates", "Always (measure_claims())", P_ALWAYS, "always (measure_claims())",
            "default", "magetypes",
            "Read-only SIMD scan predicate (opaque / grayscale / binary alpha / float claims) powering measure_claims() and compaction.",
        )
    if rel == "planar_simd.rs":
        return (
            "Planar & Code Packing", "Always (planar reconstruction)", P_ALWAYS, "always (planar SIMD)",
            "default", "archmage / magetypes",
            "Native-width 0-bit-exact SIMD planar YCbCr/monochrome/RGB reconstruction with siting-exact chroma upsampling.",
        )
    if rel == "f16_scalar.rs":
        return (
            "Depth & Packing", "HDR", P_HDR, "with_f16()",
            "default", "magetypes",
            "Hardware F16C (AVX2) / NEON-fp16 / WASM SIMD IEEE-754 binary16 <-> F32 converter; dead-stripped in WEB_SDR.",
        )
    if rel == "strip_simd.rs":
        if "srgb8_matrix_approx" in fn:
            return (
                "Gamut & Fused TF+Matrix", "WEB_SDR", P_SRGB, "WEB_SDR fused matrix",
                "default", "archmage",
                "Opt-in Q14 fixed-point SIMD fused U8 sRGB-TRC -> 3x3 matrix -> sRGB-TRC U8 (<=1 LSB).",
            )
        if "srgb8_matrix" in fn:
            return (
                "Gamut & Fused TF+Matrix", "WEB_SDR", P_SRGB, "WEB_SDR fused matrix",
                "default", "archmage",
                "Exact 1-pass SIMD fused U8 sRGB-TRC -> 3x3 matrix -> sRGB-TRC U8 (0-bit scalar parity).",
            )
        if "lin_f32_to_srgb" in fn:
            return (
                "SDR Transfers", "WEB_SDR", P_SRGB, "with_srgb()",
                "default", "archmage / linear-srgb",
                "Fused SIMD linear F32 -> sRGB U8 polynomial + quantization in one pass.",
            )
        if "premul" in fn:
            return (
                "Alpha, Premul & Matte", "LAYOUT", P_LAYOUT, "with_byte_layout()",
                "default", "archmage",
                "Exact integer SIMD RGBA8/BGRA8 straight -> premultiplied matching scalar bit-for-bit.",
            )
        if "gray8" in fn:
            return (
                "Gray & Luma", "LAYOUT", P_LAYOUT, "with_byte_layout()",
                "default", "archmage",
                "SIMD fixed-point RGB8/BGR8/RGBA8/BGRA8 -> Gray8 encoded Y' luma kernel.",
            )
        if "unpack_strip" in fn or "pack_strip" in fn:
            return (
                "Universal Strip Core", "WEB_SDR / HDR / OKLAB", P_STRIP, "with_strip_simd()",
                "default", "archmage / magetypes",
                "Native-width SIMD AoS <-> 64-pixel SoA StripBuf deinterleave/interleave codec (U8/U16/F32).",
            )
        return (
            "Depth & Packing", "WEB_SDR / HDR / OKLAB", P_STRIP, "with_strip_simd()",
            "default", "archmage / magetypes",
            "Direct contiguous SIMD integer <-> F32 slice normalization / quantization.",
        )
    if rel == "transfers.rs":
        if "pq_" in fn:
            return (
                "HDR Transfers & Tone Map", "HDR", P_HDR, "with_hdr_simd()",
                "hdr-transfers", "magemath",
                "SIMD SMPTE ST 2084 PQ EOTF/OETF with diffuse-white anchor scaling.",
            )
        if "hlg_" in fn:
            return (
                "HDR Transfers & Tone Map", "HDR", P_HDR, "with_hdr_simd()",
                "hdr-transfers", "magemath",
                "SIMD ARIB STD-B67 HLG scene EOTF/OETF slice kernel.",
            )
        if "bt709" in fn:
            return (
                "SDR Transfers", "ROW_PIPELINE", P_ROW_ONLY, "with_bt709()",
                "default", "magemath",
                "SIMD ITU-R BT.709 EOTF/OETF via magemath Powf.",
            )
        if "gamma_pow" in fn:
            return (
                "SDR Transfers", "ROW_PIPELINE / GAINMAP", P_GAMMA_POW, "with_gamma22() / with_gainmap()",
                "default", "magemath",
                "Shared SIMD power kernel (Adobe RGB 563/256, DCI Cinema 2.6, non-unit gain-map gamma) with zero extra monomorphizations.",
            )
        return (
            "SDR Transfers", "ROW_PIPELINE", P_ROW_ONLY, "with_gamma22()",
            "default", "magemath",
            "SIMD ITU-T H.273 Gamma 2.2 EOTF/OETF kernel via magemath Powf.",
        )
    if rel == "gainmap_simd.rs":
        return (
            "Gain Map SIMD", "GAINMAP", P_GAINMAP, "with_gainmap()",
            "gainmap", "archmage / magemath",
            "Opt-in ISO 21496-1 / UltraHDR SIMD vertical blend, exp2 gain decode, and linear combine kernel (dead-stripped from ROW_PIPELINE).",
        )
    if rel == "hlg_render.rs":
        return (
            "HDR Transfers & Tone Map", "HDR", P_HDR, "with_hdr_simd()",
            "hdr-transfers", "magemath",
            "SIMD BT.2100-3 display HLG OOTF directly on SoA r/g/b slices.",
        )
    if rel == "tonemap/bt2446a.rs":
        return (
            "HDR Transfers & Tone Map", "Always (bt2446a)", P_ALWAYS, "feature: bt2446a",
            "bt2446a", "magemath / attune",
            "SIMD ITU-R BT.2446 Method A HDR -> SDR tone-mapping kernel (8-wide V3/NEON/WASM128, 16-wide AVX-512).",
        )
    if rel == "tonemap/gamut_compress.rs":
        return (
            "Oklab & Soft Compress", "OKLAB", P_OKLAB, "with_oklab()",
            "oklab", "magemath / attune",
            "SIMD OKLch rational-knee soft gamut compression kernel.",
        )
    if rel == "accelerators.rs":
        if "srgb" in fn:
            return (
                "SDR Transfers", "WEB_SDR", P_SRGB, "with_srgb()",
                "default", "linear-srgb",
                "SIMD sRGB EOTF/OETF/U8->linear wrapper delegating to linear-srgb (dead-stripped in SCALAR/LAYOUT).",
            )
        if "f16" in fn:
            return (
                "Depth & Packing", "HDR", P_HDR, "with_f16()",
                "default", "f16_scalar / magetypes",
                "Hardware F16C/NEON-fp16 binary16 <-> F32 slice entry wired by Accelerators::with_f16().",
            )
        if "oklab" in fn:
            return (
                "Oklab & Soft Compress", "OKLAB", P_OKLAB, "with_oklab()",
                "oklab", "magemath / attune",
                "SIMD SoA linear RGB <-> Oklab using division-free magemath::Cbrtf (0-bit scalar parity).",
            )
        if "soft_compress" in fn:
            return (
                "Oklab & Soft Compress", "OKLAB", P_OKLAB, "with_oklab()",
                "oklab", "tonemap/gamut_compress",
                "Strip dispatcher wiring OKLch SoftCompress SIMD behind Accelerators::with_oklab().",
            )
        if "hlg_display" in fn:
            return (
                "HDR Transfers & Tone Map", "HDR", P_HDR, "with_hdr_simd()",
                "hdr-transfers", "hlg_render",
                "Strip dispatcher wiring BT.2100-3 display HLG OOTF SIMD behind Accelerators::with_hdr_simd().",
            )
        return (
            "Gamut & Fused TF+Matrix", "WEB_SDR / HDR", P_GAMUT, "with_gamut_3x3()",
            "default", "attune",
            "SIMD SoA 3x3 linear gamut matrix (plain mul+add, no FMA contraction, 0-bit scalar parity across AVX-512/AVX2/NEON/WASM128).",
        )
    return (
        "Universal Strip Core", "ALL", ["ALL"], "ALL", "default", "archmage",
        "SIMD row conversion kernel.",
    )


def detect_git_ref() -> str:
    try:
        out = subprocess.check_output(
            ["jj", "--no-pager", "log", "-r", "@-", "--no-graph", "-T", "bookmarks"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        for tok in out.split():
            tok = tok.rstrip("*")
            if tok:
                return tok
    except Exception:
        pass
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if branch and branch != "HEAD":
            return branch
    except Exception:
        pass
    return "feat/0.5-greenfield"


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "site" / "dist" / "kernels-data.js"
    entries = []

    strip_lines = (SRC / "strip.rs").read_text().splitlines()

    # 1. ByteFastPath variants from strip.rs
    in_enum = False
    for idx, line in enumerate(strip_lines, 1):
        if "pub(crate) enum ByteFastPath" in line:
            in_enum = True
            continue
        if in_enum:
            if line.startswith("}"):
                break
            m = re.match(r"^\s{4}([A-Z][A-Za-z0-9]+)\b", line)
            if m:
                name = m.group(1)
                fam, accel, presets, slot, feat, backend, why = classify_byte_fast_path(name)
                entries.append({
                    "id": f"byte:{name}",
                    "name": name,
                    "kind": "ByteFastPath",
                    "family": fam,
                    "accel": accel,
                    "presets": presets,
                    "slot": slot,
                    "feature": feat,
                    "backend": backend,
                    "tiers": "zero-float byte/int fast path (garb/strip_simd or scalar)",
                    "file": "zenpixels-convert/src/strip.rs",
                    "line": idx,
                    "why": why,
                })

    # 2. FastRow variants from strip.rs
    in_fast = False
    for idx, line in enumerate(strip_lines, 1):
        if "pub(crate) enum FastRow" in line:
            in_fast = True
            continue
        if in_fast:
            if line.startswith("}"):
                break
            m = re.match(r"^\s{4}([A-Z][A-Za-z0-9]+)\b", line)
            if m:
                name = m.group(1)
                fam, accel, presets, slot, feat, backend, why = FAST_ROW_META.get(
                    name,
                    ("SDR Transfers", "WEB_SDR", P_SRGB, "with_srgb()", "default", "strip_simd", "Direct contiguous row fast path."),
                )
                entries.append({
                    "id": f"fastrow:{name}",
                    "name": name,
                    "kind": "FastRow",
                    "family": fam,
                    "accel": accel,
                    "presets": presets,
                    "slot": slot,
                    "feature": feat,
                    "backend": backend,
                    "tiers": "direct row SIMD (AVX2 / NEON / WASM128) or 0-bit scalar",
                    "file": "zenpixels-convert/src/strip.rs",
                    "line": idx,
                    "why": why,
                })

    # 3. MicroOp variants from strip.rs
    in_micro = False
    for idx, line in enumerate(strip_lines, 1):
        if "pub(crate) enum MicroOp" in line:
            in_micro = True
            continue
        if in_micro:
            if line.startswith("}"):
                break
            m = re.match(r"^\s{4}([A-Z][A-Za-z0-9]+)\b", line)
            if m:
                name = m.group(1)
                fam, accel, presets, slot, feat, backend, why = MICRO_OP_META.get(
                    name,
                    ("Universal Strip Core", "SCALAR", ALL_PRESETS, "scalar core", "default", "strip", "64-pixel SoA StripBuf micro-op."),
                )
                entries.append({
                    "id": f"micro:{name}",
                    "name": name,
                    "kind": "Strip MicroOp",
                    "family": fam,
                    "accel": accel,
                    "presets": presets,
                    "slot": slot,
                    "feature": feat,
                    "backend": backend,
                    "tiers": "1 KiB stack StripBuf SoA (bound SIMD slot or 0-bit scalar)",
                    "file": "zenpixels-convert/src/strip.rs",
                    "line": idx,
                    "why": why,
                })

    # 4. Dispatched SIMD kernel entry points across 0.5 source files
    dispatch_specs = [
        ("strip_simd.rs", re.compile(r"^pub\(crate\)\s+fn\s+(simd_\w+)"), "SIMD Kernel", "AVX2+FMA (v3), NEON, WASM128, scalar"),
        ("transfers.rs", re.compile(r"^\s*pub\(crate\)\s+fn\s+(\w+_simd_slice)"), "SIMD Kernel", "AVX-512 (opt-in), AVX2+FMA, NEON, WASM128, scalar"),
        ("gainmap_simd.rs", re.compile(r"^pub\(crate\)\s+fn\s+(simd_\w+)"), "SIMD Kernel", "AVX2+FMA, NEON, WASM128, scalar"),
        ("planar_simd.rs", re.compile(r"^pub\(crate\)\s+fn\s+(simd_reconstruct_\w+)"), "SIMD Kernel", "AVX2+FMA (v3), NEON, WASM128, scalar"),
        ("hlg_render.rs", re.compile(r"^\s*pub\(crate\)\s+fn\s+(apply_soa_simd)"), "SIMD Kernel", "AVX2+FMA, NEON, WASM128, scalar"),
        ("accelerators.rs", re.compile(r"^fn\s+(simd_(?:gamut_3x3_soa|rgb_to_oklab_soa|oklab_to_rgb_soa|srgb_eotf_slice|srgb_oetf_slice|srgb_u8_to_lin_slice|f16_to_f32_slice|f32_to_f16_slice|soft_compress_strip|hlg_display_soa))\b"), "SIMD Kernel", "AVX-512 (opt-in), AVX2, NEON, WASM128, scalar"),
        ("tonemap/bt2446a.rs", re.compile(r"^pub\(crate\)\s+fn\s+(bt2446a_tier)\b"), "SIMD Kernel", "AVX-512 16-wide (opt-in), AVX2+FMA / NEON / WASM128 8-wide, scalar"),
    ]
    seen_fns = set()
    for rel, pattern, kind, tiers in dispatch_specs:
        p = SRC / rel
        if not p.exists():
            continue
        for idx, line in enumerate(p.read_text().splitlines(), 1):
            m = pattern.match(line)
            if not m:
                continue
            fn_name = m.group(1)
            if (rel, fn_name) in seen_fns:
                continue
            seen_fns.add((rel, fn_name))
            fam, accel, presets, slot, feat, backend, why = classify_simd_fn(rel, fn_name)
            entries.append({
                "id": f"simd:{rel}:{fn_name}",
                "name": fn_name,
                "kind": kind,
                "family": fam,
                "accel": accel,
                "presets": presets,
                "slot": slot,
                "feature": feat,
                "backend": backend,
                "tiers": tiers,
                "file": f"zenpixels-convert/src/{rel}",
                "line": idx,
                "why": why,
            })

    # 5. Attune / arcane / magetypes kernels in orient/, scan.rs, f16_scalar.rs, gamut_compress.rs
    attr_files = [
        "f16_scalar.rs",
        "tonemap/gamut_compress.rs",
        "orient/mod.rs",
        "orient/pxn_x86.rs",
        "orient/pxn_neon.rs",
        "orient/rgb3_x86.rs",
        "scan.rs",
    ]
    for rel in attr_files:
        p = SRC / rel
        if not p.exists():
            continue
        lines = p.read_text().splitlines()
        for idx, line in enumerate(lines):
            stripped = line.lstrip()
            if not re.match(r"^#\[(archmage::)?(attune|arcane|magetypes)\b", stripped):
                continue
            fn_name = None
            for j in range(idx + 1, min(len(lines), idx + 12)):
                m = re.search(r"\bfn\s+(\w+)", lines[j])
                if m:
                    fn_name = m.group(1)
                    break
            if not fn_name or (rel, fn_name) in seen_fns:
                continue
            seen_fns.add((rel, fn_name))
            fam, accel, presets, slot, feat, backend, why = classify_simd_fn(rel, fn_name)
            kind = (
                "Transpose Kernel" if rel.startswith("orient/")
                else "Scan Predicate" if rel == "scan.rs"
                else "SIMD Kernel"
            )
            tiers = "AVX2 / NEON (explicit target_feature)" if ("arcane" in stripped or "wrap" in stripped or rel.startswith("orient/pxn_") or rel == "orient/rgb3_x86.rs") else "AVX2+FMA, NEON, WASM128, scalar"
            entries.append({
                "id": f"simd:{rel}:{fn_name}",
                "name": fn_name,
                "kind": kind,
                "family": fam,
                "accel": accel,
                "presets": presets,
                "slot": slot,
                "feature": feat,
                "backend": backend,
                "tiers": tiers,
                "file": f"zenpixels-convert/src/{rel}",
                "line": idx + 1,
                "why": why,
            })

    # 6. Core 0.5 orchestration engines (strip core + planar decode/capture + integer code map)
    def find_line(rel_file: str, needle: str, default_line: int) -> int:
        p = SRC / rel_file
        if p.exists():
            for i, l in enumerate(p.read_text().splitlines(), 1):
                if needle in l:
                    return i
        return default_line

    entries.extend([
        {
            "id": "core:exec_strip_row",
            "name": "strip::exec_strip_row",
            "kind": "Universal Strip Core",
            "family": "Universal Strip Core",
            "accel": "SCALAR",
            "presets": ALL_PRESETS,
            "slot": "scalar core",
            "feature": "default",
            "backend": "1 KiB stack StripBuf + bound SIMD slots",
            "tiers": "64-pixel L1 stack SoA loop (0 heap alloc, 0-bit SIMD/scalar parity)",
            "file": "zenpixels-convert/src/strip.rs",
            "line": find_line("strip.rs", "fn exec_strip_row(", 1902),
            "why": "Runs any arbitrary multi-stage conversion over a 1 KiB aligned stack tile with zero heap scratch and 0 B of linked SIMD unless opted in.",
        },
        {
            "id": "planar:reconstruct_planar_into",
            "name": "planar::reconstruct_planar_into",
            "kind": "Planar & Code Engine",
            "family": "Planar & Code Packing",
            "accel": "SCALAR",
            "presets": ALL_PRESETS,
            "slot": "planar + RowPlan",
            "feature": "default",
            "backend": "planar + RowPlan",
            "tiers": "phase-exact chroma upsample (4:2:0/4:2:2/4:4:4/NV12/P010) + H.273 YCbCr/YCgCo/GBR -> RowPlan",
            "file": "zenpixels-convert/src/planar.rs",
            "line": find_line("planar.rs", "pub fn reconstruct_planar_into(", 622),
            "why": "Decodes multi-plane YCbCr/YCgCo/GBR/RGB/monochrome frames with crop-origin-aware chroma siting and feeds RowPlan in O(width) row memory.",
        },
        {
            "id": "planar:PlanarCapturePlan::execute",
            "name": "planar_capture::PlanarCapturePlan::execute",
            "kind": "Planar & Code Engine",
            "family": "Planar & Code Packing",
            "accel": "SCALAR",
            "presets": ALL_PRESETS,
            "slot": "RowPlan + f64 capture",
            "feature": "default",
            "backend": "RowPlan + 5-row O(width) ring",
            "tiers": "RowPlan Stage 1 + exact f64 H.273 matrix + siting-aware chroma downsample + BitPacking::pack_code",
            "file": "zenpixels-convert/src/planar_capture.rs",
            "line": find_line("planar_capture.rs", "pub fn execute(", 741),
            "why": "Captures strided interleaved pixels into subsampled YCbCr/YCgCo/GBR/planar RGB using a 5-row (~230 KiB at 4K) CaptureScratch ring instead of a full-frame temporary.",
        },
        {
            "id": "codes:CodeMap::map_words",
            "name": "codes::CodeMap::map_words",
            "kind": "Planar & Code Engine",
            "family": "Planar & Code Packing",
            "accel": "SCALAR",
            "presets": ALL_PRESETS,
            "slot": "scalar integer",
            "feature": "default",
            "backend": "exact integer code remap",
            "tiers": "exact bit-depth/range/alignment remap across SampleEncoding (U8/U10/U12/U16, P010, narrow/full)",
            "file": "zenpixels-convert/src/codes.rs",
            "line": find_line("codes.rs", "pub fn map_words(", 201),
            "why": "Remaps raw coded integer samples across bit depths, shifts, and narrow/full ranges without passing through floating point.",
        },
    ])

    by_kind = {}
    by_family = {}
    for e in entries:
        by_kind[e["kind"]] = by_kind.get(e["kind"], 0) + 1
        by_family[e["family"]] = by_family.get(e["family"], 0) + 1

    payload = {
        "ref": detect_git_ref(),
        "total": len(entries),
        "byKind": by_kind,
        "byFamily": by_family,
        "entries": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("window.KERNEL_CATALOG = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"Wrote {out_path}: {len(entries)} entries, ref={payload['ref']} ({by_kind})")


if __name__ == "__main__":
    main()
