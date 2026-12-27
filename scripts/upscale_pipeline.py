#!/usr/bin/env python3
"""High-throughput, resumable Dota 2 loading screen upscaling pipeline.

Modes:
  --preflight            Verify GPU, CUDA, spandrel, and VRAM-based tile sizing.
  --scan                 Triage raw loading screens into triage_report.json & quarantine/.
  --benchmark            Download (if missing) painterly 4x models & render 1:1 4K crop sheets.
  --run --model <name>   Run full 4x SR -> linear-light 16:9 unstretch/downscale -> export.
  --verify               Verify integrity, dimensions, RGB stats, parity, and disk sizes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont
from tqdm import tqdm

# Allow large Dota 2 textures without triggering Pillow decompression bomb warnings.
Image.MAX_IMAGE_PIXELS = None

DEFAULT_RAW_DIR = Path("/home/mah/projects/dwalls/wallpapers")
DEFAULT_PROJECT_DIR = Path("/home/mah/projects/dwalls/dota2-upscaler")
DEFAULT_OUTPUT_DIR = DEFAULT_PROJECT_DIR / "output"
DEFAULT_MODELS_DIR = DEFAULT_PROJECT_DIR / "models"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Curated painterly 4x open-weights models suited for digital art / Dota 2 loading screens.
MODEL_CATALOG: dict[str, dict[str, str]] = {
    "4x_NMKD-Siax_200k": {
        "filename": "4x_NMKD-Siax_200k.pth",
        "url": "https://huggingface.co/gemasai/4x_NMKD-Siax_200k/resolve/main/4x_NMKD-Siax_200k.pth",
        "notes": "Balanced painterly detail and natural texture retention (ESRGAN/RRDB).",
    },
    "4x_foolhardy_Remacri": {
        "filename": "4x_foolhardy_Remacri.pth",
        "url": "https://huggingface.co/FacehugmanIII/4x_foolhardy_Remacri/resolve/main/4x_foolhardy_Remacri.pth",
        "notes": "Sharp brushwork & metallic/armor highlights without waxy smoothing (ESRGAN/RRDB).",
    },
    "4xNomos8kSC": {
        "filename": "4xNomos8kSC.safetensors",
        "url": "https://huggingface.co/Phips/4xNomos8kSC/resolve/main/4xNomos8kSC.safetensors",
        "notes": "Clean super-resolution trained on diverse high-res textures (safetensors).",
    },
}

TARGETS = {
    "4k": (3840, 2160),
    "1440p": (2560, 1440),
    "thumb": (800, 450),
}

_SRGB_ICC_BYTES: Optional[bytes] = None
_SRGB_PROFILE: Optional[ImageCms.ImageCmsProfile] = None


def get_srgb_icc() -> bytes:
    """Return standard sRGB ICC profile bytes (cached)."""
    global _SRGB_ICC_BYTES, _SRGB_PROFILE
    if _SRGB_ICC_BYTES is None:
        _SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        _SRGB_ICC_BYTES = _SRGB_PROFILE.tobytes()
    return _SRGB_ICC_BYTES


def get_srgb_profile() -> ImageCms.ImageCmsProfile:
    if _SRGB_PROFILE is None:
        get_srgb_icc()
    assert _SRGB_PROFILE is not None
    return _SRGB_PROFILE


# ---------------------------------------------------------------------------
# Step 0: GPU & Spandrel Pre-flight
# ---------------------------------------------------------------------------

def recommend_tile_size(vram_gib: float) -> int:
    """Auto-size default inference tile dimension from detected VRAM."""
    if vram_gib <= 4.5:
        return 256
    if vram_gib <= 8.5:
        return 384
    if vram_gib <= 12.5:
        return 512
    return 640


def get_system_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024 ** 2)
    except OSError:
        pass
    return 8.0


_EXTRA_ARCHES_INSTALLED = False


def _install_spandrel_extra_arches() -> None:
    """Install spandrel_extra_arches once with a PyTorch >=2.16 shim for removed torch.jit.script."""
    global _EXTRA_ARCHES_INSTALLED
    if _EXTRA_ARCHES_INSTALLED:
        return
    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]
    import spandrel_extra_arches
    spandrel_extra_arches.install(ignore_duplicates=True)
    _EXTRA_ARCHES_INSTALLED = True


def preflight_check(tile_size_override: Optional[int] = None) -> dict[str, Any]:
    """Verify CUDA GPU and spandrel availability; fail loudly if CUDA is unavailable."""
    import torch
    import spandrel

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is NOT available (torch.cuda.is_available() == False). "
            "Refusing to fall back to CPU."
        )

    _install_spandrel_extra_arches()
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    tile_size = tile_size_override if tile_size_override else recommend_tile_size(vram_gib)
    ram_gib = get_system_ram_gib()

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "spandrel": getattr(spandrel, "__version__", "unknown"),
        "gpu_name": props.name,
        "vram_gib": round(vram_gib, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "bf16_hardware": bool(props.major >= 8 and torch.cuda.is_bf16_supported()),
        "system_ram_gib": round(ram_gib, 2),
        "chosen_tile_size": tile_size,
        "oxipng_available": shutil.which("oxipng") is not None,
    }
    return info


def print_preflight(info: dict[str, Any]) -> None:
    print("=== Pre-Flight GPU & Spandrel Verification ===")
    print(f"Python:             {info['python']}")
    print(f"PyTorch:            {info['torch']}")
    print(f"Spandrel:           {info['spandrel']} (spandrel_extra_arches installed)")
    print(f"GPU:                {info['gpu_name']}")
    print(f"Total VRAM:         {info['vram_gib']:.2f} GiB")
    print(f"Compute Capability: {info['compute_capability']}")
    print(f"HW BF16 support:    {info['bf16_hardware']}")
    print(f"System RAM:         {info['system_ram_gib']:.2f} GiB")
    print(f"Tile size:          {info['chosen_tile_size']} px (32 px feathered overlap)")
    print(f"oxipng on PATH:     {info['oxipng_available']}")


# ---------------------------------------------------------------------------
# Color Science & High-Precision Resampling
# ---------------------------------------------------------------------------


def srgb_to_linear_f32(arr: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] (float16/float32) to linear light float32 (exact piecewise EOTF)."""
    x = arr.astype(np.float32, copy=False)
    np.clip(x, 0.0, 1.0, out=x)
    low = x / 12.92
    high = np.power((x + 0.055) / 1.055, 2.4)
    return np.where(x <= 0.04045, low, high).astype(np.float32)


def linear_to_srgb_u8_dither(linear: np.ndarray, seed: int = 0) -> np.ndarray:
    """Convert linear float32 [0, 1] to 8-bit sRGB with triangular (TPDF) dithering."""
    x = np.clip(linear, 0.0, 1.0)
    low = x * 12.92
    high = 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055
    srgb = np.where(x <= 0.0031308, low, high) * 255.0

    # Triangular probability density function dithering in [-0.5, +0.5] LSB
    # (sum of two uniform [-0.25, 0.25] variables) to prevent dark-fog banding.
    rng = np.random.default_rng(seed)
    tpdf = (
        rng.random(srgb.shape, dtype=np.float32)
        + rng.random(srgb.shape, dtype=np.float32)
        - 1.0
    ) * 0.5
    srgb += tpdf
    np.clip(srgb, 0.0, 255.0, out=srgb)
    return np.rint(srgb).astype(np.uint8)


def _sinc(x: np.ndarray) -> np.ndarray:
    y = np.ones_like(x, dtype=np.float64)
    nz = x != 0.0
    px = np.pi * x[nz]
    y[nz] = np.sin(px) / px
    return y


def _kernel_weights(kernel: str, x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    if kernel == "lanczos3":
        a = 3.0
        w = _sinc(x) * _sinc(x / a)
        return np.where(ax < a, w, 0.0)
    if kernel == "lanczos2":
        a = 2.0
        w = _sinc(x) * _sinc(x / a)
        return np.where(ax < a, w, 0.0)
    if kernel == "catmull":
        # Catmull-Rom cubic (B=0, C=0.5)
        a = -0.5
        w1 = (a + 2.0) * ax**3 - (a + 3.0) * ax**2 + 1.0
        w2 = a * ax**3 - 5.0 * a * ax**2 + 8.0 * a * ax - 4.0 * a
        return np.where(ax <= 1.0, w1, np.where(ax < 2.0, w2, 0.0))
    raise ValueError(f"Unsupported resampling kernel: {kernel}")


def _build_resample_matrix(in_size: int, out_size: int, kernel: str) -> np.ndarray:
    """Build exact normalized 1D separable resampling matrix (out_size, in_size) in float32."""
    radius = 3.0 if kernel == "lanczos3" else 2.0
    scale = out_size / in_size
    inv_scale = in_size / out_size
    # When downscaling, widen the filter support by inv_scale to prevent aliasing.
    support = radius * max(1.0, inv_scale)
    filter_scale = min(1.0, scale)

    out_centers = (np.arange(out_size, dtype=np.float64) + 0.5) * inv_scale - 0.5
    in_coords = np.arange(in_size, dtype=np.float64)

    # Compute matrix in small row chunks if needed (for 8192->3840 this is ~120MB fp32, fine for one shot).
    mat = np.zeros((out_size, in_size), dtype=np.float32)
    chunk = 256
    for i0 in range(0, out_size, chunk):
        i1 = min(i0 + chunk, out_size)
        centers = out_centers[i0:i1, None]
        lo = max(0, int(math.floor(centers.min() - support)))
        hi = min(in_size, int(math.ceil(centers.max() + support)) + 1)
        dist = (in_coords[None, lo:hi] - centers) * filter_scale
        w = _kernel_weights(kernel, dist)
        row_sum = w.sum(axis=1, keepdims=True)
        row_sum = np.where(row_sum == 0.0, 1.0, row_sum)
        mat[i0:i1, lo:hi] = (w / row_sum).astype(np.float32)
    return mat


_MAT_CACHE: dict[tuple[int, int, str], np.ndarray] = {}
_MAT_CACHE_LOCK = threading.Lock()


def get_resample_matrix(in_size: int, out_size: int, kernel: str) -> np.ndarray:
    key = (in_size, out_size, kernel)
    with _MAT_CACHE_LOCK:
        mat = _MAT_CACHE.get(key)
        if mat is None:
            mat = _build_resample_matrix(in_size, out_size, kernel)
            _MAT_CACHE[key] = mat
        return mat


def resample_linear_rgb(
    img_srgb_f16: np.ndarray,
    out_w: int,
    out_h: int,
    kernel: str = "lanczos3",
    dither_seed: int = 0,
) -> np.ndarray:
    """Convert HxWx3 sRGB [0,1] -> linear float32 -> exact separable resize -> dithered sRGB uint8.

    Processes one channel at a time to keep peak RAM low on 8K masters.
    """
    in_h, in_w, _ = img_srgb_f16.shape
    wy = get_resample_matrix(in_h, out_h, kernel)
    wx = get_resample_matrix(in_w, out_w, kernel)
    wx_t = wx.T  # (in_w, out_w)

    out_lin = np.empty((out_h, out_w, 3), dtype=np.float32)
    for c in range(3):
        ch_lin = srgb_to_linear_f32(img_srgb_f16[:, :, c])
        # Resize shorter/first dim cleanly to minimize intermediate footprint.
        if out_h * in_w <= in_h * out_w:
            tmp = wy @ ch_lin  # (out_h, in_w)
            out_lin[:, :, c] = tmp @ wx_t
        else:
            tmp = ch_lin @ wx_t  # (in_h, out_w)
            out_lin[:, :, c] = wy @ tmp
    return linear_to_srgb_u8_dither(out_lin, seed=dither_seed)


# ---------------------------------------------------------------------------
# Image Sanitization & Normalization
# ---------------------------------------------------------------------------

def normalize_id(path: Path, raw_dir: Path) -> str:
    """Normalize a file path to a lowercase ASCII snake_case ID."""
    rel = path.relative_to(raw_dir)
    stem = rel.with_suffix("").as_posix()
    stem = stem.replace("/", "__")
    # Transliterate non-ASCII gracefully by dropping/replacing
    ascii_stem = stem.encode("ascii", "ignore").decode("ascii").lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", ascii_stem)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unnamed"


def load_rgb_srgb(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode an image into clean 3-channel uint8 RGB sRGB, flattening alpha if present."""
    with Image.open(path) as im:
        orig_mode = im.mode
        icc_raw = im.info.get("icc_profile")
        meta = {
            "orig_mode": orig_mode,
            "has_icc": bool(icc_raw),
            "icc_converted": False,
        }

        if im.mode in ("RGBA", "LA", "PA"):
            rgba = im.convert("RGBA")
            alpha = np.asarray(rgba.getchannel("A"))
            if alpha.min() == 255:
                # Fully opaque alpha — strip cleanly.
                rgb_im = rgba.convert("RGB")
                meta["alpha_action"] = "stripped_opaque"
            else:
                # Flatten onto black background cleanly.
                bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                bg.alpha_composite(rgba)
                rgb_im = bg.convert("RGB")
                meta["alpha_action"] = "flattened_on_black"
        elif im.mode == "RGB":
            rgb_im = im.copy()
        else:
            rgb_im = im.convert("RGB")

        if icc_raw:
            try:
                src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_raw))
                desc = (ImageCms.getProfileDescription(src_profile) or "").lower()
                if "srgb" not in desc:
                    rgb_im = ImageCms.profileToProfile(
                        rgb_im,
                        src_profile,
                        get_srgb_profile(),
                        outputMode="RGB",
                    )
                    meta["icc_converted"] = True
            except Exception:
                # Broken ICC profile — keep decoded RGB as-is and tag as sRGB on export.
                meta["icc_converted"] = False

        arr = np.asarray(rgb_im, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image, got shape {arr.shape}")
        return arr, meta


def detect_black_bars(
    rgb: np.ndarray,
    black_thresh: int = 8,
    min_bar_frac: float = 0.03,
) -> Optional[dict[str, int]]:
    """Detect solid black letterboxing/pillarboxing bars on edges.

    Returns dict(top, bottom, left, right, crop_w, crop_h) if significant bars exist, else None.
    """
    h, w, _ = rgb.shape
    if h < 64 or w < 64:
        return None

    # A row/column is considered solid black bar if its 99th percentile luminance <= black_thresh
    # and its mean luminance <= black_thresh * 0.6.
    max_ch = rgb.max(axis=2)

    row_p99 = np.percentile(max_ch, 99, axis=1)
    row_mean = max_ch.mean(axis=1)
    row_black = (row_p99 <= black_thresh) & (row_mean <= black_thresh * 0.6)

    top = 0
    while top < h and row_black[top]:
        top += 1
    bottom = 0
    while bottom < h - top and row_black[h - 1 - bottom]:
        bottom += 1

    col_p99 = np.percentile(max_ch, 99, axis=0)
    col_mean = max_ch.mean(axis=0)
    col_black = (col_p99 <= black_thresh) & (col_mean <= black_thresh * 0.6)

    left = 0
    while left < w and col_black[left]:
        left += 1
    right = 0
    while right < w - left and col_black[w - 1 - right]:
        right += 1

    # Ignore images that are completely black (handled as corrupt/blank separately).
    if top + bottom >= h * 0.9 or left + right >= w * 0.9:
        return {
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right,
            "crop_x": 0,
            "crop_y": 0,
            "crop_w": w,
            "crop_h": h,
            "all_black": True,
        }

    # Only flag letterboxing when bars are significant (>= min_bar_frac of that dimension).
    sig_top = top >= h * min_bar_frac
    sig_bottom = bottom >= h * min_bar_frac
    sig_left = left >= w * min_bar_frac
    sig_right = right >= w * min_bar_frac

    if not (sig_top or sig_bottom or sig_left or sig_right):
        return None

    t = top if sig_top else 0
    b = bottom if sig_bottom else 0
    l = left if sig_left else 0
    r = right if sig_right else 0

    return {
        "top": int(t),
        "bottom": int(b),
        "left": int(l),
        "right": int(r),
        "crop_x": int(l),
        "crop_y": int(t),
        "crop_w": int(w - l - r),
        "crop_h": int(h - t - b),
    }


def atomic_save_image(
    img: Image.Image,
    out_path: Path,
    fmt: str,
    quality: int,
    optimize_png: bool = False,
) -> None:
    """Atomically write image to <out_path>.tmp and rename on completion."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    icc = get_srgb_icc()

    try:
        if fmt == "png":
            img.save(tmp_path, format="PNG", compress_level=3, icc_profile=icc)
            if optimize_png and shutil.which("oxipng"):
                subprocess.run(
                    ["oxipng", "-o", "2", "--strip", "safe", str(tmp_path)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        elif fmt == "webp":
            img.save(
                tmp_path,
                format="WEBP",
                quality=quality,
                method=6,
                icc_profile=icc,
            )
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def outputs_for_id(output_dir: Path, img_id: str, fmt: str) -> dict[str, Path]:
    ext = "png" if fmt == "png" else "webp"
    return {
        "4k": output_dir / "4k" / f"{img_id}_4k.{ext}",
        "1440p": output_dir / "1440p" / f"{img_id}_1440p.{ext}",
        "thumb": output_dir / "thumbs" / f"{img_id}.webp",
    }


def is_output_complete(paths: dict[str, Path]) -> bool:
    """Return True if all 3 outputs exist, are non-empty, decode cleanly, and match exact dimensions."""
    for key, p in paths.items():
        if not p.is_file() or p.stat().st_size == 0:
            return False
        try:
            with Image.open(p) as im:
                if im.size != TARGETS[key]:
                    return False
                im.verify()
        except Exception:
            return False
    return True


# ---------------------------------------------------------------------------
# Step 1: Input Triage (--scan)
# ---------------------------------------------------------------------------

def run_scan(raw_dir: Path, output_dir: Path, copy_quarantine: bool = True) -> dict[str, Any]:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir = output_dir / "quarantine"
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"Scanning {len(files)} image files in {raw_dir} ...")

    raw_ids = [normalize_id(p, raw_dir) for p in files]
    id_counts = Counter(raw_ids)
    duplicates = sorted(k for k, v in id_counts.items() if v > 1)
    seen_ids: Counter[str] = Counter()

    buckets: dict[str, list[dict[str, Any]]] = {
        "stretch_2to1": [],
        "native_16to9": [],
        "quarantine": [],
    }
    res_counter: Counter[str] = Counter()
    reason_counter: Counter[str] = Counter()

    for p, base_id in tqdm(zip(files, raw_ids), total=len(files), desc="Triage", unit="img"):
        seen_ids[base_id] += 1
        img_id = base_id if id_counts[base_id] == 1 else f"{base_id}_{seen_ids[base_id]}"
        rec: dict[str, Any] = {
            "id": img_id,
            "base_id": base_id,
            "path": str(p),
            "filename": p.name,
            "duplicate_base_id": id_counts[base_id] > 1,
        }

        try:
            rgb, meta = load_rgb_srgb(p)
            h, w, c = rgb.shape
            ar = w / h if h > 0 else 0.0
            res_str = f"{w}x{h}"
            res_counter[res_str] += 1

            # Lightweight metrics useful later for diverse benchmark selection.
            gray = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)
            mean_luma = float(gray.mean())
            dark_frac = float((gray < 32.0).mean())

            rec.update({
                "width": w,
                "height": h,
                "channels": c,
                "aspect_ratio": round(ar, 5),
                "orig_mode": meta["orig_mode"],
                "has_icc": meta["has_icc"],
                "mean_luma": round(mean_luma, 2),
                "dark_frac": round(dark_frac, 4),
            })

            bars = detect_black_bars(rgb)
            if bars is not None:
                rec["black_bars"] = bars
                if bars.get("all_black"):
                    rec["reason"] = "all_black"
                else:
                    rec["reason"] = "letterboxed_black_bars"
                bucket = "quarantine"
            elif abs(ar - 2.0) / 2.0 <= 0.02 and w >= 512 and h >= 256:
                bucket = "stretch_2to1"
            elif abs(ar - (16.0 / 9.0)) / (16.0 / 9.0) <= 0.01 and w >= 640 and h >= 360:
                bucket = "native_16to9"
            else:
                bucket = "quarantine"
                if w < 512 or h < 256:
                    rec["reason"] = f"too_small_{w}x{h}"
                elif abs(ar - 1.0) <= 0.05:
                    rec["reason"] = "square"
                elif ar < 1.0:
                    rec["reason"] = "portrait"
                else:
                    rec["reason"] = f"non_standard_ar_{ar:.3f}"

        except Exception as exc:
            bucket = "quarantine"
            rec["reason"] = f"corrupt_or_unreadable: {exc}"

        if bucket == "quarantine":
            reason_counter[rec.get("reason", "unknown")] += 1
            if copy_quarantine:
                dst = quarantine_dir / p.name
                if not dst.exists():
                    try:
                        shutil.copy2(p, dst)
                    except OSError:
                        pass

        buckets[bucket].append(rec)

    report = {
        "raw_dir": str(raw_dir),
        "total_files": len(files),
        "counts": {k: len(v) for k, v in buckets.items()},
        "duplicate_normalized_basenames": duplicates,
        "resolutions": dict(res_counter.most_common()),
        "quarantine_reasons": dict(reason_counter.most_common()),
        "buckets": buckets,
    }

    report_path = output_dir / "triage_report.json"
    tmp_path = report_path.with_name(report_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    os.replace(tmp_path, report_path)

    print("\n=== Triage Summary ===")
    print(f"Total files:    {report['total_files']}")
    print(f"stretch_2to1:   {report['counts']['stretch_2to1']}")
    print(f"native_16to9:   {report['counts']['native_16to9']}")
    print(f"quarantine:     {report['counts']['quarantine']}")
    print(f"Duplicate IDs:  {len(duplicates)}")
    if duplicates:
        print(f"  -> {duplicates[:15]}")
    if reason_counter:
        print("Quarantine reasons:")
        for reason, cnt in reason_counter.most_common():
            print(f"  - {reason}: {cnt}")
    print(f"Report written: {report_path}")
    return report


# ---------------------------------------------------------------------------
# Spandrel Model Loader & Tiled Inference Engine
# ---------------------------------------------------------------------------

class UpscalerEngine:
    """Tiled 4x Spandrel inference engine with feathered overlap & NaN FP32 retry."""

    def __init__(
        self,
        model_path: Path,
        tile_size: int = 256,
        tile_overlap: int = 32,
        device: str = "cuda",
        force_fp32: bool = False,
    ) -> None:
        import torch
        import spandrel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is NOT available. Refusing to run on CPU.")

        _install_spandrel_extra_arches()
        descriptor = spandrel.ModelLoader().load_from_file(str(model_path))
        if not isinstance(descriptor, spandrel.ImageModelDescriptor):
            raise TypeError(
                f"Loaded model is {type(descriptor).__name__}, expected ImageModelDescriptor."
            )

        self.model_path = model_path
        self.descriptor = descriptor
        self.model = descriptor.model.to(device).eval()
        self.scale = int(descriptor.scale)
        self.device = torch.device(device)
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap

        props = torch.cuda.get_device_properties(0)
        self.use_bf16 = (
            not force_fp32
            and props.major >= 8
            and bool(torch.cuda.is_bf16_supported())
            and bool(getattr(descriptor, "supports_bfloat16", False))
        )
        self.use_fp16 = (
            not force_fp32
            and not self.use_bf16
            and bool(getattr(descriptor, "supports_half", False))
        )
        self.autocast_dtype = (
            torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else None)
        )
        self.nan_retries = 0
        self._weight_cache: dict[tuple[int, int, bool, bool, bool, bool], np.ndarray] = {}

    def _get_feather_weight(
        self,
        h: int,
        w: int,
        has_top: bool,
        has_bottom: bool,
        has_left: bool,
        has_right: bool,
    ) -> np.ndarray:
        """Build 2D raised-cosine feather mask for tile blending (no border darkening)."""
        key = (h, w, has_top, has_bottom, has_left, has_right)
        cached = self._weight_cache.get(key)
        if cached is not None:
            return cached

        ov = self.tile_overlap * self.scale
        wy = np.ones((h,), dtype=np.float32)
        wx = np.ones((w,), dtype=np.float32)

        def _ramp(n: int) -> np.ndarray:
            t = (np.arange(n, dtype=np.float32) + 0.5) / n
            return 0.5 - 0.5 * np.cos(np.pi * t)

        if has_top and ov > 0:
            n = min(ov, h)
            wy[:n] = np.minimum(wy[:n], _ramp(n))
        if has_bottom and ov > 0:
            n = min(ov, h)
            wy[-n:] = np.minimum(wy[-n:], _ramp(n)[::-1])
        if has_left and ov > 0:
            n = min(ov, w)
            wx[:n] = np.minimum(wx[:n], _ramp(n))
        if has_right and ov > 0:
            n = min(ov, w)
            wx[-n:] = np.minimum(wx[-n:], _ramp(n)[::-1])

        mask = (wy[:, None] * wx[None, :])[:, :, None].astype(np.float32)
        self._weight_cache[key] = mask
        return mask

    def _run_tile(self, tile_chw: "torch.Tensor") -> "torch.Tensor":
        import torch

        t_in = tile_chw.unsqueeze(0).to(self.device, non_blocking=True)
        with torch.inference_mode():
            if self.autocast_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.autocast_dtype):
                    out = self.model(t_in)
                if not torch.isfinite(out).all():
                    # Automatic FP32 retry on NaN/Inf tile.
                    self.nan_retries += 1
                    out = self.model(t_in.float())
                    if self.nan_retries >= 2:
                        # Circuit breaker: stop wasting a failed FP16 pass on every tile.
                        print(
                            f"  [WARN] {self.model_path.name}: {self.nan_retries} NaN/Inf tiles in "
                            f"{self.autocast_dtype}; switching to FP32 for remaining tiles."
                        )
                        self.autocast_dtype = None
            else:
                out = self.model(t_in.float())
        out = out.squeeze(0).float()
        if not torch.isfinite(out).all():
            raise RuntimeError("Tile produced NaN/Inf even after FP32 retry.")
        return out.clamp(0.0, 1.0)

    def upscale(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Upscale HxWx3 uint8 RGB -> (H*scale)x(W*scale)x3 float16 [0, 1] in memory."""
        import torch

        h, w, _ = rgb_u8.shape
        scale = self.scale
        tile = self.tile_size
        ov = self.tile_overlap
        pad = min(ov, h - 1, w - 1)  # mirrored border padding matches overlap width for clean edges
        if pad > 0:
            padded = cv2.copyMakeBorder(rgb_u8, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        else:
            padded = rgb_u8
        ph, pw, _ = padded.shape

        # Compute tile step (stride).
        stride = max(tile - ov, 1)

        def _starts(length: int) -> list[int]:
            if length <= tile:
                return [0]
            pts = list(range(0, length - tile, stride))
            if not pts or pts[-1] != length - tile:
                pts.append(length - tile)
            return pts

        ys = _starts(ph)
        xs = _starts(pw)

        out_ph = ph * scale
        out_pw = pw * scale
        accum = np.zeros((out_ph, out_pw, 3), dtype=np.float32)
        wsum = np.zeros((out_ph, out_pw, 1), dtype=np.float32)

        for y0 in ys:
            y1 = min(y0 + tile, ph)
            for x0 in xs:
                x1 = min(x0 + tile, pw)
                patch = padded[y0:y1, x0:x1, :]
                t_chw = torch.from_numpy(
                    np.ascontiguousarray(patch.transpose(2, 0, 1))
                ).float().div_(255.0)

                out_chw = self._run_tile(t_chw)
                out_hwc = out_chw.permute(1, 2, 0).cpu().numpy()

                oy0, oy1 = y0 * scale, y1 * scale
                ox0, ox1 = x0 * scale, x1 * scale
                mask = self._get_feather_weight(
                    oy1 - oy0,
                    ox1 - ox0,
                    has_top=y0 > 0,
                    has_bottom=y1 < ph,
                    has_left=x0 > 0,
                    has_right=x1 < pw,
                )
                accum[oy0:oy1, ox0:ox1] += out_hwc * mask
                wsum[oy0:oy1, ox0:ox1] += mask

        np.maximum(wsum, 1e-6, out=wsum)
        accum /= wsum

        # Crop off the mirrored border padding.
        spad = pad * scale
        cropped = accum[spad : spad + h * scale, spad : spad + w * scale, :]
        return np.clip(cropped, 0.0, 1.0).astype(np.float16)


# ---------------------------------------------------------------------------
# Step 2: Painterly Model Download & Calibration (--benchmark)
# ---------------------------------------------------------------------------

def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "dota2-upscaler/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", "0"))
            with open(tmp, "wb") as fp, tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {dst.name}",
            ) as bar:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fp.write(chunk)
                    bar.update(len(chunk))
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def resolve_model_path(name_or_path: str, models_dir: Path, allow_download: bool = False) -> Path:
    """Resolve a model by direct path, stem inside models_dir, or MODEL_CATALOG key."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate

    for ext in ("", ".safetensors", ".pth", ".pt"):
        p = models_dir / f"{name_or_path}{ext}"
        if p.is_file():
            return p

    if name_or_path in MODEL_CATALOG:
        spec = MODEL_CATALOG[name_or_path]
        dst = models_dir / spec["filename"]
        if not dst.is_file() and allow_download:
            download_file(spec["url"], dst)
        if dst.is_file():
            return dst

    raise FileNotFoundError(
        f"Model '{name_or_path}' not found in {models_dir}. "
        f"Available catalog models: {list(MODEL_CATALOG.keys())}"
    )


def ensure_benchmark_models(models_dir: Path, allow_download: bool = True) -> list[Path]:
    """Return local model weights for calibration, downloading catalog models if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    local = sorted(
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".safetensors"}
    )
    if len(local) >= 3:
        return local

    if allow_download:
        for key, spec in MODEL_CATALOG.items():
            dst = models_dir / spec["filename"]
            if not dst.is_file():
                print(f"Fetching {key}: {spec['notes']}")
                try:
                    download_file(spec["url"], dst)
                except Exception as exc:
                    print(f"  WARNING: failed to download {key}: {exc}")

    local = sorted(
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".safetensors"}
    )
    if not local:
        raise FileNotFoundError(f"No .pth or .safetensors models found in {models_dir}.")
    return local


def _detail_score(rgb: np.ndarray) -> float:
    """Estimate center-region high-frequency detail (Sobel gradient magnitude)."""
    h, w, _ = rgb.shape
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 4, 3 * w // 4
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def select_benchmark_samples(report: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Auto-select 5 diverse images from the triage report."""
    valid = report["buckets"]["stretch_2to1"] + report["buckets"]["native_16to9"]
    stretch = report["buckets"]["stretch_2to1"]
    native = report["buckets"]["native_16to9"]

    selected: list[tuple[str, dict[str, Any]]] = []
    used_ids: set[str] = set()

    def _pick(label: str, rec: Optional[dict[str, Any]]) -> None:
        if rec and rec["id"] not in used_ids:
            selected.append((label, rec))
            used_ids.add(rec["id"])

    # 1. Dark/foggy scene: highest dark_frac among 2:1 or 16:9
    dark_sorted = sorted(valid, key=lambda r: (r.get("dark_frac", 0.0), -r.get("mean_luma", 128.0)), reverse=True)
    _pick("dark_foggy", dark_sorted[0] if dark_sorted else None)

    # 2. Lower-res 1024x512 if present
    lowres = [r for r in stretch if r.get("width") == 1024 and r.get("height") == 512 and r["id"] not in used_ids]
    if lowres:
        _pick("lowres_1024x512", lowres[0])

    # 3. Native 16:9 if present
    nat_candidates = [r for r in native if r["id"] not in used_ids]
    if nat_candidates:
        # Prefer 1920x1080 or 2048x1080 over already-4K so upscaling difference is obvious.
        nat_candidates.sort(key=lambda r: abs(r.get("width", 0) - 1920))
        _pick("native_16to9", nat_candidates[0])

    # 4. Text / emblem candidate by filename keywords
    text_kw = re.compile(r"(ti\d+|international|logo|team|emblem|cup|banner|champion|league|major|crownfall|alliance|navi|secret|liquid|og_|lgd|eg_|vp_)")
    text_candidates = [r for r in valid if r["id"] not in used_ids and text_kw.search(r["id"])]
    if text_candidates:
        _pick("text_emblem", text_candidates[0])

    # 5. Detailed hero face/armor: sample up to 60 candidates and pick highest center Sobel detail.
    hero_candidates = [r for r in valid if r["id"] not in used_ids]
    step = max(1, len(hero_candidates) // 60)
    best_hero = None
    best_score = -1.0
    for rec in hero_candidates[::step]:
        try:
            rgb, _ = load_rgb_srgb(Path(rec["path"]))
            sc = _detail_score(rgb)
            if sc > best_score:
                best_score = sc
                best_hero = rec
        except Exception:
            continue
    _pick("hero_detail", best_hero)

    # Fill up to 5 if any category wasn't present (e.g., no 1024x512).
    for rec in valid:
        if len(selected) >= 5:
            break
        if rec["id"] not in used_ids:
            _pick(f"sample_{len(selected) + 1}", rec)

    return selected[:5]


def _pick_crop_box(rgb_4k: np.ndarray, crop_size: int = 512) -> tuple[int, int]:
    """Find a high-detail crop position near the center for 1:1 inspection."""
    h, w, _ = rgb_4k.shape
    cx, cy = w // 2, h // 2
    # Search a 3x3 grid around center for highest gradient variance.
    best = (max(0, cx - crop_size // 2), max(0, cy - crop_size // 2))
    best_score = -1.0
    for dy in (-crop_size, -crop_size // 2, 0):
        for dx in (-crop_size, -crop_size // 2, 0):
            x0 = max(0, min(w - crop_size, cx + dx))
            y0 = max(0, min(h - crop_size, cy + dy))
            patch = cv2.cvtColor(rgb_4k[y0 : y0 + crop_size, x0 : x0 + crop_size], cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
            sc = float(np.sqrt(gx * gx + gy * gy).mean())
            if sc > best_score:
                best_score = sc
                best = (x0, y0)
    return best


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def run_benchmark(
    raw_dir: Path,
    output_dir: Path,
    models_dir: Path,
    tile_size: int,
    kernel: str = "lanczos3",
    allow_download: bool = True,
    force_fp32: bool = False,
) -> None:
    import torch

    report_path = output_dir / "triage_report.json"
    if not report_path.is_file():
        print("No triage_report.json found — running --scan first.")
        report = run_scan(raw_dir, output_dir, copy_quarantine=True)
    else:
        with open(report_path, "r", encoding="utf-8") as fp:
            report = json.load(fp)

    model_paths = ensure_benchmark_models(models_dir, allow_download=allow_download)
    samples = select_benchmark_samples(report)
    calib_dir = output_dir / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Calibration Benchmark ===")
    print(f"Models ({len(model_paths)}): {[p.stem for p in model_paths]}")
    print(f"Samples ({len(samples)}):")
    for label, rec in samples:
        print(f"  - [{label}] {rec['id']} ({rec['width']}x{rec['height']}, dark={rec.get('dark_frac')})")

    # Pre-load raw images & build baseline 4K bicubic references (in exact target 3840x2160).
    raw_data: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int]]] = {}
    for label, rec in samples:
        rgb, _ = load_rgb_srgb(Path(rec["path"]))
        bicubic_4k = np.asarray(
            Image.fromarray(rgb).resize(TARGETS["4k"], Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
        crop_xy = _pick_crop_box(bicubic_4k, crop_size=512)
        raw_data[rec["id"]] = (rgb, bicubic_4k, crop_xy)

    model_crops: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    stats: dict[str, Any] = {}

    for mpath in model_paths:
        mname = mpath.stem
        print(f"\n--- Loading model: {mname} ---")
        engine = UpscalerEngine(mpath, tile_size=tile_size, tile_overlap=32, force_fp32=force_fp32)
        print(
            f"  scale={engine.scale}x | autocast={engine.autocast_dtype} | "
            f"tile={engine.tile_size} | overlap={engine.tile_overlap}"
        )
        timings = []
        for label, rec in samples:
            img_id = rec["id"]
            rgb, _, (cx, cy) = raw_data[img_id]
            t0 = time.perf_counter()
            sr_f16 = engine.upscale(rgb)
            dt_sr = time.perf_counter() - t0

            t1 = time.perf_counter()
            out_4k = resample_linear_rgb(
                sr_f16, TARGETS["4k"][0], TARGETS["4k"][1], kernel=kernel, dither_seed=42
            )
            dt_ds = time.perf_counter() - t1

            crop = out_4k[cy : cy + 512, cx : cx + 512].copy()
            model_crops[img_id][mname] = crop
            timings.append({
                "id": img_id,
                "label": label,
                "sr_sec": round(dt_sr, 2),
                "downscale_sec": round(dt_ds, 2),
            })
            print(f"  [{label}] {img_id}: SR={dt_sr:.1f}s | 4K-linear={dt_ds:.1f}s | nan_retries={engine.nan_retries}")
            del sr_f16, out_4k

        peak_vram_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        stats[mname] = {
            "path": str(mpath),
            "scale": engine.scale,
            "autocast": str(engine.autocast_dtype),
            "nan_retries": engine.nan_retries,
            "peak_vram_gib": round(peak_vram_gib, 2),
            "timings": timings,
            "avg_sr_sec": round(sum(t["sr_sec"] for t in timings) / len(timings), 2),
        }
        del engine
        torch.cuda.empty_cache()

    # Render side-by-side 1:1 4K crop comparison sheets.
    font_title = _load_font(22)
    font_sub = _load_font(16)
    crop_sz = 512
    pad = 16
    header_h = 56

    model_names = [p.stem for p in model_paths]
    cols = 1 + len(model_names)  # Baseline Bicubic + each model
    sheet_w = pad + cols * (crop_sz + pad)
    sheet_h = header_h + crop_sz + 180 + pad * 2  # extra strip for context preview

    for label, rec in samples:
        img_id = rec["id"]
        _, bicubic_4k, (cx, cy) = raw_data[img_id]
        sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
        draw = ImageDraw.Draw(sheet)

        draw.text(
            (pad, 12),
            f"[{label}] {img_id}  |  {rec['width']}x{rec['height']} -> 3840x2160  |  1:1 crop @ ({cx},{cy})  |  kernel={kernel}",
            fill=(240, 240, 245),
            font=font_title,
        )

        # Column 0: Bicubic baseline
        panels = [("Raw Bicubic (4K)", bicubic_4k[cy : cy + crop_sz, cx : cx + crop_sz])]
        for mname in model_names:
            panels.append((mname, model_crops[img_id][mname]))

        for idx, (title, patch) in enumerate(panels):
            x = pad + idx * (crop_sz + pad)
            y = header_h
            sheet.paste(Image.fromarray(patch), (x, y))
            draw.rectangle([x, y, x + crop_sz - 1, y + crop_sz - 1], outline=(70, 70, 82), width=1)
            draw.rectangle([x, y + crop_sz + 4, x + crop_sz, y + crop_sz + 32], fill=(32, 32, 40))
            draw.text((x + 8, y + crop_sz + 8), title, fill=(230, 230, 240), font=font_sub)

        # Reference thumbnail at bottom showing the crop rectangle
        ref_w, ref_h = 240, 135
        ref_im = Image.fromarray(bicubic_4k).resize((ref_w, ref_h), Image.Resampling.LANCZOS)
        rx, ry = pad, header_h + crop_sz + 40
        sheet.paste(ref_im, (rx, ry))
        rdraw = ImageDraw.Draw(sheet)
        sx = ref_w / TARGETS["4k"][0]
        sy = ref_h / TARGETS["4k"][1]
        rdraw.rectangle(
            [
                rx + int(cx * sx),
                ry + int(cy * sy),
                rx + int((cx + crop_sz) * sx),
                ry + int((cy + crop_sz) * sy),
            ],
            outline=(255, 80, 80),
            width=2,
        )
        rdraw.text(
            (rx + ref_w + 16, ry + 10),
            "Red box marks the 512x512 1:1 crop extracted from 3840x2160.",
            fill=(190, 190, 200),
            font=font_sub,
        )

        out_sheet = calib_dir / f"compare_{label}_{img_id}.png"
        atomic_save_image(sheet, out_sheet, fmt="png", quality=95)
        print(f"Saved comparison sheet: {out_sheet}")

    bench_report = {
        "kernel": kernel,
        "tile_size": tile_size,
        "samples": [{"label": l, "id": r["id"], "width": r["width"], "height": r["height"]} for l, r in samples],
        "models": stats,
    }
    bench_path = calib_dir / "benchmark_report.json"
    with open(bench_path, "w", encoding="utf-8") as fp:
        json.dump(bench_report, fp, indent=2)
    print(f"\nBenchmark report saved: {bench_path}")


# ---------------------------------------------------------------------------
# Step 3 & 4: Full Resumable Producer-Consumer Pipeline (--run)
# ---------------------------------------------------------------------------

def run_pipeline(
    raw_dir: Path,
    output_dir: Path,
    models_dir: Path,
    model_name: str,
    fmt: str,
    kernel: str,
    tile_size: int,
    force: bool,
    optimize_png: bool,
    workers: int,
    limit: Optional[int] = None,
    force_fp32: bool = False,
) -> None:
    import torch

    report_path = output_dir / "triage_report.json"
    if not report_path.is_file():
        print("No triage_report.json found — running --scan first.")
        report = run_scan(raw_dir, output_dir, copy_quarantine=True)
    else:
        with open(report_path, "r", encoding="utf-8") as fp:
            report = json.load(fp)

    for sub in ("4k", "1440p", "thumbs", "calibration", "quarantine"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path(model_name, models_dir, allow_download=True)
    engine = UpscalerEngine(model_path, tile_size=tile_size, tile_overlap=32, force_fp32=force_fp32)
    print(
        f"Loaded {model_path.name} | scale={engine.scale}x | "
        f"autocast={engine.autocast_dtype} | tile={engine.tile_size}"
    )

    items = report["buckets"]["stretch_2to1"] + report["buckets"]["native_16to9"]
    if limit is not None:
        items = items[:limit]

    todo: list[dict[str, Any]] = []
    skipped = 0
    for rec in items:
        paths = outputs_for_id(output_dir, rec["id"], fmt)
        if not force and is_output_complete(paths):
            skipped += 1
            continue
        todo.append(rec)

    print(f"Total valid: {len(items)} | Skipped (complete): {skipped} | To process: {len(todo)}")
    if not todo:
        print("Nothing to do — all outputs already complete.")
        return

    errors_path = output_dir / "errors.jsonl"
    error_lock = threading.Lock()
    error_count = 0

    def log_error(img_id: str, path: str, stage: str, exc: BaseException) -> None:
        nonlocal error_count
        with error_lock:
            error_count += 1
            with open(errors_path, "a", encoding="utf-8") as fp:
                fp.write(
                    json.dumps({
                        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "id": img_id,
                        "path": path,
                        "stage": stage,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=5),
                    })
                    + "\n"
                )

    # Cap bounded queue depth based on system RAM to prevent OOM on 8K arrays.
    ram_gib = get_system_ram_gib()
    q_depth = 2 if ram_gib <= 12.0 else 3
    work_q: queue.Queue[Optional[tuple[dict[str, Any], np.ndarray]]] = queue.Queue(maxsize=q_depth)
    num_workers = max(1, min(workers, 4 if ram_gib <= 12.0 else 8))

    pbar = tqdm(total=len(todo), desc="Upscaling", unit="img")
    pbar_lock = threading.Lock()
    start_ts = time.perf_counter()
    completed = 0

    def cpu_worker() -> None:
        nonlocal completed
        while True:
            item = work_q.get()
            if item is None:
                work_q.task_done()
                return
            rec, sr_f16 = item
            img_id = rec["id"]
            src_path = rec["path"]
            paths = outputs_for_id(output_dir, img_id, fmt)
            try:
                seed = zlib.crc32(img_id.encode("utf-8")) & 0x7FFFFFFF
                for key, (tw, th) in TARGETS.items():
                    out_u8 = resample_linear_rgb(sr_f16, tw, th, kernel=kernel, dither_seed=seed)
                    im = Image.fromarray(out_u8, mode="RGB")
                    if key == "thumb":
                        atomic_save_image(im, paths[key], fmt="webp", quality=82, optimize_png=False)
                    else:
                        q_val = 95 if fmt == "webp" else 100
                        atomic_save_image(im, paths[key], fmt=fmt, quality=q_val, optimize_png=optimize_png)
                    del out_u8, im
                with error_lock:
                    cur_err = error_count
                with pbar_lock:
                    completed += 1
                    elapsed = max(time.perf_counter() - start_ts, 1e-6)
                    ipm = completed / elapsed * 60.0
                    vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                    pbar.set_postfix_str(
                        f"{ipm:.1f} img/m | VRAM {vram_mb:.0f}MB | err {cur_err} | nan {engine.nan_retries}"
                    )
                    pbar.update(1)
            except Exception as exc:
                log_error(img_id, src_path, "cpu_postprocess", exc)
                with pbar_lock:
                    pbar.update(1)
            finally:
                del sr_f16
                work_q.task_done()

    threads = [threading.Thread(target=cpu_worker, daemon=True) for _ in range(num_workers)]
    for t in threads:
        t.start()

    try:
        for rec in todo:
            try:
                rgb, _ = load_rgb_srgb(Path(rec["path"]))
                sr_f16 = engine.upscale(rgb)
                del rgb
                work_q.put((rec, sr_f16))
            except Exception as exc:
                torch.cuda.empty_cache()
                log_error(rec["id"], rec["path"], "gpu_inference", exc)
                with pbar_lock:
                    pbar.update(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user — draining in-flight worker items...")
    finally:
        for _ in threads:
            while True:
                try:
                    work_q.put(None, timeout=1.0)
                    break
                except queue.Full:
                    if not any(t.is_alive() for t in threads):
                        break
        for t in threads:
            t.join(timeout=60.0)
        pbar.close()

    print(
        f"\nFinished: {completed} succeeded, {error_count} errors, "
        f"{skipped} skipped, {engine.nan_retries} NaN FP32 retries."
    )


# ---------------------------------------------------------------------------
# Step 5: Verification (--verify)
# ---------------------------------------------------------------------------

def _dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def run_verify(output_dir: Path, fmt: str) -> None:
    ext = "png" if fmt == "png" else "webp"
    dirs = {
        "4k": (output_dir / "4k", f"_4k.{ext}", TARGETS["4k"]),
        "1440p": (output_dir / "1440p", f"_1440p.{ext}", TARGETS["1440p"]),
        "thumb": (output_dir / "thumbs", ".webp", TARGETS["thumb"]),
    }

    ids_by_dir: dict[str, set[str]] = {}
    issues: list[dict[str, str]] = []

    for label, (d, suffix, expected_size) in dirs.items():
        if not d.is_dir():
            print(f"MISSING directory: {d}")
            ids_by_dir[label] = set()
            continue

        files = sorted(f for f in d.iterdir() if f.is_file() and f.name.endswith(suffix))
        ids = set()
        for f in tqdm(files, desc=f"Verify {label}", unit="img"):
            img_id = f.name[: -len(suffix)]
            ids.add(img_id)
            try:
                with Image.open(f) as im:
                    im.load()
                    if im.size != expected_size:
                        issues.append({"file": str(f), "issue": f"size {im.size} != {expected_size}"})
                    if im.mode != "RGB":
                        issues.append({"file": str(f), "issue": f"mode {im.mode} != RGB"})
                    arr = np.asarray(im, dtype=np.uint8)
                    std = float(arr.std())
                    mn, mx = int(arr.min()), int(arr.max())
                    if std < 1.0 or (mx - mn) < 5:
                        issues.append({"file": str(f), "issue": f"low variance std={std:.2f} min={mn} max={mx}"})
            except Exception as exc:
                issues.append({"file": str(f), "issue": f"corrupt: {exc}"})

        ids_by_dir[label] = ids
        sz_mb = _dir_size_bytes(d) / (1024 ** 2)
        print(f"Folder {label:5s}: {len(ids):5d} files | {sz_mb:8.1f} MiB | {d}")

    all_ids = set().union(*ids_by_dir.values()) if ids_by_dir else set()
    parity_ok = all(s == all_ids for s in ids_by_dir.values())
    print(f"\n1:1 parity across 4k/1440p/thumbs: {'OK' if parity_ok else 'MISMATCH'}")
    if not parity_ok:
        for label, s in ids_by_dir.items():
            missing = sorted(all_ids - s)
            if missing:
                print(f"  Missing in {label}: {len(missing)} (e.g., {missing[:5]})")

    print(f"Total issues found: {len(issues)}")
    for iss in issues[:20]:
        print(f"  - {iss['file']}: {iss['issue']}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Dota 2 loading screen triage, AI 4x upscale, linear-light 16:9 export pipeline."
    )
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Raw extracted loading screens dir.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output root dir.")
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Model weights dir.")
    p.add_argument("--format", choices=["png", "webp"], default="png", help="Format for 4K & 1440p outputs.")
    p.add_argument(
        "--kernel",
        choices=["lanczos3", "lanczos2", "catmull"],
        default="lanczos3",
        help="Resampling kernel for linear-light downscale.",
    )
    p.add_argument("--tile-size", type=int, default=None, help="Override auto VRAM-sized inference tile size.")
    p.add_argument("--workers", type=int, default=2, help="CPU post-processing worker threads (default: 2).")
    p.add_argument("--model", type=str, default=None, help="Model name or path for --run.")
    p.add_argument("--force", action="store_true", help="Re-process outputs even if already complete.")
    p.add_argument("--optimize-png", action="store_true", help="Run oxipng -o 2 --strip safe if on PATH.")
    p.add_argument("--no-download", action="store_true", help="Do not auto-download missing catalog models.")
    p.add_argument("--fp32", action="store_true", help="Force FP32 inference (skip FP16/BF16 autocast).")
    p.add_argument("--limit", type=int, default=None, help="Optional max images to process in --run.")

    mode = p.add_argument_group("modes")
    mode.add_argument("--preflight", action="store_true", help="Run Step 0 GPU & spandrel check.")
    mode.add_argument("--scan", action="store_true", help="Run Step 1 input triage scan.")
    mode.add_argument("--benchmark", action="store_true", help="Run Step 2 painterly model calibration.")
    mode.add_argument("--run", action="store_true", help="Run Step 3/4 full batch pipeline.")
    mode.add_argument("--verify", action="store_true", help="Run Step 5 integrity verification.")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not any((args.preflight, args.scan, args.benchmark, args.run, args.verify)):
        build_parser().print_help()
        return 1

    tile_size = args.tile_size
    if args.preflight or args.benchmark or args.run:
        info = preflight_check(tile_size_override=tile_size)
        tile_size = info["chosen_tile_size"]
        print_preflight(info)

    if args.scan:
        run_scan(args.raw_dir, args.output_dir, copy_quarantine=True)

    if args.benchmark:
        assert tile_size is not None
        run_benchmark(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            models_dir=args.models_dir,
            tile_size=tile_size,
            kernel=args.kernel,
            allow_download=not args.no_download,
            force_fp32=args.fp32,
        )

    if args.run:
        if not args.model:
            print("ERROR: --run requires --model <name>", file=sys.stderr)
            return 2
        assert tile_size is not None
        run_pipeline(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            models_dir=args.models_dir,
            model_name=args.model,
            fmt=args.format,
            kernel=args.kernel,
            tile_size=tile_size,
            force=args.force,
            optimize_png=args.optimize_png,
            workers=args.workers,
            limit=args.limit,
            force_fp32=args.fp32,
        )

    if args.verify:
        run_verify(args.output_dir, fmt=args.format)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
