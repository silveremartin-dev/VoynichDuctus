"""Folio-Agnostic Recto/Verso Show-Through (Bleed-Through) Subtraction.

Physical model (Tonazzini / Sharma / Dubois-Pathak):
    D_obs(y, x) = D_recto(y, x) + alpha * (G_sigma * D_verso_flipped_aligned)(y, x)

Given any manuscript folio scan `img_path` (e.g., `f1r.jpg`), automatically
discovers its opposite-side scan (`f1v.jpg`) in the same directory via regex
(`r <-> v`), registers the horizontally-flipped verso onto the recto using
parchment-silhouette + low-frequency ECC affine alignment, estimates the local
vellum translucency factor `alpha`, and removes verso show-through while
strictly protecting genuine recto ink strokes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


_FOLIO_SIDE_RE = re.compile(r"^(f\d+)([rv])(\d*)$", re.IGNORECASE)


def find_opposite_folio_path(img_path: Path) -> Optional[Path]:
    """Folio-agnostically resolves the opposite side (r <-> v) scan if present on disk."""
    m = _FOLIO_SIDE_RE.match(img_path.stem)
    if not m:
        return None
    prefix, side, suffix = m.group(1), m.group(2).lower(), m.group(3)
    opp_side = "v" if side == "r" else "r"
    cand = img_path.with_name(f"{prefix}{opp_side}{suffix}{img_path.suffix}")
    if cand.exists():
        return cand
    return None


def _iron_gall_luma(img_bgr: np.ndarray) -> np.ndarray:
    """Blue+green channel luminance maximizing iron-gall ink contrast over yellowed parchment."""
    if img_bgr.ndim == 2:
        return img_bgr.astype(np.float32)
    b = img_bgr[:, :, 0].astype(np.float32)
    g = img_bgr[:, :, 1].astype(np.float32)
    return 0.55 * b + 0.45 * g


def _parchment_mask(gray_u8: np.ndarray) -> np.ndarray:
    """Extracts the parchment leaf foreground mask (excluding black scanner borders)."""
    # Most Beinecke scans have a dark border (< 45) surrounding the bright vellum leaf
    mask = (gray_u8 > 45).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def _register_flipped_verso(
    recto_bgr: np.ndarray,
    verso_bgr: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Registers horizontally-flipped verso onto recto via coarse-to-fine ECC affine alignment."""
    H_r, W_r = recto_bgr.shape[:2]
    verso_flip = cv2.flip(verso_bgr, 1)
    if verso_flip.shape[:2] != (H_r, W_r):
        verso_flip = cv2.resize(verso_flip, (W_r, H_r), interpolation=cv2.INTER_LINEAR)

    # Downscale to ~550 px height for fast, robust parchment-leaf + bleed alignment
    target_h = 550.0
    scale = min(1.0, target_h / float(max(1, H_r)))
    sw = max(64, int(round(W_r * scale)))
    sh = max(64, int(round(H_r * scale)))

    r_gray = cv2.cvtColor(cv2.resize(recto_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    v_gray = cv2.cvtColor(cv2.resize(verso_flip, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    # Combine parchment silhouette (strongest invariant cue) + blurred darkness (bleed-through cue)
    r_leaf = _parchment_mask(r_gray).astype(np.float32) / 255.0
    v_leaf = _parchment_mask(v_gray).astype(np.float32) / 255.0

    r_blur = cv2.GaussianBlur(r_gray.astype(np.float32), (0, 0), 2.5)
    v_blur = cv2.GaussianBlur(v_gray.astype(np.float32), (0, 0), 2.5)
    r_feat = 0.65 * cv2.GaussianBlur(r_leaf, (0, 0), 3.0) + 0.35 * (1.0 - r_blur / 255.0)
    v_feat = 0.65 * cv2.GaussianBlur(v_leaf, (0, 0), 3.0) + 0.35 * (1.0 - v_blur / 255.0)

    warp = np.eye(2, 3, dtype=np.float32)
    # Initialize translation from parchment-leaf centroid difference (100% folio-agnostic)
    r_ys, r_xs = np.where(r_leaf > 0.5)
    v_ys, v_xs = np.where(v_leaf > 0.5)
    if len(r_xs) > 100 and len(v_xs) > 100:
        warp[0, 2] = float(np.mean(v_xs) - np.mean(r_xs))
        warp[1, 2] = float(np.mean(v_ys) - np.mean(r_ys))
    ecc_ok = False
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-4)
        _cc, warp = cv2.findTransformECC(
            r_feat, v_feat, warp, cv2.MOTION_AFFINE, criteria, None, 5
        )
        # Validate physical plausibility of affine warp
        a00, a01, tx = float(warp[0, 0]), float(warp[0, 1]), float(warp[0, 2])
        a10, a11, ty = float(warp[1, 0]), float(warp[1, 1]), float(warp[1, 2])
        det = a00 * a11 - a01 * a10
        angle_deg = abs(np.degrees(np.arctan2(a10, a00)))
        if (
            0.86 <= det <= 1.16
            and angle_deg <= 5.0
            and abs(tx) <= 0.14 * sw
            and abs(ty) <= 0.14 * sh
        ):
            ecc_ok = True
        else:
            warp = np.eye(2, 3, dtype=np.float32)
    except cv2.error:
        warp = np.eye(2, 3, dtype=np.float32)

    # Scale translation back to full HD coordinates
    warp_hd = warp.copy()
    warp_hd[0, 2] /= scale
    warp_hd[1, 2] /= scale

    warped_verso = cv2.warpAffine(
        verso_flip,
        warp_hd,
        (W_r, H_r),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Compute leaf alignment IoU at low res as quality telemetry
    v_leaf_w = cv2.warpAffine(
        v_leaf, warp, (sw, sh), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT
    )
    inter = int(np.count_nonzero((r_leaf > 0.5) & (v_leaf_w > 0.5)))
    union = int(np.count_nonzero((r_leaf > 0.5) | (v_leaf_w > 0.5)))
    leaf_iou = float(inter) / float(max(1, union))

    meta = {
        "ecc_converged": ecc_ok,
        "leaf_iou": round(leaf_iou, 4),
        "tx_px": round(float(warp_hd[0, 2]), 1),
        "ty_px": round(float(warp_hd[1, 2]), 1),
    }
    return warped_verso, meta


def _estimate_parchment_background(luma: np.ndarray, grid_h: int = 8, grid_w: int = 6) -> np.ndarray:
    """Estimates smooth low-frequency parchment luminance without swallowing large painted illustrations."""
    H, W = luma.shape[:2]
    # Global parchment baseline from bright pixels (excluding black scanner borders)
    valid_global = luma[luma > 55.0]
    global_bg = float(np.percentile(valid_global, 82)) if valid_global.size > 100 else 200.0

    bg_grid = np.full((grid_h, grid_w), global_bg, dtype=np.float32)
    ys = np.linspace(0, H, grid_h + 1, dtype=int)
    xs = np.linspace(0, W, grid_w + 1, dtype=int)
    for r in range(grid_h):
        for c in range(grid_w):
            patch = luma[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            bright = patch[patch > 55.0]
            if bright.size > 100:
                # 82nd percentile ignores both ink strokes AND large painted leaves
                bg_grid[r, c] = max(global_bg - 25.0, float(np.percentile(bright, 82)))
    return cv2.resize(bg_grid, (W, H), interpolation=cv2.INTER_CUBIC)


class RectoVersoBleedRemover:
    """Removes verso show-through ink from parchment scans using the opposite folio side."""

    def __init__(
        self,
        alpha_min: float = 0.14,
        alpha_max: float = 0.55,
        verso_ink_thresh: float = 22.0,
        recto_protect_ratio: float = 1.80,
        recto_strong_thresh: float = 42.0,
    ) -> None:
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.verso_ink_thresh = float(verso_ink_thresh)
        self.recto_protect_ratio = float(recto_protect_ratio)
        self.recto_strong_thresh = float(recto_strong_thresh)

    def remove_bleed(
        self,
        recto_bgr: np.ndarray,
        verso_bgr: np.ndarray,
        px_per_mm: float = 14.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Subtracts registered verso bleed-through while preserving 100% of strong recto ink."""
        warped_verso, reg_meta = _register_flipped_verso(recto_bgr, verso_bgr)
        if reg_meta["leaf_iou"] < 0.80:
            reg_meta["applied"] = False
            reg_meta["reason"] = "low_leaf_iou"
            return recto_bgr, reg_meta

        # Low-frequency parchment background (preserves large painted verso illustrations in dark_v!)
        L_r = _iron_gall_luma(recto_bgr)
        L_v = _iron_gall_luma(warped_verso)
        bg_r = _estimate_parchment_background(L_r)
        bg_v = _estimate_parchment_background(L_v)

        dark_r = np.clip(bg_r - L_r, 0.0, 255.0)
        dark_v = np.clip(bg_v - L_v, 0.0, 255.0)

        # Diffuse verso ink slightly through vellum thickness (~0.25 mm)
        sigma_px = max(0.8, 0.25 * px_per_mm)
        dark_v_diff = cv2.GaussianBlur(dark_v, (0, 0), sigma_px)

        # Estimate translucency alpha from bleed-dominated pixels (strong verso, faint recto)
        bleed_sample_mask = (
            (dark_v_diff >= self.verso_ink_thresh)
            & (dark_r >= 4.0)
            & (dark_r <= 0.72 * dark_v_diff)
            & (L_r > 50.0)
        )
        n_samples = int(np.count_nonzero(bleed_sample_mask))
        if n_samples < 200:
            reg_meta["applied"] = False
            reg_meta["reason"] = "insufficient_bleed_samples"
            reg_meta["bleed_samples"] = n_samples
            return recto_bgr, reg_meta

        ratios = dark_r[bleed_sample_mask] / np.maximum(1.0, dark_v_diff[bleed_sample_mask])
        alpha = float(np.clip(np.median(ratios), self.alpha_min, self.alpha_max))

        # Expected bleed darkness at every pixel
        expected_bleed = alpha * dark_v_diff

        # Smooth recto-ink protection gate (spatially smoothed to prevent grain speckle):
        #   gate = 1.0 when dark_r is consistent with bleed-through (<= 1.35 * expected_bleed)
        #   gate -> 0.0 when dark_r is clearly genuine strong recto ink
        dark_r_smooth = cv2.GaussianBlur(dark_r, (0, 0), max(0.8, 0.12 * px_per_mm))
        strong_recto = (dark_r_smooth >= self.recto_strong_thresh) & (
            dark_r_smooth >= self.recto_protect_ratio * np.maximum(8.0, expected_bleed)
        )
        ratio_rb = dark_r_smooth / np.maximum(8.0, expected_bleed)
        soft_gate = np.clip((self.recto_protect_ratio - ratio_rb) / max(0.2, self.recto_protect_ratio - 1.25), 0.0, 1.0)
        soft_gate[strong_recto] = 0.0
        soft_gate[dark_v_diff < 12.0] = 0.0
        soft_gate = cv2.GaussianBlur(soft_gate.astype(np.float32), (0, 0), max(0.8, 0.14 * px_per_mm))
        soft_gate[strong_recto] = 0.0

        # Lift bleed-through pixels smoothly back toward local parchment RGB (per-channel)
        cleaned = recto_bgr.astype(np.float32)
        if cleaned.ndim == 3:
            for ch in range(3):
                r_ch = cleaned[:, :, ch]
                bg_ch = _estimate_parchment_background(r_ch)
                d_ch = np.clip(bg_ch - r_ch, 0.0, 255.0)
                delta_ch = np.minimum(d_ch, expected_bleed * 1.25) * soft_gate
                cleaned[:, :, ch] = np.clip(r_ch + delta_ch, 0.0, 255.0)
            delta = np.mean(cleaned - recto_bgr.astype(np.float32), axis=2)
        else:
            delta = np.minimum(dark_r, expected_bleed * 1.25) * soft_gate
            cleaned = np.clip(cleaned + delta, 0.0, 255.0)

        bleed_pixels_cleaned = int(np.count_nonzero(delta >= 5.0))
        reg_meta.update(
            {
                "applied": True,
                "alpha": round(alpha, 3),
                "bleed_samples": n_samples,
                "bleed_pixels_cleaned": bleed_pixels_cleaned,
            }
        )
        return cleaned.astype(np.uint8), reg_meta

    def remove_bleed_from_path(
        self,
        recto_bgr: np.ndarray,
        img_path: Path,
        px_per_mm: float = 14.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Auto-discovers opposite side on disk and removes bleed-through if available."""
        opp_path = find_opposite_folio_path(img_path)
        if opp_path is None:
            return recto_bgr, {"applied": False, "reason": "no_opposite_folio"}
        verso_bgr = cv2.imread(str(opp_path))
        if verso_bgr is None:
            return recto_bgr, {"applied": False, "reason": "unreadable_opposite_folio"}
        cleaned, meta = self.remove_bleed(recto_bgr, verso_bgr, px_per_mm=px_per_mm)
        meta["opposite_folio"] = opp_path.name
        return cleaned, meta
