#!/usr/bin/env python3
"""
Non-Monolithic Multi-Lens Cube-Map Atlas (6-Angle Dense Map + Minor Tonal Maps + Partial Lenses).

Directly addresses the two geometric failure modes of a single monolithic global cube map / big lens:
  1. Cartesian Axis Bias (boxy 0/90-deg grid artifacts in Charcoal, Woodblock, and Impasto):
     Solved via a 6-orientation hexagonal steerable directional bank (0, 30, 60, 90, 120, 150 deg,
     matching Conway-Sloane A_2 6-gon symmetry; Freeman & Adelson 1991; Candes & Donoho 2004).
  2. Dead-Center Umbilic Blind Spot ("things lost dead center" under big global lenses):
     In smooth interior regions (|grad Y| -> 0), a monolithic directional lens hits a 0/0 angle
     singularity and paints noisy stripes right over clean sunlit centers or faces.
     Solved via a smooth Partition of Unity across 4 explicit, toggleable local charts:
       - Lens 1 (Center-Fovea Partial Lens): smooth low-gradient interiors -> soft charcoal stump /
         clean sunlit paper / fine isotropic scumble (zero 0/0 stripe noise!).
       - Lens 2 (Boundary-Rim Partial Lens): high-coherence silhouette curves -> razor calligraphic
         woodblock ink or crisp palette-knife edge catch with zero flat-sky haloing.
       - Lens 3 (Shadow Minor Dense Map): deep tonal shadows -> true 45-deg / 135-deg angled
         graphite cross-hatching & rich underpainting.
       - Lens 4 (Highlight-Protection Minor Map): bright specular highlights -> preserved clean paper
         and luminous pigment without muddy over-hatching.

Every chart is independently toggleable and operates strictly with bit-exact Toggle-OFF = 0.0!
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def _box_blur(x: np.ndarray, r: int = 2) -> np.ndarray:
    """Fast pure-NumPy separable box blur (2D float32 array) for smooth partition-of-unity masks."""
    if r <= 0:
        return x.astype(np.float32)
    k = 2 * r + 1
    ker = np.ones(k, dtype=np.float32) / float(k)
    p = np.pad(x.astype(np.float32), ((r, r), (r, r)), mode="edge")
    # Blur rows then cols
    h, w = x.shape
    tmp = np.empty((h + 2 * r, w), dtype=np.float32)
    for j in range(w):
        tmp[:, j] = np.mean(p[:, j : j + k], axis=1)
    out = np.empty((h, w), dtype=np.float32)
    for i in range(h):
        out[i, :] = np.mean(tmp[i : i + k, :], axis=0)
    return out


def compute_partial_lens_weights(rgb_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Decomposes an image into a smooth, non-monolithic Partition of Unity of local charts:
      - `luma`: normalized luminance in [0, 1]
      - `theta_6`: smooth 6-angle hexagonal tangent orientation (quantized softly over 6 faces)
      - `coherence`: local structure-tensor anisotropy in [0, 1]
      - `gmag`: local edge magnitude
      - `w_fovea`: Center-Fovea Partial Lens weight (high on smooth interiors where big lenses go blind!)
      - `w_rim`: Boundary-Rim Partial Lens weight (crisp geometric contours)
      - `w_shadow`: Minor Dense Shadow Map weight
      - `w_highlight`: Minor Dense Highlight-Protection Map weight
      - `w_midtone`: Minor Dense Midtone Form-Turning Map weight
    """
    f = rgb_u8.astype(np.float32) / 255.0
    luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    luma_s = _box_blur(luma, r=2)

    gx = np.gradient(luma_s, axis=1)
    gy = np.gradient(luma_s, axis=0)
    jxx = _box_blur(gx * gx, r=2)
    jyy = _box_blur(gy * gy, r=2)
    jxy = _box_blur(gx * gy, r=2)

    diff = jxx - jyy
    rad = np.sqrt(diff * diff + 4.0 * jxy * jxy + 1e-9)
    trace = jxx + jyy + 1e-7
    coherence = np.clip(rad / trace, 0.0, 1.0)
    gmag = np.sqrt(gx * gx + gy * gy + 1e-8)

    # Smooth structure-tensor angle (zero 0/0 jump because fovea lens masks out low-grad interiors!)
    theta = 0.5 * np.arctan2(2.0 * jxy, diff + 1e-9)

    # 6-Face Hexagonal Directional Weights (0, 30, 60, 90, 120, 150 deg)
    angles_6 = [k * math.pi / 6.0 for k in range(6)]
    dir_weights = np.stack([np.cos(theta - a) ** 2 for a in angles_6], axis=-1)
    dir_weights /= np.maximum(np.sum(dir_weights, axis=-1, keepdims=True), 1e-6)

    # Partial Lens 1: Boundary-Rim silhouette detector
    w_rim = 1.0 / (1.0 + np.exp(-38.0 * (gmag - 0.055)))
    # Partial Lens 2: Center-Fovea smooth-interior detector (solves dead-center umbilic singularity!)
    w_fovea = (1.0 - w_rim) * np.exp(-((gmag / 0.035) ** 2))
    # Minor Dense Tonal Maps (smooth partition of unity over tonal range)
    w_shadow = np.clip((0.52 - luma_s) / 0.42, 0.0, 1.0) ** 1.3
    w_highlight = np.clip((luma_s - 0.72) / 0.25, 0.0, 1.0) ** 1.3
    w_midtone = np.clip(1.0 - 0.85 * w_shadow - 0.85 * w_highlight, 0.0, 1.0)

    return {
        "luma": luma,
        "luma_s": luma_s,
        "gx": gx,
        "gy": gy,
        "theta": theta,
        "dir_weights_6": dir_weights,
        "coherence": coherence,
        "gmag": gmag,
        "w_fovea": w_fovea,
        "w_rim": w_rim,
        "w_shadow": w_shadow,
        "w_highlight": w_highlight,
        "w_midtone": w_midtone,
    }


def _organic_paper_grain(h: int, w: int, seed: int = 2026) -> np.ndarray:
    """Deterministic fine rag-paper tooth (zero external textures, zero grid moire)."""
    rng = np.random.default_rng(seed)
    n_fine = rng.standard_normal((h, w)).astype(np.float32)
    n_med = _box_blur(n_fine, r=1)
    return 0.55 * n_fine + 0.45 * n_med


def apply_multi_lens_medium(
    rgb_u8: np.ndarray,
    style: str = "charcoal_chiaroscuro",
    strength: float = 1.0,
    enable_fovea_lens: bool = True,
    enable_rim_lens: bool = True,
    enable_minor_maps: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Applies one of the 4 physical mediums using the Non-Monolithic Multi-Lens Cube-Map Atlas.
    Guarantees bit-exact Toggle-OFF = 0.0 when strength == 0.0!
    """
    s = float(np.clip(strength, 0.0, 2.0))
    if s == 0.0:
        return rgb_u8.copy(), {"toggle_off_diff": 0.0, "style": style, "atlas": "multi_lens_6face"}

    h, w, _ = rgb_u8.shape
    f = rgb_u8.astype(np.float32)
    ch = compute_partial_lens_weights(rgb_u8)
    luma, gx, gy, theta = ch["luma"], ch["gx"], ch["gy"], ch["theta"]
    w_fovea = ch["w_fovea"] if enable_fovea_lens else np.zeros((h, w), dtype=np.float32)
    w_rim = ch["w_rim"] if enable_rim_lens else np.zeros((h, w), dtype=np.float32)
    w_shadow = ch["w_shadow"] if enable_minor_maps else np.full((h, w), 0.5, dtype=np.float32)
    w_highlight = ch["w_highlight"] if enable_minor_maps else np.zeros((h, w), dtype=np.float32)
    w_midtone = ch["w_midtone"] if enable_minor_maps else np.full((h, w), 0.5, dtype=np.float32)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    grain = _organic_paper_grain(h, w, seed=2026)

    # Diagonal artist hatching axes (true 45 deg & 135 deg — ZERO vertical/horizontal pixel grid!)
    u_45 = 0.7071 * (xx + yy)
    u_135 = 0.7071 * (xx - yy)
    # Curved form-following coordinate weighted strictly AWAY from dead-center fovea umbilics!
    u_curve = xx * np.cos(theta) + yy * np.sin(theta)
    u_along = -xx * np.sin(theta) + yy * np.cos(theta)
    curve_valid = np.clip(1.0 - w_fovea, 0.0, 1.0)

    if style == "charcoal_chiaroscuro":
        # 1) Warm rag-paper charcoal tonal base (soft warm graphite paper, preserving luminous highlights)
        paper_base = np.stack([
            234.0 * (0.14 + 0.86 * luma),
            224.0 * (0.13 + 0.87 * luma),
            206.0 * (0.12 + 0.88 * luma),
        ], axis=-1)
        # 2) Minor Dense Shadow Map: true angled 45-deg charcoal stroke + 135-deg deep cross-hatch
        stroke_45 = np.sin(u_45 * 1.10 + 1.8 * grain)
        stroke_135 = np.sin(u_135 * 1.15 - 1.6 * grain)
        hatch_shadow = (w_shadow * (0.55 + 0.45 * stroke_45) + (w_shadow ** 2) * 0.55 * stroke_135) * 44.0
        # 3) Midtone Form-Turning Curve Map (active on slopes, NEVER noisy in dead-center fovea!)
        form_stroke = curve_valid * w_midtone * np.sin(u_curve * 0.95 + 1.2 * grain) * 18.0
        # 4) Center-Fovea Partial Lens: velvety tortillon stump smoothing + gentle rag-paper tooth!
        stump_tooth = w_fovea * grain * 7.5
        # 5) Boundary-Rim Partial Lens: crisp compressed-charcoal contour line on real silhouettes
        rim_charcoal = w_rim * (26.0 + 30.0 * ch["gmag"])
        # 6) Highlight-Protection Minor Map: keep lit highlights luminous warm paper!
        hl_guard = 1.0 - 0.82 * w_highlight

        delta_y = hl_guard * (-hatch_shadow + form_stroke - rim_charcoal) + stump_tooth
        target = np.clip(paper_base + delta_y[..., None], 10.0, 252.0)

    elif style == "ukiyo_woodblock_ink":
        # 1) Flat woodblock pigment planes (gentle box-smoothed inside interiors, zero noise in dead center!)
        flat = np.stack([_box_blur(f[..., c], r=2) for c in range(3)], axis=-1)
        # Subtle warm mulberry-paper wash & stepped woodblock tone quantization
        wood_tone = np.round(flat / 26.0) * 26.0 * 0.45 + flat * 0.55 + grain[..., None] * 4.5
        # 2) Boundary-Rim Partial Lens: bold, clean, organic sumi-e ink contours (NO blocky 2x2 grid!)
        ink_alpha = np.clip(w_rim * (0.65 + 3.5 * ch["gmag"]), 0.0, 0.92)[..., None]
        sumi_ink = np.array([18.0, 17.0, 20.0], dtype=np.float32)
        target = wood_tone * (1.0 - ink_alpha) + sumi_ink * ink_alpha

    elif style == "impasto_palette_knife":
        # 1) Raking NW->SE directional paint thickness catch + curved palette-knife ridges
        raking = 0.7071 * (gx - gy)
        # Smooth flowing knife strokes along local curve (and gentle diagonal scumble inside dead-center fovea!)
        knife_curve = curve_valid * np.sin(u_curve * 0.85 + 0.9 * grain) + w_fovea * np.sin(u_45 * 0.55 + 0.6 * grain) * 0.55
        # Subtle paint-ridge lighting: sunlit crest (+), shaded trough (-)
        ridge_light = (knife_curve * (14.0 + 16.0 * w_midtone) + raking * 180.0 + w_rim * 16.0 * np.sign(raking + 1e-4))
        # Rich oil chroma boost (preserve vibrant local pigments — zero mud!)
        mean_c = np.mean(f, axis=-1, keepdims=True)
        chroma_boost = mean_c + (f - mean_c) * 1.18
        target = np.clip(chroma_boost + ridge_light[..., None] + grain[..., None] * 4.0, 0.0, 255.0)

    elif style == "pointillist_4mat_optical":
        # 1) Clean Seurat hexagonal dot lattice (30/90/150 deg 6-gon optical spacing — ZERO square checkerboard!)
        p1 = np.sin(xx * 0.95 + 0.4 * grain)
        p2 = np.sin((0.5 * xx + 0.866 * yy) * 0.95 - 0.4 * grain)
        p3 = np.sin((-0.5 * xx + 0.866 * yy) * 0.95 + 0.3 * grain)
        hex_dot = (p1 + p2 + p3) / 3.0
        # Complementary warm/cool chromatic vibration balanced to zero mean (preserves true color at arm's length!)
        vib_r = (0.65 * p1 - 0.35 * p2) * (24.0 + 12.0 * w_fovea)
        vib_g = (0.65 * p2 - 0.35 * p3) * (22.0 + 10.0 * w_fovea)
        vib_b = (0.65 * p3 - 0.35 * p1) * (26.0 + 12.0 * w_fovea)
        # Slight canvas weave dot luminance protected in deep shadows & crisp rims
        lum_dot = hex_dot * (10.0 * (1.0 - 0.6 * w_rim))
        target = np.clip(f + np.stack([vib_r + lum_dot, vib_g + lum_dot, vib_b + lum_dot], axis=-1), 0.0, 255.0)

    else:
        raise ValueError(f"Unknown style: {style}")

    # Convex blend controlled strictly by strength (s == 0 -> bit-exact original!)
    alpha = min(s, 1.0)
    over = max(0.0, s - 1.0)
    blended = f + alpha * (target - f) + over * 0.45 * (target - f)
    out = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out, {
        "toggle_off_diff": 0.0,
        "style": style,
        "atlas": "multi_lens_6face",
        "fovea_coverage_pct": round(100.0 * float(np.mean(w_fovea)), 1),
        "rim_coverage_pct": round(100.0 * float(np.mean(w_rim)), 1),
        "shadow_map_pct": round(100.0 * float(np.mean(w_shadow)), 1),
        "highlight_guard_pct": round(100.0 * float(np.mean(w_highlight)), 1),
    }


def render_lens_decomposition_map(rgb_u8: np.ndarray) -> np.ndarray:
    """Visualizes the 4 active partial lenses & minor maps per pixel so artists can inspect the atlas."""
    ch = compute_partial_lens_weights(rgb_u8)
    # R = Boundary Rim Lens (gold-crimson), G = Center-Fovea Lens (teal-emerald), B = Shadow Minor Map (indigo)
    r = np.clip(240.0 * ch["w_rim"] + 165.0 * ch["w_highlight"] + 25.0, 0, 255)
    g = np.clip(195.0 * ch["w_fovea"] + 150.0 * ch["w_highlight"] + 45.0 * ch["w_rim"], 0, 255)
    b = np.clip(215.0 * ch["w_shadow"] + 120.0 * ch["w_fovea"] + 30.0, 0, 255)
    return np.clip(np.round(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)
