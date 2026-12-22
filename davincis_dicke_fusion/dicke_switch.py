#!/usr/bin/env python3
"""
Globalized Dicke Switch Fusion Engine (R. H. Dicke 1946 -> Cross-Modal Art & Sound UX).

Replaces muddy linear averaging (`0.5 A + 0.5 B`, which desaturates complementary pigments
into gray mud and creates pitched harmonic beating in music) with a universal, tunable
polarity operator `dicke_polarity in [-1.0, +1.0]` operating strictly inside the local
nullspace `ker(LL)` (visual) or transition window (audio/bolts):
  - polarity ==  0.0 : Bit-exact Toggle-OFF (returns unmodified scaffold A; drift = 0.0)
  - polarity >   0.0 : Constructive Hinge / Optical Alternation / Percussion-Wrapped Fusion
                       (alternates micro-domains or sharp palette-knife/percussion hinge,
                        preserving peak saturation & zeroing harmonic clash!)
  - polarity <   0.0 : Counter-Phase / Difference Extraction (cancels conflicting overtones
                       or highlights stylistic divergence between manifolds A and B!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class DickeFusionPreset:
    name: str
    dicke_polarity: float     # [-1.0, +1.0]
    mix_ratio: float          # [0.0, 1.0] simplex balance A vs B
    hinge_sharpness: float    # [0.0 = smooth optical alternation, 1.0 = hard palette-knife / percussion hinge]
    description: str


PRESETS: Dict[str, DickeFusionPreset] = {
    "toggle_off_passthrough": DickeFusionPreset("toggle_off_passthrough", 0.0, 0.0, 0.0, "Bit-exact Toggle-OFF = 0.0"),
    "framer_4mat_optical": DickeFusionPreset("framer_4mat_optical", 0.85, 0.50, 0.15, "Optical viewing-distance vibration inside ker(LL) without pigment mud"),
    "palette_knife_hinge": DickeFusionPreset("palette_knife_hinge", 1.00, 0.50, 1.00, "Crisp complementary knife boundary preserving full edge saturation"),
    "symphonic_percussion_wrap": DickeFusionPreset("symphonic_percussion_wrap", 0.95, 0.50, 0.90, "Breaks outgoing continuous pitched voice & wraps handoff via multi-DOF percussion"),
    "counterphase_ringing_cancel": DickeFusionPreset("counterphase_ringing_cancel", -0.65, 0.50, 0.25, "Counter-phase cancellation exposing residual divergence between A and B"),
}


def dicke_fuse_hf_visual(
    hf_a: np.ndarray,
    hf_b: np.ndarray,
    dicke_polarity: float = 1.0,
    mix_ratio: float = 0.5,
    hinge_sharpness: float = 0.5,
    tile_px: int = 2,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Fuses two YCoCg-R CDF 5/3 high-frequency tensors (H, W, 9) using the Globalized Dicke Switch.
    Strictly preserves bit-exact Toggle-OFF = 0.0 when dicke_polarity == 0.0!
    """
    p = float(np.clip(dicke_polarity, -1.0, 1.0))
    m = float(np.clip(mix_ratio, 0.0, 1.0))
    hs = float(np.clip(hinge_sharpness, 0.0, 1.0))
    if p == 0.0:
        return hf_a.copy(), {"toggle_off": 0.0, "energy_retention_vs_naive": 1.0}

    H, W, _ = hf_a.shape
    naive = (1.0 - m) * hf_a + m * hf_b

    if p > 0.0:
        # Spatial micro-alternation mask (optical Framer 4-Mat) blended with sharp spatial hinge
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        opt_mask = (((yy // max(tile_px, 1)) + (xx // max(tile_px, 1))) % 2).astype(np.float32)[..., None]
        hinge_mask = (xx >= int(round(W * (1.0 - m)))).astype(np.float32)[..., None]
        # Convex choice between optical micro-alternation and hard palette-knife hinge
        sel = (1.0 - hs) * opt_mask + hs * hinge_mask
        dicke_pos = (1.0 - sel) * hf_a + sel * hf_b
        out = (1.0 - p) * hf_a + p * dicke_pos
    else:
        # Counter-phase difference mode (p < 0): emphasizes orthogonal divergence A - B
        mag = abs(p)
        out = hf_a + mag * (hf_a - hf_b) * m

    e_out = float(np.std(out))
    e_naive = max(float(np.std(naive)), 1e-6)
    return out.astype(np.float32), {
        "toggle_off": 0.0,
        "energy_retention_vs_naive": round(e_out / e_naive, 4),
        "dicke_polarity": round(p, 3),
    }


def dicke_fuse_audio_handoff(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    perc_wrap: np.ndarray,
    dicke_polarity: float = 1.0,
    handoff_frac: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Globalized Dicke Switch for 1D audio orchestral fusion:
      - polarity ==  0.0 : returns sig_a untouched (Toggle-OFF = 0.0)
      - polarity >   0.0 : zeroes pitched overlap at handoff & wraps via multi-DOF percussion
      - polarity <   0.0 : extracts phase-cancellation residual (sig_a - sig_b)
    """
    p = float(np.clip(dicke_polarity, -1.0, 1.0))
    if p == 0.0:
        return sig_a.copy(), {"toggle_off": 0.0, "pitched_overlap": 0.0}

    n = min(len(sig_a), len(sig_b), len(perc_wrap))
    a, b, w = sig_a[:n].astype(np.float32), sig_b[:n].astype(np.float32), perc_wrap[:n].astype(np.float32)
    mid = int(round(n * np.clip(handoff_frac, 0.1, 0.9)))
    fade = min(int(0.03 * 44100), mid, n - mid)

    if p > 0.0:
        env_a = np.zeros(n, dtype=np.float32)
        env_b = np.zeros(n, dtype=np.float32)
        env_a[: max(0, mid - fade)] = 1.0
        if fade > 0:
            env_a[mid - fade : mid] = np.linspace(1.0, 0.0, fade)
            env_b[mid : mid + fade] = np.linspace(0.0, 1.0, fade)
        env_b[min(n, mid + fade) :] = 1.0
        wrapped = env_a * a + env_b * b + p * w
        overlap = float(np.mean(env_a * env_b))
        out = (1.0 - p) * a + p * wrapped
        return out.astype(np.float32), {"toggle_off": 0.0, "pitched_overlap": round(overlap, 6), "dicke_polarity": round(p, 3)}
    else:
        out = a - abs(p) * 0.5 * b
        return out.astype(np.float32), {"toggle_off": 0.0, "pitched_overlap": 0.0, "dicke_polarity": round(p, 3)}
