#!/usr/bin/env python3
"""
Foveal Collision Fusion Gauge — Operationalizing Biological Metamerism (Phengaris x Myrmica)
& Plomp-Levelt (1965) Critical-Band Roughness for Creative Cross-Family Fusions.

Why fusions cohere vs collapse into dissonant mush:
  A bounded auditory receiver does not compare infinite-dimensional physical anatomy;
  it projects incoming waveforms onto a low-rank resonant fovea (dominant spectral peak,
  3rd-quartile rolloff, spectral bandwidth, centroid, RMS energy, attack-vs-sustain dipfold).
  Two physically unrelated voices (like a Myrmica queen gaster and a Phengaris pupa comb,
  or a Violin and a French Horn) fuse constructively when they collide inside this low-rank
  fovea WITHOUT triggering a critical-band beating nogood (Plomp & Levelt 1965).

Guarantees bit-exact Toggle-OFF = 0.0 when fusion_alpha == 0.0.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .orchestral_manifold import SR, NoteEvent, synth_note_on_manifold


def hz_to_bark(f_hz: float) -> float:
    """Zwicker (1961) / Traunmuller (1990) critical-band Bark scale."""
    f = max(20.0, float(f_hz))
    return (26.81 * f) / (1960.0 + f) - 0.53


def extract_foveal_signature(wav: np.ndarray, sr: int = SR) -> Dict[str, float]:
    """
    Extract the 6D low-rank acoustic fovea vector matching our bioacoustic audit:
      (fpeak_hz, thirdq_hz, stdev_bw_hz, centroid_hz, rms, attack_to_sustain_ratio)
    """
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    n = len(x)
    if n < 64:
        return {
            "fpeak_hz": 0.0, "thirdq_hz": 0.0, "stdev_bw_hz": 0.0,
            "centroid_hz": 0.0, "rms": 0.0, "attack_sustain_ratio": 1.0,
        }

    rms = float(np.sqrt(np.mean(x * x)))
    n_att = min(n // 3, int(0.065 * sr))
    rms_att = float(np.sqrt(np.mean(x[:n_att] ** 2))) if n_att > 16 else rms
    rms_sus = float(np.sqrt(np.mean(x[n_att:] ** 2))) if n > n_att + 16 else rms
    att_sus = float(rms_att / max(rms_sus, 1e-6))

    win = np.hanning(n)
    n_fft = max(4096, 1 << (n - 1).bit_length())
    mag2 = np.abs(np.fft.rfft(x * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mask = (freqs >= 50.0) & (freqs <= 10000.0)
    f_m = freqs[mask]
    p_m = mag2[mask]
    tot = float(np.sum(p_m))
    if tot <= 1e-18:
        return {
            "fpeak_hz": 0.0, "thirdq_hz": 0.0, "stdev_bw_hz": 0.0,
            "centroid_hz": 0.0, "rms": round(rms, 6), "attack_sustain_ratio": round(att_sus, 4),
        }

    fpeak = float(f_m[int(np.argmax(p_m))])
    cdf = np.cumsum(p_m) / tot
    q3_idx = int(np.searchsorted(cdf, 0.75))
    thirdq = float(f_m[min(q3_idx, len(f_m) - 1)])
    centroid = float(np.sum(f_m * p_m) / tot)
    stdev = float(math.sqrt(max(0.0, float(np.sum(((f_m - centroid) ** 2) * p_m) / tot))))

    return {
        "fpeak_hz": round(fpeak, 2),
        "thirdq_hz": round(thirdq, 2),
        "stdev_bw_hz": round(stdev, 2),
        "centroid_hz": round(centroid, 2),
        "rms": round(rms, 6),
        "attack_sustain_ratio": round(att_sus, 4),
    }


def _top_spectral_peaks(wav: np.ndarray, sr: int = SR, top_k: int = 8) -> List[Tuple[float, float]]:
    """Extract top_k local spectral peaks (freq_hz, norm_amp) for Plomp-Levelt roughness."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < 256:
        return []
    n_fft = max(4096, 1 << (min(len(x), 32768) - 1).bit_length())
    seg = x[:min(len(x), 32768)]
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    peaks: List[Tuple[float, float]] = []
    for i in range(2, len(mag) - 2):
        if freqs[i] < 60.0 or freqs[i] > 6000.0:
            continue
        if mag[i] > mag[i - 1] and mag[i] >= mag[i + 1] and mag[i] > mag[i - 2] and mag[i] >= mag[i + 2]:
            peaks.append((float(freqs[i]), float(mag[i])))
    peaks.sort(key=lambda t: t[1], reverse=True)
    # Enforce >=25 Hz spacing between distinct partials
    picked: List[Tuple[float, float]] = []
    for f, a in peaks:
        if all(abs(f - pf) >= 25.0 for pf, _ in picked):
            picked.append((f, a))
        if len(picked) >= top_k:
            break
    if not picked:
        return []
    max_a = picked[0][1] + 1e-12
    return [(f, a / max_a) for f, a in picked]


def plomp_levelt_roughness(wav_a: np.ndarray, wav_b: np.ndarray, sr: int = SR) -> float:
    """
    Cross-voice Plomp & Levelt (1965) / Sethares (1993) critical-band dissonance roughness in [0, 1].
    Peaks sharply when partial pairs fall at ~0.25 of a critical bandwidth (beating nogood).
    """
    pa = _top_spectral_peaks(wav_a, sr=sr, top_k=7)
    pb = _top_spectral_peaks(wav_b, sr=sr, top_k=7)
    if not pa or not pb:
        return 0.0

    rough = 0.0
    for fa, aa in pa:
        for fb, ab in pb:
            fmin = min(fa, fb)
            df = abs(fa - fb)
            # Sethares (1993) parameterization of Plomp-Levelt (1965) curve
            s = 0.24 / (0.021 * fmin + 19.0)
            x = s * df
            d_pair = math.exp(-3.5 * x) - math.exp(-5.75 * x) if df > 1.0 else 0.0
            rough += min(aa, ab) * max(0.0, d_pair)
    # Normalize by single-voice partial energy (not k^2 non-beating pairs!)
    denom = max(min(sum(a for _, a in pa), sum(b for _, b in pb)), 1e-9)
    return float(np.clip((rough / denom) * 2.2, 0.0, 1.0))


def evaluate_foveal_fusion(
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    sr: int = SR,
    goal: str = "fuse",
) -> Dict[str, Any]:
    """
    Score two waveforms under the Low-Rank Perceptual Fovea + Critical-Band Nogood Gauge.

    Parameters
    ----------
    goal : "fuse" (want high foveal lock + low roughness, e.g. instrument morphing)
           or "separate" (want distinct foveas + low roughness, e.g. two audiobook speakers!)
    """
    sig_a = extract_foveal_signature(wav_a, sr=sr)
    sig_b = extract_foveal_signature(wav_b, sr=sr)

    # Psychoacoustic log2-octave coordinates (pitch fpeak + timbral brightness centroid/Q3 + BW/dipfold)
    def oct_diff(fa: float, fb: float) -> float:
        return abs(math.log2(max(fa, 20.0) / max(fb, 20.0)))

    d_peak = oct_diff(sig_a["fpeak_hz"], sig_b["fpeak_hz"]) / 0.55
    d_q3 = oct_diff(sig_a["thirdq_hz"], sig_b["thirdq_hz"]) / 1.10
    d_cent = oct_diff(sig_a["centroid_hz"], sig_b["centroid_hz"]) / 0.85
    d_bw = abs(math.log1p(sig_a["stdev_bw_hz"]) - math.log1p(sig_b["stdev_bw_hz"])) / 1.15
    d_dip = abs(math.log(max(sig_a["attack_sustain_ratio"], 0.05)) - math.log(max(sig_b["attack_sustain_ratio"], 0.05))) / 1.50

    foveal_dist = float(math.sqrt(0.42 * d_peak**2 + 0.22 * d_cent**2 + 0.16 * d_q3**2 + 0.12 * d_bw**2 + 0.08 * d_dip**2))
    foveal_lock = float(math.exp(-0.85 * foveal_dist * foveal_dist))
    roughness = plomp_levelt_roughness(wav_a, wav_b, sr=sr)

    if goal == "separate":
        # Two audiobook characters should occupy DISTINCT foveas with LOW beating roughness!
        separation_clarity = float((1.0 - foveal_lock) * (1.0 - 0.85 * roughness))
        verdict = (
            "CLEAR_CHARACTER_SEPARATION"
            if (separation_clarity >= 0.40 and roughness < 0.25)
            else ("DISSONANT_MASKING_CLASH" if roughness >= 0.25 else "VOICE_FOVEA_OVERLAP_RISK")
        )
        recommended_alpha = 0.0
    else:
        coherence = float(foveal_lock * (1.0 - 0.85 * roughness))
        separation_clarity = float(1.0 - foveal_lock)
        if roughness >= 0.22:
            verdict = "DISSONANT_NOGOOD_CLASH"
            recommended_alpha = 0.20  # suggests percussion-wrap hinge instead of direct blend!
        elif foveal_lock >= 0.55:
            verdict = "CONSTRUCTIVE_FOVEAL_METAMER"
            recommended_alpha = 0.50
        else:
            verdict = "ORTHOGONAL_HARMONY"
            recommended_alpha = 0.35

    coherence = float(foveal_lock * (1.0 - 0.85 * roughness))
    return {
        "goal": goal,
        "verdict": verdict,
        "foveal_lock_score": round(foveal_lock, 4),
        "foveal_distance": round(foveal_dist, 4),
        "critical_band_roughness_nogood": round(roughness, 4),
        "fusion_coherence_score": round(coherence, 4),
        "character_separation_clarity": round(separation_clarity, 4),
        "recommended_dicke_alpha": round(recommended_alpha, 2),
        "recommend_percussion_wrap": bool(roughness >= 0.22),
        "signature_a": sig_a,
        "signature_b": sig_b,
    }


def fuse_with_foveal_gauge(
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    fusion_alpha: float = 0.5,
    sr: int = SR,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Fuse two audio signals with exact Toggle-OFF = 0.0 at fusion_alpha == 0.0,
    returning the fused waveform plus live Foveal Collision Gauge telemetry.
    """
    a = np.asarray(wav_a, dtype=np.float32).reshape(-1)
    b = np.asarray(wav_b, dtype=np.float32).reshape(-1)
    n = min(len(a), len(b))
    a_c, b_c = a[:n], b[:n]
    alpha = float(np.clip(fusion_alpha, 0.0, 1.0))

    gauge = evaluate_foveal_fusion(a_c, b_c, sr=sr, goal="fuse")
    gauge["fusion_alpha"] = alpha
    if alpha == 0.0:
        gauge["toggle_off"] = 0.0
        return a_c.copy(), gauge

    # Equal-power sinusoidal cross-chart blend preserving RMS loudness
    out = (math.cos(0.5 * math.pi * alpha) * a_c + math.sin(0.5 * math.pi * alpha) * b_c).astype(np.float32)
    gauge["fused_signature"] = extract_foveal_signature(out, sr=sr)
    return out, gauge


def gauge_instrument_pair(
    fam_a: str,
    inst_a: str,
    freq_a: float,
    fam_b: str,
    inst_b: str,
    freq_b: float,
    dur_s: float = 1.2,
    fusion_alpha: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convenience wrapper synthesizing two Sound Deck voices and running the Foveal Collision Gauge."""
    wa = synth_note_on_manifold(NoteEvent(fam_a, inst_a, freq_a, 0.0, dur_s, 0.85), diphthong_bolt=1.0)
    wb = synth_note_on_manifold(NoteEvent(fam_b, inst_b, freq_b, 0.0, dur_s, 0.85), diphthong_bolt=1.0)
    fused, meta = fuse_with_foveal_gauge(wa, wb, fusion_alpha=fusion_alpha, sr=SR)
    meta["pair"] = f"{inst_a}({freq_a:.1f}Hz) x {inst_b}({freq_b:.1f}Hz)"
    return fused, meta
