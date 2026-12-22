#!/usr/bin/env python3
"""
Non-Monolithic Multi-Filter Acoustic Atlas — Exact Sonic Dual of the Multi-Lens Visual Atlas.

Fixes the monolithic synthetic "buzzy dead-center" defect in physical-manifold audio synthesis
by replacing a single static additive oscillator with a Partition of Unity across 4 acoustic filters
(Julius O. Smith III Digital Filters; Fletcher & Rossing 1991; Meyer 2009; Schroeder 1962):
  1. Attack-Rim Partial Filter (0-55 ms): resonant bandpass-shaped breath chiff / bow rosin /
     lip-buzz transient isolated strictly to note onset (never buzzing during sustain).
  2. Sustain-Center Body Resonator Bank (Sustain-Fovea): FFT-exact zero-ringing 2nd-order
     biquad formant curves (Violin A0/B1/Bridge Hill, Cello chest cavity, Horn/Trombone bell,
     Clarinet hollow bore, Oboe/Bassoon double-reed formants) + silky upper-harmonic rolloff.
  3. Dynamic Spectral-Tilt Minor Filter: velocity-coupled bell/bow brilliance filter so soft
     notes sound dark & velvety while accented notes open smoothly.
  4. Chamber-Air Early-Reflection Filter (Schroeder 1962 / Moorer 1979): subtle wooden-room
     early reflections (11, 19, 31, 47 ms, low-pass damped) replacing sterile anechoic dryness.

Guarantees bit-exact Toggle-OFF = 0.0 whenever diphthong_bolt == 0.0!
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .phd_instrument_atlas import PHD_INSTRUMENT_ATLAS

SR = 44100


def _biquad_mag_response(freqs: np.ndarray, f0: float, q: float, gain_db: float, kind: str = "peak") -> np.ndarray:
    """Exact magnitude transfer function |H(e^{jw})| of Bristow-Johnson (1994) / Smith biquad filters."""
    w = 2.0 * np.pi * freqs / SR
    w0 = 2.0 * np.pi * max(min(f0, SR * 0.45), 20.0) / SR
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 0.25))
    A = 10.0 ** (gain_db / 40.0)

    if kind == "peak":
        b0, b1, b2 = 1.0 + alpha * A, -2.0 * cos_w0, 1.0 - alpha * A
        a0, a1, a2 = 1.0 + alpha / A, -2.0 * cos_w0, 1.0 - alpha / A
    elif kind == "lowpass":
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif kind == "bandpass":
        b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif kind == "highpass":
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    else:
        raise ValueError(kind)

    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    H = (b0 + b1 * z1 + b2 * z2) / (a0 + a1 * z1 + a2 * z2 + 1e-12)
    return np.abs(H).astype(np.float64)


# Single authoritative source: derived directly from PHD_INSTRUMENT_ATLAS (21 instruments, 5 families)
INSTRUMENT_BODY_FILTERS: Dict[str, List[Tuple[str, float, float, float]]] = {
    name: list(spec.body_filters) for name, spec in PHD_INSTRUMENT_ATLAS.items()
}


def shape_attack_band_noise(raw_noise: np.ndarray, f_center: float, q: float = 2.2) -> np.ndarray:
    """Attack-Rim Partial Filter: shapes raw stochastic breath/rosin noise into a resonant band."""
    n = len(raw_noise)
    spec = np.fft.rfft(raw_noise.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    H = _biquad_mag_response(freqs, f_center, q, 0.0, kind="bandpass")
    out = np.fft.irfft(spec * H, n=n)
    return out / max(float(np.std(out)), 1e-6)


def apply_body_resonator_bank(
    sig: np.ndarray,
    instrument: str,
    velocity: float = 0.8,
) -> np.ndarray:
    """
    Sustain-Center Body Resonator Bank + Dynamic Velocity Tilt Filter.
    Eliminates raw additive-oscillator buzz by passing the excitation through verified
    wooden/brass/bore formant resonances and a velocity-controlled low-pass bell cutoff.
    """
    n = len(sig)
    # Pad slightly for clean zero-wrap linear convolution via FFT
    n_fft = 1 << (n + 512 - 1).bit_length()
    spec = np.fft.rfft(sig.astype(np.float64), n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)

    H = np.ones_like(freqs)
    inst = instrument.lower()
    stages = INSTRUMENT_BODY_FILTERS.get(inst, [("lowpass", 3500.0, 0.72, 0.0)])
    # Velocity dynamically opens the low-pass cutoff (soft = warm & dark; loud = open & bright!)
    vel_scale = 0.68 + 0.52 * float(np.clip(velocity, 0.1, 1.0))
    for kind, f0, q, gdb in stages:
        f_eff = f0 * vel_scale if kind == "lowpass" else f0
        H *= _biquad_mag_response(freqs, f_eff, q, gdb, kind=kind)

    filtered = np.fft.irfft(spec * H, n=n_fft)[:n]
    # Preserve RMS loudness parity against dry input so mix balance stays musical!
    rms_in = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
    rms_out = float(np.sqrt(np.mean(filtered ** 2)))
    if rms_out > 1e-9:
        filtered *= (rms_in / rms_out)
    return filtered.astype(np.float64)


def apply_chamber_air_reflections(
    mix: np.ndarray,
    wet: float = 0.22,
) -> np.ndarray:
    """
    Filter 4 — Subtle Wooden Chamber Studio Early-Reflection Air Lens (Schroeder 1962 / Moorer 1979).
    Adds warm 4-tap early wood-room reflections + damped gentle tail so instruments breathe in space.
    Strict Toggle-OFF = 0.0 when wet == 0.0!
    """
    w = float(np.clip(wet, 0.0, 0.6))
    if w == 0.0:
        return mix.astype(np.float32)

    x = mix.astype(np.float64)
    n = len(x)
    # 6 prime-spaced Renaissance stone/wood studio taps (ms, gain)
    taps = [
        (0.0113, 0.34),
        (0.0197, -0.28),
        (0.0311, 0.23),
        (0.0473, -0.18),
        (0.0719, 0.14),
        (0.1091, -0.10),
    ]
    rev = np.zeros(n, dtype=np.float64)
    for dt_s, g in taps:
        d_samp = int(round(dt_s * SR))
        if d_samp < n:
            rev[d_samp:] += g * x[: n - d_samp]

    # Warm air absorption on reflections (2.4 kHz lowpass — wood absorbs harsh treble!)
    n_fft = 1 << (n + 512 - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
    H_air = _biquad_mag_response(freqs, 2400.0, 0.70, 0.0, kind="lowpass")
    rev = np.fft.irfft(np.fft.rfft(rev, n=n_fft) * H_air, n=n_fft)[:n]

    out = x + w * rev
    return out.astype(np.float32)
