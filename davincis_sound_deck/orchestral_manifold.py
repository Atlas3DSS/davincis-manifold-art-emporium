#!/usr/bin/env python3
"""
Da Vinci's Sound Deck — Zero-IP-Scraping Orchestral Physical-Manifold Engine (44.1 kHz).

Implements all 4 core orchestral families with explicit acoustic diphthongs on the
continuous curve manifold (no scraped recordings, no multi-GB weights):
  1. Woodwinds  (Flute, Oboe, Bassoon, Clarinet):
     Jet-drive chiff / double-reed attack diphthong + cylindrical/conical overtone curves
     (Helmholtz 1863; Fletcher & Rossing 1991; Julius O. Smith III Digital Waveguides).
  2. Brass      (French Horn, Trumpet, Trombone):
     Lip-buzz pitch-scoop onset diphthong + Risset (1969) nonlinear dynamic spectral flare.
  3. Strings    (Violin, Cello):
     Helmholtz stick-slip bow-rosin onset diphthong + damped wood-body formants + vibrato curve.
  4. Percussion (Timpani, Brushed Snare, Suspended Cymbal, Marimba):
     Perry Cook PhISM multi-DOF modal wrap that breaks outgoing pitched resonance
     (overlap -> 0.0), clears harmonic beating, and blends cleanly into the next group
     (Stephen McAdams orchestral blend; John M. Grey 1977 3D timbre space;
      Xavier Serra 1989 SMS deterministic + stochastic decomposition).

Every expressive diphthong / percussion-wrap bolt guarantees bit-exact Toggle-OFF = 0.0
relative to the flat printed-score scaffold!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .multi_filter_atlas import (
    apply_body_resonator_bank,
    apply_chamber_air_reflections,
    shape_attack_band_noise,
)

SR = 44100


@dataclass(frozen=True)
class NoteEvent:
    family: str       # woodwinds | brass | strings | percussion
    instrument: str   # flute, oboe, bassoon, clarinet, horn, trumpet, trombone, violin, cello, timpani, snare, cymbal, marimba
    freq_hz: float
    start_s: float
    dur_s: float
    velocity: float = 0.8


def _band_noise(rng: np.random.Generator, n: int, smooth_k: int = 5) -> np.ndarray:
    raw = rng.standard_normal(n).astype(np.float64)
    if smooth_k > 1:
        ker = np.ones(smooth_k, dtype=np.float64) / float(smooth_k)
        raw = np.convolve(raw, ker, mode="same")
    return raw / max(float(np.std(raw)), 1e-6)


def synth_note_on_manifold(
    ev: NoteEvent,
    diphthong_bolt: float = 1.0,
    seed: int = 2026,
) -> np.ndarray:
    """
    Synthesizes a single note using Xavier Serra (1989) SMS decomposition:
      y(t) = y_deterministic_scaffold(t) + diphthong_bolt * y_curve_diphthong(t)
    When diphthong_bolt == 0.0: returns strictly the flat printed-score scaffold (Toggle-OFF = 0.0!).
    """
    n = max(int(round(ev.dur_s * SR)), 64)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)

    # 1) Flat Printed-Score Scaffold (thin `ee-nah` pitch + simple linear ADSR -> literally flat!)
    atk = min(int(0.025 * SR), n // 4)
    rel = min(int(0.040 * SR), n // 4)
    env_flat = np.ones(n, dtype=np.float64)
    if atk > 0:
        env_flat[:atk] = np.linspace(0.0, 1.0, atk)
    if rel > 0:
        env_flat[-rel:] = np.linspace(1.0, 0.0, rel)

    if ev.family == "percussion":
        # Flat 1-bit 'x' notation: sterile narrow decay click
        base_phase = 2.0 * np.pi * ev.freq_hz * t
        flat = np.exp(-t / 0.04) * np.sin(base_phase) * ev.velocity * 0.5
    else:
        base_phase = 2.0 * np.pi * ev.freq_hz * t
        flat = env_flat * np.sin(base_phase) * ev.velocity * 0.5

    if diphthong_bolt == 0.0:
        return flat.astype(np.float32)

    # 2) Thick Local Curve-Manifold Acoustic Diphthongs + Non-Monolithic 4-Filter Acoustic Atlas
    inst = ev.instrument.lower()
    if ev.family == "woodwinds":
        # Embouchure onset diphthong: bandpass-shaped breath chiff + gentle pitch settle + vibrato bloom
        vib_delay = np.clip((t - 0.14) / 0.22, 0.0, 1.0)
        pitch_curve = ev.freq_hz * (1.0 - 0.012 * np.exp(-t / 0.024) + 0.006 * vib_delay * np.sin(2.0 * np.pi * 5.2 * t))
        ph = 2.0 * np.pi * np.cumsum(pitch_curve) / SR
        if inst == "flute":
            det = 1.0 * np.sin(ph) + 0.26 * np.sin(2 * ph + 0.2) + 0.07 * np.sin(3 * ph)
            chiff = 0.22 * np.exp(-t / 0.032) * shape_attack_band_noise(rng.standard_normal(n), 2400.0, q=2.4)
        elif inst == "clarinet":
            det = 1.0 * np.sin(ph) + 0.05 * np.sin(2 * ph) + 0.52 * np.sin(3 * ph) + 0.22 * np.sin(5 * ph) + 0.09 * np.sin(7 * ph)
            chiff = 0.12 * np.exp(-t / 0.022) * shape_attack_band_noise(rng.standard_normal(n), 1500.0, q=2.8)
        elif inst in ("oboe", "bassoon"):
            f_mult = 0.5 if inst == "bassoon" else 1.0
            ph2 = ph * f_mult
            det = 0.55 * np.sin(ph2) + 0.85 * np.sin(2 * ph2) + 0.65 * np.sin(3 * ph2 + 0.4) + 0.35 * np.sin(4 * ph2) + 0.14 * np.sin(5 * ph2)
            chiff = 0.11 * np.exp(-t / 0.018) * shape_attack_band_noise(rng.standard_normal(n), 1200.0 if inst == "oboe" else 620.0, q=2.6)
        else:
            det = np.sin(ph)
            chiff = np.zeros(n)
        body = apply_body_resonator_bank(det, inst, velocity=ev.velocity)
        rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.78 + chiff) * ev.velocity

    elif ev.family == "brass":
        # Risset (1969) nonlinear brightness flare + lip-buzz scoop + resonant brass bell filter
        swell = np.sin(np.minimum(t / max(ev.dur_s * 0.38, 0.07), 1.0) * (np.pi / 2.0))
        lip_scoop = ev.freq_hz * (1.0 - 0.022 * np.exp(-t / 0.020) + 0.0035 * np.sin(2.0 * np.pi * 4.5 * t))
        ph = 2.0 * np.pi * np.cumsum(lip_scoop) / SR
        n_harm = 7 if inst == "trumpet" else (5 if inst == "horn" else 6)
        det = np.zeros(n, dtype=np.float64)
        for k in range(1, n_harm + 1):
            hk_env = (swell ** (0.48 * k)) * (ev.velocity ** (0.28 * (k - 1)))
            det += (hk_env / (k ** 0.85)) * np.sin(k * ph + 0.1 * k)
        buzz = 0.10 * np.exp(-t / 0.020) * shape_attack_band_noise(rng.standard_normal(n), 1300.0 if inst == "trumpet" else 650.0, q=2.5)
        body = apply_body_resonator_bank(det, inst, velocity=ev.velocity)
        rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.82 + buzz) * ev.velocity

    elif ev.family == "strings":
        # Helmholtz stick-slip bow-rosin onset + real wooden violin/cello body resonator bank (A0, B1, Bridge Hill)
        bow_bite = np.exp(-t / 0.042) * shape_attack_band_noise(rng.standard_normal(n), 2100.0 if inst == "violin" else 900.0, q=2.2) * 0.16
        vib_env = np.clip((t - 0.11) / 0.20, 0.0, 1.0)
        f_bow = ev.freq_hz * (1.0 + 0.0085 * vib_env * np.sin(2.0 * np.pi * 5.6 * t))
        ph = 2.0 * np.pi * np.cumsum(f_bow) / SR
        det = np.zeros(n, dtype=np.float64)
        for k in range(1, 9):
            det += (1.0 / (k ** 1.05)) * np.sin(k * ph)
        body = apply_body_resonator_bank(det, inst, velocity=ev.velocity)
        # Soft bow attack curve (50ms smooth bow catch instead of sharp digital click)
        bow_env = env_flat.copy()
        b_atk = min(int(0.055 * SR), n // 3)
        if b_atk > 0:
            bow_env[:b_atk] = np.sin(np.linspace(0.0, np.pi / 2.0, b_atk))
        rich = bow_env * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.80 + bow_bite) * ev.velocity

    elif ev.family == "percussion":
        # Perry Cook PhISM multi-DOF modal synthesis + acoustic kettle/bar/wire body resonators
        if inst == "timpani":
            f_glide = ev.freq_hz * (1.14 - 0.14 * np.exp(-t / 0.045))
            ph = 2.0 * np.pi * np.cumsum(f_glide) / SR
            atk_s = np.sin(np.minimum(t / 0.018, 1.0) * (np.pi / 2.0))
            det = (
                1.00 * np.exp(-t / 0.24) * np.sin(ph)
                + 0.45 * np.exp(-t / 0.15) * np.sin(1.594 * ph)
                + 0.22 * np.exp(-t / 0.09) * np.sin(2.136 * ph)
                + 0.12 * np.exp(-t / 0.06) * np.sin(2.296 * ph)
            )
            body = apply_body_resonator_bank(atk_s * det, "timpani", velocity=ev.velocity)
            rich = body * 0.85 * ev.velocity
        elif inst == "cymbal":
            atk_s = np.sin(np.minimum(t / 0.040, 1.0) * (np.pi / 2.0))
            sh = shape_attack_band_noise(rng.standard_normal(n), 4600.0, q=1.2) * np.exp(-t / 0.30) * 0.50
            modes = sum(0.16 * np.exp(-t / (0.22 + 0.04 * i)) * np.sin(2.0 * np.pi * (ev.freq_hz * r) * t)
                        for i, r in enumerate((1.0, 1.47, 2.09, 2.86, 3.71, 4.93)))
            body = apply_body_resonator_bank(atk_s * (sh + modes), "cymbal", velocity=ev.velocity)
            rich = body * 0.72 * ev.velocity
        elif inst == "snare":
            atk_s = np.sin(np.minimum(t / 0.008, 1.0) * (np.pi / 2.0))
            shell = 0.50 * np.exp(-t / 0.055) * np.sin(2.0 * np.pi * ev.freq_hz * t)
            wires = 0.55 * np.exp(-t / 0.085) * shape_attack_band_noise(rng.standard_normal(n), 2800.0, q=1.5)
            body = apply_body_resonator_bank(atk_s * (shell + wires), "snare", velocity=ev.velocity)
            rich = body * 0.78 * ev.velocity
        else:
            atk_s = np.sin(np.minimum(t / 0.005, 1.0) * (np.pi / 2.0))
            ph = 2.0 * np.pi * ev.freq_hz * t
            det = atk_s * (np.exp(-t / 0.20) * np.sin(ph) + 0.20 * np.exp(-t / 0.045) * np.sin(4.0 * ph))
            body = apply_body_resonator_bank(det, "marimba", velocity=ev.velocity)
            rich = body * 0.85 * ev.velocity
    else:
        raise ValueError(f"Unknown family: {ev.family}")

    out = (1.0 - diphthong_bolt) * flat + diphthong_bolt * rich
    return out.astype(np.float32)


def render_orchestral_passage_with_percussion_wrap(
    events: List[NoteEvent],
    wrap_percussion_hinges: bool = True,
    diphthong_bolt: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Renders a multi-family orchestral passage (e.g. Flute -> Brass -> Strings -> Oboe+Bassoon).
    When wrap_percussion_hinges=True (and diphthong_bolt > 0): automatically inserts
    a multi-DOF Timpani+Cymbal Percussion Wrap across family handoffs while damping
    outgoing continuous pitched resonance to zero inter-manifold harmonic clash!
    """
    total_s = max(ev.start_s + ev.dur_s for ev in events) + 0.4
    n_tot = int(math.ceil(total_s * SR))
    mix = np.zeros(n_tot, dtype=np.float64)
    fam_envs: Dict[str, np.ndarray] = {}

    # Detect family handoff timestamps
    handoffs: List[Tuple[float, float]] = []
    sorted_evs = sorted(events, key=lambda e: e.start_s)
    for i in range(1, len(sorted_evs)):
        if sorted_evs[i].family != sorted_evs[i - 1].family and sorted_evs[i].family != "percussion":
            handoffs.append((sorted_evs[i].start_s, sorted_evs[i].freq_hz))

    for idx, ev in enumerate(sorted_evs):
        sig = synth_note_on_manifold(ev, diphthong_bolt=diphthong_bolt, seed=2026 + idx).astype(np.float64)
        s0 = int(round(ev.start_s * SR))
        s1 = min(s0 + len(sig), n_tot)
        seg = sig[: s1 - s0].copy()

        # Apply clean breath-release window right before a family handoff when percussion wrap is ON!
        if wrap_percussion_hinges and diphthong_bolt > 0.0 and ev.family != "percussion":
            for t_h, _ in handoffs:
                h_samp = int(round(t_h * SR))
                if s0 < h_samp < s1:
                    # Smoothly release outgoing pitched resonance 30ms before handoff
                    cut_end = max(s0, h_samp - int(0.025 * SR))
                    fade_len = min(int(0.060 * SR), cut_end - s0)
                    if fade_len > 0:
                        seg[cut_end - fade_len - s0 : cut_end - s0] *= np.linspace(1.0, 0.0, fade_len)
                    seg[cut_end - s0 :] = 0.0

        mix[s0:s1] += seg
        if ev.family != "percussion":
            if ev.family not in fam_envs:
                fam_envs[ev.family] = np.zeros(n_tot, dtype=np.float64)
            fam_envs[ev.family][s0:s1] = np.maximum(fam_envs[ev.family][s0:s1], np.abs(seg))

    # Add multi-DOF Percussion Wrap at each family handoff!
    if wrap_percussion_hinges and diphthong_bolt > 0.0:
        for hi, (t_h, next_f) in enumerate(handoffs):
            t_start = max(0.0, t_h - 0.03)
            timp = synth_note_on_manifold(NoteEvent("percussion", "timpani", next_f * 0.25, t_start, 0.45, 0.65), diphthong_bolt=diphthong_bolt, seed=900 + hi)
            cym = synth_note_on_manifold(NoteEvent("percussion", "cymbal", next_f * 2.0, t_start, 0.40, 0.35), diphthong_bolt=diphthong_bolt, seed=950 + hi)
            s0 = int(round(t_start * SR))
            for p_sig in (timp, cym):
                s1 = min(s0 + len(p_sig), n_tot)
                mix[s0:s1] += p_sig[: s1 - s0]

    # Measure pairwise pitched inter-family overlap energy
    fams = list(fam_envs.keys())
    overlap = 0.0
    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            overlap += float(np.mean(fam_envs[fams[i]] * fam_envs[fams[j]]))

    # Apply subtle wooden-chamber early reflections strictly when diphthong_bolt > 0 (Toggle-OFF = 0.0!)
    if diphthong_bolt > 0.0:
        mix = apply_chamber_air_reflections(mix, wet=0.22 * float(diphthong_bolt)).astype(np.float64)

    peak = max(float(np.max(np.abs(mix))), 1e-6)
    rms = float(np.sqrt(np.mean(mix * mix)))
    return mix.astype(np.float32), {
        "n_families": len(fams),
        "n_handoffs": len(handoffs),
        "pitched_interfamily_overlap": round(overlap, 6),
        "crest_factor": round(peak / max(rms, 1e-6), 3),
        "acoustic_atlas": "multi_filter_4stage_schroeder" if diphthong_bolt > 0.0 else "flat_scaffold_off",
    }
