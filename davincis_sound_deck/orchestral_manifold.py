#!/usr/bin/env python3
"""
Da Vinci's Sound Deck — Zero-IP-Scraping 21-Instrument, 5-Family PhD Physical-Manifold Engine (44.1 kHz).

Every instrument's dense local acoustic chart is grounded in published musical acoustics PhDs
(see `phd_instrument_atlas.py` for full per-instrument lineage & formant tables):
  1. Bowed Strings (violin, viola, cello, double_bass):
     Helmholtz (1863) 26-harmonic stick-slip sawtooth + bow-point comb (beta~1/9) + wood-box k=1
     radiation roll-in + McIntyre/Schumacher/Woodhouse (1983) bow-hair micro-friction jitter &
     continuous rosin silk + Jansson (1997) / Mathews-Kohut (1973) sharp wood peaks & mid-box dip.
  2. Woodwinds (flute, clarinet, oboe, bassoon, saxophone):
     - Flute: Fabre & Hirschberg (2000) edge-tone octave overblow chiff + continuous airy jet turbulence.
     - Clarinet: Benade (1976) / Wolfe & Smith (UNSW) 1.5 kHz tone-hole cutoff (odd harmonics below 1.5 kHz,
       even harmonics smoothly admitted above 1.5 kHz).
     - Oboe & Bassoon: Meyer (2009) weakened fundamental + twin conical double-reed formants + reed crow.
     - Saxophone: Benade / Scavone wide conical single-reed bore (full even+odd harmonics + reed air).
  3. Brass (horn, trumpet, trombone, tuba):
     Risset (1969) velocity-coupled harmonic onset delay + Gilbert & Campbell nonlinear shock-wave
     cuivre flare at fortissimo + Meyer (2009) directional bell cutoff.
  4. Plucked & Struck Strings (piano, harp, guitar, harpsichord):
     - Piano: Fletcher (1964) string stiffness inharmonicity B*k^2 + Weinreich (1977) coupled unison
       two-stage decay (fast prompt + slow aftersound) + Askenfelt/Jansson felt hammer brightness.
     - Harp: Le Carrou & Gautier (CNRS) soft beta=0.28 pluck comb + A0/T1 soundbox coupling.
     - Guitar: Richardson (Cardiff) nylon beta=0.18 pluck + nail transient + coupled A0/T(1,1) wood body.
     - Harpsichord: Fletcher (1977) / Valimaki bridge-close beta=0.11 quill pluck + bright wire upper harmonics.
  5. Percussion (timpani, marimba, vibraphone, tubular_bells, snare, cymbal):
     Rayleigh (1877) circular membrane + Rossing (1976-2000) arch-cut 1:4:10 bars, butterfly-valve
     vibraphone tremolo, virtual chime strike-tone + Cook (1997) PhISM + Touze/Chaigne bronze shimmer.

Every expressive diphthong / percussion-wrap bolt guarantees bit-exact Toggle-OFF = 0.0
relative to the flat printed-score scaffold!
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .multi_filter_atlas import (
    apply_body_resonator_bank,
    apply_chamber_air_reflections,
    apply_nonlinear_acoustic_warmth,
    organic_human_pitch,
    pink_lowfreq_drift,
    shape_attack_band_noise,
)

SR = 44100


@dataclass(frozen=True)
class NoteEvent:
    family: str       # woodwinds | brass | strings | plucked_struck | percussion
    instrument: str   # any of the 21 instruments in PHD_INSTRUMENT_ATLAS
    freq_hz: float
    start_s: float
    dur_s: float
    velocity: float = 0.8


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

    # 1) Flat Printed-Score Scaffold (thin `ee-nah` pitch + linear ADSR -> Toggle-OFF = 0.0!)
    atk = min(int(0.025 * SR), n // 4)
    rel = min(int(0.040 * SR), n // 4)
    env_flat = np.ones(n, dtype=np.float64)
    if atk > 0:
        env_flat[:atk] = np.linspace(0.0, 1.0, atk)
    if rel > 0:
        env_flat[-rel:] = np.linspace(1.0, 0.0, rel)

    base_phase = 2.0 * np.pi * ev.freq_hz * t
    if ev.family == "percussion":
        flat = np.exp(-t / 0.04) * np.sin(base_phase) * ev.velocity * 0.5
    elif ev.family == "plucked_struck":
        flat = np.exp(-t / 0.25) * np.sin(base_phase) * ev.velocity * 0.5
    else:
        flat = env_flat * np.sin(base_phase) * ev.velocity * 0.5

    if diphthong_bolt == 0.0:
        return flat.astype(np.float32)

    # 2) Thick PhD-Grounded Local Acoustic Charts across all 5 Families (21 Instruments)
    inst = ev.instrument.lower()

    if ev.family == "woodwinds":
        # Organic breathing pressure arch (kills flat organ-like sustain!)
        breath_drift = 1.0 + 0.065 * pink_lowfreq_drift(n, rng, f_cut_hz=2.0)
        breath_arch = (0.78 + 0.22 * np.sin(np.pi * np.clip(t / max(ev.dur_s, 0.06), 0.0, 1.0))) * breath_drift
        if inst == "flute":
            # Fabre & Hirschberg (2000): edge-tone octave overblow chiff + organic 1/f human pitch +
            # breath-coupled airy jet turbulence (1.8-6 kHz) + gentle wandering embouchure vibrato
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=5.3, vib_depth=0.0072, vib_delay_s=0.12,
                drift_cents=5.0, jitter_cents=1.4, scoop_frac=-0.012, scoop_tau=0.022,
            )
            overblow = 0.68 * np.exp(-t / 0.028) * np.sin(2.0 * ph + 0.35)
            # Subtle harmonic phase spread + velocity-coupled upper partials
            det = (
                1.00 * np.sin(ph)
                + (0.30 + 0.16 * ev.velocity) * np.sin(2.0 * ph + 0.22)
                + (0.10 + 0.06 * ev.velocity) * np.sin(3.0 * ph - 0.15)
                + 0.04 * np.sin(4.0 * ph + 0.4)
                + overblow
            )
            jet_hi = shape_attack_band_noise(rng.standard_normal(n), 3150.0, q=1.2)
            jet_warm = shape_attack_band_noise(rng.standard_normal(n), 1150.0, q=1.6)
            chiff = ((0.32 * np.exp(-t / 0.032) + 0.070) * jet_hi + 0.035 * jet_warm) * breath_arch
        elif inst == "clarinet":
            # Benade (1976) / Wolfe & Smith (UNSW): odd harmonics strictly dominate BELOW 1,500 Hz
            # tone-hole cutoff f_c, even harmonics enter smoothly ABOVE 1,500 Hz + warm reed body!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=4.9, vib_depth=0.0042, vib_delay_s=0.16,
                drift_cents=4.5, jitter_cents=1.1, scoop_frac=-0.009, scoop_tau=0.018,
            )
            det = np.zeros(n, dtype=np.float64)
            f_cut = 1500.0
            max_k = min(15, max(6, int((SR * 0.40) / max(ev.freq_hz, 80.0))))
            for k in range(1, max_k + 1):
                fk = k * ev.freq_hz
                odd_w = 1.0 if (k % 2 == 1) else (0.04 + 0.60 / (1.0 + math.exp(-(fk - f_cut) / 260.0)))
                det += (odd_w / (k ** 0.88)) * np.sin(k * ph + 0.14 * k)
            reed_air = shape_attack_band_noise(rng.standard_normal(n), 1750.0, q=2.0)
            chiff = (0.16 * np.exp(-t / 0.022) + 0.032) * reed_air * breath_arch
        elif inst in ("oboe", "bassoon"):
            # Meyer (2009) / Almeida & Wolfe (UNSW): conical double-reed weakened k=1, twin formants, reed crow!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=(5.5 if inst == "oboe" else 4.7), vib_depth=0.0068,
                vib_delay_s=0.12, drift_cents=5.0, jitter_cents=1.3, scoop_frac=-0.010, scoop_tau=0.017,
            )
            max_k = min(16, max(7, int((SR * 0.40) / max(ev.freq_hz, 55.0))))
            det = np.zeros(n, dtype=np.float64)
            for k in range(1, max_k + 1):
                w_k = (0.48 if inst == "oboe" else 0.54) if k == 1 else (1.0 / (k ** 0.76))
                det += w_k * np.sin(k * ph + 0.25 * k)
            chiff = (0.17 * np.exp(-t / 0.019) + 0.028) * shape_attack_band_noise(
                rng.standard_normal(n), 1400.0 if inst == "oboe" else 680.0, q=2.2
            ) * breath_arch
        elif inst == "saxophone":
            # Benade (1976) / Scavone (McGill): wide conical single-reed bore + expressive scoop + warm reed air!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=5.1, vib_depth=0.0092, vib_delay_s=0.11,
                drift_cents=6.5, jitter_cents=1.5, scoop_frac=-0.020, scoop_tau=0.030,
            )
            max_k = min(17, max(8, int((SR * 0.40) / max(ev.freq_hz, 80.0))))
            det = np.zeros(n, dtype=np.float64)
            for k in range(1, max_k + 1):
                det += (1.0 / (k ** 0.85)) * np.sin(k * ph + 0.18 * k)
            chiff = (0.18 * np.exp(-t / 0.028) + 0.048) * shape_attack_band_noise(
                rng.standard_normal(n), 1850.0, q=1.7
            ) * breath_arch
        else:
            det = np.sin(base_phase)
            chiff = np.zeros(n)
        warm_det = apply_nonlinear_acoustic_warmth(det * breath_arch, "woodwinds", inst, velocity=ev.velocity)
        body = apply_body_resonator_bank(warm_det / max(float(np.std(warm_det)), 1e-6) * 0.44 + chiff, inst, velocity=ev.velocity)
        rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.82) * ev.velocity

    elif ev.family == "brass":
        # Risset (1969) velocity-coupled harmonic onset delay + Gilbert & Campbell nonlinear shock-wave cuivre flare
        # + organic human lip pitch drift & breath-coupled bell air!
        swell_t = {"trumpet": 0.22, "horn": 0.38, "trombone": 0.32, "tuba": 0.44}.get(inst, 0.35)
        swell = np.sin(np.minimum(t / max(ev.dur_s * swell_t, 0.055), 1.0) * (np.pi / 2.0))
        breath_arch = (0.76 + 0.24 * np.sin(np.pi * np.clip(t / max(ev.dur_s, 0.06), 0.0, 1.0))) * (
            1.0 + 0.055 * pink_lowfreq_drift(n, rng, f_cut_hz=1.8)
        )
        scoop = {"trumpet": 0.018, "horn": 0.022, "trombone": 0.024, "tuba": 0.026}.get(inst, 0.020)
        _, ph = organic_human_pitch(
            t, ev.freq_hz, rng, vib_rate=(4.8 if inst == "trumpet" else 4.2), vib_depth=0.0042,
            vib_delay_s=0.18, drift_cents=5.2, jitter_cents=1.2, scoop_frac=-scoop, scoop_tau=0.024,
        )
        n_harm = {"trumpet": 13, "trombone": 11, "horn": 6, "tuba": 6}.get(inst, 7)
        cuivre = {"trumpet": 1.0, "trombone": 0.85, "horn": 0.38, "tuba": 0.30}.get(inst, 0.6)
        det = np.zeros(n, dtype=np.float64)
        for k in range(1, n_harm + 1):
            hk_env = (swell ** (0.45 * k)) * (ev.velocity ** (0.28 * (k - 1) * (1.3 - 0.5 * cuivre)))
            roll = 0.72 if cuivre > 0.7 else 1.06
            det += (hk_env / (k ** roll)) * np.sin(k * ph + 0.14 * k)
        # Apply nonlinear shock-wave brass warmth BEFORE bell filter (keeps horn dark & rich, trumpet bright!)
        warm_det = apply_nonlinear_acoustic_warmth(det * breath_arch, "brass", inst, velocity=ev.velocity)
        buzz_f = {"trumpet": 1450.0, "trombone": 820.0, "horn": 540.0, "tuba": 280.0}.get(inst, 800.0)
        lip_air = shape_attack_band_noise(rng.standard_normal(n), buzz_f, q=2.2)
        buzz = (0.14 * np.exp(-t / 0.022) + 0.018 * swell) * lip_air * breath_arch
        body = apply_body_resonator_bank(warm_det / max(float(np.std(warm_det)), 1e-6) * 0.44 + buzz, inst, velocity=ev.velocity)
        rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.84) * ev.velocity

    elif ev.family == "strings":
        # Helmholtz (1863) / Mathews-Kohut (1973) / McIntyre-Schumacher-Woodhouse (1983) / Weinreich (1977) / Jansson (1997):
        # 26-harmonic Helmholtz sawtooth + dual-polarization coupled string plane (0.45 Hz natural acoustic beating!) +
        # organic 1/f human vibrato/intonation + spruce soundboard bow-catch thump + bow-coupled horsehair rosin silk!
        cfg = {
            "violin":      (5.9, 0.0112, 1.0 / 9.2, 0.58, 3900.0, 1950.0, 0.082, 0.022, 278.0),
            "viola":       (5.5, 0.0100, 1.0 / 8.8, 0.54, 3100.0, 1450.0, 0.075, 0.026, 230.0),
            "cello":       (5.1, 0.0090, 1.0 / 8.5, 0.50, 2350.0, 1050.0, 0.072, 0.032, 104.0),
            "double_bass": (4.3, 0.0068, 1.0 / 8.0, 0.46, 1450.0, 620.0,  0.078, 0.044, 64.0),
        }.get(inst, (5.7, 0.010, 1.0 / 9.0, 0.55, 3200.0, 1500.0, 0.072, 0.026, 250.0))
        vib_rate, vib_depth, beta, k1_rad, ros_hi_f, ros_mid_f, silk_lvl, atk_s, a0_hz = cfg

        _, ph = organic_human_pitch(
            t, ev.freq_hz, rng, vib_rate=vib_rate, vib_depth=vib_depth, vib_delay_s=0.10, vib_ramp_s=0.17,
            drift_cents=6.0, jitter_cents=1.5, scoop_frac=-0.0085, scoop_tau=0.018,
        )
        # Secondary orthogonal string polarization plane (subtle 0.48 Hz natural detune -> lush acoustic depth!)
        ph_perp = ph + 2.0 * np.pi * (0.48 * t) + 0.65

        max_k = min(26, max(10, int((SR * 0.43) / max(ev.freq_hz, 40.0))))
        det = np.zeros(n, dtype=np.float64)
        for k in range(1, max_k + 1):
            comb = abs(math.sin(k * math.pi * beta) / max(k * math.pi * beta, 1e-6))
            rad_eff = k1_rad if k == 1 else (0.94 if k == 2 else 1.0)
            amp_k = rad_eff * (0.30 + 0.70 * comb) / (k ** 0.70)
            sign_k = 1.0 if (k % 2 == 1) else -1.0
            # Blend primary horizontal bow polarization (78%) + orthogonal string plane (22%)
            det += (sign_k * amp_k) * (0.78 * np.sin(k * ph + 0.09 * k) + 0.22 * np.sin(k * ph_perp - 0.11 * k))

        bow_pressure = 1.0 + 0.08 * pink_lowfreq_drift(n, rng, f_cut_hz=2.2) + 0.055 * shape_attack_band_noise(
            rng.standard_normal(n), 22.0, q=0.9
        )
        det = apply_nonlinear_acoustic_warmth(det * bow_pressure, "strings", inst, velocity=ev.velocity)

        # Envelope-coupled SMS rosin silk + subtle hollow spruce A0 bow-catch knock at attack!
        rosin_hi = shape_attack_band_noise(rng.standard_normal(n), ros_hi_f, q=1.2)
        rosin_mid = shape_attack_band_noise(rng.standard_normal(n), ros_mid_f, q=1.5)
        wood_knock = 0.09 * np.exp(-t / 0.014) * shape_attack_band_noise(rng.standard_normal(n), a0_hz * 1.35, q=2.5)
        bow_catch = np.exp(-t / (atk_s * 1.2)) * (0.35 * rosin_hi + 0.17 * rosin_mid) + wood_knock
        bow_sustain_silk = silk_lvl * np.clip(bow_pressure, 0.65, 1.35) * rosin_hi

        excited = det / max(float(np.std(det)), 1e-6) * 0.44 + bow_catch + bow_sustain_silk
        body = apply_body_resonator_bank(excited, inst, velocity=ev.velocity)

        bow_env = np.ones(n, dtype=np.float64)
        b_atk = min(int(atk_s * SR), n // 3)
        b_rel = min(int(0.058 * SR), n // 3)
        if b_atk > 0:
            bow_env[:b_atk] = np.sin(np.linspace(0.0, np.pi / 2.0, b_atk)) ** 0.80
        if b_rel > 0:
            bow_env[-b_rel:] = np.cos(np.linspace(0.0, np.pi / 2.0, b_rel))
        arch = 0.78 + 0.22 * np.sin(np.pi * np.clip(t / max(ev.dur_s, 0.05), 0.0, 1.0))
        rich = bow_env * arch * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.86) * ev.velocity

    elif ev.family == "plucked_struck":
        # Full-bodied Piano (Fletcher 1964 + Weinreich 1977), Harp (Le Carrou), Guitar (Richardson), Harpsichord (Fletcher 1977):
        # Adds physical string-tension pitch drop on impact (+8..16 cents relaxing naturally), dual-polarization beating,
        # spruce soundboard knock, nonlinear warmth, and open upper-harmonic presence (kills muffled dullness!).
        if inst == "piano":
            B = 0.00018 * (ev.freq_hz / 261.63) ** 0.65
            beta = 1.0 / 7.8
            max_k = min(20, max(10, int((SR * 0.42) / max(ev.freq_hz, 40.0))))
            det = np.zeros(n, dtype=np.float64)
            tau_base = max(0.38, 1.50 * (261.63 / max(ev.freq_hz, 60.0)) ** 0.42)
            # Subtle hammer-impact tension drop (+8 cents relaxing in 22 ms) + organic string drift
            _, ph_base = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=1.2, vib_depth=0.0, drift_cents=2.4, jitter_cents=0.6,
                scoop_frac=+0.0046, scoop_tau=0.022,
            )
            for k in range(1, max_k + 1):
                stiff = math.sqrt(1.0 + B * k * k)
                fk = k * ev.freq_hz * stiff
                if fk >= SR * 0.45:
                    break
                comb = abs(math.sin(k * math.pi * beta))
                vel_bright = (ev.velocity ** (0.28 * (k - 1)))
                tau_prompt = tau_base / (k ** 1.02) * 0.48
                tau_after = tau_base / (k ** 0.78) * 1.55
                env_k = 0.64 * np.exp(-t / max(tau_prompt, 0.018)) + 0.36 * np.exp(-t / max(tau_after, 0.05))
                # 3-string trichord unison mistuning (Weinreich 1977: warm lush piano chorus!)
                ph_k = k * stiff * ph_base
                beat = (
                    0.46 * np.sin(ph_k)
                    + 0.32 * np.sin(ph_k + 2.0 * np.pi * (0.42 + 0.07 * k) * t + 0.5)
                    + 0.22 * np.sin(ph_k - 2.0 * np.pi * (0.31 + 0.05 * k) * t + 1.2)
                )
                det += (vel_bright * (0.28 + 0.72 * comb) / (k ** 0.80)) * env_k * beat
            hammer_felt = 0.24 * np.exp(-t / 0.011) * shape_attack_band_noise(rng.standard_normal(n), 1550.0, q=1.3)
            soundboard_knock = 0.16 * np.exp(-t / 0.018) * shape_attack_band_noise(rng.standard_normal(n), 210.0, q=1.8)
            atk_s = np.sin(np.minimum(t / 0.0045, 1.0) * (np.pi / 2.0))
            warm_det = apply_nonlinear_acoustic_warmth(det, "plucked_struck", inst, velocity=ev.velocity)
            excited = atk_s * (warm_det / max(float(np.max(np.abs(warm_det))), 1e-6) * 0.84 + hammer_felt + soundboard_knock)
        elif inst == "harp":
            beta = 0.28
            max_k = min(18, max(8, int((SR * 0.42) / max(ev.freq_hz, 60.0))))
            det = np.zeros(n, dtype=np.float64)
            tau_base = max(0.50, 1.75 * (261.63 / max(ev.freq_hz, 65.0)) ** 0.38)
            _, ph_base = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=1.0, vib_depth=0.0, drift_cents=2.5, jitter_cents=0.6,
                scoop_frac=+0.0065, scoop_tau=0.025,
            )
            for k in range(1, max_k + 1):
                comb = abs(math.sin(k * math.pi * beta))
                env_k = np.exp(-t / max(tau_base / (k ** 1.12), 0.018))
                det += ((0.18 + 0.82 * comb) / (k ** 1.02)) * env_k * (
                    0.74 * np.sin(k * ph_base) + 0.26 * np.sin(k * ph_base + 2.0 * np.pi * (0.55 * t) + 0.7)
                )
            finger_pl = 0.16 * np.exp(-t / 0.013) * shape_attack_band_noise(rng.standard_normal(n), 1600.0, q=1.5)
            box_thump = 0.12 * np.exp(-t / 0.020) * shape_attack_band_noise(rng.standard_normal(n), 185.0, q=2.0)
            atk_s = np.sin(np.minimum(t / 0.0065, 1.0) * (np.pi / 2.0))
            warm_det = apply_nonlinear_acoustic_warmth(det, "plucked_struck", inst, velocity=ev.velocity)
            excited = atk_s * (warm_det / max(float(np.max(np.abs(warm_det))), 1e-6) * 0.84 + finger_pl + box_thump)
        elif inst == "guitar":
            # Richardson (Cardiff): nylon string pluck beta=0.18 + real tension pitch-drop (+12 cents relaxing)
            # + dual-polarization string shimmer + fingernail click + hollow A0 wood soundhole thump!
            beta = 0.18
            max_k = min(20, max(10, int((SR * 0.42) / max(ev.freq_hz, 75.0))))
            det = np.zeros(n, dtype=np.float64)
            tau_base = max(0.42, 1.28 * (220.0 / max(ev.freq_hz, 80.0)) ** 0.35)
            _, ph_base = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=1.0, vib_depth=0.0, drift_cents=3.2, jitter_cents=0.8,
                scoop_frac=+0.0072, scoop_tau=0.020,
            )
            for k in range(1, max_k + 1):
                comb = abs(math.sin(k * math.pi * beta))
                env_k = np.exp(-t / max(tau_base / (k ** 0.96), 0.015))
                det += ((0.24 + 0.76 * comb) / (k ** 0.82)) * env_k * (
                    0.72 * np.sin(k * ph_base + 0.12 * k)
                    + 0.28 * np.sin(k * ph_base + 2.0 * np.pi * (0.62 * t) + 0.9)
                )
            nail_click = 0.28 * np.exp(-t / 0.008) * shape_attack_band_noise(rng.standard_normal(n), 2850.0, q=1.4)
            wood_a0 = 0.18 * np.exp(-t / 0.022) * shape_attack_band_noise(rng.standard_normal(n), 112.0, q=2.4)
            atk_s = np.sin(np.minimum(t / 0.0038, 1.0) * (np.pi / 2.0))
            warm_det = apply_nonlinear_acoustic_warmth(det, "plucked_struck", inst, velocity=ev.velocity)
            excited = atk_s * (warm_det / max(float(np.max(np.abs(warm_det))), 1e-6) * 0.84 + nail_click + wood_a0)
        else:
            beta = 0.11
            max_k = min(24, max(10, int((SR * 0.43) / max(ev.freq_hz, 65.0))))
            det = np.zeros(n, dtype=np.float64)
            tau_base = max(0.32, 1.02 * (261.63 / max(ev.freq_hz, 65.0)) ** 0.35)
            _, ph_base = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=1.0, vib_depth=0.0, drift_cents=2.2, jitter_cents=0.7,
                scoop_frac=+0.0050, scoop_tau=0.016,
            )
            for k in range(1, max_k + 1):
                comb = abs(math.sin(k * math.pi * beta))
                env_k = np.exp(-t / max(tau_base / (k ** 0.80), 0.020))
                det += ((0.25 + 0.75 * comb) / (k ** 0.72)) * env_k * (
                    0.75 * np.sin(k * ph_base) + 0.25 * np.sin(k * ph_base + 2.0 * np.pi * (0.75 * t) + 0.6)
                )
            quill = 0.32 * np.exp(-t / 0.0065) * shape_attack_band_noise(rng.standard_normal(n), 4600.0, q=1.3)
            atk_s = np.sin(np.minimum(t / 0.003, 1.0) * (np.pi / 2.0))
            warm_det = apply_nonlinear_acoustic_warmth(det, "plucked_struck", inst, velocity=ev.velocity)
            excited = atk_s * (warm_det / max(float(np.max(np.abs(warm_det))), 1e-6) * 0.84 + quill)

        body = apply_body_resonator_bank(excited, inst, velocity=ev.velocity)
        rel_p = min(int(0.038 * SR), n // 4)
        if rel_p > 0:
            body[-rel_p:] *= np.linspace(1.0, 0.0, rel_p)
        rich = (body / max(float(np.max(np.abs(body))), 1e-6) * 0.86) * ev.velocity

    elif ev.family == "percussion":
        # Rayleigh (1877) + Rossing (1976-2000) + Cook (1997) PhISM + Chaigne / Touze
        if inst == "timpani":
            f_glide = ev.freq_hz * (1.14 - 0.14 * np.exp(-t / 0.045))
            ph = 2.0 * np.pi * np.cumsum(f_glide) / SR
            atk_s = np.sin(np.minimum(t / 0.018, 1.0) * (np.pi / 2.0))
            det = (
                1.00 * np.exp(-t / 0.28) * np.sin(ph)
                + 0.45 * np.exp(-t / 0.17) * np.sin(1.504 * ph)   # Rossing air-loaded near-fifth!
                + 0.24 * np.exp(-t / 0.11) * np.sin(1.995 * ph)   # Air-loaded octave!
                + 0.12 * np.exp(-t / 0.07) * np.sin(2.440 * ph)
            )
            body = apply_body_resonator_bank(atk_s * det, "timpani", velocity=ev.velocity)
            rich = body * 0.85 * ev.velocity
        elif inst == "vibraphone":
            # Rossing (2000): aluminum bar 1 : 4.0 : 9.98 + motorized 5.5 Hz butterfly-valve tremolo!
            atk_s = np.sin(np.minimum(t / 0.006, 1.0) * (np.pi / 2.0))
            trem = 0.72 + 0.28 * np.sin(2.0 * np.pi * 5.5 * t)
            ph = 2.0 * np.pi * ev.freq_hz * t
            det = atk_s * (
                1.00 * trem * np.exp(-t / 0.85) * np.sin(ph)
                + 0.22 * np.exp(-t / 0.18) * np.sin(4.0 * ph)
                + 0.07 * np.exp(-t / 0.05) * np.sin(9.98 * ph)
            )
            body = apply_body_resonator_bank(det, "vibraphone", velocity=ev.velocity)
            rich = (body / max(float(np.max(np.abs(body))), 1e-6) * 0.82) * ev.velocity
        elif inst == "tubular_bells":
            # Rossing & Perrin (1987): virtual strike-tone chime ratios (0.50, 1.00, 1.50, 2.00, 2.76, 3.76)
            atk_s = np.sin(np.minimum(t / 0.004, 1.0) * (np.pi / 2.0))
            ph = 2.0 * np.pi * ev.freq_hz * t
            det = atk_s * (
                0.28 * np.exp(-t / 1.10) * np.sin(0.50 * ph)
                + 0.85 * np.exp(-t / 0.90) * np.sin(1.00 * ph)
                + 0.60 * np.exp(-t / 0.65) * np.sin(1.50 * ph)
                + 0.42 * np.exp(-t / 0.45) * np.sin(2.00 * ph)
                + 0.25 * np.exp(-t / 0.28) * np.sin(2.76 * ph)
                + 0.14 * np.exp(-t / 0.16) * np.sin(3.76 * ph)
            )
            body = apply_body_resonator_bank(det, "tubular_bells", velocity=ev.velocity)
            rich = (body / max(float(np.max(np.abs(body))), 1e-6) * 0.82) * ev.velocity
        elif inst == "cymbal":
            atk_s = np.sin(np.minimum(t / 0.040, 1.0) * (np.pi / 2.0))
            sh = shape_attack_band_noise(rng.standard_normal(n), 4800.0, q=1.1) * np.exp(-t / 0.34) * 0.52
            modes = sum(
                0.16 * np.exp(-t / (0.24 + 0.04 * i)) * np.sin(2.0 * np.pi * (ev.freq_hz * r) * t)
                for i, r in enumerate((1.0, 1.47, 2.09, 2.86, 3.71, 4.93))
            )
            body = apply_body_resonator_bank(atk_s * (sh + modes), "cymbal", velocity=ev.velocity)
            rich = body * 0.72 * ev.velocity
        elif inst == "snare":
            atk_s = np.sin(np.minimum(t / 0.008, 1.0) * (np.pi / 2.0))
            shell = 0.50 * np.exp(-t / 0.055) * np.sin(2.0 * np.pi * ev.freq_hz * t)
            wires = 0.55 * np.exp(-t / 0.085) * shape_attack_band_noise(rng.standard_normal(n), 2800.0, q=1.5)
            body = apply_body_resonator_bank(atk_s * (shell + wires), "snare", velocity=ev.velocity)
            rich = body * 0.78 * ev.velocity
        else:
            # Rosewood Marimba (Rossing 1:4:10 arch-cut bar)
            atk_s = np.sin(np.minimum(t / 0.005, 1.0) * (np.pi / 2.0))
            ph = 2.0 * np.pi * ev.freq_hz * t
            det = atk_s * (
                np.exp(-t / 0.22) * np.sin(ph)
                + 0.22 * np.exp(-t / 0.050) * np.sin(4.0 * ph)
                + 0.06 * np.exp(-t / 0.018) * np.sin(10.0 * ph)
            )
            body = apply_body_resonator_bank(det, "marimba", velocity=ev.velocity)
            rich = body * 0.85 * ev.velocity

    elif ev.family == "world_and_extended":
        # 6th Family: World, Non-Standard & Extended Vocalization Physics (Open Acoustics Only, CARE/AIATSIS/ICIP!)
        if inst == "didgeridoo":
            # Tarnopolsky, Fletcher, Hollenberg, Lange, Smith & Wolfe (Nature 2005):
            # Low lip-reed drone (~68-82 Hz) with organic circular-breathing pitch wander + sweeping vocal-tract formants!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=2.2, vib_depth=0.008, vib_delay_s=0.0,
                drift_cents=6.0, jitter_cents=1.6, scoop_frac=-0.010, scoop_tau=0.035,
            )
            max_k = min(38, max(14, int(3800.0 / max(ev.freq_hz, 50.0))))
            f_formant1 = 920.0 + 520.0 * np.sin(2.0 * np.pi * 1.85 * t)
            f_formant2 = 1950.0 + 580.0 * np.cos(2.0 * np.pi * 2.75 * t + 0.6)
            det = np.zeros(n, dtype=np.float64)
            for k in range(1, max_k + 1):
                fk = k * ev.freq_hz
                g1 = np.exp(-0.5 * ((fk - f_formant1) / 210.0) ** 2)
                g2 = 0.72 * np.exp(-0.5 * ((fk - f_formant2) / 280.0) ** 2)
                drone_base = 1.15 if k <= 2 else (0.35 / (k ** 0.70))
                amp_k = drone_base + (1.35 / (k ** 0.35)) * (g1 + g2)
                det += amp_k * np.sin(k * ph + 0.2 * k)
            warm_det = apply_nonlinear_acoustic_warmth(det, "world_and_extended", inst, velocity=ev.velocity)
            air_pulse = (0.08 + 0.055 * np.sin(2.0 * np.pi * 3.7 * t)) * shape_attack_band_noise(rng.standard_normal(n), 1500.0, q=1.5)
            body = apply_body_resonator_bank(warm_det / max(float(np.std(warm_det)), 1e-6) * 0.44 + air_pulse, "didgeridoo", velocity=ev.velocity)
            rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.85) * ev.velocity

        elif inst == "khoomei_overtone_voice":
            # Levin & Edgerton (Sci. Am. 1999) / Sakakibara / Sundberg: organic human glottal drone + sharp overtone isolate!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=4.6, vib_depth=0.0035, vib_delay_s=0.15,
                drift_cents=4.5, jitter_cents=1.4, scoop_frac=-0.012, scoop_tau=0.030,
            )
            prog = t / max(ev.dur_s, 0.1)
            k_target = np.where(prog < 0.25, 6.0, np.where(prog < 0.50, 8.0, np.where(prog < 0.75, 9.0, 10.0)))
            sm = max(16, int(0.045 * SR))
            k_smooth = np.convolve(k_target, np.ones(sm) / sm, mode="same")
            f_whistle = k_smooth * ev.freq_hz
            det = np.zeros(n, dtype=np.float64)
            for k in range(1, 15):
                fk = k * ev.freq_hz
                whistle_gain = 3.2 * np.exp(-0.5 * ((fk - f_whistle) / 48.0) ** 2)
                drone_w = (0.85 if k <= 3 else 0.20) / (k ** 0.65)
                det += (drone_w + whistle_gain) * np.sin(k * ph)
            warm_det = apply_nonlinear_acoustic_warmth(det, "world_and_extended", inst, velocity=ev.velocity)
            breath = 0.05 * shape_attack_band_noise(rng.standard_normal(n), 2200.0, q=1.7)
            body = apply_body_resonator_bank(warm_det / max(float(np.std(warm_det)), 1e-6) * 0.44 + breath, "khoomei_overtone_voice", velocity=ev.velocity)
            rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.85) * ev.velocity

        elif inst == "sitar":
            # Raman (1921) / Burridge, Kappraff & Morshedi (SIAM 1982): curved jawari late bloom + organic meend glide + taraf!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=4.2, vib_depth=0.004, vib_delay_s=0.18,
                drift_cents=4.0, jitter_cents=1.0, scoop_frac=-0.035, scoop_tau=0.085,
            )
            max_k = min(32, max(16, int(7200.0 / max(ev.freq_hz, 90.0))))
            det = np.zeros(n, dtype=np.float64)
            for k in range(1, max_k + 1):
                if k <= 3:
                    w_k = 0.38 / (k ** 0.45)
                    env_k = np.exp(-t / (1.10 / (k ** 0.35)))
                else:
                    # Burridge (1982) curved jawari bridge: grazing impact pushes energy UP into 1.5-5.5 kHz!
                    w_k = 1.18 / ((k - 2) ** 0.34)
                    bloom = 1.0 - np.exp(-t / (0.028 + 0.0045 * k))
                    env_k = bloom * np.exp(-t / max(1.02 / ((k - 2) ** 0.30), 0.16))
                det += w_k * env_k * np.sin(k * ph + 0.35 * k)
            taraf = 0.14 * np.exp(-t / 1.30) * (np.sin(2.0 * np.pi * 3.0 * ev.freq_hz * t) + 0.8 * np.sin(2.0 * np.pi * 4.0 * ev.freq_hz * t + 0.4))
            mizrab = 0.28 * np.exp(-t / 0.008) * shape_attack_band_noise(rng.standard_normal(n), 3400.0, q=1.4)
            atk_s = np.sin(np.minimum(t / 0.004, 1.0) * (np.pi / 2.0))
            warm_det = apply_nonlinear_acoustic_warmth(det, "world_and_extended", inst, velocity=ev.velocity)
            excited = atk_s * (warm_det / max(float(np.max(np.abs(warm_det))), 1e-6) * 0.82 + taraf + mizrab)
            body = apply_body_resonator_bank(excited, "sitar", velocity=ev.velocity)
            rich = (body / max(float(np.max(np.abs(body))), 1e-6) * 0.86) * ev.velocity

        elif inst == "shakuhachi":
            # Ando (1986) / Fletcher & Rossing (1991) / Wolfe & Smith (UNSW): organic meri/kari bend + breath-coupled muraiki!
            _, ph = organic_human_pitch(
                t, ev.freq_hz, rng, vib_rate=4.6, vib_depth=0.011, vib_delay_s=0.16,
                drift_cents=7.0, jitter_cents=1.8, scoop_frac=-0.048, scoop_tau=0.11,
            )
            breath_mod = 1.0 + 0.12 * pink_lowfreq_drift(n, rng, f_cut_hz=2.1)
            det = (1.0 * np.sin(ph) + 0.24 * np.sin(2.0 * ph + 0.2) + 0.38 * np.sin(3.0 * ph) + 0.15 * np.sin(5.0 * ph)) * breath_mod
            muraiki = (0.46 * np.exp(-t / 0.068) + 0.15) * shape_attack_band_noise(rng.standard_normal(n), 2800.0, q=1.1) * breath_mod
            body = apply_body_resonator_bank(det / max(float(np.std(det)), 1e-6) * 0.44 + muraiki, "shakuhachi", velocity=ev.velocity)
            rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.84) * ev.velocity

        elif inst == "kalimba_mbira":
            # Rossing (2000) / Tracey / Berliner: cantilevered clamped-free tine (1.00 : 6.27 : 17.55) + buzz shimmer!
            atk_s = np.sin(np.minimum(t / 0.003, 1.0) * (np.pi / 2.0))
            ph = 2.0 * np.pi * ev.freq_hz * t
            det = atk_s * (
                1.00 * np.exp(-t / 0.65) * np.sin(ph)
                + 0.44 * np.exp(-t / 0.11) * np.sin(6.27 * ph)    # Iconic clamped-bar 6.27x metallic overtone!
                + 0.14 * np.exp(-t / 0.030) * np.sin(17.55 * ph)
            )
            buzz = 0.14 * np.exp(-t / 0.24) * shape_attack_band_noise(rng.standard_normal(n), 4200.0, q=1.3) * (0.5 + 0.5 * np.sin(ph))
            body = apply_body_resonator_bank(det + buzz, "kalimba_mbira", velocity=ev.velocity)
            rich = (body / max(float(np.max(np.abs(body))), 1e-6) * 0.84) * ev.velocity

        elif inst == "singing_bowl":
            # Inacio et al. (2006) / Terwagne & Bush (MIT, Nonlinearity 2011):
            # Split near-degenerate shell mode doublets (1.00, 2.76, 5.40) beating slowly at 2.4-4.8 Hz!
            atk_s = np.sin(np.minimum(t / 0.015, 1.0) * (np.pi / 2.0))
            det = np.zeros(n, dtype=np.float64)
            for ratio, amp, tau, df_beat in [(1.00, 0.90, 1.85, 2.4), (2.76, 0.58, 1.35, 3.7), (5.40, 0.25, 0.75, 4.9)]:
                f1 = ev.freq_hz * ratio
                if f1 + df_beat < SR * 0.44:
                    det += amp * np.exp(-t / tau) * (0.52 * np.sin(2.0 * np.pi * f1 * t) + 0.48 * np.sin(2.0 * np.pi * (f1 + df_beat) * t + 0.5))
            body = apply_body_resonator_bank(atk_s * det, "singing_bowl", velocity=ev.velocity)
            rich = (body / max(float(np.max(np.abs(body))), 1e-6) * 0.84) * ev.velocity

        else:
            # Yodel Biomechanical M1 <-> M2 Register Flip (Titze / Herbst / Sundberg):
            # Abrupt 15 ms jump from rich M1 chest voice (f0) to pure airy M2 falsetto (1.68*f0) and back!
            prog = t / max(ev.dur_s, 0.1)
            # Smooth 15ms bifurcation step: M1 -> M2 -> M1 -> M2
            is_m2 = ((prog >= 0.28) & (prog < 0.55)) | (prog >= 0.74)
            m2_mask = np.convolve(is_m2.astype(np.float64), np.ones(max(8, int(0.015 * SR))) / max(8, int(0.015 * SR)), mode="same")
            f_inst = ev.freq_hz * (1.0 + 0.6818 * m2_mask) * (1.0 + 0.007 * np.sin(2.0 * np.pi * 5.5 * t))
            ph = 2.0 * np.pi * np.cumsum(f_inst) / SR
            # M1 chest: rich 10-harmonic glottal pulse; M2 falsetto: pure flute-like 2-harmonic sine + breath air!
            m1_sig = sum((1.0 / (k ** 0.95)) * np.sin(k * ph) for k in range(1, 11))
            m2_sig = 1.0 * np.sin(ph) + 0.16 * np.sin(2.0 * ph) + 0.08 * shape_attack_band_noise(rng.standard_normal(n), 2600.0, q=1.5)
            det = (1.0 - m2_mask) * (m1_sig / max(float(np.std(m1_sig)), 1e-6)) + m2_mask * (m2_sig / max(float(np.std(m2_sig)), 1e-6))
            body = apply_body_resonator_bank(det * 0.42, "yodel_register_flip", velocity=ev.velocity)
            rich = env_flat * (body / max(float(np.max(np.abs(body))), 1e-6) * 0.84) * ev.velocity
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
    Renders a multi-family orchestral passage with optional Percussion-Wrap Hinges
    that clear inter-family harmonic clash and exact Toggle-OFF = 0.0 parity.
    """
    total_s = max(ev.start_s + ev.dur_s for ev in events) + 0.4
    n_tot = int(math.ceil(total_s * SR))
    mix = np.zeros(n_tot, dtype=np.float64)
    fam_envs: Dict[str, np.ndarray] = {}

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

        if wrap_percussion_hinges and diphthong_bolt > 0.0 and ev.family != "percussion":
            for t_h, _ in handoffs:
                h_samp = int(round(t_h * SR))
                if s0 < h_samp < s1:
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

    if wrap_percussion_hinges and diphthong_bolt > 0.0:
        for hi, (t_h, next_f) in enumerate(handoffs):
            t_start = max(0.0, t_h - 0.03)
            timp = synth_note_on_manifold(NoteEvent("percussion", "timpani", next_f * 0.25, t_start, 0.45, 0.65), diphthong_bolt=diphthong_bolt, seed=900 + hi)
            cym = synth_note_on_manifold(NoteEvent("percussion", "cymbal", next_f * 2.0, t_start, 0.40, 0.35), diphthong_bolt=diphthong_bolt, seed=950 + hi)
            s0 = int(round(t_start * SR))
            for p_sig in (timp, cym):
                s1 = min(s0 + len(p_sig), n_tot)
                mix[s0:s1] += p_sig[: s1 - s0]

    fams = list(fam_envs.keys())
    overlap = 0.0
    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            overlap += float(np.mean(fam_envs[fams[i]] * fam_envs[fams[j]]))

    if diphthong_bolt > 0.0:
        mix = apply_chamber_air_reflections(mix, wet=0.34 * float(diphthong_bolt)).astype(np.float64)

    peak = max(float(np.max(np.abs(mix))), 1e-6)
    rms = float(np.sqrt(np.mean(mix * mix)))
    return mix.astype(np.float32), {
        "n_families": len(fams),
        "n_handoffs": len(handoffs),
        "pitched_interfamily_overlap": round(overlap, 6),
        "crest_factor": round(peak / max(rms, 1e-6), 3),
        "acoustic_atlas": "phd_30instrument_6family_causal_modal_hadamard_fdn_v2" if diphthong_bolt > 0.0 else "flat_scaffold_off",
    }


def write_wav_mono_pcm16(path: Path, samples: np.ndarray, sr: int = SR, headroom: float = 0.90) -> None:
    """Write normalized mono 16-bit PCM WAV using pure stdlib wave + NumPy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max(float(np.max(np.abs(samples))), 1e-6)
    scaled = np.clip(samples / max(peak, 1.0) * headroom, -1.0, 1.0)
    pcm = np.round(scaled * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
