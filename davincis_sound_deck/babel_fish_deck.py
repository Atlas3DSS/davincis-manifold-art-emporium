#!/usr/bin/env python3
"""
Consented-Voice Audiobook & Babel Fish Prosody Deck — Da Vinci's Sound Deck.

Core conceptual factorization:
  Speech Delivery = [Speaker-Centered Prosodic Scaffold (F0 + rhythm + turn-handoff rubato)]
                    (x) [Local Language Vocal-Tract Dipfold Chart (F1/F2/F3 biquad formants)]
                    (x) [Globalized Dicke Switch Direction (Intimate <-> Theatrical + Chamber Air)]

Strict Ethical Provenance Boundary (Non-Negotiable):
  CONSENT_PROVENANCE_REQUIRED = True.
  Unauthorized cloning of non-consenting human voices is explicitly blocked in code:
  every VoiceProfile MUST attest `consent_status` in
  {"SYNTHETIC_PHYSICAL_MANIFOLD", "CONSENTED_NARRATOR_ATTESTED"}. Any unattested
  or third-party unconsented voice profile raises PermissionError immediately.

Physical Foundation (Zero Scraped Audio):
  - Source-filter vocal tract synthesis (Fant 1960; Klatt 1980; Peterson & Barney 1952)
  - 2nd-order biquad formant cascade from multi_filter_atlas.py (Bristow-Johnson 1994)
  - Cross-lingual prosody transfer: preserves the exact dramatic F0 contour & syllable
    timing scaffold while swapping local language vowel-diphthong formant charts
    (English, Spanish, Japanese, French)
  - Two-character dialogue verification via Foveal Collision Fusion Gauge (goal="separate")
    so narrator and character voices never blur in the listener's auditory fovea
  - Bit-exact Toggle-OFF = 0.0 when diphthong_bolt == 0.0 (flat robotic monotone baseline)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from .foveal_fusion_gauge import evaluate_foveal_fusion
from .multi_filter_atlas import SR, _biquad_mag_response, apply_chamber_air_reflections

CONSENT_PROVENANCE_REQUIRED = True
ALLOWED_CONSENT_STATUSES = frozenset({
    "SYNTHETIC_PHYSICAL_MANIFOLD",
    "CONSENTED_NARRATOR_ATTESTED",
})


@dataclass(frozen=True)
class VoiceProfile:
    voice_id: str
    label: str
    consent_status: str
    base_f0_hz: float
    tract_scale: float        # 1.0 = adult neutral, <1.0 = deeper longer tract, >1.0 = brighter shorter tract
    breathiness: float        # 0.02..0.18 glottal aspiration
    vibrato_hz: float
    vibrato_depth: float


CONSENTED_VOICES: Dict[str, VoiceProfile] = {
    "narrator_warm_baritone": VoiceProfile(
        voice_id="narrator_warm_baritone",
        label="Studio Narrator (Warm Physical Baritone)",
        consent_status="SYNTHETIC_PHYSICAL_MANIFOLD",
        base_f0_hz=122.0,
        tract_scale=0.92,
        breathiness=0.06,
        vibrato_hz=5.1,
        vibrato_depth=0.008,
    ),
    "apprentice_bright_alto": VoiceProfile(
        voice_id="apprentice_bright_alto",
        label="Apprentice Character (Clear Physical Alto)",
        consent_status="SYNTHETIC_PHYSICAL_MANIFOLD",
        base_f0_hz=218.0,
        tract_scale=1.14,
        breathiness=0.09,
        vibrato_hz=5.6,
        vibrato_depth=0.011,
    ),
    "elder_gravitas_bass": VoiceProfile(
        voice_id="elder_gravitas_bass",
        label="Archivist Elder (Deep Physical Bass)",
        consent_status="SYNTHETIC_PHYSICAL_MANIFOLD",
        base_f0_hz=94.0,
        tract_scale=0.84,
        breathiness=0.11,
        vibrato_hz=4.5,
        vibrato_depth=0.007,
    ),
    "consented_author_demo": VoiceProfile(
        voice_id="consented_author_demo",
        label="Consented Author Voice Slot (Attested)",
        consent_status="CONSENTED_NARRATOR_ATTESTED",
        base_f0_hz=156.0,
        tract_scale=1.00,
        breathiness=0.07,
        vibrato_hz=5.2,
        vibrato_depth=0.009,
    ),
}


def verify_voice_consent(profile: VoiceProfile) -> None:
    """Hard provenance gate rejecting any unconsented voice profile."""
    if CONSENT_PROVENANCE_REQUIRED and profile.consent_status not in ALLOWED_CONSENT_STATUSES:
        raise PermissionError(
            f"Unauthorized voice synthesis blocked for '{profile.voice_id}': "
            f"consent_status='{profile.consent_status}' not in {sorted(ALLOWED_CONSENT_STATUSES)}"
        )


# Local language phonetic dipfold charts: list of syllable vowel-glide formant pairs
# Each syllable: (start (F1, F2, F3), end (F1, F2, F3), consonant_onset_hz, duration_weight)
# Grounded in Peterson & Barney (1952) and Fant (1960) vocal-tract formant tables.
LANGUAGE_CHARTS: Dict[str, Dict[str, Any]] = {
    "english": {
        "label": "English (Wide Diphthongal Glides)",
        "rhythm_style": "stress_timed",
        "syllables": [
            ((720, 1180, 2500), (380, 2150, 2900), 2800.0, 1.10),  # /aI/ glide
            ((530, 1840, 2550), (340, 2220, 2950), 1900.0, 0.85),  # /eI/ glide
            ((480, 920, 2400),  (320, 740, 2320),  1200.0, 0.95),  # /oU/ glide
            ((660, 1720, 2450), (540, 1480, 2450), 3400.0, 0.78),  # /ae -> schwa/
            ((300, 2260, 3000), (420, 1950, 2650), 2200.0, 0.90),  # /i:/ release
            ((710, 1120, 2480), (460, 920, 2380),  1600.0, 1.22),  # closing cadence
        ],
    },
    "spanish": {
        "label": "Spanish (Crisp Pure 5-Vowel Syllable-Timed)",
        "rhythm_style": "syllable_timed",
        "syllables": [
            ((740, 1280, 2560), (720, 1300, 2560), 2600.0, 0.98),  # pure /a/
            ((460, 1960, 2680), (450, 1980, 2680), 2100.0, 0.96),  # pure /e/
            ((310, 2280, 3020), (315, 2250, 3000), 3200.0, 0.95),  # pure /i/
            ((480, 880, 2420),  (470, 860, 2400),  1400.0, 0.97),  # pure /o/
            ((330, 780, 2340),  (340, 810, 2360),  1800.0, 0.96),  # pure /u/
            ((730, 1290, 2550), (500, 940, 2420),  1500.0, 1.05),  # /ao/ closure
        ],
    },
    "japanese": {
        "label": "Japanese (Mora-Timed Crisp Pitch Accent)",
        "rhythm_style": "mora_timed",
        "syllables": [
            ((720, 1240, 2540), (710, 1260, 2540), 2400.0, 0.92),  # /a/
            ((340, 1380, 2480), (350, 1420, 2480), 2900.0, 0.90),  # unrounded /ɯ/
            ((300, 2320, 3050), (305, 2300, 3020), 3600.0, 0.90),  # /i/
            ((460, 920, 2440),  (455, 910, 2440),  1600.0, 0.92),  # /o/
            ((470, 1920, 2640), (465, 1910, 2640), 2200.0, 0.92),  # /e/
            ((710, 1250, 2520), (690, 1230, 2500), 1700.0, 0.98),  # crisp mora finish
        ],
    },
    "french": {
        "label": "French (Front-Rounded Formants & Phrase-Final Lift)",
        "rhythm_style": "phrase_final",
        "syllables": [
            ((290, 1860, 2340), (300, 1840, 2320), 2500.0, 0.92),  # front rounded /y/
            ((410, 1560, 2360), (420, 1520, 2360), 2000.0, 0.92),  # front rounded /ø/
            ((700, 1320, 2540), (680, 1340, 2540), 2800.0, 0.94),  # /a/
            ((380, 2120, 2820), (370, 2140, 2840), 3300.0, 0.92),  # /e/
            ((460, 860, 2380),  (450, 850, 2380),  1500.0, 0.95),  # /o/
            ((410, 1540, 2360), (430, 1480, 2340), 1800.0, 1.32),  # French phrase-final lengthening!
        ],
    },
}

# Speaker-centered prosodic scaffolds (preserved invariant across language swaps!)
# Each entry: (f0_rel_start, f0_rel_end, amp_rel, pause_after_s)
PROSODY_SCAFFOLDS: Dict[str, Dict[str, Any]] = {
    "florence_discovery": {
        "title": "Renaissance Discovery (Wonder -> Question -> Warm Resolution)",
        "turn_handoff_accel": False,
        "contour": [
            (0.96, 1.08, 0.85, 0.05),
            (1.06, 1.18, 0.95, 0.04),
            (1.14, 1.28, 1.00, 0.16),  # rising curiosity peak + breath beat
            (1.10, 1.02, 0.90, 0.05),
            (1.00, 0.92, 0.88, 0.04),
            (0.92, 0.80, 0.82, 0.12),  # warm falling resolution
        ],
    },
    "storm_warning": {
        "title": "Dramatic Storm Warning (Urgent Onset -> Dramatic Pause -> Gravity)",
        "turn_handoff_accel": True,
        "contour": [
            (1.18, 1.26, 1.00, 0.03),
            (1.22, 1.14, 0.96, 0.03),
            (1.12, 1.04, 0.94, 0.24),  # theatrical silence beat
            (0.96, 0.90, 0.92, 0.04),
            (0.90, 0.84, 0.90, 0.03),
            (0.84, 0.72, 0.85, 0.10),
        ],
    },
    "lullaby_cadence": {
        "title": "Intimate Fireplace Cadence (Soft Warm Storytelling)",
        "turn_handoff_accel": False,
        "contour": [
            (1.02, 1.05, 0.78, 0.07),
            (1.04, 0.98, 0.80, 0.06),
            (0.98, 0.94, 0.76, 0.14),
            (0.96, 0.92, 0.75, 0.06),
            (0.90, 0.85, 0.72, 0.06),
            (0.85, 0.78, 0.68, 0.14),
        ],
    },
}


def _synth_glottal_source(f0_track: np.ndarray, breathiness: float, rng: np.random.Generator) -> np.ndarray:
    """Liljencrants-Fant-inspired harmonic glottal pulse source + gentle breath aspiration."""
    n = len(f0_track)
    phase = 2.0 * np.pi * np.cumsum(f0_track) / SR
    # Warm rich voice spectrum (~1/k^1.35 spectral slope, smooth rather than harsh sawtooth!)
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 18):
        sig += (1.0 / (k ** 1.32)) * np.sin(k * phase + 0.15 * k)
    sig /= max(float(np.std(sig)), 1e-6)
    noise = rng.normal(0.0, 1.0, size=n)
    return sig + float(breathiness) * noise


def _apply_time_varying_formants(
    exc: np.ndarray,
    f_start: Tuple[float, float, float],
    f_end: Tuple[float, float, float],
    tract_scale: float,
    theatrical: float,
) -> np.ndarray:
    """
    Time-varying diphthong vocal-tract biquad cascade (cross-faded start -> end formants)
    using exact Bristow-Johnson biquad responses so vowel glides are silky and artifact-free.
    """
    n = len(exc)
    n_fft = 1 << (n + 512 - 1).bit_length()
    spec = np.fft.rfft(exc, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)

    # Theatrical Dicke Switch opens upper singer's formant (~2900 Hz) & widens articulation!
    brilliance_db = 2.0 + 4.5 * float(np.clip(0.5 * (theatrical + 1.0), 0.0, 1.0))
    lp_hz = 3400.0 + 1800.0 * float(np.clip(0.5 * (theatrical + 1.0), 0.0, 1.0))

    def build_H(ftrip: Tuple[float, float, float]) -> np.ndarray:
        f1, f2, f3 = [f * tract_scale for f in ftrip]
        H = _biquad_mag_response(freqs, f1, 5.0, 11.0, "peak")
        H *= _biquad_mag_response(freqs, f2, 6.5, 9.0, "peak")
        H *= _biquad_mag_response(freqs, f3, 7.5, 5.5, "peak")
        H *= _biquad_mag_response(freqs, 2950.0 * tract_scale, 3.0, brilliance_db, "peak")
        H *= _biquad_mag_response(freqs, lp_hz, 0.72, 0.0, "lowpass")
        H *= _biquad_mag_response(freqs, 85.0, 0.75, 0.0, "highpass")
        return H

    y_start = np.fft.irfft(spec * build_H(f_start), n=n_fft)[:n]
    y_end = np.fft.irfft(spec * build_H(f_end), n=n_fft)[:n]
    # Smooth raised-cosine diphthong glide weight across the syllable
    t_norm = np.linspace(0.0, 1.0, n)
    w_end = 0.5 * (1.0 - np.cos(np.pi * t_norm))
    y = (1.0 - w_end) * y_start + w_end * y_end
    rms = float(np.sqrt(np.mean(y * y)))
    return y / max(rms, 1e-6)


def render_babel_fish_utterance(
    voice_id: str = "narrator_warm_baritone",
    language: str = "english",
    scaffold_id: str = "florence_discovery",
    dicke_direction: float = 0.35,
    diphthong_bolt: float = 1.0,
    chamber_air: float = 0.18,
    custom_profile: VoiceProfile | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Render a consented-voice audiobook utterance applying a local language formant-dipfold chart
    over a speaker-centered prosodic scaffold.

    Toggle-OFF = 0.0 when diphthong_bolt == 0.0 -> deterministic flat monotone baseline.
    """
    profile = custom_profile if custom_profile is not None else CONSENTED_VOICES[voice_id]
    verify_voice_consent(profile)

    if language not in LANGUAGE_CHARTS:
        raise ValueError(f"Unknown language chart '{language}'; choose from {sorted(LANGUAGE_CHARTS)}")
    if scaffold_id not in PROSODY_SCAFFOLDS:
        raise ValueError(f"Unknown prosody scaffold '{scaffold_id}'; choose from {sorted(PROSODY_SCAFFOLDS)}")

    dip = float(np.clip(diphthong_bolt, 0.0, 1.0))
    dicke = float(np.clip(dicke_direction, -1.0, 1.0))
    lang = LANGUAGE_CHARTS[language]
    scaf = PROSODY_SCAFFOLDS[scaffold_id]

    rng = np.random.default_rng(20261222 + (abs(hash((profile.voice_id, language, scaffold_id))) % 9973))

    # Dicke direction [-1=Intimate whisper-close .. +1=Theatrical stage projection]
    pitch_span_scale = 0.75 + 0.55 * (0.5 * (dicke + 1.0))
    tempo_scale = 1.12 - 0.22 * (0.5 * (dicke + 1.0))

    chunks: List[np.ndarray] = []
    f0_anchors: List[float] = []
    for idx, (syl, pros) in enumerate(zip(lang["syllables"], scaf["contour"])):
        f_start, f_end, cons_hz, dur_w = syl
        f0_s, f0_e, amp_r, pause_s = pros
        # Whale-T1 inspired turn-handoff acceleration on final syllable when active
        if scaf["turn_handoff_accel"] and idx == len(lang["syllables"]) - 1:
            dur_w *= 0.84

        dur_s = 0.27 * dur_w * tempo_scale
        n = int(round(dur_s * SR))
        t = np.arange(n, dtype=np.float64) / SR

        # Flat monotone Toggle-OFF=0.0 baseline vs full living prosodic F0 track
        f0_flat = np.full(n, profile.base_f0_hz, dtype=np.float64)
        f0_living = profile.base_f0_hz * (
            1.0 + pitch_span_scale * (np.linspace(f0_s, f0_e, n) - 1.0)
        ) * (1.0 + profile.vibrato_depth * np.sin(2.0 * np.pi * profile.vibrato_hz * t))
        f0_track = (1.0 - dip) * f0_flat + dip * f0_living
        f0_anchors.append(float(np.mean(f0_track)))

        # Crisp consonant burst (first 24 ms) only when diphthong_bolt > 0
        exc = _synth_glottal_source(f0_track, profile.breathiness * dip, rng)
        if dip == 0.0:
            # Strict deterministic flat scaffold baseline
            voiced = np.sin(2.0 * np.pi * np.cumsum(f0_flat) / SR) * 0.45
        else:
            voiced = _apply_time_varying_formants(exc, f_start, f_end, profile.tract_scale, dicke) * 0.42
            # Consonant attack transient (bandpass burst around cons_hz)
            n_c = min(n // 4, int(0.024 * SR))
            burst = rng.normal(0.0, 1.0, size=n_c)
            n_fft_c = max(512, 1 << (n_c - 1).bit_length())
            fc_freqs = np.fft.rfftfreq(n_fft_c, d=1.0 / SR)
            H_c = _biquad_mag_response(fc_freqs, cons_hz, 3.0, 0.0, "bandpass")
            burst = np.fft.irfft(np.fft.rfft(burst, n=n_fft_c) * H_c, n=n_fft_c)[:n_c]
            burst = burst / max(float(np.std(burst)), 1e-6) * 0.14 * np.sin(np.pi * np.arange(n_c) / n_c)
            voiced[:n_c] += dip * burst

        # Smooth syllable amplitude envelope
        env = np.sin(np.pi * np.clip(t / dur_s, 0.0, 1.0)) ** 0.55
        amp = amp_r if dip > 0.0 else 0.80
        chunks.append((voiced * env * amp).astype(np.float32))
        n_pause = int(round(pause_s * tempo_scale * SR))
        if n_pause > 0:
            chunks.append(np.zeros(n_pause, dtype=np.float32))

    raw = np.concatenate(chunks)
    if dip > 0.0 and chamber_air > 0.0:
        out = apply_chamber_air_reflections(raw, wet=float(np.clip(chamber_air, 0.0, 0.45)))
    else:
        out = raw.astype(np.float32)

    peak = float(np.max(np.abs(out)))
    if peak > 0.92:
        out = (out / peak * 0.92).astype(np.float32)

    meta = {
        "voice_id": profile.voice_id,
        "voice_label": profile.label,
        "consent_status": profile.consent_status,
        "consent_gate_enforced": True,
        "language": language,
        "language_label": lang["label"],
        "scaffold_id": scaffold_id,
        "scaffold_title": scaf["title"],
        "dicke_direction": dicke,
        "diphthong_bolt": dip,
        "toggle_off_exact": (dip == 0.0),
        "dur_sec": round(len(out) / SR, 3),
        "syllable_mean_f0_hz": [round(x, 1) for x in f0_anchors],
    }
    return out, meta


def render_audiobook_dialogue(
    language: str = "english",
    voice_a: str = "narrator_warm_baritone",
    voice_b: str = "apprentice_bright_alto",
    dicke_direction: float = 0.40,
    diphthong_bolt: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Render a two-character consented-voice audiobook exchange AND automatically audit
    voice-separation clarity with the Foveal Collision Fusion Gauge (goal='separate').
    """
    wa, ma = render_babel_fish_utterance(voice_a, language, "florence_discovery", dicke_direction, diphthong_bolt)
    wb, mb = render_babel_fish_utterance(voice_b, language, "storm_warning", dicke_direction, diphthong_bolt)
    sep_gauge = evaluate_foveal_fusion(wa, wb, sr=SR, goal="separate")
    gap = np.zeros(int(0.28 * SR), dtype=np.float32)
    mix = np.concatenate([wa, gap, wb]).astype(np.float32)
    return mix, {
        "mode": "audiobook_dialogue",
        "language": language,
        "character_a": ma,
        "character_b": mb,
        "foveal_character_separation_audit": sep_gauge,
        "dur_sec": round(len(mix) / SR, 3),
    }
