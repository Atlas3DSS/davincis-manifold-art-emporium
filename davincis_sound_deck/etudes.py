#!/usr/bin/env python3
"""
Da Vinci's Sound Deck — Five Playable Musical Études (44.1 kHz, Zero Copyrighted IP).

Each étude is an original miniature piece crafted to make the physical-manifold
difference immediately audible to any musician or listener:
  - Toggle `diphthong_bolt = 0.0`: lifeless, flat printed-score sine playback
  - Toggle `diphthong_bolt = 1.0`: living breath chiff, lip-buzz flare, bow-rosin vibrato,
    and resonant multi-DOF percussion wraps that eliminate harmonic clash across families.

Études exported:
  1. woodwinds_birdsong   — Morning Birdsong Arpeggio (Flute, Clarinet, Oboe, Bassoon)
  2. brass_fanfare        — Renaissance Courtyard Fanfare (Trumpet, French Horn, Trombone)
  3. strings_nocturne     — Florence Rain Nocturne (Violin & Cello duet)
  4. percussion_clockwork — Clockmaker's Polyrhythm (Marimba, Timpani, Brushed Snare, Cymbal)
  5. full_overture        — Da Vinci's Workshop Overture (All 4 families + Percussion-Wrap hinges)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .orchestral_manifold import (
    SR,
    NoteEvent,
    render_orchestral_passage_with_percussion_wrap,
    synth_note_on_manifold,
)


# Equal-temperament pitch helper (A4 = 440 Hz)
_NOTE_SEMI = {
    "C": -9, "C#": -8, "Db": -8, "D": -7, "D#": -6, "Eb": -6,
    "E": -5, "F": -4, "F#": -3, "Gb": -3, "G": -2, "G#": -1,
    "Ab": -1, "A": 0, "A#": 1, "Bb": 1, "B": 2,
}


def hz(note: str) -> float:
    """Converts pitch name like 'D5', 'F#4', 'Bb3' to exact frequency in Hz."""
    if len(note) >= 3 and note[1] in ("#", "b"):
        name, octv = note[:2], int(note[2:])
    else:
        name, octv = note[0], int(note[1:])
    semi = _NOTE_SEMI[name] + (octv - 4) * 12
    return round(440.0 * (2.0 ** (semi / 12.0)), 3)


@dataclass(frozen=True)
class EtudeSpec:
    id: str
    title: str
    family_focus: str
    subtitle: str
    what_to_listen_for: str
    events: Tuple[NoteEvent, ...]
    wrap_percussion_hinges: bool = False


def _seq(
    family: str,
    instrument: str,
    notes: List[Tuple[str, float, float, float]],
) -> List[NoteEvent]:
    """Helper: list of (pitch, start_s, dur_s, velocity) -> NoteEvent list."""
    return [NoteEvent(family, instrument, hz(p), t0, dur, vel) for p, t0, dur, vel in notes]


ETUDES: Dict[str, EtudeSpec] = {
    "woodwinds_birdsong": EtudeSpec(
        id="woodwinds_birdsong",
        title="Etude I: Morning Birdsong Arpeggio",
        family_focus="Woodwinds (Flute, Clarinet, Oboe, Bassoon)",
        subtitle="Pastoral D-major dance showcasing airy flute chiff, warm hollow clarinet, singing oboe, and deep bassoon.",
        what_to_listen_for="Listen at the very start of each flute note for the crisp puff of breath ('chiff') and gentle vibrato bloom; notice the clarinet's warm woody odd harmonics against the oboe's bright double-reed voice.",
        events=tuple(
            # Dancing flute melody
            _seq("woodwinds", "flute", [
                ("D5", 0.00, 0.34, 0.82), ("F#5", 0.32, 0.34, 0.85), ("A5", 0.64, 0.42, 0.90),
                ("B5", 1.04, 0.28, 0.86), ("A5", 1.30, 0.32, 0.82), ("G5", 1.60, 0.30, 0.78),
                ("F#5", 1.88, 0.34, 0.80), ("E5", 2.20, 0.34, 0.76), ("D5", 2.52, 0.72, 0.84),
            ])
            # Warm clarinet inner counter-melody
            + _seq("woodwinds", "clarinet", [
                ("A4", 0.32, 0.64, 0.62), ("G4", 0.96, 0.64, 0.60),
                ("F#4", 1.60, 0.60, 0.62), ("A4", 2.20, 1.00, 0.64),
            ])
            # Singing oboe echo phrase
            + _seq("woodwinds", "oboe", [
                ("F#5", 3.30, 0.40, 0.80), ("G5", 3.68, 0.34, 0.84), ("A5", 4.00, 0.56, 0.88),
                ("F#5", 4.54, 0.38, 0.78), ("D5", 4.90, 0.85, 0.82),
            ])
            # Anchoring bassoon ground
            + _seq("woodwinds", "bassoon", [
                ("D3", 0.00, 1.25, 0.70), ("G3", 1.28, 0.92, 0.68), ("A3", 2.20, 1.05, 0.72),
                ("D3", 3.30, 1.22, 0.72), ("A2", 4.52, 0.40, 0.74), ("D3", 4.90, 0.90, 0.76),
            ])
        ),
    ),
    "brass_fanfare": EtudeSpec(
        id="brass_fanfare",
        title="Etude II: Renaissance Courtyard Fanfare",
        family_focus="Brass (Trumpet, French Horn, Trombone)",
        subtitle="Heroic Bb-major brass call and warm horn response built on Risset nonlinear brightness flares.",
        what_to_listen_for="Compare soft French horn phrases against loud accented trumpet notes: loud notes physically bloom brighter over time instead of just getting louder like a volume knob.",
        events=tuple(
            # Bright heroic trumpet call
            _seq("brass", "trumpet", [
                ("F4", 0.00, 0.24, 0.82), ("Bb4", 0.24, 0.24, 0.88), ("D5", 0.48, 0.44, 0.94),
                ("F5", 0.94, 0.62, 0.98), ("Eb5", 1.58, 0.28, 0.86), ("D5", 1.86, 0.30, 0.88),
                ("C5", 2.16, 0.52, 0.84),
            ])
            # Noble velvet French horn answer (softer velocity -> darker golden bloom!)
            + _seq("brass", "horn", [
                ("Bb3", 2.75, 0.50, 0.62), ("D4", 3.22, 0.48, 0.68), ("F4", 3.68, 0.56, 0.74),
                ("G4", 4.22, 0.42, 0.72), ("F4", 4.62, 0.95, 0.78),
            ])
            # Trombone pedal + triumphant cadence
            + _seq("brass", "trombone", [
                ("Bb2", 0.00, 1.55, 0.76), ("F2", 1.58, 1.10, 0.74),
                ("G2", 2.75, 1.45, 0.70), ("F2", 4.20, 0.42, 0.76), ("Bb2", 4.62, 1.00, 0.84),
            ])
            # Final trumpet octave crown
            + _seq("brass", "trumpet", [
                ("Bb4", 4.62, 0.98, 0.92),
            ])
        ),
    ),
    "strings_nocturne": EtudeSpec(
        id="strings_nocturne",
        title="Etude III: Florence Rain Nocturne",
        family_focus="Bowed Strings (Violin, Viola, Cello, Double Bass)",
        subtitle="Lyrical D-minor string quartet built on Helmholtz 26-harmonic sawtooth bows, Jansson Bridge Hill formants, Mathews-Kohut wood dips, and continuous rosin silk.",
        what_to_listen_for="Hear the unmistakable bowed horsehair rosin bite and soaring Violin Bridge Hill brilliance over warm Viola harmony, woody Cello arpeggios, and deep Double Bass pedal — zero brass-horn mud.",
        events=tuple(
            # Deep Double Bass pizz/arco ground
            _seq("strings", "double_bass", [
                ("D2", 0.00, 2.50, 0.72), ("Bb1", 2.56, 1.24, 0.74), ("A1", 3.84, 1.24, 0.76), ("D2", 5.12, 1.15, 0.80),
            ])
            # Flowing woody Cello arpeggio cradle
            + _seq("strings", "cello", [
                ("D3", 0.00, 0.68, 0.72), ("A3", 0.64, 0.68, 0.68), ("F3", 1.28, 0.68, 0.70), ("A3", 1.92, 0.68, 0.68),
                ("Bb2", 2.56, 0.68, 0.74), ("F3", 3.20, 0.68, 0.70), ("A2", 3.84, 0.68, 0.74), ("E3", 4.48, 0.68, 0.70),
                ("D3", 5.12, 1.15, 0.78),
            ])
            # Warm velvety Viola inner voice (Hutchins alto formant)
            + _seq("strings", "viola", [
                ("F4", 0.64, 1.20, 0.56), ("E4", 1.92, 0.64, 0.54), ("D4", 2.56, 1.24, 0.58),
                ("C#4", 3.84, 1.24, 0.58), ("F4", 5.12, 1.15, 0.60),
            ])
            # Singing cantabile Violin melody on A & E strings (unmistakably violin!)
            + _seq("strings", "violin", [
                ("A5", 0.40, 0.88, 0.84), ("Bb5", 1.28, 0.64, 0.88), ("A5", 1.92, 0.62, 0.82),
                ("G5", 2.56, 0.66, 0.80), ("F5", 3.20, 0.64, 0.84), ("E5", 3.84, 0.66, 0.82),
                ("G5", 4.48, 0.62, 0.86), ("F5", 5.10, 0.36, 0.82), ("D5", 5.44, 0.85, 0.84),
            ])
        ),
    ),
    "percussion_clockwork": EtudeSpec(
        id="percussion_clockwork",
        title="Etude IV: Clockmaker's Polyrhythm",
        family_focus="Percussion (Marimba, Vibes, Chimes, Timpani, Snare, Cymbal)",
        subtitle="Playful rhythmic showcase of Rayleigh circular drums, Rossing 1:4:10 bars, motorized vibraphone tremolo, cathedral chimes, and PhISM wires/bronze.",
        what_to_listen_for="Hear the wooden rosewood marimba trade phrases with shimmering motorized-tremolo vibraphone and cathedral tubular bells over tuned timpani pitch glides.",
        events=tuple(
            _seq("percussion", "marimba", [
                ("C5", 0.00, 0.28, 0.86), ("E5", 0.24, 0.28, 0.82), ("G5", 0.48, 0.30, 0.88), ("A5", 0.72, 0.30, 0.85),
                ("G5", 0.96, 0.28, 0.82), ("E5", 1.20, 0.28, 0.80), ("D5", 1.44, 0.30, 0.84), ("C5", 1.68, 0.32, 0.86),
            ])
            + _seq("percussion", "vibraphone", [
                ("E5", 1.92, 0.75, 0.84), ("G5", 2.16, 0.75, 0.86), ("C6", 2.40, 0.95, 0.90),
                ("A5", 2.88, 0.75, 0.82), ("G5", 3.16, 0.85, 0.84), ("E5", 3.64, 1.00, 0.88),
            ])
            + _seq("percussion", "tubular_bells", [
                ("C5", 1.92, 1.35, 0.65), ("G4", 2.88, 1.35, 0.62), ("C5", 3.64, 1.45, 0.78),
            ])
            + _seq("percussion", "timpani", [
                ("C3", 0.00, 0.52, 0.85), ("G2", 0.96, 0.52, 0.82),
                ("C3", 1.92, 0.52, 0.88), ("G2", 2.88, 0.52, 0.84), ("C3", 3.64, 0.68, 0.92),
            ])
            + _seq("percussion", "snare", [
                ("D4", 0.48, 0.18, 0.62), ("D4", 1.44, 0.18, 0.68),
                ("D4", 2.40, 0.18, 0.65), ("D4", 3.16, 0.14, 0.45), ("D4", 3.40, 0.18, 0.72),
            ])
            + _seq("percussion", "cymbal", [
                ("G4", 1.90, 0.65, 0.42), ("C5", 3.62, 0.80, 0.52),
            ])
        ),
    ),
    "plucked_chamber": EtudeSpec(
        id="plucked_chamber",
        title="Etude VI: Villa Medici Plucked & Struck Suite",
        family_focus="Plucked/Struck (Grand Piano, Harp, Guitar, Harpsichord)",
        subtitle="New 5th family grounded in Fletcher/Weinreich coupled piano strings, Le Carrou concert harp, Richardson nylon guitar, and Fletcher/Valimaki harpsichord.",
        what_to_listen_for="Compare the Piano's two-stage prompt+aftersound bloom, the Harp's rounded crystalline arpeggio, the Nylon Guitar's woody soundhole warmth, and the Harpsichord's bright metallic quill pluck.",
        events=tuple(
            # Bar 1-2: Concert Grand Piano chords & melody (Fletcher inharmonicity + Weinreich two-stage decay)
            _seq("plucked_struck", "piano", [
                ("C3", 0.00, 1.40, 0.78), ("G3", 0.02, 1.38, 0.70), ("E4", 0.04, 1.36, 0.76),
                ("G4", 0.45, 0.65, 0.82), ("A4", 0.90, 0.55, 0.80), ("G4", 1.35, 0.80, 0.84),
                ("F3", 1.45, 1.30, 0.76), ("C4", 1.47, 1.28, 0.72), ("A4", 1.49, 1.26, 0.78),
            ])
            # Bar 3: Concert Pedal Harp sweeping crystalline arpeggio (Le Carrou beta=0.28)
            + _seq("plucked_struck", "harp", [
                ("C4", 2.65, 1.25, 0.78), ("E4", 2.82, 1.20, 0.80), ("G4", 2.99, 1.15, 0.82),
                ("B4", 3.16, 1.15, 0.84), ("D5", 3.33, 1.15, 0.86), ("G5", 3.50, 1.30, 0.88),
            ])
            # Bar 4: Classical Nylon Guitar woody phrase (Richardson A0 98 Hz + T(1,1) 205 Hz)
            + _seq("plucked_struck", "guitar", [
                ("A2", 4.10, 1.10, 0.76), ("E3", 4.32, 0.90, 0.74), ("A3", 4.54, 0.85, 0.78),
                ("C4", 4.76, 0.85, 0.80), ("B3", 5.05, 0.85, 0.76), ("A3", 5.35, 1.00, 0.80),
            ])
            # Bar 5: Baroque Harpsichord sparkling cadence (bridge-close beta=0.11 quill pluck)
            + _seq("plucked_struck", "harpsichord", [
                ("G4", 5.75, 0.42, 0.82), ("F4", 6.00, 0.42, 0.80), ("E4", 6.25, 0.42, 0.82),
                ("D4", 6.50, 0.45, 0.84), ("C4", 6.80, 1.05, 0.88), ("C3", 6.80, 1.05, 0.84), ("E4", 6.82, 1.03, 0.82), ("G4", 6.84, 1.01, 0.82),
            ])
        ),
    ),
    "reeds_and_low_brass": EtudeSpec(
        id="reeds_and_low_brass",
        title="Etude VII: Twilight Reeds & Low Brass",
        family_focus="Saxophone, Clarinet, Trombone & Concert Tuba",
        subtitle="Showcasing Benade/Scavone wide-conical Saxophone, Benade 1.5 kHz cutoff Clarinet, Gilbert cylindrical Trombone, and Myers/Campbell velvet Tuba.",
        what_to_listen_for="Hear the Saxophone's expressive scoop and full even+odd velvet warmth answer the Clarinet's hollow woody chalumeau over a deep resonant Tuba pedal.",
        events=tuple(
            # Concert Tuba velvet pedal ground
            _seq("brass", "tuba", [
                ("F2", 0.00, 1.55, 0.80), ("Bb1", 1.60, 1.55, 0.82), ("C2", 3.20, 1.40, 0.82), ("F2", 4.65, 1.30, 0.86),
            ])
            # Tenor Trombone warm midrange counter-line
            + _seq("brass", "trombone", [
                ("C3", 0.40, 1.10, 0.72), ("D3", 1.60, 1.10, 0.74), ("E3", 3.20, 1.25, 0.76), ("F3", 4.65, 1.25, 0.80),
            ])
            # Bb Clarinet opening woody chalumeau/clarion phrase
            + _seq("woodwinds", "clarinet", [
                ("A4", 0.15, 0.48, 0.78), ("G4", 0.62, 0.44, 0.76), ("F4", 1.06, 0.56, 0.80),
                ("D4", 1.68, 0.62, 0.78), ("F4", 2.32, 0.72, 0.82),
            ])
            # Alto Saxophone expressive velvet answer
            + _seq("woodwinds", "saxophone", [
                ("C5", 2.95, 0.54, 0.84), ("Bb4", 3.48, 0.46, 0.82), ("A4", 3.94, 0.48, 0.84),
                ("G4", 4.42, 0.36, 0.80), ("A4", 4.78, 1.15, 0.88),
            ])
        ),
    ),
    "full_overture": EtudeSpec(
        id="full_overture",
        title="Etude V: Da Vinci's Workshop Overture",
        family_focus="All 4 Families + Percussion-Wrap Hinges",
        subtitle="An 8-second miniature symphony: Woodwinds -> Brass -> Strings -> Finale, wrapped cleanly by percussion.",
        what_to_listen_for="Toggle Percussion-Wrap ON vs OFF: ON releases the outgoing family smoothly and wraps each transition with timpani+cymbal so voices never clash or mud up.",
        events=tuple(
            # Bar 1-2: Woodwind pastoral opening (Flute + Bassoon)
            _seq("woodwinds", "flute", [
                ("D5", 0.00, 0.38, 0.84), ("F#5", 0.36, 0.38, 0.86), ("A5", 0.72, 0.46, 0.90),
                ("G5", 1.16, 0.36, 0.82), ("F#5", 1.50, 0.58, 0.84),
            ])
            + _seq("woodwinds", "bassoon", [
                ("D3", 0.00, 1.16, 0.68), ("A2", 1.16, 0.92, 0.70),
            ])
            # Bar 3-4: Brass heroic answer (French Horn + Trumpet)
            + _seq("brass", "horn", [
                ("A3", 2.00, 0.46, 0.72), ("D4", 2.44, 0.48, 0.78), ("F#4", 2.90, 0.56, 0.82), ("E4", 3.44, 0.64, 0.76),
            ])
            + _seq("brass", "trumpet", [
                ("D5", 2.44, 0.48, 0.86), ("F#5", 2.90, 0.56, 0.92), ("A5", 3.44, 0.64, 0.90),
            ])
            # Bar 5-6: Singing Strings answer (Violin + Cello)
            + _seq("strings", "cello", [
                ("G2", 4.00, 1.00, 0.76), ("A2", 5.00, 1.08, 0.78),
            ])
            + _seq("strings", "violin", [
                ("B4", 4.00, 0.52, 0.82), ("A4", 4.50, 0.52, 0.80), ("G4", 5.00, 0.52, 0.82), ("F#4", 5.50, 0.58, 0.84),
            ])
            # Bar 7-8: Woodwind bright finale (Oboe + Flute + Bassoon)
            + _seq("woodwinds", "oboe", [
                ("E5", 6.00, 0.38, 0.84), ("F#5", 6.36, 0.38, 0.88), ("A5", 6.72, 1.15, 0.92),
            ])
            + _seq("woodwinds", "flute", [
                ("D6", 6.72, 1.15, 0.88),
            ])
            + _seq("woodwinds", "bassoon", [
                ("D3", 6.00, 1.88, 0.78),
            ])
        ),
        wrap_percussion_hinges=True,
    ),
    "world_and_extended_physics": EtudeSpec(
        id="world_and_extended_physics",
        title="Etude VIII: World & Extended Acoustic Physics",
        family_focus="Didgeridoo, Khoomei, Sitar, Shakuhachi, Kalimba, Bowl, Yodel",
        subtitle="Open physical acoustics only (Tarnopolsky/Wolfe Nature 2005, Burridge SIAM 1982, Levin/Edgerton, Terwagne/Bush MIT, Titze; CARE/AIATSIS/ICIP compliant, zero restricted repertoire).",
        what_to_listen_for="Hear vocal-tract formant sweeps on the drone tube, biphonic overtone whistling, curved-bridge sitar jawari buzz, notched bamboo meri glide, 6.27x kalimba tines, beating bronze bowl doublets, and M1<->M2 yodel flip.",
        events=tuple(
            _seq("world_and_extended", "didgeridoo", [("D2", 0.00, 2.05, 0.86)])
            + _seq("world_and_extended", "kalimba_mbira", [
                ("D4", 0.45, 0.55, 0.76), ("A4", 0.80, 0.55, 0.78), ("F#4", 1.15, 0.55, 0.76), ("D5", 1.50, 0.65, 0.82),
            ])
            + _seq("world_and_extended", "khoomei_overtone_voice", [("D3", 2.15, 2.00, 0.86)])
            + _seq("world_and_extended", "singing_bowl", [("D4", 2.10, 2.25, 0.55)])
            + _seq("world_and_extended", "sitar", [
                ("D3", 4.25, 1.35, 0.84), ("A3", 4.75, 1.15, 0.82), ("D4", 5.20, 1.20, 0.86),
            ])
            + _seq("world_and_extended", "shakuhachi", [
                ("A4", 4.45, 0.90, 0.80), ("F#4", 5.30, 0.95, 0.82),
            ])
            + _seq("world_and_extended", "yodel_register_flip", [("G3", 6.30, 1.55, 0.84)])
            + _seq("world_and_extended", "singing_bowl", [("G4", 6.35, 1.75, 0.50)])
        ),
    ),
}


def render_etude(
    etude_id: str,
    diphthong_bolt: float = 1.0,
    wrap_percussion_hinges: bool | None = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Renders any named étude at 44.1 kHz with exact Toggle-OFF = 0.0 flat-score parity."""
    if etude_id not in ETUDES:
        raise ValueError(f"Unknown etude_id: {etude_id}")
    spec = ETUDES[etude_id]
    use_wrap = spec.wrap_percussion_hinges if wrap_percussion_hinges is None else bool(wrap_percussion_hinges)
    wav, meta = render_orchestral_passage_with_percussion_wrap(
        list(spec.events),
        wrap_percussion_hinges=use_wrap,
        diphthong_bolt=float(diphthong_bolt),
    )
    out_meta: Dict[str, object] = {
        "etude_id": spec.id,
        "title": spec.title,
        "family_focus": spec.family_focus,
        "duration_s": round(len(wav) / SR, 2),
        "n_notes": len(spec.events),
        "diphthong_bolt": round(float(diphthong_bolt), 3),
        "wrap_percussion_hinges": use_wrap,
        **meta,
    }
    return wav, out_meta
