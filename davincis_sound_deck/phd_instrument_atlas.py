#!/usr/bin/env python3
"""
PhD-Grounded Acoustic Manifold Atlas for Da Vinci's Sound Deck (30 Instruments, 6 Families).

Every instrument's dense local acoustic chart (body/bore formants, anti-resonance notches,
excitation mechanism, cultural sovereignty status, and controllable local-manifold parameters)
is explicitly grounded in peer-reviewed musical acoustics literature (pre-2009 root ancestors + modern PhDs).

Cultural Sovereignty & CARE / AIATSIS / ICIP Guardrail:
  For non-Western and Indigenous acoustic traditions (e.g., didgeridoo/yidaki, overtone throat
  singing, mbira, shakuhachi, sitar, singing bowls), this atlas models ONLY published, open
  physical acoustics equations (vocal-tract impedance, curved bridge mechanics, shell modes)
  with original non-ceremonial demonstrations. Sacred songs, restricted clan rhythms, and
  anything a community designates as closed ("not this") are strictly excluded.

Design principle (Theorem of Generality, Not Universality):
  - Sparse global prior: harmonic pitch + musical ADSR score (Toggle-OFF = 0.0).
  - Dense local acoustic chart: species/instrument-specific resonators, dips, excitation
    transients, and continuous physics (Helmholtz sawtooth, Benade tone-hole cutoff,
    Gilbert brass shock flare, Weinreich coupled-string double decay, Rossing modal bars).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class InstrumentPhDSpec:
    instrument: str
    family: str
    display_name: str
    phd_lineage: Tuple[str, ...]
    key_physics: str
    typical_range_hz: Tuple[float, float]
    # Body/bore resonator bank: (kind, f0_hz, Q, gain_db)
    body_filters: Tuple[Tuple[str, float, float, float], ...]
    # Signature verification band (lo_hz, hi_hz) distinguishing this local chart
    signature_band_hz: Tuple[float, float]
    # Explicit CARE / AIATSIS / ICIP sovereignty scope note
    sovereignty_scope: str = "OPEN_PHYSICAL_ACOUSTICS_ONLY_NO_RESTRICTED_REPERTOIRE"


PHD_INSTRUMENT_ATLAS: Dict[str, InstrumentPhDSpec] = {
    # ======================== 1. BOWED STRINGS (4) ========================
    "violin": InstrumentPhDSpec(
        instrument="violin",
        family="strings",
        display_name="Violin",
        phd_lineage=(
            "Hermann von Helmholtz (1863, stick-slip sawtooth corner)",
            "Max V. Mathews & J. Kohut (1973, wood-box resonances & vibrato AM)",
            "M. E. McIntyre, R. T. Schumacher & Jim Woodhouse (1983, JASA, bow-hair friction)",
            "Erik V. Jansson (1997, Violin Bridge Hill 2.4-3.2 kHz & A0/B1 modes)",
            "Carleen Maley Hutchins (1983); George Bissinger (2008); Claudia Fritz (CNRS)",
        ),
        key_physics="26-harmonic Helmholtz sawtooth + beta=1/9 bow-point comb + attenuated k=1 box radiation + 1.18 kHz mid-box dip + 2.7 kHz Bridge Hill + continuous rosin silk & 22 Hz bow-hair micro-jitter.",
        typical_range_hz=(196.0, 2637.0),
        body_filters=(
            ("highpass", 220.0, 0.85, 0.0),
            ("peak", 278.0, 6.5, 4.5),     # A0 f-hole Helmholtz air cavity
            ("peak", 465.0, 7.0, 3.0),     # B1- lower spruce/maple plate
            ("peak", 545.0, 7.5, 5.0),     # B1+ main wood corpus mode
            ("peak", 1180.0, 2.8, -8.0),   # Mid-box anti-resonance dip (separates from horn!)
            ("peak", 2700.0, 3.2, 12.0),   # Bridge Hill (Jansson 1997)
            ("peak", 5100.0, 2.4, 7.0),    # Spruce top-plate bow sheen
            ("lowpass", 9800.0, 0.72, 0.0),
        ),
        signature_band_hz=(1800.0, 4500.0),
    ),
    "viola": InstrumentPhDSpec(
        instrument="viola",
        family="strings",
        display_name="Viola",
        phd_lineage=(
            "Carleen Maley Hutchins (1983, Sci. Am., viola acoustic scaling & A0/B1 mismatch)",
            "Erik V. Jansson (1997); George Bissinger (2008); Jim Woodhouse (1983)",
            "Jurgen Meyer (2009, Acoustics and the Performance of Music, warm dark alto formant)",
        ),
        key_physics="Slightly undersized corpus relative to C3 pitch shifts A0/B1 up to 230/385 Hz with dark velvety 1.85 kHz Bridge Hill and rich nasal alto warmth.",
        typical_range_hz=(130.8, 1175.0),
        body_filters=(
            ("highpass", 130.0, 0.85, 0.0),
            ("peak", 230.0, 5.8, 5.0),     # Viola A0
            ("peak", 385.0, 6.2, 5.5),     # Viola B1 rich alto warmth
            ("peak", 820.0, 2.8, -6.5),    # Mid-corpus dip
            ("peak", 1850.0, 3.2, 9.5),    # Viola Bridge Hill (darker than violin)
            ("peak", 3700.0, 2.4, 5.0),    # Soft rosin sheen
            ("lowpass", 8000.0, 0.72, 0.0),
        ),
        signature_band_hz=(1300.0, 3200.0),
    ),
    "cello": InstrumentPhDSpec(
        instrument="cello",
        family="strings",
        display_name="Cello",
        phd_lineage=(
            "Hermann von Helmholtz (1863); Jim Woodhouse (1983)",
            "Neville H. Fletcher & Thomas D. Rossing (1991, cello A0 ~100 Hz & B1 ~195 Hz)",
            "Jurgen Meyer (2009); Colin Gough (2015, cello corpus & wolf-note coupling)",
        ),
        key_physics="Deep wooden chest resonance (A0 104 Hz, B1 205 Hz) with k=1 radiation attenuation, 480 Hz hollow wood dip (cutting horn bulge), and singing 1.18/2.65 kHz Bridge Hill bow grit.",
        typical_range_hz=(65.4, 659.0),
        body_filters=(
            ("highpass", 72.0, 0.85, 0.0),
            ("peak", 104.0, 5.5, 3.5),     # Cello A0 air cavity
            ("peak", 205.0, 6.0, 4.5),     # Cello B1 wood body
            ("peak", 480.0, 2.6, -6.5),    # Mid-hollow dip (prevents French horn mud!)
            ("peak", 1180.0, 3.0, 9.5),    # Cello Bridge Hill
            ("peak", 2650.0, 2.4, 8.5),    # Upper bow-rosin grit
            ("lowpass", 7200.0, 0.72, 0.0),
        ),
        signature_band_hz=(900.0, 3200.0),
    ),
    "double_bass": InstrumentPhDSpec(
        instrument="double_bass",
        family="strings",
        display_name="Double Bass",
        phd_lineage=(
            "Anders Askenfelt (1982, KTH Stockholm, double bass modal & bow-force acoustics)",
            "Fletcher & Rossing (1991); Colin Gough (2015); Jurgen Meyer (2009)",
        ),
        key_physics="Heavy low-tension strings with strong rosin bite on slow bow onset, massive A0 (64 Hz) & B1 (118 Hz) wood resonances, and woody 580 Hz bridge projection.",
        typical_range_hz=(41.2, 246.9),
        body_filters=(
            ("highpass", 38.0, 0.85, 0.0),
            ("peak", 64.0, 4.8, 5.5),      # Double Bass A0
            ("peak", 118.0, 5.0, 5.0),     # B1 wood plate
            ("peak", 290.0, 2.5, -5.0),    # Mid dip
            ("peak", 620.0, 2.8, 7.5),     # Bass bridge growl
            ("peak", 1450.0, 2.2, 5.5),    # Rosin string grit
            ("lowpass", 4200.0, 0.72, 0.0),
        ),
        signature_band_hz=(450.0, 1800.0),
    ),

    # ======================== 2. WOODWINDS (5) ========================
    "flute": InstrumentPhDSpec(
        instrument="flute",
        family="woodwinds",
        display_name="Concert Flute",
        phd_lineage=(
            "Arthur H. Benade (1976, Fundamentals of Musical Acoustics)",
            "Benoit Fabre & Avraham Hirschberg (2000, Acustica, jet-drive edge-tone aeroacoustics)",
            "Joe Wolfe & John Smith (UNSW Sydney, flute acoustic impedance & register overblow)",
            "Neville H. Fletcher & Thomas D. Rossing (1991)",
        ),
        key_physics="Fabre-Hirschberg edge-tone octave-overblow chiff (2*f0 spikes in first 35 ms before f0 locks) + continuous airy jet breath turbulence (1.8-6 kHz) + pure low-order open-pipe harmonics.",
        typical_range_hz=(261.6, 2093.0),
        body_filters=(
            ("highpass", 220.0, 0.80, 0.0),
            ("peak", 560.0, 1.8, 2.5),
            ("peak", 1950.0, 2.0, 3.0),    # Airy jet brilliance
            ("peak", 4200.0, 1.6, 2.5),    # Embouchure breath air
            ("lowpass", 7200.0, 0.72, 0.0),
        ),
        signature_band_hz=(1800.0, 5500.0),
    ),
    "clarinet": InstrumentPhDSpec(
        instrument="clarinet",
        family="woodwinds",
        display_name="Bb Clarinet",
        phd_lineage=(
            "Arthur H. Benade (1976, tone-hole lattice cutoff frequency f_c ~ 1.5 kHz)",
            "Joe Wolfe & John Smith (UNSW Sydney, clarinet bore impedance & chalumeau/clarion transition)",
            "Jean Kergomard & Philippe Guillemain (LMA CNRS, cylindrical reed waveguides)",
            "Jurgen Meyer (2009)",
        ),
        key_physics="Stopped cylindrical bore suppresses EVEN harmonics strictly below Benade's 1.5 kHz tone-hole cutoff while smoothly admitting even harmonics above 1.5 kHz (woody hollow chalumeau without square-wave buzz).",
        typical_range_hz=(146.8, 1568.0),
        body_filters=(
            ("highpass", 130.0, 0.80, 0.0),
            ("peak", 390.0, 2.0, 4.0),     # Woody chalumeau core
            ("peak", 1480.0, 2.8, 5.5),    # Benade tone-hole cutoff radiation peak
            ("peak", 3200.0, 2.2, 2.5),
            ("lowpass", 4600.0, 0.74, 0.0),
        ),
        signature_band_hz=(1100.0, 2400.0),
    ),
    "oboe": InstrumentPhDSpec(
        instrument="oboe",
        family="woodwinds",
        display_name="Oboe",
        phd_lineage=(
            "Jurgen Meyer (2009, iconic twin double-reed formants at 1.1 kHz & 2.85 kHz)",
            "Arthur H. Benade (1976); Fletcher & Rossing (1991)",
            "Joe Wolfe & John Smith (UNSW Sydney, conical double-reed impedance); Andre Almeida (UNSW)",
        ),
        key_physics="Narrow conical double-reed bore with weakened fundamental k=1, sharp twin fixed formants (1.12 kHz nasal core + 2.85 kHz singing brilliance), and brief double-reed crow onset.",
        typical_range_hz=(233.1, 1568.0),
        body_filters=(
            ("highpass", 210.0, 0.85, 0.0),
            ("peak", 1120.0, 3.8, 9.0),    # Primary conical double-reed formant (Meyer 2009)
            ("peak", 1850.0, 2.4, -4.0),   # Inter-formant valley
            ("peak", 2850.0, 3.4, 7.5),    # Upper singing nasal brilliance
            ("lowpass", 5400.0, 0.74, 0.0),
        ),
        signature_band_hz=(950.0, 3400.0),
    ),
    "bassoon": InstrumentPhDSpec(
        instrument="bassoon",
        family="woodwinds",
        display_name="Bassoon",
        phd_lineage=(
            "Jurgen Meyer (2009, fixed bassoon formants ~460 Hz & 1.2 kHz)",
            "Fletcher & Rossing (1991); Arthur H. Benade (1976); Andre Almeida & Joe Wolfe (UNSW)",
        ),
        key_physics="Long folded conical double-reed bore: attenuated fundamental below 150 Hz, rich nasal woody main formant at 470 Hz + secondary 1.18 kHz buzz, crisp double-reed articulation.",
        typical_range_hz=(58.3, 523.2),
        body_filters=(
            ("highpass", 55.0, 0.85, 0.0),
            ("peak", 470.0, 3.4, 8.5),     # Woody bassoon main formant (Meyer 2009)
            ("peak", 1180.0, 3.0, 6.0),    # Reedy singing upper formant
            ("lowpass", 2800.0, 0.72, 0.0),
        ),
        signature_band_hz=(360.0, 1450.0),
    ),
    "saxophone": InstrumentPhDSpec(
        instrument="saxophone",
        family="woodwinds",
        display_name="Alto / Tenor Saxophone",
        phd_lineage=(
            "Arthur H. Benade (1976, wide conical single-reed acoustics)",
            "Gary Scavone (McGill University, saxophone waveguide & vocal-tract coupling)",
            "Joe Wolfe, John Smith & Jer Ming Chen (UNSW Sydney, saxophone impedance & altissimo)",
        ),
        key_physics="Wide conical single-reed bore supports full even+odd harmonics, warm velvety 640 Hz body + expressive 1.65 kHz brassy-reed edge, continuous subtle reed air, and vocal pitch scoop.",
        typical_range_hz=(138.6, 880.0),
        body_filters=(
            ("highpass", 115.0, 0.80, 0.0),
            ("peak", 640.0, 2.4, 6.5),     # Velvety conical horn-reed body
            ("peak", 1680.0, 2.8, 6.0),    # Expressive reed singing presence
            ("peak", 3300.0, 2.2, 3.0),    # Subtle metallic-reed air
            ("lowpass", 5200.0, 0.72, 0.0),
        ),
        signature_band_hz=(500.0, 2200.0),
    ),

    # ======================== 3. BRASS (4) ========================
    "horn": InstrumentPhDSpec(
        instrument="horn",
        family="brass",
        display_name="French Horn",
        phd_lineage=(
            "Jean-Claude Risset (1969, brass velocity-coupled harmonic onset delay)",
            "Jurgen Meyer (2009, backward-facing wide flared bell damping >1.5 kHz)",
            "Murray Campbell, Clive Greated & Joel Gilbert (Edinburgh / CNRS Le Mans, horn acoustics)",
        ),
        key_physics="Long conical narrow bore + hand-in-bell backward radiation strongly damps >1.5 kHz, producing velvety golden low-mid warmth (340/750 Hz) with smooth late brassy bloom only at fortissimo.",
        typical_range_hz=(87.3, 698.5),
        body_filters=(
            ("highpass", 75.0, 0.80, 0.0),
            ("peak", 340.0, 2.0, 5.5),     # Golden French horn chest core
            ("peak", 760.0, 2.2, 2.5),
            ("lowpass", 1550.0, 0.72, 0.0),
        ),
        signature_band_hz=(150.0, 900.0),
    ),
    "trumpet": InstrumentPhDSpec(
        instrument="trumpet",
        family="brass",
        display_name="Bb Trumpet",
        phd_lineage=(
            "Jean-Claude Risset (1969, dynamic brass spectral flare)",
            "Joel Gilbert, Murray Campbell & Arnold Myers (CNRS Le Mans / Edinburgh, nonlinear cuivre shock waves)",
            "Arthur H. Benade (1976); Jurgen Meyer (2009, directional bell beaming >1.2 kHz)",
        ),
        key_physics="Cylindrical bore drives nonlinear Gilbert-Campbell shock-wave steepening at high velocity: sharp delayed upper harmonics (1.2-5.5 kHz), crisp lip-buzz onset, directional bell sting.",
        typical_range_hz=(164.8, 1046.5),
        body_filters=(
            ("highpass", 155.0, 0.85, 0.0),
            ("peak", 1240.0, 2.6, 6.5),    # Trumpet bell brilliance formant
            ("peak", 2600.0, 2.8, 5.5),    # Cuivre brassy sting
            ("lowpass", 5800.0, 0.76, 0.0),
        ),
        signature_band_hz=(1100.0, 3800.0),
    ),
    "trombone": InstrumentPhDSpec(
        instrument="trombone",
        family="brass",
        display_name="Tenor Trombone",
        phd_lineage=(
            "Joel Gilbert & Murray Campbell (nonlinear shock propagation in cylindrical slide bore)",
            "Arthur H. Benade (1976); Jurgen Meyer (2009); Jean-Claude Risset (1969)",
        ),
        key_physics="Long cylindrical slide bore creates dramatic nonlinear brassy flare at forte (520 Hz core + 1.45 kHz brass bite) and warm dark noble sustain at piano.",
        typical_range_hz=(82.4, 523.2),
        body_filters=(
            ("highpass", 70.0, 0.80, 0.0),
            ("peak", 520.0, 2.4, 5.5),
            ("peak", 1450.0, 2.4, 4.5),    # Cylindrical brass bite
            ("lowpass", 3400.0, 0.72, 0.0),
        ),
        signature_band_hz=(400.0, 2000.0),
    ),
    "tuba": InstrumentPhDSpec(
        instrument="tuba",
        family="brass",
        display_name="Concert Tuba",
        phd_lineage=(
            "Arnold Myers & Murray Campbell (University of Edinburgh, wide conical bass brass classification)",
            "Arthur H. Benade (1976); Jurgen Meyer (2009)",
        ),
        key_physics="Very wide conical bore suppresses shock-wave harshness and beams warm deep 180-500 Hz pedal warmth with slow rounded lip-buzz bloom.",
        typical_range_hz=(43.7, 349.2),
        body_filters=(
            ("highpass", 36.0, 0.80, 0.0),
            ("peak", 210.0, 1.9, 6.0),     # Deep velvet tuba core
            ("peak", 490.0, 2.0, 2.5),
            ("lowpass", 1150.0, 0.70, 0.0),
        ),
        signature_band_hz=(60.0, 550.0),
    ),

    # ======================== 4. PLUCKED & STRUCK STRINGS (4 — NEW!) ========================
    "piano": InstrumentPhDSpec(
        instrument="piano",
        family="plucked_struck",
        display_name="Concert Grand Piano",
        phd_lineage=(
            "Neville H. Fletcher (1964, JASA, piano string stiffness inharmonicity B*k^2)",
            "Gabriel Weinreich (1977, JASA, coupled unison strings two-stage prompt+aftersound decay)",
            "Anders Askenfelt & Erik V. Jansson (1990-1993, KTH Stockholm, nonlinear felt hammer contact)",
            "Antoine Chaigne & Anders Askenfelt (1994, JASA, time-domain struck string model)",
        ),
        key_physics="Stiff-string stretched partials f_k = k*f0*sqrt(1 + B*k^2) + Weinreich 3-string unison beating & two-stage decay (fast prompt attack + slow singing aftersound) + velocity-coupled felt hammer brightness + spruce soundboard.",
        typical_range_hz=(27.5, 4186.0),
        body_filters=(
            ("highpass", 32.0, 0.80, 0.0),
            ("peak", 180.0, 1.8, 3.5),     # Spruce soundboard bass warmth
            ("peak", 920.0, 2.0, 3.0),     # Mid-register clarity
            ("peak", 2800.0, 2.2, 2.5),    # Hammer felt brilliance
            ("lowpass", 8200.0, 0.72, 0.0),
        ),
        signature_band_hz=(180.0, 3500.0),
    ),
    "harp": InstrumentPhDSpec(
        instrument="harp",
        family="plucked_struck",
        display_name="Concert Pedal Harp",
        phd_lineage=(
            "Jean-Loic Le Carrou, Francois Gautier & Emmanuel Foltete (Sorbonne / Institut d'Alembert, concert harp A0/T1 soundboard coupling)",
            "Neville H. Fletcher & Thomas D. Rossing (1991, plucked string beta-comb & gut damping)",
            "Kevin Karplus & Alex Strong (1983); Julius O. Smith III (Stanford CCRMA)",
        ),
        key_physics="Soft finger pluck near beta=0.28 suppresses every 3rd-4th partial for crystalline rounded warmth, rapid upper-harmonic damping with long singing fundamental, and coupled A0/T1 soundbox resonance.",
        typical_range_hz=(65.4, 3136.0),
        body_filters=(
            ("highpass", 65.0, 0.80, 0.0),
            ("peak", 175.0, 3.2, 4.5),     # Harp A0 soundbox air mode (Le Carrou)
            ("peak", 380.0, 3.0, 4.0),     # T1 spruce soundboard mode
            ("peak", 1600.0, 2.0, 2.0),    # Crystalline gut shimmer
            ("lowpass", 5800.0, 0.72, 0.0),
        ),
        signature_band_hz=(250.0, 2500.0),
    ),
    "guitar": InstrumentPhDSpec(
        instrument="guitar",
        family="plucked_struck",
        display_name="Classical Nylon Guitar",
        phd_lineage=(
            "Bernard E. Richardson (Cardiff University, classical guitar coupled T(1,1) air-top plate modes)",
            "Erik V. Jansson (1971); Neville H. Fletcher & Thomas D. Rossing (1991)",
            "Matti Karjalainen & Vesa Valimaki (Aalto University, plucked nylon guitar waveguide modeling)",
        ),
        key_physics="Nylon string plucked near soundhole (beta=0.18) with sharp nail-click transient, strong coupled A0 (98 Hz) + T(1,1) spruce top (205 Hz) wood body, and progressive high-harmonic damping.",
        typical_range_hz=(82.4, 987.8),
        body_filters=(
            ("highpass", 75.0, 0.85, 0.0),
            ("peak", 98.0, 5.2, 5.5),      # Guitar soundhole Helmholtz A0 (Richardson)
            ("peak", 205.0, 4.8, 5.0),     # T(1,1) main spruce top resonance
            ("peak", 440.0, 3.2, 2.5),     # Back/top secondary mode
            ("peak", 2400.0, 2.2, 3.5),    # Fingernail pluck presence
            ("lowpass", 6400.0, 0.72, 0.0),
        ),
        signature_band_hz=(180.0, 3000.0),
    ),
    "harpsichord": InstrumentPhDSpec(
        instrument="harpsichord",
        family="plucked_struck",
        display_name="Harpsichord",
        phd_lineage=(
            "Neville H. Fletcher (1977, JASA, harpsichord plectrum pluck & bridge coupling)",
            "Vesa Valimaki, Henri Penttinen & Mikael Laurson (Aalto University, harpsichord plectrum & jack return)",
            "Edward L. Kottick (University of Iowa, harpsichord acoustics)",
        ),
        key_physics="Stiff quill plectrum plucks very close to bridge (beta=0.11), unleashing brilliant metallic upper harmonics up to 10 kHz, crisp jack-pluck transient, and zero velocity-dynamics compression.",
        typical_range_hz=(65.4, 2093.0),
        body_filters=(
            ("highpass", 90.0, 0.85, 0.0),
            ("peak", 320.0, 2.5, 2.5),
            ("peak", 2100.0, 2.4, 6.0),    # Bright metallic wire projection
            ("peak", 4800.0, 2.2, 6.5),    # Quill-pluck crisp treble sparkle
            ("lowpass", 10500.0, 0.74, 0.0),
        ),
        signature_band_hz=(2000.0, 8000.0),
    ),

    # ======================== 5. PERCUSSION (6 — ADDED VIBRAPHONE & TUBULAR BELLS!) ========================
    "timpani": InstrumentPhDSpec(
        instrument="timpani",
        family="percussion",
        display_name="Concert Timpani",
        phd_lineage=(
            "Lord Rayleigh (1877, Theory of Sound, circular membrane Bessel ratios 1:1.594:2.136:2.296)",
            "Thomas D. Rossing (1982, kettle air-loading harmonizing modes toward 1:1.5:2.0:2.5)",
            "Antoine Chaigne & Patrick Rucz (ENSTA Paris, time-domain timpani acoustics); Perry R. Cook (1997)",
        ),
        key_physics="Air-loaded circular membrane over copper kettle shifts preferred modes near harmonic 1:1.5:2.0 ratios with characteristic tension-release pitch drop after mallet strike.",
        typical_range_hz=(73.4, 220.0),
        body_filters=(
            ("highpass", 55.0, 0.80, 0.0),
            ("peak", 145.0, 2.2, 5.0),     # Copper kettle cavity
            ("lowpass", 1450.0, 0.72, 0.0),
        ),
        signature_band_hz=(70.0, 450.0),
    ),
    "marimba": InstrumentPhDSpec(
        instrument="marimba",
        family="percussion",
        display_name="Rosewood Marimba",
        phd_lineage=(
            "Thomas D. Rossing (1976, 2000, Science of Percussion Instruments, arch-cut 1:4:10 bar tuning)",
            "Antoine Chaigne & Vincent Doutaut (1997, JASA, wooden bar & tube resonator physics)",
            "Perry R. Cook (1997, PhISM)",
        ),
        key_physics="Deeply undercut rosewood bar tunes 2nd bending mode to exact 4.0*f0 (2 octaves) with warm tubular resonator sustaining the fundamental while upper wood thump decays rapidly.",
        typical_range_hz=(130.8, 2093.0),
        body_filters=(
            ("highpass", 100.0, 0.80, 0.0),
            ("peak", 520.0, 1.9, 4.5),     # Rosewood bar + tuned resonator warmth
            ("lowpass", 3600.0, 0.72, 0.0),
        ),
        signature_band_hz=(220.0, 1800.0),
    ),
    "vibraphone": InstrumentPhDSpec(
        instrument="vibraphone",
        family="percussion",
        display_name="Vibraphone",
        phd_lineage=(
            "Thomas D. Rossing (2000, aluminum arch-cut bar 1:4:10 modes & butterfly-valve tremolo)",
            "Fletcher & Rossing (1991); Perry R. Cook (1997)",
        ),
        key_physics="Low-damping aluminum bar (1 : 4.0 : 9.98 ratios) rings with crystalline long sustain modulated by motorized 5.5 Hz butterfly-valve tremolo inside the resonator tubes.",
        typical_range_hz=(174.6, 1397.0),
        body_filters=(
            ("highpass", 150.0, 0.80, 0.0),
            ("peak", 750.0, 1.8, 3.0),
            ("peak", 2600.0, 2.0, 2.5),    # Metallic bell-bar clarity
            ("lowpass", 6200.0, 0.72, 0.0),
        ),
        signature_band_hz=(350.0, 3200.0),
    ),
    "tubular_bells": InstrumentPhDSpec(
        instrument="tubular_bells",
        family="percussion",
        display_name="Tubular Bells (Chimes)",
        phd_lineage=(
            "Thomas D. Rossing & Robert Perrin (1987, Applied Acoustics, chime virtual strike-tone modes)",
            "Lord Rayleigh (1890, bell partial physics); Fletcher & Rossing (1991)",
        ),
        key_physics="Hollow brass tube modes (0.50, 1.00, 1.50, 2.00, 2.76, 3.76) produce the classic cathedral virtual strike-tone illusion with long metallic shimmer.",
        typical_range_hz=(261.6, 1046.5),
        body_filters=(
            ("highpass", 180.0, 0.80, 0.0),
            ("peak", 1450.0, 2.2, 4.5),    # Brass chime strike brilliance
            ("peak", 3600.0, 2.0, 4.0),
            ("lowpass", 9200.0, 0.74, 0.0),
        ),
        signature_band_hz=(900.0, 5000.0),
    ),
    "snare": InstrumentPhDSpec(
        instrument="snare",
        family="percussion",
        display_name="Brushed / Concert Snare",
        phd_lineage=(
            "Thomas D. Rossing, I. Bork, H. Zhao & D. O. Fystrom (1992, JASA, acoustics of snare drums)",
            "Perry R. Cook (1997, PhISM stochastic snare-wire excitation)",
        ),
        key_physics="Coupled batter/snare membranes plus stochastic metal snare-wire rattle burst (2.4-6.5 kHz) with sharp transient envelope.",
        typical_range_hz=(160.0, 350.0),
        body_filters=(
            ("highpass", 160.0, 0.75, 0.0),
            ("peak", 2400.0, 1.8, 4.5),    # Snare wire buzz band
            ("lowpass", 8200.0, 0.75, 0.0),
        ),
        signature_band_hz=(1800.0, 6500.0),
    ),
    "cymbal": InstrumentPhDSpec(
        instrument="cymbal",
        family="percussion",
        display_name="Suspended Bronze Cymbal",
        phd_lineage=(
            "Thomas D. Rossing & R. B. Shepherd (1983, JASA, acoustics of cymbals)",
            "Cyril Touze & Antoine Chaigne (2000, ENSTA Paris, nonlinear energy cascade to broadband shimmer)",
            "Perry R. Cook (1997, PhISM)",
        ),
        key_physics="Thin bronze plate transitions via Touze-Chaigne nonlinear modal coupling from metallic partials into dense silky high-frequency shimmer (3-9 kHz).",
        typical_range_hz=(350.0, 1200.0),
        body_filters=(
            ("highpass", 650.0, 0.75, 0.0),
            ("peak", 4400.0, 1.6, 4.0),    # Bronze shimmer core
            ("lowpass", 10200.0, 0.75, 0.0),
        ),
        signature_band_hz=(3000.0, 9500.0),
    ),

    # ======================== 6. WORLD, NON-STANDARD & EXTENDED VOCAL PHYSICS (7 — NEW!) ========================
    "didgeridoo": InstrumentPhDSpec(
        instrument="didgeridoo",
        family="world_and_extended",
        display_name="Vocal-Tract Drone Tube (Didgeridoo Physics)",
        phd_lineage=(
            "Alex Tarnopolsky, Neville H. Fletcher, Lloyd Hollenberg, Benjamin Lange, John Smith & Joe Wolfe (2005, Nature 436:39; JASA 2006 — vocal-tract impedance minima carve moving spectral formants)",
            "Neville H. Fletcher (1996, Australian J. Phys., lip-reed conical drone tube acoustics)",
        ),
        key_physics="Low lip-reed drone (~68-82 Hz) coupled directly to the player's vocal tract: vocal-tract impedance minima carve dramatic sweeping vowel-formant diphthongs (700-2,400 Hz) while lip-buzz pulses drive rich harmonics up to 4 kHz.",
        typical_range_hz=(55.0, 110.0),
        body_filters=(
            ("highpass", 48.0, 0.80, 0.0),
            ("peak", 74.0, 3.2, 5.5),       # Wooden tube fundamental drone
            ("peak", 480.0, 2.2, -5.0),     # Vocal-tract impedance anti-resonance notch
            ("peak", 1350.0, 3.6, 9.0),     # Active vocal-tract formant passband (Tarnopolsky et al. 2005)
            ("peak", 2450.0, 3.0, 6.5),     # Upper tongue-constriction formant brilliance
            ("lowpass", 4800.0, 0.72, 0.0),
        ),
        signature_band_hz=(900.0, 3000.0),
        sovereignty_scope="AIATSIS_ICIP_PHYSICS_ONLY: Models published UNSW/Nature 2005 vocal-tract drone acoustics only; excludes all Yolngu ceremonial songs, clan rhythms, and restricted repertoire.",
    ),
    "khoomei_overtone_voice": InstrumentPhDSpec(
        instrument="khoomei_overtone_voice",
        family="world_and_extended",
        display_name="Biphonic Overtone Voice (Khoomei Physics)",
        phd_lineage=(
            "Theodore C. Levin & Michael E. Edgerton (1999, Scientific American 281:80-87 — Tuvan biphonic overtone acoustics)",
            "Ken-Ichi Sakakibara, Hiroshi Imagawa, Seiji Niimi & Johan Sundberg (KTH Stockholm — double-cavity vocal-tract filtering)",
            "Bernard Lortat-Jacob & Tran Quang Hai (CNRS — overtone singing harmonics)",
        ),
        key_physics="Simultaneous glottal fundamental drone (~110-140 Hz) plus a razor-sharp vocal-tract resonance (Q ~ 16-24) isolating a single high harmonic (k = 6..12, 700-1,800 Hz) as a clear whistling melody above the drone.",
        typical_range_hz=(90.0, 180.0),
        body_filters=(
            ("highpass", 75.0, 0.80, 0.0),
            ("peak", 125.0, 2.5, 4.0),      # Glottal drone body
            ("peak", 520.0, 2.2, -7.0),     # Suppressed mid-spectrum separating drone from whistling overtone!
            ("peak", 1320.0, 4.5, 8.5),     # Focused double-cavity overtone window
            ("lowpass", 5200.0, 0.72, 0.0),
        ),
        signature_band_hz=(700.0, 2400.0),
        sovereignty_scope="OPEN_BIOMECHANICAL_OVERTONE_PHYSICS: Generic biphonic glottal+tract physics; excludes sacred/lineage-restricted ceremonial chants.",
    ),
    "sitar": InstrumentPhDSpec(
        instrument="sitar",
        family="world_and_extended",
        display_name="Curved-Bridge Plucked String (Sitar Jawari)",
        phd_lineage=(
            "C. V. Raman (1921, Proc. Indian Assoc. Cult. Sci., tanpura/sitar grazing-bridge harmonics)",
            "R. Burridge, J. Kappraff & C. Morshedi (1982, SIAM J. Appl. Math. 42:1231 — one-sided parabolic jawari bridge constraint)",
            "Siddharth, Vesa Valimaki & Julius O. Smith III (Stanford CCRMA — nonlinear jawari waveguide & taraf sympathetic shimmer)",
        ),
        key_physics="Parabolic jawari bridge wraps/unwraps against the plucked wire, transferring energy INTO upper harmonics (1.5-6 kHz) AFTER onset (late-blooming metallic buzz) plus sympathetic taraf resonance & meend pitch glide.",
        typical_range_hz=(110.0, 880.0),
        body_filters=(
            ("highpass", 95.0, 0.80, 0.0),
            ("peak", 240.0, 2.6, 3.5),      # Tumba gourd resonance
            ("peak", 1850.0, 2.8, 7.5),     # Jawari grazing-bridge upper-harmonic bloom
            ("peak", 3850.0, 2.4, 7.0),     # Metallic taraf sympathetic shimmer
            ("lowpass", 8800.0, 0.72, 0.0),
        ),
        signature_band_hz=(1500.0, 6000.0),
    ),
    "shakuhachi": InstrumentPhDSpec(
        instrument="shakuhachi",
        family="world_and_extended",
        display_name="Notched End-Blown Bamboo Flute (Shakuhachi)",
        phd_lineage=(
            "Yoshinori Ando (1986, J. Acoust. Soc. Jpn., shakuhachi bore & utaguchi edge acoustics)",
            "Neville H. Fletcher & Thomas D. Rossing (1991, end-blown notched flute aeroacoustics)",
            "Joe Wolfe & John Smith (UNSW Sydney — bamboo bore impedance & meri/kari pitch-timbre bending)",
        ),
        key_physics="Wide open utaguchi bamboo edge creates rich muraiki breath-jet turbulence (1.6-5.5 kHz) coupled to expressive meri/kari pitch-bend diphthongs (up to +-100 cents) and warm hollow bamboo odd-tilted harmonics.",
        typical_range_hz=(261.6, 1568.0),
        body_filters=(
            ("highpass", 220.0, 0.80, 0.0),
            ("peak", 580.0, 2.0, 4.0),      # Hollow bamboo body core
            ("peak", 1650.0, 2.2, 4.5),     # Utaguchi edge-tone projection
            ("peak", 3400.0, 1.5, 5.5),     # Muraiki breath-jet wind halo
            ("lowpass", 7400.0, 0.72, 0.0),
        ),
        signature_band_hz=(1500.0, 5500.0),
    ),
    "kalimba_mbira": InstrumentPhDSpec(
        instrument="kalimba_mbira",
        family="world_and_extended",
        display_name="Cantilevered Tine Lamellophone (Kalimba / Mbira)",
        phd_lineage=(
            "Thomas D. Rossing (2000, Science of Percussion Instruments, clamped-free bar ratios 1.00 : 6.27 : 17.55)",
            "Andrew Tracey & Paul Berliner (ethnomusicology & acoustics of African lamellophones & buzzers)",
        ),
        key_physics="Clamped cantilevered metal tine rings with unmistakable non-harmonic 6.27*f0 metallic click on onset over a pure singing fundamental resonated by a warm 320 Hz wood/gourd cavity + subtle bottle-cap buzz shimmer.",
        typical_range_hz=(196.0, 1397.0),
        body_filters=(
            ("highpass", 150.0, 0.80, 0.0),
            ("peak", 320.0, 2.8, 5.5),      # Wood/gourd resonator cavity
            ("peak", 2600.0, 2.0, 4.5),     # Clamped-tine 6.27x metallic plink & buzz ring
            ("lowpass", 7800.0, 0.72, 0.0),
        ),
        signature_band_hz=(250.0, 4000.0),
    ),
    "singing_bowl": InstrumentPhDSpec(
        instrument="singing_bowl",
        family="world_and_extended",
        display_name="Coupled-Doublet Bronze Shell (Singing Bowl)",
        phd_lineage=(
            "Octavio Inacio, Luis L. Henrique & Jose Antunes (2006, Acta Acustica united with Acustica, singing bowl modal dynamics)",
            "Denis Terwagne & John W. M. Bush (2011, Nonlinearity 24:R51-R66, MIT — Tibetan singing bowl acoustics & Faraday modes)",
        ),
        key_physics="Near-degenerate bronze shell mode doublets (1.00, 2.76, 5.40, each split by 2.4-4.8 Hz rim asymmetry) create hypnotic slow acoustic beating with long singing decay and zero harshness.",
        typical_range_hz=(180.0, 880.0),
        body_filters=(
            ("highpass", 140.0, 0.80, 0.0),
            ("peak", 520.0, 2.2, 3.5),
            ("peak", 1650.0, 2.4, 4.5),     # Bronze upper rim ring
            ("lowpass", 6800.0, 0.72, 0.0),
        ),
        signature_band_hz=(300.0, 3500.0),
    ),
    "yodel_register_flip": InstrumentPhDSpec(
        instrument="yodel_register_flip",
        family="world_and_extended",
        display_name="Biomechanical M1<->M2 Register Flip (Yodel Physics)",
        phd_lineage=(
            "Ingo R. Titze (NCVS, Principles of Voice Production — nonlinear glottal register bifurcation M1 chest <-> M2 falsetto)",
            "Christian T. Herbst (University of Vienna, electroglottography of laryngeal register breaks)",
            "Johan Sundberg (KTH Stockholm — vocal tract formant tracking across registers)",
        ),
        key_physics="Abrupt 15 ms biomechanical glottal jump from rich chest voice M1 (warm 12-harmonic vowel spectrum at f0) up a major sixth/octave into airy flute-like falsetto M2 (pure low-harmonic spectrum at 1.68*f0) and back.",
        typical_range_hz=(140.0, 440.0),
        body_filters=(
            ("highpass", 110.0, 0.80, 0.0),
            ("peak", 680.0, 3.2, 6.0),      # Open-throat F1 vowel formant
            ("peak", 1350.0, 3.0, 4.5),     # F2 vowel projection
            ("peak", 2950.0, 3.0, 4.5),     # Singer's formant cluster (Sundberg)
            ("lowpass", 6200.0, 0.72, 0.0),
        ),
        signature_band_hz=(400.0, 3200.0),
    ),
}


def list_instruments_by_family() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for name, spec in PHD_INSTRUMENT_ATLAS.items():
        out.setdefault(spec.family, []).append(name)
    return out
