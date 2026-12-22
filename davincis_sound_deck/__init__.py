"""Da Vinci's Sound Deck — Zero-IP-Scraping Orchestral Physical-Manifold Engine, Foveal Gauge & Babel Fish."""
from .babel_fish_deck import (
    CONSENTED_VOICES,
    LANGUAGE_CHARTS,
    PROSODY_SCAFFOLDS,
    VoiceProfile,
    render_audiobook_dialogue,
    render_babel_fish_utterance,
    verify_voice_consent,
)
from .etudes import ETUDES, EtudeSpec, hz, render_etude
from .foveal_fusion_gauge import (
    evaluate_foveal_fusion,
    extract_foveal_signature,
    fuse_with_foveal_gauge,
    gauge_instrument_pair,
    plomp_levelt_roughness,
)
from .multi_filter_atlas import (
    INSTRUMENT_BODY_FILTERS,
    apply_body_resonator_bank,
    apply_chamber_air_reflections,
    shape_attack_band_noise,
)
from .orchestral_manifold import (
    SR,
    NoteEvent,
    render_orchestral_passage_with_percussion_wrap,
    synth_note_on_manifold,
)
from .phd_instrument_atlas import (
    PHD_INSTRUMENT_ATLAS,
    InstrumentPhDSpec,
    list_instruments_by_family,
)

__all__ = [
    "SR",
    "NoteEvent",
    "synth_note_on_manifold",
    "render_orchestral_passage_with_percussion_wrap",
    "PHD_INSTRUMENT_ATLAS",
    "InstrumentPhDSpec",
    "list_instruments_by_family",
    "ETUDES",
    "EtudeSpec",
    "hz",
    "render_etude",
    "extract_foveal_signature",
    "plomp_levelt_roughness",
    "evaluate_foveal_fusion",
    "fuse_with_foveal_gauge",
    "gauge_instrument_pair",
    "VoiceProfile",
    "CONSENTED_VOICES",
    "LANGUAGE_CHARTS",
    "PROSODY_SCAFFOLDS",
    "verify_voice_consent",
    "render_babel_fish_utterance",
    "render_audiobook_dialogue",
]
