"""Da Vinci's Sound Deck — Zero-IP-Scraping Orchestral Physical-Manifold Engine & Playable Études."""
from .etudes import ETUDES, EtudeSpec, hz, render_etude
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

__all__ = [
    "SR",
    "NoteEvent",
    "synth_note_on_manifold",
    "render_orchestral_passage_with_percussion_wrap",
    "ETUDES",
    "EtudeSpec",
    "hz",
    "render_etude",
]
