"""Globalized Dicke Switch Fusion Engine (R. H. Dicke 1946 -> Cross-Modal Art & Sound UX)."""
from .dicke_switch import (
    PRESETS,
    DickeFusionPreset,
    dicke_fuse_audio_handoff,
    dicke_fuse_hf_visual,
)

__all__ = [
    "PRESETS",
    "DickeFusionPreset",
    "dicke_fuse_hf_visual",
    "dicke_fuse_audio_handoff",
]
