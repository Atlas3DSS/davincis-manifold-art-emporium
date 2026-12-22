#!/usr/bin/env python3
"""
Da Vinci's Manifold Art Emporium — Drop-In ComfyUI Custom Node Suite (8 Nodes).

Every single physical-manifold authoring tool gets its own ComfyUI node with:
  - `ui_mode`: "zero_chrome" (3-dial artist preset mode) OR "power_user" (full knee dials)
  - Bit-exact `Toggle-OFF = 0.0` (strength=0.0 or dicke_polarity=0.0 -> 0.0 passthrough diff)
  - Zero scraped artist IP, zero external network calls, pure physical-manifold math + ~27 KB Bolts!

Nodes exported:
  1. DaVinci_Framer4Mat_OpticalBlend_Node
  2. DaVinci_KubelkaMunk_PigmentMix_Node
  3. DaVinci_PlatonicStyleControl_Node
  4. DaVinci_DickeSwitch_Fusion_Node         (Globalized Dicke Switch Fusion UX Tool!)
  5. DaVinci_MoltAndBolt_KeyManager_Node     (6-gon 3.0-bpw .key.xz Bolt/Molt manager!)
  6. DaVinci_SoundDeck_OrchestralVoice_Node  (Woodwinds, Brass, Strings w/ Acoustic Diphthongs!)
  7. DaVinci_SoundDeck_PercussionWrap_Node   (Multi-DOF PhISM Percussion-Wrap Hinge!)
  8. DaVinci_SoundDeck_FullSymphony_Node     (Complete 4-Family Orchestral Manifold Renderer!)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from davincis_dicke_fusion.dicke_switch import PRESETS, dicke_fuse_audio_handoff, dicke_fuse_hf_visual
from davincis_sound_deck.babel_fish_deck import (
    CONSENTED_VOICES,
    LANGUAGE_CHARTS,
    PROSODY_SCAFFOLDS,
    render_audiobook_dialogue,
    render_babel_fish_utterance,
)
from davincis_sound_deck.foveal_fusion_gauge import fuse_with_foveal_gauge
from davincis_sound_deck.orchestral_manifold import (
    SR,
    NoteEvent,
    render_orchestral_passage_with_percussion_wrap,
    synth_note_on_manifold,
)
from davincis_sound_deck.phd_instrument_atlas import PHD_INSTRUMENT_ATLAS
from davincis_visual_deck.visual_manifold import (
    apply_curve_style_physical,
    apply_framer_4mat_optical_blend,
    cdf53_2d_fwd,
    cdf53_2d_inv,
    kubelka_munk_mix_rgb,
    rgb_to_ycocg_r,
    ycocg_r_to_rgb,
)
from molt_and_bolt.key_codec import molt_blend_bolts, pack_tensors_6gon_xz, unpack_tensors_6gon_xz


def _to_u8_batch(image_tensor: Any) -> Tuple[np.ndarray, bool]:
    """Accepts ComfyUI IMAGE tensor (B,H,W,C in [0,1] torch or numpy) or uint8 (H,W,3)."""
    is_torch = hasattr(image_tensor, "detach")
    arr = image_tensor.detach().cpu().numpy() if is_torch else np.asarray(image_tensor)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.dtype != np.uint8:
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    else:
        u8 = arr.copy()
    return u8, is_torch


def _from_u8_batch(u8: np.ndarray, as_torch: bool) -> Any:
    f32 = (u8.astype(np.float32) / 255.0)
    if as_torch:
        import torch
        return torch.from_numpy(f32)
    return f32


class DaVinci_Framer4Mat_OpticalBlend_Node:
    CATEGORY = "DaVinci Manifold Emporium/Visual Deck"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "ui_mode": (["zero_chrome", "power_user"], {"default": "zero_chrome"}),
                "dicke_polarity": ("FLOAT", {"default": 0.85, "min": -1.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "chroma_amp": ("FLOAT", {"default": 14.0, "min": 0.0, "max": 40.0, "step": 1.0}),
            },
        }

    def execute(self, image: Any, ui_mode: str = "zero_chrome", dicke_polarity: float = 0.85, chroma_amp: float = 14.0):
        u8, is_t = _to_u8_batch(image)
        if dicke_polarity == 0.0:
            return (_from_u8_batch(u8, is_t), json.dumps({"mode": ui_mode, "toggle_off": 0.0}))
        amp = 14.0 if ui_mode == "zero_chrome" else chroma_amp
        outs, infos = [], []
        for im in u8:
            rec, info = apply_framer_4mat_optical_blend(im, dicke_polarity=dicke_polarity, chroma_amp=amp)
            outs.append(rec)
            infos.append(info)
        return (_from_u8_batch(np.stack(outs, axis=0), is_t), json.dumps({"mode": ui_mode, "frames": infos}))


class DaVinci_KubelkaMunk_PigmentMix_Node:
    CATEGORY = "DaVinci Manifold Emporium/Visual Deck"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("mixed_image", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "pigment_a": ("IMAGE",),
                "pigment_b": ("IMAGE",),
                "mix_weight_b": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def execute(self, pigment_a: Any, pigment_b: Any, mix_weight_b: float = 0.5):
        ua, is_t = _to_u8_batch(pigment_a)
        ub, _ = _to_u8_batch(pigment_b)
        if mix_weight_b == 0.0:
            return (_from_u8_batch(ua, is_t), json.dumps({"toggle_off": 0.0, "law": "kubelka_munk_1931"}))
        outs = [kubelka_munk_mix_rgb(a, b, w_b=mix_weight_b) for a, b in zip(ua, ub)]
        return (_from_u8_batch(np.stack(outs, axis=0), is_t), json.dumps({"law": "kubelka_munk_1931", "mix_weight_b": mix_weight_b}))


class DaVinci_PlatonicStyleControl_Node:
    CATEGORY = "DaVinci Manifold Emporium/Visual Deck"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("styled_image", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "ui_mode": (["zero_chrome", "power_user"], {"default": "zero_chrome"}),
                "style_preset": (["impasto_palette_knife", "ukiyo_woodblock_ink", "pointillist_4mat_optical", "charcoal_chiaroscuro"], {"default": "impasto_palette_knife"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            }
        }

    def execute(self, image: Any, ui_mode: str = "zero_chrome", style_preset: str = "impasto_palette_knife", strength: float = 1.0):
        u8, is_t = _to_u8_batch(image)
        if strength == 0.0:
            return (_from_u8_batch(u8, is_t), json.dumps({"mode": ui_mode, "toggle_off": 0.0, "style": style_preset}))
        outs = [apply_curve_style_physical(im, style=style_preset, strength=strength)[0] for im in u8]
        return (_from_u8_batch(np.stack(outs, axis=0), is_t), json.dumps({"mode": ui_mode, "style": style_preset, "strength": strength, "toggle_off": 0.0}))


class DaVinci_DickeSwitch_Fusion_Node:
    """Globalized Dicke Switch Fusion UX Tool for cross-style & cross-color fusions inside ker(LL)."""
    CATEGORY = "DaVinci Manifold Emporium/Dicke Fusion"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("fused_image", "fusion_telemetry")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image_a": ("IMAGE",),
                "image_b": ("IMAGE",),
                "ui_mode": (["zero_chrome", "power_user"], {"default": "zero_chrome"}),
                "preset": (list(PRESETS.keys()), {"default": "palette_knife_hinge"}),
            },
            "optional": {
                "dicke_polarity": ("FLOAT", {"default": 1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "mix_ratio": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "hinge_sharpness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    def execute(
        self,
        image_a: Any,
        image_b: Any,
        ui_mode: str = "zero_chrome",
        preset: str = "palette_knife_hinge",
        dicke_polarity: float = 1.0,
        mix_ratio: float = 0.5,
        hinge_sharpness: float = 1.0,
    ):
        ua, is_t = _to_u8_batch(image_a)
        ub, _ = _to_u8_batch(image_b)
        pr = PRESETS[preset]
        p = pr.dicke_polarity if ui_mode == "zero_chrome" else dicke_polarity
        m = pr.mix_ratio if ui_mode == "zero_chrome" else mix_ratio
        hs = pr.hinge_sharpness if ui_mode == "zero_chrome" else hinge_sharpness
        if p == 0.0:
            return (_from_u8_batch(ua, is_t), json.dumps({"mode": ui_mode, "preset": preset, "toggle_off": 0.0}))

        outs, metas = [], []
        for a, b in zip(ua, ub):
            h, w, _ = a.shape
            ph, pw = h % 2, w % 2
            aa = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge") if (ph or pw) else a
            bb = np.pad(b, ((0, ph), (0, pw), (0, 0)), mode="edge") if (ph or pw) else b
            ll_a, lh_a, hl_a, hh_a = cdf53_2d_fwd(rgb_to_ycocg_r(aa))
            _, lh_b, hl_b, hh_b = cdf53_2d_fwd(rgb_to_ycocg_r(bb))
            hfa = np.concatenate([lh_a, hl_a, hh_a], axis=-1).astype(np.float32)
            hfb = np.concatenate([lh_b, hl_b, hh_b], axis=-1).astype(np.float32)
            hfo, meta = dicke_fuse_hf_visual(hfa, hfb, dicke_polarity=p, mix_ratio=m, hinge_sharpness=hs)
            hfi = np.rint(hfo).astype(np.int32)
            rec = ycocg_r_to_rgb(cdf53_2d_inv(ll_a, hfi[..., 0:3], hfi[..., 3:6], hfi[..., 6:9]))[:h, :w]
            outs.append(rec)
            metas.append(meta)
        return (_from_u8_batch(np.stack(outs, axis=0), is_t), json.dumps({"mode": ui_mode, "preset": preset, "frames": metas}))


class DaVinci_MoltAndBolt_KeyManager_Node:
    """Packs, verifies, or Molt-blends portable ~27 KB 6-gon 3.0-bpw .key.xz Bolts."""
    CATEGORY = "DaVinci Manifold Emporium/Molt & Bolt"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("bolt_receipt_json",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "key_a_path": ("STRING", {"default": ""}),
                "key_b_path": ("STRING", {"default": ""}),
                "molt_alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def execute(self, key_a_path: str, key_b_path: str = "", molt_alpha: float = 0.5):
        pa = Path(key_a_path)
        ta, ma = unpack_tensors_6gon_xz(pa.read_bytes())
        if key_b_path:
            tb, _ = unpack_tensors_6gon_xz(Path(key_b_path).read_bytes())
            blended = molt_blend_bolts(ta, tb, alpha=molt_alpha)
            xz, sha = pack_tensors_6gon_xz(blended)
            return (json.dumps({"action": "molt_blend", "molt_alpha": molt_alpha, "bytes": len(xz), "sha256": sha}),)
        return (json.dumps({"action": "inspect", "format": ma.get("format"), "n_tensors": len(ta)}),)


class DaVinci_SoundDeck_OrchestralVoice_Node:
    """Synthesizes any of 21 PhD-grounded instruments across 5 families on the acoustic curve manifold."""
    CATEGORY = "DaVinci Manifold Emporium/Sound Deck"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "family": (["woodwinds", "brass", "strings", "plucked_struck", "percussion", "world_and_extended"], {"default": "strings"}),
                "instrument": (sorted(PHD_INSTRUMENT_ATLAS.keys()), {"default": "violin"}),
                "freq_hz": ("FLOAT", {"default": 523.25, "min": 32.0, "max": 3520.0, "step": 1.0}),
                "dur_s": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 10.0, "step": 0.1}),
                "diphthong_bolt": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def execute(self, family: str, instrument: str, freq_hz: float = 523.25, dur_s: float = 1.5, diphthong_bolt: float = 1.0):
        spec = PHD_INSTRUMENT_ATLAS.get(instrument.lower())
        eff_family = spec.family if spec is not None else family
        ev = NoteEvent(eff_family, instrument, freq_hz, 0.0, dur_s, 0.85)
        wav = synth_note_on_manifold(ev, diphthong_bolt=diphthong_bolt)
        audio_dict = {"waveform": wav[None, None, :], "sample_rate": SR}
        return (
            audio_dict,
            json.dumps({
                "family": eff_family,
                "instrument": instrument,
                "diphthong_bolt": diphthong_bolt,
                "samples": len(wav),
                "phd_lineage": list(spec.phd_lineage) if spec else [],
            }),
        )


class DaVinci_SoundDeck_PercussionWrap_Node:
    """Globalized Dicke Switch Percussion-Wrap Hinge breaking outgoing pitched voice clash."""
    CATEGORY = "DaVinci Manifold Emporium/Sound Deck"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("wrapped_audio", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "audio_a": ("AUDIO",),
                "audio_b": ("AUDIO",),
                "dicke_polarity": ("FLOAT", {"default": 0.95, "min": -1.0, "max": 1.0, "step": 0.05}),
                "root_hz": ("FLOAT", {"default": 110.0, "min": 40.0, "max": 440.0, "step": 1.0}),
            }
        }

    def execute(self, audio_a: Dict[str, Any], audio_b: Dict[str, Any], dicke_polarity: float = 0.95, root_hz: float = 110.0):
        wa = np.asarray(audio_a["waveform"]).reshape(-1)
        wb = np.asarray(audio_b["waveform"]).reshape(-1)
        dur = min(len(wa), len(wb)) / SR
        p_timp = synth_note_on_manifold(NoteEvent("percussion", "timpani", root_hz, 0.0, dur, 0.65), diphthong_bolt=1.0)
        out, meta = dicke_fuse_audio_handoff(wa, wb, p_timp, dicke_polarity=dicke_polarity)
        return ({"waveform": out[None, None, :], "sample_rate": SR}, json.dumps(meta))


class DaVinci_SoundDeck_FullSymphony_Node:
    """Complete 4-Family Orchestral Passage Renderer (Flute -> Brass -> Strings -> Oboe+Bassoon + Percussion Wrap)."""
    CATEGORY = "DaVinci Manifold Emporium/Sound Deck"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("symphony_audio", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "ui_mode": (["zero_chrome", "power_user"], {"default": "zero_chrome"}),
                "wrap_percussion_hinges": ("BOOLEAN", {"default": True}),
                "diphthong_bolt": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def execute(self, ui_mode: str = "zero_chrome", wrap_percussion_hinges: bool = True, diphthong_bolt: float = 1.0):
        evs = [
            NoteEvent("woodwinds", "flute", 587.33, 0.0, 1.15, 0.85),
            NoteEvent("brass", "horn", 349.23, 1.0, 1.15, 0.85),
            NoteEvent("strings", "cello", 220.00, 2.0, 1.15, 0.85),
            NoteEvent("woodwinds", "oboe", 440.00, 3.0, 1.15, 0.85),
        ]
        mix, meta = render_orchestral_passage_with_percussion_wrap(
            evs, wrap_percussion_hinges=wrap_percussion_hinges, diphthong_bolt=diphthong_bolt
        )
        meta["mode"] = ui_mode
        return ({"waveform": mix[None, None, :], "sample_rate": SR}, json.dumps(meta))


class DaVinci_FovealCollision_FusionGauge_Node:
    """Scores and fuses two audio sources via the Low-Rank Perceptual Fovea & Plomp-Levelt Nogood Gauge."""
    CATEGORY = "DaVinci Manifold Emporium/Sound Deck"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("fused_audio", "foveal_gauge_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "audio_a": ("AUDIO",),
                "audio_b": ("AUDIO",),
                "fusion_alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def execute(self, audio_a: Dict[str, Any], audio_b: Dict[str, Any], fusion_alpha: float = 0.5):
        wa = np.asarray(audio_a["waveform"]).reshape(-1)
        wb = np.asarray(audio_b["waveform"]).reshape(-1)
        out, meta = fuse_with_foveal_gauge(wa, wb, fusion_alpha=fusion_alpha, sr=SR)
        return ({"waveform": out[None, None, :], "sample_rate": SR}, json.dumps(meta))


class DaVinci_BabelFish_AudiobookDeck_Node:
    """Consented-Voice Audiobook & Cross-Lingual Babel Fish Prosody Deck (zero unauthorized voice cloning)."""
    CATEGORY = "DaVinci Manifold Emporium/Sound Deck"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("speech_audio", "telemetry_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mode": (["utterance", "dialogue"], {"default": "utterance"}),
                "voice_id": (list(CONSENTED_VOICES.keys()), {"default": "narrator_warm_baritone"}),
                "language": (list(LANGUAGE_CHARTS.keys()), {"default": "english"}),
                "scaffold_id": (list(PROSODY_SCAFFOLDS.keys()), {"default": "florence_discovery"}),
                "dicke_direction": ("FLOAT", {"default": 0.35, "min": -1.0, "max": 1.0, "step": 0.05}),
                "diphthong_bolt": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def execute(
        self,
        mode: str = "utterance",
        voice_id: str = "narrator_warm_baritone",
        language: str = "english",
        scaffold_id: str = "florence_discovery",
        dicke_direction: float = 0.35,
        diphthong_bolt: float = 1.0,
    ):
        if mode == "dialogue":
            wav, meta = render_audiobook_dialogue(
                language=language, voice_a=voice_id, dicke_direction=dicke_direction, diphthong_bolt=diphthong_bolt
            )
        else:
            wav, meta = render_babel_fish_utterance(
                voice_id=voice_id,
                language=language,
                scaffold_id=scaffold_id,
                dicke_direction=dicke_direction,
                diphthong_bolt=diphthong_bolt,
            )
        return ({"waveform": wav[None, None, :], "sample_rate": SR}, json.dumps(meta))


NODE_CLASS_MAPPINGS = {
    "DaVinci_Framer4Mat_OpticalBlend_Node": DaVinci_Framer4Mat_OpticalBlend_Node,
    "DaVinci_KubelkaMunk_PigmentMix_Node": DaVinci_KubelkaMunk_PigmentMix_Node,
    "DaVinci_PlatonicStyleControl_Node": DaVinci_PlatonicStyleControl_Node,
    "DaVinci_DickeSwitch_Fusion_Node": DaVinci_DickeSwitch_Fusion_Node,
    "DaVinci_MoltAndBolt_KeyManager_Node": DaVinci_MoltAndBolt_KeyManager_Node,
    "DaVinci_SoundDeck_OrchestralVoice_Node": DaVinci_SoundDeck_OrchestralVoice_Node,
    "DaVinci_SoundDeck_PercussionWrap_Node": DaVinci_SoundDeck_PercussionWrap_Node,
    "DaVinci_SoundDeck_FullSymphony_Node": DaVinci_SoundDeck_FullSymphony_Node,
    "DaVinci_FovealCollision_FusionGauge_Node": DaVinci_FovealCollision_FusionGauge_Node,
    "DaVinci_BabelFish_AudiobookDeck_Node": DaVinci_BabelFish_AudiobookDeck_Node,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DaVinci_Framer4Mat_OpticalBlend_Node": "Da Vinci: Framer 4-Mat Optical Blend (ker LL)",
    "DaVinci_KubelkaMunk_PigmentMix_Node": "Da Vinci: Kubelka-Munk Pigment Mix",
    "DaVinci_PlatonicStyleControl_Node": "Da Vinci: Platonic Curve-Style Control",
    "DaVinci_DickeSwitch_Fusion_Node": "Da Vinci: Globalized Dicke Switch Fusion",
    "DaVinci_MoltAndBolt_KeyManager_Node": "Da Vinci: Molt & Bolt 6-Gon Key Manager",
    "DaVinci_SoundDeck_OrchestralVoice_Node": "Da Vinci Sound Deck: Orchestral Voice",
    "DaVinci_SoundDeck_PercussionWrap_Node": "Da Vinci Sound Deck: Percussion Wrap Hinge",
    "DaVinci_SoundDeck_FullSymphony_Node": "Da Vinci Sound Deck: Full 4-Family Symphony",
    "DaVinci_FovealCollision_FusionGauge_Node": "Da Vinci Sound Deck: Foveal Collision Fusion Gauge",
    "DaVinci_BabelFish_AudiobookDeck_Node": "Da Vinci Sound Deck: Consented-Voice Babel Fish Deck",
}
