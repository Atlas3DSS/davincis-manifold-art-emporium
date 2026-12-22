#!/usr/bin/env python3
"""
Da Vinci's Manifold Art Emporium — Local Zero-Chrome & Power-User Studio Server.

Zero external CDNs, zero external network calls, zero scraped IP.
Hardened loopback server (default http://127.0.0.1:8787):
  - Externalized static assets (/static/studio.css, /static/studio.js) with zero inline scripts/styles/handlers
  - Strict CSP, X-Frame-Options: DENY, X-Content-Type-Options: nosniff
  - Loopback Host, Origin, and Sec-Fetch-Site validation on every request
  - 64 KiB Content-Length cap + strict finite JSON parsing (rejects NaN/Infinity)
  - Zero-Chrome Workshop Floor: 6 one-click Painter's Recipes across 4 recognizable scenes +
    5 playable orchestral Études with instant Flat-Score (0%) vs Living-Manifold (100%) A/B buttons!
  - Power-User Knee Dials: unlocks every underlying physics slider, Globalized Dicke Switch [-1..+1],
    single-voice audition, and live telemetry JSON.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from davincis_dicke_fusion.dicke_switch import PRESETS, dicke_fuse_hf_visual
from davincis_sound_deck.babel_fish_deck import (
    CONSENTED_VOICES,
    LANGUAGE_CHARTS,
    PROSODY_SCAFFOLDS,
    render_audiobook_dialogue,
    render_babel_fish_utterance,
)
from davincis_sound_deck.etudes import ETUDES, render_etude
from davincis_sound_deck.foveal_fusion_gauge import gauge_instrument_pair
from davincis_sound_deck.orchestral_manifold import (
    SR,
    NoteEvent,
    render_orchestral_passage_with_percussion_wrap,
    synth_note_on_manifold,
)
from davincis_visual_deck.canvas_scenes import PAINTER_RECIPES, make_painter_scene
from davincis_visual_deck.multi_lens_atlas import apply_multi_lens_medium
from davincis_visual_deck.visual_manifold import (
    apply_curve_style_physical,
    apply_framer_4mat_optical_blend,
    cdf53_2d_fwd,
    cdf53_2d_inv,
    kubelka_munk_mix_rgb,
    rgb_to_ycocg_r,
    ycocg_r_to_rgb,
)

MAX_POST_BYTES = 65536
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
STRICT_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "media-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


def _finite_float(payload: Dict[str, Any], key: str, default: float) -> float:
    val = payload.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Non-numeric field: {key}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float field: {key}")
    return f


def _parse_strict_json(raw: bytes) -> Dict[str, Any]:
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok}")

    obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_const)
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def _is_loopback_host(host_header: str) -> bool:
    if not host_header:
        return False
    h = host_header.strip()
    if h.startswith("["):
        end = h.find("]")
        if end < 0:
            return False
        name = h[: end + 1].lower()
    else:
        name = h.split(":", 1)[0].lower()
    return name in LOOPBACK_HOSTS


def _is_loopback_origin(origin_header: str) -> bool:
    if not origin_header:
        return True
    parsed = urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


def make_studio_canvas(size: int = 256) -> np.ndarray:
    """Classic still-life sphere plate retained alongside the 4 recognizable painter scenes."""
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size), np.linspace(-1.0, 1.0, size), indexing="ij")
    r = np.clip(188.0 - 52.0 * xx - 38.0 * yy, 25, 245)
    g = np.clip(154.0 - 44.0 * xx - 34.0 * yy, 20, 235)
    b = np.clip(112.0 - 30.0 * xx - 22.0 * yy, 18, 220)
    img = np.stack([r, g, b], axis=-1)

    d1 = np.sqrt((xx + 0.30) ** 2 + (yy + 0.08) ** 2)
    m1 = d1 < 0.42
    nz1 = np.sqrt(np.clip(0.42 ** 2 - d1 ** 2, 0.0, 1.0)) / 0.42
    nx1 = (xx + 0.30) / 0.42
    ny1 = (yy + 0.08) / 0.42
    lit1 = np.clip(0.25 + 0.85 * (-0.6 * nx1 - 0.6 * ny1 + 0.53 * nz1), 0.12, 1.0)
    img[m1, 0] = 28.0 * lit1[m1] + 18.0 * (lit1[m1] ** 6) * 200.0
    img[m1, 1] = 64.0 * lit1[m1] + 22.0 * (lit1[m1] ** 6) * 200.0
    img[m1, 2] = 205.0 * lit1[m1] + 28.0 * (lit1[m1] ** 6) * 200.0

    d2 = np.sqrt((xx - 0.36) ** 2 + (yy - 0.18) ** 2)
    m2 = d2 < 0.36
    nz2 = np.sqrt(np.clip(0.36 ** 2 - d2 ** 2, 0.0, 1.0)) / 0.36
    nx2 = (xx - 0.36) / 0.36
    ny2 = (yy - 0.18) / 0.36
    lit2 = np.clip(0.28 + 0.80 * (-0.55 * nx2 - 0.55 * ny2 + 0.63 * nz2), 0.15, 1.0)
    img[m2, 0] = 242.0 * lit2[m2]
    img[m2, 1] = 198.0 * lit2[m2]
    img[m2, 2] = 36.0 * lit2[m2]

    m3 = np.abs((yy - 0.55 * xx) + 0.48) < 0.065
    img[m3] = np.array([196.0, 44.0, 34.0])
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _encode_png_b64(rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_wav_b64(samples_f32: np.ndarray, sr: int = SR) -> str:
    peak = max(float(np.max(np.abs(samples_f32))), 1e-6)
    scaled = np.clip(samples_f32 / max(peak, 1.0) * 0.92, -1.0, 1.0)
    pcm = np.round(scaled * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_visual_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Executes Globalized Dicke Switch visual fusion / style / Framer 4-Mat / Kubelka-Munk on chosen scene."""
    scene = str(payload.get("scene", "sunlit_tuscan_arch"))
    base = make_studio_canvas(256) if scene == "still_life_spheres" else make_painter_scene(scene, 256)

    ui_mode = str(payload.get("ui_mode", "zero_chrome"))
    preset_name = str(payload.get("preset", "palette_knife_hinge"))
    style_a = str(payload.get("style_a", "impasto_palette_knife"))
    style_b = str(payload.get("style_b", "ukiyo_woodblock_ink"))
    strength = _finite_float(payload, "strength", 1.35)

    if preset_name in PRESETS and ui_mode == "zero_chrome" and payload.get("tool") == "dicke_fusion" and "dicke_polarity" not in payload:
        pr = PRESETS[preset_name]
        polarity = pr.dicke_polarity
        mix_ratio = pr.mix_ratio
        hinge = pr.hinge_sharpness
    else:
        polarity = _finite_float(payload, "dicke_polarity", 0.85)
        mix_ratio = _finite_float(payload, "mix_ratio", 0.50)
        hinge = _finite_float(payload, "hinge_sharpness", 0.75)

    chroma_amp = _finite_float(payload, "chroma_amp", 14.0)
    tool = str(payload.get("tool", "single_style"))

    if tool == "framer_4mat":
        out, info = apply_framer_4mat_optical_blend(base, dicke_polarity=polarity, chroma_amp=chroma_amp)
    elif tool == "kubelka_munk":
        a_rgb = np.full_like(base, [20, 40, 200], dtype=np.uint8)
        b_rgb = np.full_like(base, [245, 220, 30], dtype=np.uint8)
        km = kubelka_munk_mix_rgb(a_rgb, b_rgb, w_b=float(np.clip(mix_ratio, 0.0, 1.0)))
        naive = np.clip(np.round((1.0 - mix_ratio) * a_rgb + mix_ratio * b_rgb), 0, 255).astype(np.uint8)
        out = np.concatenate([km[:, :128], naive[:, 128:]], axis=1)
        info = {
            "left_half": "kubelka_munk_1931",
            "right_half": "naive_rgb_linear",
            "km_mean_rgb": [round(float(x), 1) for x in km.mean(axis=(0, 1))],
            "naive_mean_rgb": [round(float(x), 1) for x in naive.mean(axis=(0, 1))],
            "toggle_off": 0.0,
        }
    elif tool == "single_style":
        out, info = apply_multi_lens_medium(base, style=style_a, strength=strength)
    else:
        im_a, _ = apply_multi_lens_medium(base, style=style_a, strength=strength)
        im_b, _ = apply_multi_lens_medium(base, style=style_b, strength=strength)
        if polarity == 0.0:
            out = im_a.copy()
            info = {"toggle_off": 0.0, "dicke_polarity": 0.0, "energy_retention_vs_naive": 1.0}
        else:
            ll_a, lh_a, hl_a, hh_a = cdf53_2d_fwd(rgb_to_ycocg_r(im_a))
            _, lh_b, hl_b, hh_b = cdf53_2d_fwd(rgb_to_ycocg_r(im_b))
            hfa = np.concatenate([lh_a, hl_a, hh_a], axis=-1).astype(np.float32)
            hfb = np.concatenate([lh_b, hl_b, hh_b], axis=-1).astype(np.float32)
            hfo, info = dicke_fuse_hf_visual(
                hfa, hfb, dicke_polarity=polarity, mix_ratio=mix_ratio, hinge_sharpness=hinge
            )
            hfi = np.rint(hfo).astype(np.int32)
            out = ycocg_r_to_rgb(cdf53_2d_inv(ll_a, hfi[..., 0:3], hfi[..., 3:6], hfi[..., 6:9]))

    return {
        "ok": True,
        "ui_mode": ui_mode,
        "scene": scene,
        "tool": tool,
        "image_png_data_url": _encode_png_b64(out),
        "scaffold_png_data_url": _encode_png_b64(base),
        "telemetry": info,
    }


def render_audio_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Executes Da Vinci's Sound Deck playable Étude, single voice, or legacy 4-note passage -> WAV data URL."""
    mode = str(payload.get("mode", "etude"))
    diphthong_bolt = float(np.clip(_finite_float(payload, "diphthong_bolt", 1.0), 0.0, 1.0))
    wrap = payload.get("wrap_percussion_hinges", None)

    if mode == "etude":
        etude_id = str(payload.get("etude_id", "full_overture"))
        wav, meta = render_etude(etude_id, diphthong_bolt=diphthong_bolt, wrap_percussion_hinges=(None if wrap is None else bool(wrap)))
    elif mode == "voice":
        fam = str(payload.get("family", "woodwinds"))
        inst = str(payload.get("instrument", "flute"))
        freq = float(np.clip(_finite_float(payload, "freq_hz", 523.25), 55.0, 2093.0))
        dur = float(np.clip(_finite_float(payload, "dur_s", 1.4), 0.2, 4.0))
        wav = synth_note_on_manifold(NoteEvent(fam, inst, freq, 0.0, dur, 0.85), diphthong_bolt=diphthong_bolt)
        flat = synth_note_on_manifold(NoteEvent(fam, inst, freq, 0.0, dur, 0.85), diphthong_bolt=0.0)
        delta_rms = float(np.sqrt(np.mean((wav - flat) ** 2)))
        meta = {
            "family": fam,
            "instrument": inst,
            "freq_hz": freq,
            "diphthong_bolt": diphthong_bolt,
            "delta_rms_vs_flat_scaffold": round(delta_rms, 6),
            "toggle_off_exact": (diphthong_bolt == 0.0 and delta_rms == 0.0),
        }
    else:
        evs = [
            NoteEvent("woodwinds", "flute", 587.33, 0.0, 1.15, 0.85),
            NoteEvent("brass", "horn", 349.23, 1.0, 1.15, 0.85),
            NoteEvent("strings", "cello", 220.00, 2.0, 1.15, 0.85),
            NoteEvent("woodwinds", "oboe", 440.00, 3.0, 1.15, 0.85),
        ]
        wav, meta = render_orchestral_passage_with_percussion_wrap(
            evs, wrap_percussion_hinges=bool(True if wrap is None else wrap), diphthong_bolt=diphthong_bolt
        )
        meta["diphthong_bolt"] = diphthong_bolt
        meta["wrap_percussion_hinges"] = bool(True if wrap is None else wrap)

    return {
        "ok": True,
        "mode": mode,
        "sample_rate": SR,
        "audio_wav_data_url": _encode_wav_b64(wav, SR),
        "telemetry": meta,
    }


def render_foveal_gauge_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run the Phengaris-inspired Foveal Collision Fusion Gauge on any two Sound Deck voices."""
    fam_a = str(payload.get("family_a", "strings"))
    inst_a = str(payload.get("instrument_a", "violin"))
    freq_a = float(np.clip(_finite_float(payload, "freq_a", 440.0), 55.0, 2093.0))
    fam_b = str(payload.get("family_b", "brass"))
    inst_b = str(payload.get("instrument_b", "horn"))
    freq_b = float(np.clip(_finite_float(payload, "freq_b", 440.0), 55.0, 2093.0))
    alpha = float(np.clip(_finite_float(payload, "fusion_alpha", 0.5), 0.0, 1.0))
    wav, meta = gauge_instrument_pair(fam_a, inst_a, freq_a, fam_b, inst_b, freq_b, dur_s=1.2, fusion_alpha=alpha)
    return {
        "ok": True,
        "sample_rate": SR,
        "audio_wav_data_url": _encode_wav_b64(wav, SR),
        "telemetry": meta,
    }


def render_babelfish_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run the Consented-Voice Audiobook & Babel Fish Prosody Deck (hard consent provenance gate)."""
    mode = str(payload.get("mode", "utterance"))
    voice_id = str(payload.get("voice_id", "narrator_warm_baritone"))
    language = str(payload.get("language", "english"))
    scaffold_id = str(payload.get("scaffold_id", "florence_discovery"))
    dicke_dir = float(np.clip(_finite_float(payload, "dicke_direction", 0.35), -1.0, 1.0))
    dip = float(np.clip(_finite_float(payload, "diphthong_bolt", 1.0), 0.0, 1.0))
    if voice_id not in CONSENTED_VOICES:
        raise ValueError(f"Unknown or unconsented voice_id: {voice_id}")
    if mode == "dialogue":
        voice_b = str(payload.get("voice_b", "apprentice_bright_alto"))
        if voice_b not in CONSENTED_VOICES:
            raise ValueError(f"Unknown or unconsented voice_b: {voice_b}")
        wav, meta = render_audiobook_dialogue(
            language=language, voice_a=voice_id, voice_b=voice_b, dicke_direction=dicke_dir, diphthong_bolt=dip
        )
    else:
        wav, meta = render_babel_fish_utterance(
            voice_id=voice_id, language=language, scaffold_id=scaffold_id, dicke_direction=dicke_dir, diphthong_bolt=dip
        )
    return {
        "ok": True,
        "sample_rate": SR,
        "audio_wav_data_url": _encode_wav_b64(wav, SR),
        "telemetry": meta,
    }


def list_bolts_api() -> Dict[str, Any]:
    bdir = REPO_ROOT / "presets_and_bolts"
    items = []
    if bdir.exists():
        for p in sorted(bdir.glob("*.key.xz")):
            b = p.read_bytes()
            items.append({
                "name": p.name,
                "bytes": len(b),
                "kb": round(len(b) / 1024.0, 2),
                "sha256": hashlib.sha256(b).hexdigest(),
            })
    return {"ok": True, "count": len(items), "bolts": items}


STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Da Vinci's Manifold Art Emporium</title>
<link rel="stylesheet" href="/static/studio.css" />
</head>
<body>
<header>
  <div>
    <h1>Da Vinci's Manifold Art Emporium</h1>
    <div class="sub">Playable Paint, Ink, Optical Color &amp; Live 4-Family Orchestral Etudes — Zero Scraped IP, Exact Off-Switch</div>
  </div>
  <div class="mode-bar">
    <button id="btn-zero" type="button" class="active">Artist Workshop (Simple)</button>
    <button id="btn-power" type="button">Power-User Physics Dials</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>1. The Painting Bench — Pick a Recipe &amp; Play</h2>
    <div class="sub">Click any card to see how physical paint, ink, or light transforms the canvas:</div>
    <div class="pill-grid">
      <button type="button" class="pill active" data-recipe="oil_knife_on_stone">Thick Oil on Stone</button>
      <button type="button" class="pill" data-recipe="woodblock_midnight_wave">Woodblock Wave</button>
      <button type="button" class="pill" data-recipe="seurat_sunflower_shimmer">Seurat Sunflowers</button>
      <button type="button" class="pill" data-recipe="charcoal_studio_bust">Charcoal Sketch</button>
      <button type="button" class="pill" data-recipe="dicke_split_oil_meets_ink">Split: Oil Meets Ink</button>
      <button type="button" class="pill" data-recipe="real_paint_vs_muddy_rgb">Real Paint vs RGB Mud</button>
    </div>
    <div id="v-blurb" class="blurb">Pick a recipe above to see how each physical brush or pigment tool behaves.</div>
    <label for="v-scene">Canvas Subject</label>
    <select id="v-scene">
      <option value="sunlit_tuscan_arch">Sunlit Tuscan Archway</option>
      <option value="coastal_wave_lantern">Midnight Wave &amp; Paper Lantern</option>
      <option value="sunday_garden_bouquet">Sunflowers &amp; Cobalt Vase</option>
      <option value="candlelit_plaster_bust">Candlelit Plaster Bust</option>
      <option value="still_life_spheres">Renaissance Still-Life Spheres</option>
    </select>
    <label for="v-str">Brush / Effect Strength [0.0 = Original Untouched .. 2.0 = Bold]: <span id="lbl-str">1.35</span></label>
    <input id="v-str" type="range" min="0" max="2" step="0.05" value="1.35" />
    <div class="power-only">
      <label for="v-tool">Underlying Operator</label>
      <select id="v-tool">
        <option value="single_style">Platonic Curve-Style Control (Single Medium)</option>
        <option value="dicke_fusion">Globalized Dicke Switch Fusion (Style A x Style B)</option>
        <option value="framer_4mat">Framer 4-Mat Optical Blend (ker LL)</option>
        <option value="kubelka_munk">Kubelka-Munk Subtractive Pigment vs Naive RGB</option>
      </select>
      <label for="v-preset">Dicke Fusion Preset</label>
      <select id="v-preset">
        <option value="palette_knife_hinge">Palette-Knife Hinge (+1.0)</option>
        <option value="framer_4mat_optical">Framer 4-Mat Optical (+0.85)</option>
        <option value="counterphase_ringing_cancel">Counter-Phase Divergence (-0.65)</option>
        <option value="toggle_off_passthrough">Bit-Exact Toggle-OFF (0.0)</option>
      </select>
      <label for="v-sa">Medium A</label>
      <select id="v-sa">
        <option value="impasto_palette_knife">Impasto Palette-Knife</option>
        <option value="ukiyo_woodblock_ink">Ukiyo Woodblock Ink</option>
        <option value="pointillist_4mat_optical">Pointillist 4-Mat Optical</option>
        <option value="charcoal_chiaroscuro">Charcoal Chiaroscuro</option>
      </select>
      <label for="v-sb">Medium B</label>
      <select id="v-sb">
        <option value="ukiyo_woodblock_ink">Ukiyo Woodblock Ink</option>
        <option value="impasto_palette_knife">Impasto Palette-Knife</option>
        <option value="pointillist_4mat_optical">Pointillist 4-Mat Optical</option>
        <option value="charcoal_chiaroscuro">Charcoal Chiaroscuro</option>
      </select>
      <label for="v-pol">Dicke Switch Polarity [-1.0 .. +1.0]: <span id="lbl-pol">0.85</span></label>
      <input id="v-pol" type="range" min="-1" max="1" step="0.05" value="0.85" />
      <label for="v-hs">Hinge Sharpness [0.0 Optical .. 1.0 Knife]: <span id="lbl-hs">0.75</span></label>
      <input id="v-hs" type="range" min="0" max="1" step="0.05" value="0.75" />
      <label for="v-mix">Mix Ratio [0.0 .. 1.0]: <span id="lbl-mix">0.50</span></label>
      <input id="v-mix" type="range" min="0" max="1" step="0.05" value="0.50" />
    </div>
    <button id="btn-render-visual" type="button" class="run">Paint Canvas</button>
    <div class="img-row">
      <div><div class="sub">Before (Original Subject)</div><img id="img-base" alt="original" /></div>
      <div><div class="sub">After (Workshop Output)</div><img id="img-out" alt="output" /></div>
    </div>
    <div class="power-only"><pre id="v-tel">Ready.</pre></div>
  </section>

  <section class="card">
    <h2>2. Da Vinci's Sound Deck — Playable Musical Etudes</h2>
    <div class="sub">Pick an orchestral family etude, then A/B compare Flat MIDI Score vs Living Instrument:</div>
    <div class="pill-grid">
      <button type="button" class="pill" data-etude="woodwinds_birdsong">I. Woodwinds Birdsong</button>
      <button type="button" class="pill" data-etude="brass_fanfare">II. Brass Fanfare</button>
      <button type="button" class="pill" data-etude="strings_nocturne">III. Strings Nocturne</button>
      <button type="button" class="pill" data-etude="percussion_clockwork">IV. Percussion Clockwork</button>
      <button type="button" class="pill active" data-etude="full_overture">V. Full Orchestra Overture</button>
    </div>
    <div id="a-blurb" class="blurb">Select any etude to hear how physical breath, bow rosin, brass flare, and percussion wraps bring sheet music alive.</div>
    <label for="a-dip">Living Expression [0.0 Flat MIDI Beep .. 1.0 Living Instrument]: <span id="lbl-dip">1.0</span></label>
    <input id="a-dip" type="range" min="0" max="1" step="0.05" value="1.0" />
    <div class="btn-row">
      <button id="btn-audio-living" type="button" class="run warm">Play Living Instrument (100%)</button>
      <button id="btn-audio-flat" type="button" class="run secondary">Compare Flat Score (0%)</button>
    </div>
    <div class="power-only">
      <label for="a-mode">Synthesis Mode</label>
      <select id="a-mode">
        <option value="etude">Playable Musical Etude</option>
        <option value="voice">Single Instrument Note Audition</option>
        <option value="symphony">4-Note Handoff Test</option>
      </select>
      <label for="a-etude">Etude Selection</label>
      <select id="a-etude">
        <option value="woodwinds_birdsong">Etude I: Morning Birdsong (Woodwinds)</option>
        <option value="brass_fanfare">Etude II: Renaissance Fanfare (Brass)</option>
        <option value="strings_nocturne">Etude III: Florence Rain Nocturne (Strings)</option>
        <option value="percussion_clockwork">Etude IV: Clockmaker Polyrhythm (Percussion)</option>
        <option value="full_overture" selected>Etude V: Da Vinci Workshop Overture (All 4)</option>
      </select>
      <label for="a-fam">Single Voice Family</label>
      <select id="a-fam">
        <option value="woodwinds">Woodwinds</option>
        <option value="brass">Brass</option>
        <option value="strings">Strings</option>
        <option value="percussion">Percussion</option>
      </select>
      <label for="a-inst">Single Voice Instrument</label>
      <select id="a-inst">
        <option value="flute">Flute</option><option value="clarinet">Clarinet</option>
        <option value="oboe">Oboe</option><option value="bassoon">Bassoon</option>
        <option value="horn">French Horn</option><option value="trumpet">Trumpet</option>
        <option value="trombone">Trombone</option><option value="violin">Violin</option>
        <option value="cello">Cello</option><option value="timpani">Timpani</option>
        <option value="cymbal">Suspended Cymbal</option><option value="snare">Brushed Snare</option>
        <option value="marimba">Marimba</option>
      </select>
      <label for="a-wrap">Percussion-Wrap Handoff Hinges</label>
      <select id="a-wrap"><option value="true">ON (Zero Pitched Clash)</option><option value="false">OFF (Direct Unwrapped Clash)</option></select>
    </div>
    <audio id="a-player" controls></audio>
    <div class="power-only"><pre id="a-tel">Ready.</pre></div>
  </section>

  <section class="card">
    <h2>3. Foveal Collision Fusion Gauge (Will Two Voices Fuse or Clash?)</h2>
    <div class="sub">Operationalizes biological metamerism (Phengaris x Myrmica foveal lock) + Plomp-Levelt critical-band roughness before you fuse:</div>
    <label for="f-pair">Instrument Fusion Pair</label>
    <select id="f-pair">
      <option value="strings:violin:440:brass:horn:440">Violin x French Horn (Unison 440 Hz — Warm Metamer)</option>
      <option value="woodwinds:oboe:523.25:strings:violin:523.25">Oboe x Violin (C5 — Bright Singing Lock)</option>
      <option value="brass:trumpet:440:woodwinds:oboe:466.16">Trumpet A4 x Oboe Bb4 (Minor 2nd — Nogood Clash Test)</option>
      <option value="strings:cello:220:woodwinds:flute:659.25">Cello A3 x Flute E5 (Orthogonal Separation)</option>
    </select>
    <label for="f-alpha">Fusion Angle [0.0 = Voice A Untouched .. 1.0 = Voice B]: <span id="lbl-falpha">0.50</span></label>
    <input id="f-alpha" type="range" min="0" max="1" step="0.05" value="0.50" />
    <button id="btn-foveal-run" type="button" class="run">Gauge &amp; Audition Fusion</button>
    <audio id="f-player" controls></audio>
    <pre id="f-tel">Ready.</pre>
  </section>

  <section class="card">
    <h2>4. Consented-Voice Babel Fish &amp; Audiobook Deck</h2>
    <div class="sub">Preserves one speaker-centered prosodic scaffold across local language vocal-tract charts (strict consented/physical voices only):</div>
    <div class="pill-grid">
      <button type="button" class="pill active" data-bflang="english">English</button>
      <button type="button" class="pill" data-bflang="spanish">Spanish</button>
      <button type="button" class="pill" data-bflang="japanese">Japanese</button>
      <button type="button" class="pill" data-bflang="french">French</button>
    </div>
    <label for="bf-mode">Audiobook Mode</label>
    <select id="bf-mode">
      <option value="utterance">Single Narrator (Cross-Lingual Prosody Transfer)</option>
      <option value="dialogue">Two-Character Dialogue (Foveal Separation Audited)</option>
    </select>
    <label for="bf-voice">Consented / Physical Voice</label>
    <select id="bf-voice">
      <option value="narrator_warm_baritone">Studio Narrator (Warm Physical Baritone)</option>
      <option value="apprentice_bright_alto">Apprentice Character (Clear Physical Alto)</option>
      <option value="elder_gravitas_bass">Archivist Elder (Deep Physical Bass)</option>
      <option value="consented_author_demo">Consented Author Voice Slot (Attested)</option>
    </select>
    <label for="bf-scaf">Prosody Scaffold</label>
    <select id="bf-scaf">
      <option value="florence_discovery">Renaissance Discovery (Wonder -> Resolution)</option>
      <option value="storm_warning">Storm Warning (Urgent + Turn Handoff Accel)</option>
      <option value="lullaby_cadence">Intimate Fireplace Cadence</option>
    </select>
    <label for="bf-dicke">Dicke Direction [-1.0 Intimate .. +1.0 Theatrical]: <span id="lbl-bfdicke">0.35</span></label>
    <input id="bf-dicke" type="range" min="-1" max="1" step="0.05" value="0.35" />
    <div class="btn-row">
      <button id="btn-bf-living" type="button" class="run warm">Render Living Prosody (100%)</button>
      <button id="btn-bf-flat" type="button" class="run secondary">Compare Flat Monotone (0%)</button>
    </div>
    <audio id="bf-player" controls></audio>
    <div class="power-only"><pre id="bf-tel">Ready.</pre></div>
  </section>

  <section class="card power-only">
    <h2>5. Molt &amp; Bolt 6-Gon Key Rack (17-26 KB Portable Bolts)</h2>
    <div class="badge-row">
      <span class="badge">6-gon 3.0 bpw</span><span class="badge">Toggle-OFF = 0.0</span><span class="badge">Zero Scraped IP</span>
    </div>
    <pre id="bolts-list">Loading bolts...</pre>
  </section>
</main>
<script src="/static/studio.js" defer></script>
</body>
</html>
"""


class EmporiumHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", STRICT_CSP)
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        self._send(
            code,
            json.dumps(obj, indent=2, allow_nan=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _check_loopback_guards(self, is_post: bool) -> bool:
        if not _is_loopback_host(self.headers.get("Host", "")):
            self._send_json(403, {"ok": False, "error": "forbidden_host"})
            return False
        origin = self.headers.get("Origin", "")
        if origin and not _is_loopback_origin(origin):
            self._send_json(403, {"ok": False, "error": "forbidden_origin"})
            return False
        sfs = self.headers.get("Sec-Fetch-Site", "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            self._send_json(403, {"ok": False, "error": "forbidden_fetch_site"})
            return False
        if is_post:
            cl_hdr = self.headers.get("Content-Length", "0").strip()
            try:
                cl = int(cl_hdr)
            except ValueError:
                self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                return False
            if cl < 0 or cl > MAX_POST_BYTES:
                self._send_json(413, {"ok": False, "error": "payload_too_large", "max_bytes": MAX_POST_BYTES})
                return False
        return True

    def do_GET(self) -> None:
        if not self._check_loopback_guards(is_post=False):
            return
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/static/studio.css":
            self._send(200, (STATIC_DIR / "studio.css").read_bytes(), "text/css; charset=utf-8")
        elif path == "/static/studio.js":
            self._send(200, (STATIC_DIR / "studio.js").read_bytes(), "application/javascript; charset=utf-8")
        elif path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "service": "davincis_manifold_art_emporium",
                    "zero_external_network": True,
                    "certifies_zero_unknowns": False,
                },
            )
        elif path == "/api/presets":
            self._send_json(
                200,
                {
                    "ok": True,
                    "presets": {k: vars(v) for k, v in PRESETS.items()},
                    "recipes": {k: vars(v) for k, v in PAINTER_RECIPES.items()},
                    "etudes": {
                        k: {"title": v.title, "family_focus": v.family_focus, "subtitle": v.subtitle}
                        for k, v in ETUDES.items()
                    },
                },
            )
        elif path == "/api/bolts":
            self._send_json(200, list_bolts_api())
        else:
            self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        if not self._check_loopback_guards(is_post=True):
            return
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = _parse_strict_json(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._send_json(400, {"ok": False, "error": "invalid_json", "detail": str(exc)})
            return
        try:
            if path == "/api/visual/render":
                self._send_json(200, render_visual_api(payload))
            elif path == "/api/audio/render":
                self._send_json(200, render_audio_api(payload))
            elif path == "/api/fusion/gauge":
                self._send_json(200, render_foveal_gauge_api(payload))
            elif path == "/api/babelfish/render":
                self._send_json(200, render_babelfish_api(payload))
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})
        except PermissionError as exc:
            self._send_json(403, {"ok": False, "error": "consent_required", "detail": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": "invalid_parameter", "detail": str(exc)})


def make_server(host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), EmporiumHandler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Da Vinci's Manifold Art Emporium local studio server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    srv = make_server(args.host, args.port)
    print(f"[EMPORIUM UX] Serving at http://{args.host}:{args.port} (zero external CDNs, strict CSP)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
