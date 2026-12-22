#!/usr/bin/env python3
"""
Da Vinci's Manifold Art Emporium — Local Zero-Chrome & Power-User Studio Server.

Zero external CDNs, zero external network calls, zero scraped IP.
Serves an interactive browser studio at http://127.0.0.1:8799 with:
  - Instant Zero-Chrome (3-dial artist preset) <-> Power-User (full knee dials) toggle
  - Globalized Dicke Switch Fusion UX slider [-1.0 .. +1.0] with exact Toggle-OFF = 0.0
  - Da Vinci's Visual Deck (4 Curve-Manifold Styles + Framer 4-Mat Optical + Kubelka-Munk)
  - Da Vinci's Sound Deck (all 4 orchestral families + Percussion-Wrap Symphony -> live 44.1 kHz WAV)
  - Molt & Bolt Inventory Panel listing local ~17-29 KB 6-gon .key.xz Bolts + SHA-256
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from davincis_dicke_fusion.dicke_switch import PRESETS, dicke_fuse_hf_visual
from davincis_sound_deck.orchestral_manifold import (
    SR,
    NoteEvent,
    render_orchestral_passage_with_percussion_wrap,
    synth_note_on_manifold,
)
from davincis_visual_deck.visual_manifold import (
    apply_curve_style_physical,
    apply_framer_4mat_optical_blend,
    cdf53_2d_fwd,
    cdf53_2d_inv,
    kubelka_munk_mix_rgb,
    rgb_to_ycocg_r,
    ycocg_r_to_rgb,
)


def make_studio_canvas(size: int = 256) -> np.ndarray:
    """Deterministic Renaissance still-life geometry & pigment test plate (zero external files)."""
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size), np.linspace(-1.0, 1.0, size), indexing="ij")
    # Warm ochre studio ground with vertical chiaroscuro falloff
    r = np.clip(188.0 - 52.0 * xx - 38.0 * yy, 25, 245)
    g = np.clip(154.0 - 44.0 * xx - 34.0 * yy, 20, 235)
    b = np.clip(112.0 - 30.0 * xx - 22.0 * yy, 18, 220)
    img = np.stack([r, g, b], axis=-1)

    # Ultramarine sphere with raking directional light (NW -> SE)
    d1 = np.sqrt((xx + 0.30) ** 2 + (yy + 0.08) ** 2)
    m1 = d1 < 0.42
    nz1 = np.sqrt(np.clip(0.42 ** 2 - d1 ** 2, 0.0, 1.0)) / 0.42
    nx1 = (xx + 0.30) / 0.42
    ny1 = (yy + 0.08) / 0.42
    lit1 = np.clip(0.25 + 0.85 * (-0.6 * nx1 - 0.6 * ny1 + 0.53 * nz1), 0.12, 1.0)
    img[m1, 0] = 28.0 * lit1[m1] + 18.0 * (lit1[m1] ** 6) * 200.0
    img[m1, 1] = 64.0 * lit1[m1] + 22.0 * (lit1[m1] ** 6) * 200.0
    img[m1, 2] = 205.0 * lit1[m1] + 28.0 * (lit1[m1] ** 6) * 200.0

    # Cadmium gold drapery arc (right)
    d2 = np.sqrt((xx - 0.36) ** 2 + (yy - 0.18) ** 2)
    m2 = d2 < 0.36
    nz2 = np.sqrt(np.clip(0.36 ** 2 - d2 ** 2, 0.0, 1.0)) / 0.36
    nx2 = (xx - 0.36) / 0.36
    ny2 = (yy - 0.18) / 0.36
    lit2 = np.clip(0.28 + 0.80 * (-0.55 * nx2 - 0.55 * ny2 + 0.63 * nz2), 0.15, 1.0)
    img[m2, 0] = 242.0 * lit2[m2]
    img[m2, 1] = 198.0 * lit2[m2]
    img[m2, 2] = 36.0 * lit2[m2]

    # Vermilion diagonal ribbon for crisp high-contrast orientation edge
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
    """Executes Globalized Dicke Switch visual fusion / style / Framer 4-Mat / Kubelka-Munk."""
    base = make_studio_canvas(256)
    ui_mode = str(payload.get("ui_mode", "zero_chrome"))
    preset_name = str(payload.get("preset", "palette_knife_hinge"))
    style_a = str(payload.get("style_a", "impasto_palette_knife"))
    style_b = str(payload.get("style_b", "ukiyo_woodblock_ink"))
    strength = float(payload.get("strength", 1.0))

    if preset_name in PRESETS and ui_mode == "zero_chrome":
        pr = PRESETS[preset_name]
        polarity = pr.dicke_polarity
        mix_ratio = pr.mix_ratio
        hinge = pr.hinge_sharpness
    else:
        polarity = float(payload.get("dicke_polarity", 0.85))
        mix_ratio = float(payload.get("mix_ratio", 0.50))
        hinge = float(payload.get("hinge_sharpness", 0.75))

    chroma_amp = float(payload.get("chroma_amp", 14.0))
    tool = str(payload.get("tool", "dicke_fusion"))

    if tool == "framer_4mat":
        out, info = apply_framer_4mat_optical_blend(base, dicke_polarity=polarity, chroma_amp=chroma_amp)
    elif tool == "kubelka_munk":
        a_rgb = np.full_like(base, [20, 40, 200], dtype=np.uint8)
        b_rgb = np.full_like(base, [245, 220, 30], dtype=np.uint8)
        km = kubelka_munk_mix_rgb(a_rgb, b_rgb, w_b=mix_ratio)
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
        out, info = apply_curve_style_physical(base, style=style_a, strength=strength)
    else:
        # Globalized Dicke Switch Fusion of Style A and Style B inside ker(LL)
        im_a, _ = apply_curve_style_physical(base, style=style_a, strength=strength)
        im_b, _ = apply_curve_style_physical(base, style=style_b, strength=strength)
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
        "tool": tool,
        "image_png_data_url": _encode_png_b64(out),
        "scaffold_png_data_url": _encode_png_b64(base),
        "telemetry": info,
    }


def render_audio_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Executes Da Vinci's Sound Deck voice or 4-family symphony render -> WAV data URL."""
    mode = str(payload.get("mode", "symphony"))
    diphthong_bolt = float(payload.get("diphthong_bolt", 1.0))
    wrap = bool(payload.get("wrap_percussion_hinges", True))

    if mode == "voice":
        fam = str(payload.get("family", "woodwinds"))
        inst = str(payload.get("instrument", "flute"))
        freq = float(payload.get("freq_hz", 523.25))
        dur = float(np.clip(float(payload.get("dur_s", 1.4)), 0.2, 4.0))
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
            evs, wrap_percussion_hinges=wrap, diphthong_bolt=diphthong_bolt
        )
        meta["diphthong_bolt"] = diphthong_bolt
        meta["wrap_percussion_hinges"] = wrap

    return {
        "ok": True,
        "mode": mode,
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
<style>
  :root {
    --bg: #12110f; --panel: #1b1915; --ink: #ede6d6; --muted: #a69c88;
    --accent: #d4a448; --accent2: #4f8ca8; --border: #2f2a22;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-serif, Georgia, serif; background: var(--bg); color: var(--ink); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 22px; border-bottom: 1px solid var(--border); background: #161410; }
  h1 { margin: 0; font-size: 1.25rem; letter-spacing: 0.04em; color: var(--accent); }
  .sub { font-family: ui-monospace, monospace; font-size: 0.78rem; color: var(--muted); }
  .mode-bar button { padding: 7px 14px; border: 1px solid var(--border); background: var(--panel); color: var(--ink); cursor: pointer; font-family: ui-monospace, monospace; font-size: 0.8rem; }
  .mode-bar button.active { background: var(--accent); color: #12110f; font-weight: 700; }
  main { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; padding: 20px; max-width: 1320px; margin: 0 auto; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 1.05rem; color: var(--accent); }
  label { display: block; margin: 8px 0 4px; font-family: ui-monospace, monospace; font-size: 0.8rem; color: var(--muted); }
  select, input[type=range], button.run { width: 100%; }
  select { background: #11100d; color: var(--ink); border: 1px solid var(--border); padding: 6px; border-radius: 4px; }
  button.run { margin-top: 12px; padding: 9px; background: var(--accent2); color: #fff; border: none; border-radius: 5px; cursor: pointer; font-weight: 600; }
  .power-only { display: none; border-top: 1px dashed var(--border); margin-top: 10px; padding-top: 8px; }
  body.power-user .power-only { display: block; }
  .img-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
  .img-row img { width: 100%; border-radius: 4px; border: 1px solid var(--border); image-rendering: pixelated; }
  pre { background: #0e0d0b; border: 1px solid var(--border); padding: 10px; border-radius: 4px; font-size: 0.74rem; overflow-x: auto; color: #c7d6c2; }
  audio { width: 100%; margin-top: 10px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 4px; background: #26231c; border: 1px solid var(--border); font-family: ui-monospace, monospace; font-size: 0.72rem; color: var(--accent); margin-right: 6px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Da Vinci's Manifold Art Emporium</h1>
    <div class="sub">Zero-IP-Scraping Physical-Manifold Authoring Tools | Toggle-OFF = 0.0 | ker(LL) + Acoustic Diphthongs</div>
  </div>
  <div class="mode-bar">
    <button id="btn-zero" class="active" onclick="setMode('zero_chrome')">Zero-Chrome Artist Mode</button>
    <button id="btn-power" onclick="setMode('power_user')">Power-User Knee Dials</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>1. Globalized Dicke Switch Fusion &amp; Visual Deck</h2>
    <label>Tool</label>
    <select id="v-tool">
      <option value="dicke_fusion">Globalized Dicke Switch Fusion (Style A x Style B)</option>
      <option value="single_style">Platonic Curve-Style Control (Single Style)</option>
      <option value="framer_4mat">Framer 4-Mat Optical Blend (ker LL)</option>
      <option value="kubelka_munk">Kubelka-Munk Subtractive Pigment vs Naive RGB</option>
    </select>
    <label>Artist Preset</label>
    <select id="v-preset">
      <option value="palette_knife_hinge">Palette-Knife Hinge (+1.0)</option>
      <option value="framer_4mat_optical">Framer 4-Mat Optical (+0.85)</option>
      <option value="counterphase_ringing_cancel">Counter-Phase Divergence (-0.65)</option>
      <option value="toggle_off_passthrough">Bit-Exact Toggle-OFF (0.0)</option>
    </select>
    <div class="power-only">
      <label>Style A</label>
      <select id="v-sa">
        <option value="impasto_palette_knife">Impasto Palette-Knife</option>
        <option value="ukiyo_woodblock_ink">Ukiyo Woodblock Ink</option>
        <option value="pointillist_4mat_optical">Pointillist 4-Mat Optical</option>
        <option value="charcoal_chiaroscuro">Charcoal Chiaroscuro</option>
      </select>
      <label>Style B</label>
      <select id="v-sb">
        <option value="ukiyo_woodblock_ink">Ukiyo Woodblock Ink</option>
        <option value="impasto_palette_knife">Impasto Palette-Knife</option>
        <option value="pointillist_4mat_optical">Pointillist 4-Mat Optical</option>
        <option value="charcoal_chiaroscuro">Charcoal Chiaroscuro</option>
      </select>
      <label>Dicke Switch Polarity [-1.0 .. +1.0]: <span id="lbl-pol">0.85</span></label>
      <input id="v-pol" type="range" min="-1" max="1" step="0.05" value="0.85" oninput="document.getElementById('lbl-pol').textContent=this.value" />
      <label>Hinge Sharpness [0.0 Optical .. 1.0 Knife]: <span id="lbl-hs">0.75</span></label>
      <input id="v-hs" type="range" min="0" max="1" step="0.05" value="0.75" oninput="document.getElementById('lbl-hs').textContent=this.value" />
      <label>Mix Ratio [0.0 .. 1.0]: <span id="lbl-mix">0.50</span></label>
      <input id="v-mix" type="range" min="0" max="1" step="0.05" value="0.50" oninput="document.getElementById('lbl-mix').textContent=this.value" />
      <label>Style Strength [0.0 = OFF .. 2.0]: <span id="lbl-str">1.0</span></label>
      <input id="v-str" type="range" min="0" max="2" step="0.05" value="1.0" oninput="document.getElementById('lbl-str').textContent=this.value" />
    </div>
    <button class="run" onclick="renderVisual()">Render on Curve Manifold</button>
    <div class="img-row">
      <div><div class="sub">Scaffold (LL preserved)</div><img id="img-base" alt="scaffold" /></div>
      <div><div class="sub">Dicke / Curve Output</div><img id="img-out" alt="output" /></div>
    </div>
    <pre id="v-tel">Ready.</pre>
  </section>

  <section class="card">
    <h2>2. Da Vinci's Sound Deck (4 Orchestral Families + Diphthongs)</h2>
    <label>Playback Mode</label>
    <select id="a-mode">
      <option value="symphony">Full 4-Family Symphony (Flute -&gt; Horn -&gt; Cello -&gt; Oboe)</option>
      <option value="voice">Single Orchestral Voice Audition</option>
    </select>
    <label>Acoustic Diphthong Bolt [0.0 Flat Score .. 1.0 Full Manifold]: <span id="lbl-dip">1.0</span></label>
    <input id="a-dip" type="range" min="0" max="1" step="0.05" value="1.0" oninput="document.getElementById('lbl-dip').textContent=this.value" />
    <div class="power-only">
      <label>Family (Voice Mode)</label>
      <select id="a-fam">
        <option value="woodwinds">Woodwinds (Jet / Reed Diphthong)</option>
        <option value="brass">Brass (Lip-Buzz + Risset Flare)</option>
        <option value="strings">Strings (Helmholtz Bow Stick-Slip)</option>
        <option value="percussion">Percussion (PhISM Modal Wrap)</option>
      </select>
      <label>Instrument</label>
      <select id="a-inst">
        <option value="flute">Flute</option><option value="clarinet">Clarinet</option>
        <option value="oboe">Oboe</option><option value="bassoon">Bassoon</option>
        <option value="horn">French Horn</option><option value="trumpet">Trumpet</option>
        <option value="trombone">Trombone</option><option value="violin">Violin</option>
        <option value="cello">Cello</option><option value="timpani">Timpani</option>
        <option value="cymbal">Suspended Cymbal</option><option value="snare">Brushed Snare</option>
        <option value="marimba">Marimba</option>
      </select>
      <label>Percussion-Wrap Handoff Hinges (Symphony Mode)</label>
      <select id="a-wrap"><option value="true">ON (Zero Pitched Overlap)</option><option value="false">OFF (Direct Unwrapped Clash)</option></select>
    </div>
    <button class="run" onclick="renderAudio()">Synthesize 44.1 kHz WAV</button>
    <audio id="a-player" controls></audio>
    <pre id="a-tel">Ready.</pre>
  </section>

  <section class="card">
    <h2>3. Molt &amp; Bolt 6-Gon Key Rack (~17-29 KB Portable Bolts)</h2>
    <div style="margin-bottom:8px;">
      <span class="badge">6-gon 3.0 bpw</span><span class="badge">Toggle-OFF = 0.0</span><span class="badge">Zero Scraped IP</span>
    </div>
    <pre id="bolts-list">Loading bolts...</pre>
  </section>
</main>
<script>
let uiMode = 'zero_chrome';
function setMode(m) {
  uiMode = m;
  document.body.classList.toggle('power-user', m === 'power_user');
  document.getElementById('btn-zero').classList.toggle('active', m === 'zero_chrome');
  document.getElementById('btn-power').classList.toggle('active', m === 'power_user');
}
async function renderVisual() {
  const payload = {
    ui_mode: uiMode,
    tool: document.getElementById('v-tool').value,
    preset: document.getElementById('v-preset').value,
    style_a: document.getElementById('v-sa').value,
    style_b: document.getElementById('v-sb').value,
    dicke_polarity: parseFloat(document.getElementById('v-pol').value),
    hinge_sharpness: parseFloat(document.getElementById('v-hs').value),
    mix_ratio: parseFloat(document.getElementById('v-mix').value),
    strength: parseFloat(document.getElementById('v-str').value),
  };
  const r = await fetch('/api/visual/render', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const d = await r.json();
  document.getElementById('img-base').src = d.scaffold_png_data_url;
  document.getElementById('img-out').src = d.image_png_data_url;
  document.getElementById('v-tel').textContent = JSON.stringify(d.telemetry, null, 2);
}
async function renderAudio() {
  const payload = {
    mode: document.getElementById('a-mode').value,
    diphthong_bolt: parseFloat(document.getElementById('a-dip').value),
    family: document.getElementById('a-fam').value,
    instrument: document.getElementById('a-inst').value,
    wrap_percussion_hinges: document.getElementById('a-wrap').value === 'true',
  };
  const r = await fetch('/api/audio/render', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const d = await r.json();
  document.getElementById('a-player').src = d.audio_wav_data_url;
  document.getElementById('a-tel').textContent = JSON.stringify(d.telemetry, null, 2);
}
async function loadBolts() {
  const r = await fetch('/api/bolts');
  const d = await r.json();
  document.getElementById('bolts-list').textContent = JSON.stringify(d, null, 2);
}
loadBolts();
renderVisual();
</script>
</body>
</html>
"""


class EmporiumHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # Keep local server quiet unless verbose

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        self._send(code, json.dumps(obj, indent=2).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/health":
            self._send_json(200, {"ok": True, "service": "davincis_manifold_art_emporium", "zero_external_network": True})
        elif path == "/api/presets":
            self._send_json(200, {"ok": True, "presets": {k: vars(v) for k, v in PRESETS.items()}})
        elif path == "/api/bolts":
            self._send_json(200, list_bolts_api())
        else:
            self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"ok": False, "error": "invalid_json"})
            return
        if path == "/api/visual/render":
            self._send_json(200, render_visual_api(payload))
        elif path == "/api/audio/render":
            self._send_json(200, render_audio_api(payload))
        else:
            self._send_json(404, {"ok": False, "error": "not_found"})


def make_server(host: str = "127.0.0.1", port: int = 8799) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), EmporiumHandler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Da Vinci's Manifold Art Emporium local studio server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8799)
    args = ap.parse_args()
    srv = make_server(args.host, args.port)
    print(f"[EMPORIUM UX] Serving at http://{args.host}:{args.port} (zero external CDNs)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
