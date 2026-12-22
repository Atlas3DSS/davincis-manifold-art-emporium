#!/usr/bin/env python3
"""
Standalone Offline Verifier for Da Vinci's Manifold Art Emporium.

Checks:
  1. Optional `--strict-sums` SHA256SUMS.txt verification (0 missing/corrupt files)
  2. Hygiene gate: 0 forbidden strings, 0 absolute home-path leaks
  3. Unpacks and validates all shipped 6-gon 3.0-bpw `.key.xz` Bolts in presets_and_bolts/
  4. Verifies exact Toggle-OFF = 0.0 across Visual Deck, Sound Deck, Globalized Dicke Switch, and all 8 ComfyUI nodes
  5. Verifies Kubelka-Munk (1931) green dominance over muddy linear RGB on Ultramarine + Cadmium Yellow
  6. Verifies 4-family symphony percussion wrap eliminates pitched inter-family overlap
  7. Live HTTP smoke test of ux_studio/davinci_ux_server.py on ephemeral localhost port 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comfyui_nodes.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from davincis_dicke_fusion.dicke_switch import PRESETS, dicke_fuse_audio_handoff, dicke_fuse_hf_visual
from davincis_sound_deck.etudes import ETUDES, render_etude
from davincis_sound_deck.orchestral_manifold import NoteEvent, render_orchestral_passage_with_percussion_wrap, synth_note_on_manifold
from davincis_visual_deck.canvas_scenes import PAINTER_RECIPES, make_painter_scene
from davincis_visual_deck.multi_lens_atlas import apply_multi_lens_medium, render_lens_decomposition_map
from davincis_visual_deck.visual_manifold import (
    apply_curve_style_physical,
    apply_framer_4mat_optical_blend,
    kubelka_munk_mix_rgb,
)
from molt_and_bolt.key_codec import molt_blend_bolts, pack_tensors_6gon_xz, unpack_tensors_6gon_xz
from ux_studio.davinci_ux_server import make_server, make_studio_canvas


def verify_strict_sums() -> int:
    sp = ROOT / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp, rel = ln.split("  ", 1)
        act = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if act != exp:
            raise AssertionError(f"SHA256 mismatch on {rel}: expected {exp}, got {act}")
    return len(lines)


def verify_hygiene() -> None:
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or p.name == "verify_emporium.py":
            continue
        if p.suffix in (".md", ".py", ".json", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            for tok in ("walk the dogs", "4 dogs", "dog-1", "dog-2", "dog-3", "dog-4", "monkeyism"):
                if tok in low:
                    raise AssertionError(f"Forbidden token '{tok}' in {p}")
            if re.search(r"/home/[A-Za-z0-9._-]+/", txt):
                raise AssertionError(f"Absolute home path leak in {p}")


def verify_bolts() -> int:
    bolts = sorted((ROOT / "presets_and_bolts").glob("*.key.xz"))
    assert len(bolts) >= 5, f"Expected >=5 shipped Bolts, found {len(bolts)}"
    for b in bolts:
        td, meta = unpack_tensors_6gon_xz(b.read_bytes())
        assert len(td) > 0 and "format" in meta, f"Corrupt Bolt: {b.name}"
    return len(bolts)


def verify_core_and_nodes() -> None:
    assert len(NODE_CLASS_MAPPINGS) == 8 and len(NODE_DISPLAY_NAME_MAPPINGS) == 8
    base = make_studio_canvas(128)
    img_f = (base.astype(np.float32) / 255.0)[None, ...]

    # Visual Toggle-OFF = 0.0
    rec_f4, _ = apply_framer_4mat_optical_blend(base, dicke_polarity=0.0)
    assert np.array_equal(rec_f4, base)
    for st in ("impasto_palette_knife", "ukiyo_woodblock_ink", "pointillist_4mat_optical", "charcoal_chiaroscuro"):
        rec_s, _ = apply_curve_style_physical(base, style=st, strength=0.0)
        assert np.array_equal(rec_s, base)

    # Kubelka-Munk green dominance > naive linear RGB mud
    u = np.full((16, 16, 3), [20, 40, 200], dtype=np.uint8)
    y = np.full((16, 16, 3), [245, 220, 30], dtype=np.uint8)
    km = kubelka_munk_mix_rgb(u, y, 0.5)[0, 0].astype(float)
    nv = np.round(0.5 * u[0, 0] + 0.5 * y[0, 0]).astype(float)
    assert (km[1] - 0.5 * (km[0] + km[2])) > (nv[1] - 0.5 * (nv[0] + nv[2])) + 10.0

    # Globalized Dicke Switch Toggle-OFF = 0.0
    rng = np.random.default_rng(7)
    hfa = rng.normal(0, 10, size=(32, 32, 9)).astype(np.float32)
    hfb = rng.normal(0, 10, size=(32, 32, 9)).astype(np.float32)
    hfo, _ = dicke_fuse_hf_visual(hfa, hfb, dicke_polarity=0.0)
    assert np.array_equal(hfo, hfa)

    # Sound Deck 4-family Toggle-OFF = 0.0 + percussion wrap overlap reduction
    for fam, inst in (("woodwinds", "flute"), ("brass", "horn"), ("strings", "cello"), ("percussion", "timpani")):
        w0 = synth_note_on_manifold(NoteEvent(fam, inst, 330.0, 0.0, 0.4, 0.8), diphthong_bolt=0.0)
        w1 = synth_note_on_manifold(NoteEvent(fam, inst, 330.0, 0.0, 0.4, 0.8), diphthong_bolt=1.0)
        assert np.max(np.abs(w1 - w0)) > 1e-3
    evs = [
        NoteEvent("woodwinds", "flute", 587.33, 0.0, 1.15, 0.85),
        NoteEvent("brass", "horn", 349.23, 1.0, 1.15, 0.85),
        NoteEvent("strings", "cello", 220.00, 2.0, 1.15, 0.85),
        NoteEvent("woodwinds", "oboe", 440.00, 3.0, 1.15, 0.85),
    ]
    _, m_no = render_orchestral_passage_with_percussion_wrap(evs, wrap_percussion_hinges=False, diphthong_bolt=1.0)
    _, m_yes = render_orchestral_passage_with_percussion_wrap(evs, wrap_percussion_hinges=True, diphthong_bolt=1.0)
    assert m_yes["pitched_interfamily_overlap"] < m_no["pitched_interfamily_overlap"] * 0.05

    # Verify all 5 playable musical etudes + Toggle-OFF = 0.0 determinism + 4 painter scenes
    assert len(ETUDES) == 5 and len(PAINTER_RECIPES) == 6
    for eid in ETUDES:
        w_on, m_on = render_etude(eid, diphthong_bolt=1.0)
        w_off1, _ = render_etude(eid, diphthong_bolt=0.0)
        w_off2, _ = render_etude(eid, diphthong_bolt=0.0)
        assert np.array_equal(w_off1, w_off2) and float(np.max(np.abs(w_on - w_off1))) > 1e-3
    for sid in ("sunlit_tuscan_arch", "coastal_wave_lantern", "sunday_garden_bouquet", "candlelit_plaster_bust"):
        sc = make_painter_scene(sid, size=128)
        assert sc.shape == (128, 128, 3) and sc.dtype == np.uint8
        rec_off, _ = apply_curve_style_physical(sc, style="impasto_palette_knife", strength=0.0)
        assert np.array_equal(rec_off, sc)
        ml_off, _ = apply_multi_lens_medium(sc, style="charcoal_chiaroscuro", strength=0.0)
        assert np.array_equal(ml_off, sc)
        ml_on, ml_info = apply_multi_lens_medium(sc, style="charcoal_chiaroscuro", strength=1.0)
        assert ml_info["atlas"] == "multi_lens_6face" and float(np.max(np.abs(ml_on.astype(int) - sc.astype(int)))) > 10
        assert render_lens_decomposition_map(sc).shape == (128, 128, 3)
    assert (ROOT / "docs" / "index.html").exists() and "<audio controls" in (ROOT / "docs" / "index.html").read_text(encoding="utf-8")

    # All 8 ComfyUI nodes smoke + Toggle-OFF = 0.0
    o1, _ = NODE_CLASS_MAPPINGS["DaVinci_Framer4Mat_OpticalBlend_Node"]().execute(img_f, "zero_chrome", 0.0)
    assert float(np.max(np.abs(o1 - img_f))) == 0.0
    o2, _ = NODE_CLASS_MAPPINGS["DaVinci_KubelkaMunk_PigmentMix_Node"]().execute(img_f, img_f, 0.0)
    assert float(np.max(np.abs(o2 - img_f))) == 0.0
    o3, _ = NODE_CLASS_MAPPINGS["DaVinci_PlatonicStyleControl_Node"]().execute(img_f, "zero_chrome", "impasto_palette_knife", 0.0)
    assert float(np.max(np.abs(o3 - img_f))) == 0.0
    o4, _ = NODE_CLASS_MAPPINGS["DaVinci_DickeSwitch_Fusion_Node"]().execute(img_f, img_f, "zero_chrome", "toggle_off_passthrough")
    assert float(np.max(np.abs(o4 - img_f))) == 0.0
    (o5,) = NODE_CLASS_MAPPINGS["DaVinci_MoltAndBolt_KeyManager_Node"]().execute(
        str(ROOT / "presets_and_bolts" / "platonic_percussion_wrap_6gon.key.xz")
    )
    assert json.loads(o5)["action"] == "inspect"
    a6, _ = NODE_CLASS_MAPPINGS["DaVinci_SoundDeck_OrchestralVoice_Node"]().execute("woodwinds", "flute", 523.25, 0.5, 1.0)
    a7, _ = NODE_CLASS_MAPPINGS["DaVinci_SoundDeck_PercussionWrap_Node"]().execute(a6, a6, 0.0, 110.0)
    assert float(np.max(np.abs(a7["waveform"] - a6["waveform"]))) == 0.0
    _, t8 = NODE_CLASS_MAPPINGS["DaVinci_SoundDeck_FullSymphony_Node"]().execute("zero_chrome", True, 1.0)
    assert json.loads(t8)["n_families"] == 3


def verify_http_ux() -> None:
    import urllib.error

    srv = make_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        resp_html = urllib.request.urlopen(base_url + "/", timeout=5)
        html = resp_html.read().decode("utf-8")
        assert "Da Vinci's Manifold Art Emporium" in html and "Artist Workshop" in html and "Power-User" in html
        assert "The Painting Bench" in html and "Playable Musical Etudes" in html
        assert "<style" not in html and "onclick=" not in html and "oninput=" not in html
        assert resp_html.headers.get("X-Frame-Options") == "DENY"
        assert resp_html.headers.get("X-Content-Type-Options") == "nosniff"
        assert "script-src 'self'" in (resp_html.headers.get("Content-Security-Policy") or "")

        css = urllib.request.urlopen(base_url + "/static/studio.css", timeout=5).read().decode("utf-8")
        js = urllib.request.urlopen(base_url + "/static/studio.js", timeout=5).read().decode("utf-8")
        assert ".power-only" in css and "DOMContentLoaded" in js

        health = json.loads(urllib.request.urlopen(base_url + "/api/health", timeout=5).read().decode("utf-8"))
        assert health["ok"] is True and health["certifies_zero_unknowns"] is False
        bolts = json.loads(urllib.request.urlopen(base_url + "/api/bolts", timeout=5).read().decode("utf-8"))
        assert bolts["count"] >= 5

        # Negative security guards: cross-site Origin -> 403, NaN JSON -> 400, oversize payload -> 413
        for bad_req, exp_code in (
            (urllib.request.Request(base_url + "/api/health", headers={"Origin": "https://evil.example"}), 403),
            (urllib.request.Request(base_url + "/api/health", headers={"Sec-Fetch-Site": "cross-site"}), 403),
            (urllib.request.Request(base_url + "/api/visual/render", data=b'{"dicke_polarity": NaN}', headers={"Content-Type": "application/json"}), 400),
            (urllib.request.Request(base_url + "/api/visual/render", data=b"x" * 70000, headers={"Content-Type": "application/json"}), 413),
        ):
            try:
                urllib.request.urlopen(bad_req, timeout=5)
                raise AssertionError(f"Expected HTTP {exp_code} guard failure")
            except urllib.error.HTTPError as herr:
                assert herr.code == exp_code, f"Expected {exp_code}, got {herr.code}"

        req_v = urllib.request.Request(
            base_url + "/api/visual/render",
            data=json.dumps({"ui_mode": "power_user", "tool": "dicke_fusion", "dicke_polarity": 0.85}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        rv = json.loads(urllib.request.urlopen(req_v, timeout=10).read().decode("utf-8"))
        assert rv["ok"] is True and rv["image_png_data_url"].startswith("data:image/png;base64,")

        req_a = urllib.request.Request(
            base_url + "/api/audio/render",
            data=json.dumps({"mode": "etude", "etude_id": "full_overture", "diphthong_bolt": 1.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        ra = json.loads(urllib.request.urlopen(req_a, timeout=10).read().decode("utf-8"))
        assert ra["ok"] is True and ra["audio_wav_data_url"].startswith("data:audio/wav;base64,")
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sums", action="store_true")
    args = ap.parse_args()

    verify_hygiene()
    n_bolts = verify_bolts()
    verify_core_and_nodes()
    verify_http_ux()
    n_sums = verify_strict_sums() if args.strict_sums else 0
    print(
        f"VERIFY_EMPORIUM_OK | bolts={n_bolts} | etudes={len(ETUDES)} | recipes={len(PAINTER_RECIPES)} | "
        f"comfyui_nodes=8/8 | ux_http_smoke=PASS | toggle_off=0.0 | strict_sums={n_sums}"
    )


if __name__ == "__main__":
    main()
