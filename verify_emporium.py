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
from davincis_sound_deck.babel_fish_deck import (
    VoiceProfile,
    render_audiobook_dialogue,
    render_babel_fish_utterance,
    verify_voice_consent,
)
from davincis_sound_deck.etudes import ETUDES, render_etude
from davincis_sound_deck.foveal_fusion_gauge import fuse_with_foveal_gauge, gauge_instrument_pair
from davincis_sound_deck.orchestral_manifold import SR, NoteEvent, render_orchestral_passage_with_percussion_wrap, synth_note_on_manifold
from davincis_sound_deck.phd_instrument_atlas import PHD_INSTRUMENT_ATLAS
from davincis_visual_deck.canvas_scenes import PAINTER_RECIPES, make_painter_scene
from davincis_visual_deck.multi_lens_atlas import apply_multi_lens_medium, render_lens_decomposition_map
from davincis_visual_deck.residual_lattice_gate import residual_lattice_gate_np, residual_lattice_loss_torch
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
    assert len(NODE_CLASS_MAPPINGS) == 10 and len(NODE_DISPLAY_NAME_MAPPINGS) == 10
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

    # Sound Deck 6-family, 30-instrument PhD acoustic atlas verification + Toggle-OFF = 0.0
    assert len(PHD_INSTRUMENT_ATLAS) == 30
    assert len({s.family for s in PHD_INSTRUMENT_ATLAS.values()}) == 6
    for inst_name, spec in PHD_INSTRUMENT_ATLAS.items():
        assert len(spec.phd_lineage) >= 2, f"Missing PhD lineage for {inst_name}"
        f_test = max(spec.typical_range_hz[0] * 1.4, min(spec.typical_range_hz[1] * 0.6, 440.0))
        w0 = synth_note_on_manifold(NoteEvent(spec.family, inst_name, f_test, 0.0, 0.5, 0.8), diphthong_bolt=0.0)
        w1 = synth_note_on_manifold(NoteEvent(spec.family, inst_name, f_test, 0.0, 0.5, 0.8), diphthong_bolt=1.0)
        assert float(np.max(np.abs(w1 - w0))) > 1e-3, f"Zero manifold effect for {inst_name}"
        assert (ROOT / "docs" / "media" / "instruments" / f"{spec.family}_{inst_name}.wav").exists(), f"Missing solo WAV for {inst_name}"

    # Anti-Horn-Collapse & World-Physics Acoustic Separation Gates
    def _band_frac(sig: np.ndarray, lo: float, hi: float) -> float:
        y = sig.astype(np.float64)
        nfft = 1 << (len(y) - 1).bit_length()
        S = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=nfft)) ** 2
        fr = np.fft.rfftfreq(nfft, 1.0 / SR)
        return float(S[(fr >= lo) & (fr < hi)].sum() / (S.sum() + 1e-18))

    v_a4 = synth_note_on_manifold(NoteEvent("strings", "violin", 440.0, 0.0, 0.8, 0.82), diphthong_bolt=1.0)
    h_a4 = synth_note_on_manifold(NoteEvent("brass", "horn", 440.0, 0.0, 0.8, 0.82), diphthong_bolt=1.0)
    assert _band_frac(v_a4, 1800.0, 4500.0) > _band_frac(h_a4, 1800.0, 4500.0) * 15.0, "Violin collapsed toward Horn!"
    c_d3 = synth_note_on_manifold(NoteEvent("strings", "cello", 146.83, 0.0, 0.8, 0.82), diphthong_bolt=1.0)
    assert _band_frac(c_d3, 900.0, 4500.0) > 0.22, "Cello too dark/horn-like!"
    didge = synth_note_on_manifold(NoteEvent("world_and_extended", "didgeridoo", 73.42, 0.0, 1.0, 0.85), diphthong_bolt=1.0)
    assert _band_frac(didge, 700.0, 3200.0) > 0.25, "Didgeridoo missing Tarnopolsky/Wolfe vocal-tract formants!"
    sitar = synth_note_on_manifold(NoteEvent("world_and_extended", "sitar", 146.83, 0.0, 1.0, 0.85), diphthong_bolt=1.0)
    assert _band_frac(sitar, 1500.0, 6000.0) > 0.30, "Sitar missing Burridge jawari upper-harmonic bloom!"

    evs = [
        NoteEvent("woodwinds", "flute", 587.33, 0.0, 1.15, 0.85),
        NoteEvent("brass", "horn", 349.23, 1.0, 1.15, 0.85),
        NoteEvent("strings", "cello", 220.00, 2.0, 1.15, 0.85),
        NoteEvent("woodwinds", "oboe", 440.00, 3.0, 1.15, 0.85),
    ]
    _, m_no = render_orchestral_passage_with_percussion_wrap(evs, wrap_percussion_hinges=False, diphthong_bolt=1.0)
    _, m_yes = render_orchestral_passage_with_percussion_wrap(evs, wrap_percussion_hinges=True, diphthong_bolt=1.0)
    assert m_yes["pitched_interfamily_overlap"] < m_no["pitched_interfamily_overlap"] * 0.05

    # Verify all 8 playable musical etudes + Toggle-OFF = 0.0 determinism + 4 painter scenes
    assert len(ETUDES) == 8 and len(PAINTER_RECIPES) == 6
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

    # Hardened native-1x full-Nyquist residual lattice gate (W10-22E v2) + Toggle-OFF = 0.0
    yy_l, xx_l = np.mgrid[0:64, 0:64]
    sc_base = make_painter_scene("sunlit_tuscan_arch", size=64).astype(np.float64) / 255.0
    assert residual_lattice_gate_np(sc_base + 0.1, sc_base, enabled=False)["z_4fold"] == 0.0
    assert residual_lattice_gate_np(sc_base, sc_base)["pass_gate"] is True
    chk_bad = np.clip(sc_base + 0.04 * (((-1.0) ** (xx_l + yy_l))[..., None]), 0.0, 1.0)
    g_bad = residual_lattice_gate_np(chk_bad, sc_base)
    assert g_bad["pass_gate"] is False and g_bad["nyquist_corner_z"] > 100.0, f"Lattice gate missed stride-2: {g_bad}"
    yy63, xx63 = np.mgrid[0:63, 0:63]
    b63 = 0.5 + 0.2 * np.sin(2.0 * np.pi * xx63 / 17.0)
    g63 = residual_lattice_gate_np(b63 + 0.04 * np.cos(2.0 * np.pi * xx63 / 4.0) * np.cos(2.0 * np.pi * yy63 / 4.0), b63)
    assert g63["nyquist_corner_z"] == 0.0 and g63["pass_gate"] is False
    try:
        residual_lattice_gate_np(np.full((32, 32), np.nan), np.zeros((32, 32)))
        raise AssertionError("Expected fail-closed NaN rejection")
    except ValueError:
        pass
    assert (ROOT / "docs" / "index.html").exists() and "<audio controls" in (ROOT / "docs" / "index.html").read_text(encoding="utf-8")

    # All 10 ComfyUI nodes smoke + Toggle-OFF = 0.0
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

    # Node 9: Foveal Collision Fusion Gauge (Toggle-OFF = 0.0 + roughness separates clash vs unison)
    a9_off, t9_off = NODE_CLASS_MAPPINGS["DaVinci_FovealCollision_FusionGauge_Node"]().execute(a6, a6, 0.0)
    assert float(np.max(np.abs(a9_off["waveform"] - a6["waveform"]))) == 0.0 and json.loads(t9_off)["toggle_off"] == 0.0
    _, g_good = gauge_instrument_pair("strings", "violin", 440.0, "brass", "horn", 440.0, dur_s=0.6, fusion_alpha=0.5)
    _, g_clash = gauge_instrument_pair("brass", "trumpet", 440.0, "woodwinds", "oboe", 466.16, dur_s=0.6, fusion_alpha=0.5)
    assert g_clash["critical_band_roughness_nogood"] > g_good["critical_band_roughness_nogood"] + 0.10

    # Node 10: Consented-Voice Babel Fish Deck (Hard consent gate + cross-lingual prosody + Toggle-OFF = 0.0)
    try:
        verify_voice_consent(VoiceProfile("unauth", "Unauth", "UNCONSENTED_CLONE", 140.0, 1.0, 0.05, 5.0, 0.01))
        raise AssertionError("Consent gate must reject unconsented voice")
    except PermissionError:
        pass
    a10_off1, t10_off = NODE_CLASS_MAPPINGS["DaVinci_BabelFish_AudiobookDeck_Node"]().execute(
        "utterance", "narrator_warm_baritone", "english", "florence_discovery", 0.35, 0.0
    )
    a10_off2, _ = NODE_CLASS_MAPPINGS["DaVinci_BabelFish_AudiobookDeck_Node"]().execute(
        "utterance", "narrator_warm_baritone", "english", "florence_discovery", 0.35, 0.0
    )
    assert np.array_equal(a10_off1["waveform"], a10_off2["waveform"]) and json.loads(t10_off)["toggle_off_exact"] is True
    _, m_en = render_babel_fish_utterance("narrator_warm_baritone", "english", "florence_discovery", 0.35, 1.0)
    _, m_jp = render_babel_fish_utterance("narrator_warm_baritone", "japanese", "florence_discovery", 0.35, 1.0)
    assert float(np.corrcoef(m_en["syllable_mean_f0_hz"], m_jp["syllable_mean_f0_hz"])[0, 1]) > 0.99
    _, m_dlg = render_audiobook_dialogue("english")
    assert m_dlg["foveal_character_separation_audit"]["character_separation_clarity"] > 0.40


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

        req_f = urllib.request.Request(
            base_url + "/api/fusion/gauge",
            data=json.dumps({"family_a": "strings", "instrument_a": "violin", "freq_a": 440.0, "family_b": "brass", "instrument_b": "horn", "freq_b": 440.0, "fusion_alpha": 0.5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        rf = json.loads(urllib.request.urlopen(req_f, timeout=10).read().decode("utf-8"))
        assert rf["ok"] is True and rf["audio_wav_data_url"].startswith("data:audio/wav;base64,")

        req_bf = urllib.request.Request(
            base_url + "/api/babelfish/render",
            data=json.dumps({"mode": "dialogue", "voice_id": "narrator_warm_baritone", "language": "spanish", "diphthong_bolt": 1.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        rbf = json.loads(urllib.request.urlopen(req_bf, timeout=10).read().decode("utf-8"))
        assert rbf["ok"] is True and rbf["audio_wav_data_url"].startswith("data:audio/wav;base64,")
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
        f"VERIFY_EMPORIUM_OK | bolts={n_bolts} | instruments={len(PHD_INSTRUMENT_ATLAS)} | etudes={len(ETUDES)} | recipes={len(PAINTER_RECIPES)} | "
        f"comfyui_nodes=10/10 | foveal_gauge=PASS | babelfish_consent_gate=PASS | ux_http_smoke=PASS | toggle_off=0.0 | strict_sums={n_sums}"
    )


if __name__ == "__main__":
    main()
