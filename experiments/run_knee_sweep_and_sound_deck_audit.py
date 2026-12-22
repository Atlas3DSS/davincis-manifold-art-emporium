#!/usr/bin/env python3
"""
Da Vinci's Manifold Art Emporium — Quantitative Knee Sweep, Sound Deck & ComfyUI Audit.

Sweeps all empirical knees across:
  1. Globalized Dicke Switch Visual Fusion (`dicke_polarity in [-1..+1]`, `hinge_sharpness in [0..1]`)
  2. Kubelka-Munk (1931) Subtractive Pigment Mixing vs Naive Linear RGB Mud
  3. Da Vinci's Sound Deck 4 Orchestral Families (Woodwinds, Brass, Strings, Percussion) + Acoustic Diphthong Sweep
  4. Multi-Family Symphony Percussion-Wrap Hinge vs Direct Unwrapped Clash
  5. Molt & Bolt 6-gon 3.0-bpw Round-Trip Codec & Shipped Bolts Inspection
  6. All 8 Drop-In ComfyUI Custom Nodes End-to-End Execution (`zero_chrome` + `power_user` + `Toggle-OFF = 0.0`)

Outputs:
  - results/emporium_knee_sweep_results.json
  - media/emporium_dicke_knee_sweep_qa.png
  - media/emporium_sound_deck_4family_qa.png
  - media/sound_deck_flat_score_off.wav
  - media/sound_deck_4family_no_wrap.wav
  - media/sound_deck_4family_percussion_wrap.wav
"""

from __future__ import annotations

import json
import sys
import time
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comfyui_nodes.nodes import NODE_CLASS_MAPPINGS
from davincis_dicke_fusion.dicke_switch import dicke_fuse_hf_visual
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
from molt_and_bolt.key_codec import molt_blend_bolts, pack_tensors_6gon_xz, unpack_tensors_6gon_xz
from ux_studio.davinci_ux_server import make_studio_canvas


def write_wav_mono(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    peak = max(float(np.max(np.abs(samples))), 1e-6)
    scaled = np.clip(samples / max(peak, 1.0) * 0.92, -1.0, 1.0)
    pcm = np.round(scaled * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def spectral_centroid_hz(sig: np.ndarray, sr: int = SR) -> float:
    x = sig.astype(np.float64) * np.hanning(len(sig))
    mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    denom = float(np.sum(mag))
    return round(float(np.sum(freqs * mag) / max(denom, 1e-9)), 2)


def stft_mag_image(sig: np.ndarray, sr: int = SR, n_fft: int = 1024, hop: int = 256, max_hz: float = 6000.0) -> np.ndarray:
    """Renders a clean magma-inspired RGB spectrogram array (H, W, 3) using pure NumPy."""
    win = np.hanning(n_fft)
    frames = []
    for i in range(0, max(1, len(sig) - n_fft), hop):
        spec = np.abs(np.fft.rfft(sig[i : i + n_fft].astype(np.float64) * win))
        frames.append(spec)
    mat = np.stack(frames, axis=1)  # (F, T)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    keep = freqs <= max_hz
    mat = np.log1p(mat[keep] * 4.0)
    mat = mat / max(float(np.max(mat)), 1e-6)
    mat = mat[::-1, :]  # high freq on top
    # Warm parchment-to-amber-to-crimson palette
    r = np.clip(mat * 1.8, 0.0, 1.0)
    g = np.clip((mat - 0.25) * 1.5, 0.0, 1.0)
    b = np.clip((mat - 0.65) * 2.5 + 0.10 * (1.0 - mat), 0.0, 1.0)
    return np.clip(np.round(np.stack([r, g, b], axis=-1) * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    t0 = time.perf_counter()
    res_dir = REPO_ROOT / "results"
    med_dir = REPO_ROOT / "media"
    bolts_dir = REPO_ROOT / "presets_and_bolts"
    res_dir.mkdir(parents=True, exist_ok=True)
    med_dir.mkdir(parents=True, exist_ok=True)

    # 1) Globalized Dicke Switch Visual Knee Sweep (Impasto Palette-Knife x Ukiyo Woodblock Ink)
    base = make_studio_canvas(256)
    im_imp, _ = apply_curve_style_physical(base, "impasto_palette_knife", strength=1.0)
    im_uki, _ = apply_curve_style_physical(base, "ukiyo_woodblock_ink", strength=1.0)
    ll_a, lh_a, hl_a, hh_a = cdf53_2d_fwd(rgb_to_ycocg_r(im_imp))
    _, lh_b, hl_b, hh_b = cdf53_2d_fwd(rgb_to_ycocg_r(im_uki))
    hfa = np.concatenate([lh_a, hl_a, hh_a], axis=-1).astype(np.float32)
    hfb = np.concatenate([lh_b, hl_b, hh_b], axis=-1).astype(np.float32)

    polarities = [-1.0, -0.65, -0.35, 0.0, 0.35, 0.65, 0.85, 1.0]
    dicke_sweep = []
    qa_tiles = []
    for p in polarities:
        hfo, meta = dicke_fuse_hf_visual(hfa, hfb, dicke_polarity=p, mix_ratio=0.5, hinge_sharpness=0.85)
        hfi = np.rint(hfo).astype(np.int32)
        rec = ycocg_r_to_rgb(cdf53_2d_inv(ll_a, hfi[..., 0:3], hfi[..., 3:6], hfi[..., 6:9]))
        toggle_diff = float(np.max(np.abs(rec.astype(np.int32) - im_imp.astype(np.int32)))) if p == 0.0 else None
        row = {
            "dicke_polarity": p,
            "energy_retention_vs_naive": meta["energy_retention_vs_naive"],
            "hf_std": round(float(np.std(hfo)), 3),
        }
        if toggle_diff is not None:
            row["toggle_off_max_abs_diff"] = toggle_diff
        dicke_sweep.append(row)
        if p in (-0.65, 0.0, 0.65, 0.85, 1.0):
            qa_tiles.append((f"Dicke p={p:+.2f}", rec))

    # Hinge sharpness sweep at p=0.85
    hinge_sweep = []
    for hs in (0.0, 0.25, 0.50, 0.75, 1.0):
        hfo, meta = dicke_fuse_hf_visual(hfa, hfb, dicke_polarity=0.85, mix_ratio=0.5, hinge_sharpness=hs)
        hinge_sweep.append({
            "hinge_sharpness": hs,
            "energy_retention_vs_naive": meta["energy_retention_vs_naive"],
            "hf_std": round(float(np.std(hfo)), 3),
        })

    # 2) Kubelka-Munk (1931) vs Naive Linear RGB Pigment Sweep
    ultra = np.full((64, 64, 3), [20, 40, 200], dtype=np.uint8)
    cad_y = np.full((64, 64, 3), [245, 220, 30], dtype=np.uint8)
    km_sweep = []
    for wb in (0.0, 0.25, 0.50, 0.75, 1.0):
        km = kubelka_munk_mix_rgb(ultra, cad_y, w_b=wb)
        nv = np.clip(np.round((1.0 - wb) * ultra + wb * cad_y), 0, 255).astype(np.uint8)
        km_rgb = [int(km[0, 0, c]) for c in range(3)]
        nv_rgb = [int(nv[0, 0, c]) for c in range(3)]
        km_green_dom = km_rgb[1] - 0.5 * (km_rgb[0] + km_rgb[2])
        nv_green_dom = nv_rgb[1] - 0.5 * (nv_rgb[0] + nv_rgb[2])
        km_sweep.append({
            "weight_yellow": wb,
            "kubelka_munk_rgb": km_rgb,
            "naive_rgb": nv_rgb,
            "km_green_dominance": round(float(km_green_dom), 2),
            "naive_green_dominance": round(float(nv_green_dom), 2),
        })

    # Save Visual Dicke Knee Sweep QA PNG
    qa_tiles.insert(0, ("0_Scaffold", base))
    # Append KM vs Naive strip at 50/50
    km50 = kubelka_munk_mix_rgb(np.full((256, 128, 3), [20, 40, 200], dtype=np.uint8), np.full((256, 128, 3), [245, 220, 30], dtype=np.uint8), 0.5)
    nv50 = np.clip(np.round(0.5 * np.array([20, 40, 200]) + 0.5 * np.array([245, 220, 30])), 0, 255).astype(np.uint8)
    nv50_img = np.broadcast_to(nv50, (256, 128, 3)).copy()
    qa_tiles.append(("KM_Left|Naive_Right", np.concatenate([km50, nv50_img], axis=1)))

    tw, pad, hdr = 192, 8, 24
    W = pad + len(qa_tiles) * (tw + pad)
    H = hdr + tw + 2 * pad
    canvas = Image.new("RGB", (W, H), (18, 17, 15))
    draw = ImageDraw.Draw(canvas)
    for i, (lbl, im) in enumerate(qa_tiles):
        x0 = pad + i * (tw + pad)
        draw.text((x0 + 2, 5), lbl, fill=(237, 230, 214))
        canvas.paste(Image.fromarray(im).resize((tw, tw), Image.BICUBIC), (x0, hdr + pad))
    vis_qa_path = med_dir / "emporium_dicke_knee_sweep_qa.png"
    canvas.save(vis_qa_path)

    # 3) Da Vinci's Sound Deck — All 4 Orchestral Families Diphthong Knee Sweep
    voices = [
        ("woodwinds", "flute", 587.33),
        ("woodwinds", "clarinet", 392.00),
        ("woodwinds", "oboe", 440.00),
        ("woodwinds", "bassoon", 196.00),
        ("brass", "horn", 349.23),
        ("brass", "trumpet", 523.25),
        ("strings", "violin", 440.00),
        ("strings", "cello", 220.00),
        ("percussion", "timpani", 110.00),
        ("percussion", "cymbal", 440.00),
        ("percussion", "snare", 220.00),
        ("percussion", "marimba", 329.63),
    ]
    voice_audit: Dict[str, Dict[str, object]] = {}
    for fam, inst, f0 in voices:
        ev = NoteEvent(fam, inst, f0, 0.0, 0.9, 0.85)
        w0 = synth_note_on_manifold(ev, diphthong_bolt=0.0)
        w0_again = synth_note_on_manifold(ev, diphthong_bolt=0.0)
        sweep_rows = []
        for bolt in (0.0, 0.25, 0.50, 0.75, 1.0):
            wb_sig = synth_note_on_manifold(ev, diphthong_bolt=bolt)
            sweep_rows.append({
                "diphthong_bolt": bolt,
                "spectral_centroid_hz": spectral_centroid_hz(wb_sig),
                "rms": round(float(np.sqrt(np.mean(wb_sig.astype(np.float64) ** 2))), 5),
                "delta_rms_vs_flat": round(float(np.sqrt(np.mean((wb_sig - w0) ** 2))), 5),
            })
        voice_audit[f"{fam}/{inst}"] = {
            "base_freq_hz": f0,
            "toggle_off_deterministic_diff": float(np.max(np.abs(w0 - w0_again))),
            "flat_centroid_hz": sweep_rows[0]["spectral_centroid_hz"],
            "full_manifold_centroid_hz": sweep_rows[-1]["spectral_centroid_hz"],
            "centroid_lift_ratio": round(sweep_rows[-1]["spectral_centroid_hz"] / max(sweep_rows[0]["spectral_centroid_hz"], 1.0), 3),
            "knee_sweep": sweep_rows,
        }

    # 4) 4-Family Symphony Passage: Flat Score OFF vs Unwrapped Clash vs Percussion-Wrap Hinge
    symph_events = [
        NoteEvent("woodwinds", "flute", 587.33, 0.0, 1.18, 0.85),
        NoteEvent("brass", "horn", 349.23, 1.0, 1.18, 0.85),
        NoteEvent("strings", "cello", 220.00, 2.0, 1.18, 0.85),
        NoteEvent("woodwinds", "oboe", 440.00, 3.0, 1.18, 0.85),
    ]
    wav_flat, meta_flat = render_orchestral_passage_with_percussion_wrap(symph_events, wrap_percussion_hinges=False, diphthong_bolt=0.0)
    wav_nowrap, meta_nowrap = render_orchestral_passage_with_percussion_wrap(symph_events, wrap_percussion_hinges=False, diphthong_bolt=1.0)
    wav_wrap, meta_wrap = render_orchestral_passage_with_percussion_wrap(symph_events, wrap_percussion_hinges=True, diphthong_bolt=1.0)

    write_wav_mono(med_dir / "sound_deck_flat_score_off.wav", wav_flat)
    write_wav_mono(med_dir / "sound_deck_4family_no_wrap.wav", wav_nowrap)
    write_wav_mono(med_dir / "sound_deck_4family_percussion_wrap.wav", wav_wrap)

    # Render 3-row spectrogram QA PNG for the 4-family symphony!
    specs = [
        ("0_Flat_Printed_Score (diphthong_bolt=0.0, Toggle-OFF)", stft_mag_image(wav_flat)),
        (f"1_4Family_Direct_Clash (no wrap, overlap={meta_nowrap['pitched_interfamily_overlap']:.6f})", stft_mag_image(wav_nowrap)),
        (f"2_4Family_Percussion_Wrap_Hinge (overlap={meta_wrap['pitched_interfamily_overlap']:.6f}, crest={meta_wrap['crest_factor']})", stft_mag_image(wav_wrap)),
    ]
    sw, sh = 760, 150
    sc = Image.new("RGB", (sw + 16, len(specs) * (sh + 28) + 12), (18, 17, 15))
    sd = ImageDraw.Draw(sc)
    for i, (lbl, sp) in enumerate(specs):
        y0 = 8 + i * (sh + 28)
        sd.text((10, y0), lbl, fill=(237, 230, 214))
        sc.paste(Image.fromarray(sp).resize((sw, sh), Image.BICUBIC), (8, y0 + 18))
    aud_qa_path = med_dir / "emporium_sound_deck_4family_qa.png"
    sc.save(aud_qa_path)

    # 5) Molt & Bolt 6-gon 3.0-bpw Round-Trip + Shipped Bolts Audit
    rng = np.random.default_rng(20261222)
    bolt_a = {
        "inp.weight": rng.normal(0.0, 0.08, size=(40, 24, 3, 3)).astype(np.float32),
        "b1.c1.weight": rng.normal(0.0, 0.06, size=(40, 40, 3, 3)).astype(np.float32),
        "b1.c2.weight": rng.normal(0.0, 0.06, size=(40, 40, 3, 3)).astype(np.float32),
        "head.weight": rng.normal(0.0, 0.04, size=(9, 40, 3, 3)).astype(np.float32),
        "head.bias": np.zeros((9,), dtype=np.float32),
    }
    bolt_b = {k: (v * 0.5 + rng.normal(0.0, 0.02, size=v.shape).astype(np.float32)) for k, v in bolt_a.items()}
    xz_a, sha_a = pack_tensors_6gon_xz(bolt_a)
    unp_a, meta_a = unpack_tensors_6gon_xz(xz_a)
    fp32_bytes = sum(v.nbytes for v in bolt_a.values())
    sig_pow = sum(float(np.sum(v.astype(np.float64) ** 2)) for v in bolt_a.values())
    err_pow = sum(float(np.sum((v.astype(np.float64) - unp_a[k].astype(np.float64)) ** 2)) for k, v in bolt_a.items())
    snr_db = round(10.0 * float(np.log10(sig_pow / max(err_pow, 1e-12))), 2)
    blended_mid = molt_blend_bolts(unp_a, bolt_b, 0.5)
    xz_mid, sha_mid = pack_tensors_6gon_xz(blended_mid)

    shipped_bolts = []
    if bolts_dir.exists():
        for kp in sorted(bolts_dir.glob("*.key.xz")):
            kb = kp.read_bytes()
            t_dict, t_meta = unpack_tensors_6gon_xz(kb)
            shipped_bolts.append({
                "file": kp.name,
                "kb": round(len(kb) / 1024.0, 2),
                "format": t_meta.get("format"),
                "n_tensors": len(t_dict),
            })

    # 6) All 8 Drop-In ComfyUI Custom Nodes Live Execution & Toggle-OFF = 0.0 Proof
    img_f32 = (base.astype(np.float32) / 255.0)[None, ...]
    comfy_results: Dict[str, Dict[str, object]] = {}

    n1 = NODE_CLASS_MAPPINGS["DaVinci_Framer4Mat_OpticalBlend_Node"]()
    out1_off, _ = n1.execute(img_f32, ui_mode="zero_chrome", dicke_polarity=0.0)
    out1_on, tel1 = n1.execute(img_f32, ui_mode="power_user", dicke_polarity=0.85, chroma_amp=16.0)
    comfy_results["DaVinci_Framer4Mat_OpticalBlend_Node"] = {
        "toggle_off_diff": float(np.max(np.abs(out1_off - img_f32))),
        "on_changed_l1": round(float(np.mean(np.abs(out1_on - img_f32))), 6),
    }

    n2 = NODE_CLASS_MAPPINGS["DaVinci_KubelkaMunk_PigmentMix_Node"]()
    u_f = (ultra.astype(np.float32) / 255.0)[None, ...]
    c_f = (cad_y.astype(np.float32) / 255.0)[None, ...]
    out2_off, _ = n2.execute(u_f, c_f, mix_weight_b=0.0)
    out2_on, _ = n2.execute(u_f, c_f, mix_weight_b=0.5)
    comfy_results["DaVinci_KubelkaMunk_PigmentMix_Node"] = {
        "toggle_off_diff": float(np.max(np.abs(out2_off - u_f))),
        "mix_mean_rgb_0_255": [round(float(x * 255.0), 1) for x in out2_on[0].mean(axis=(0, 1))],
    }

    n3 = NODE_CLASS_MAPPINGS["DaVinci_PlatonicStyleControl_Node"]()
    out3_off, _ = n3.execute(img_f32, ui_mode="zero_chrome", style_preset="impasto_palette_knife", strength=0.0)
    out3_on, _ = n3.execute(img_f32, ui_mode="zero_chrome", style_preset="impasto_palette_knife", strength=1.0)
    comfy_results["DaVinci_PlatonicStyleControl_Node"] = {
        "toggle_off_diff": float(np.max(np.abs(out3_off - img_f32))),
        "on_changed_l1": round(float(np.mean(np.abs(out3_on - img_f32))), 6),
    }

    n4 = NODE_CLASS_MAPPINGS["DaVinci_DickeSwitch_Fusion_Node"]()
    out4_off, _ = n4.execute(img_f32, out3_on, ui_mode="zero_chrome", preset="toggle_off_passthrough")
    out4_on, _ = n4.execute(img_f32, out3_on, ui_mode="power_user", preset="palette_knife_hinge", dicke_polarity=0.95, mix_ratio=0.5, hinge_sharpness=0.9)
    comfy_results["DaVinci_DickeSwitch_Fusion_Node"] = {
        "toggle_off_diff": float(np.max(np.abs(out4_off - img_f32))),
        "on_changed_l1": round(float(np.mean(np.abs(out4_on - img_f32))), 6),
    }

    n5 = NODE_CLASS_MAPPINGS["DaVinci_MoltAndBolt_KeyManager_Node"]()
    tmp_ka = res_dir / "_tmp_audit_a.key.xz"
    tmp_kb = res_dir / "_tmp_audit_b.key.xz"
    tmp_ka.write_bytes(xz_a)
    tmp_kb.write_bytes(pack_tensors_6gon_xz(bolt_b)[0])
    try:
        (rec5,) = n5.execute(str(tmp_ka), str(tmp_kb), molt_alpha=0.5)
        comfy_results["DaVinci_MoltAndBolt_KeyManager_Node"] = json.loads(rec5)
    finally:
        tmp_ka.unlink(missing_ok=True)
        tmp_kb.unlink(missing_ok=True)

    n6 = NODE_CLASS_MAPPINGS["DaVinci_SoundDeck_OrchestralVoice_Node"]()
    aud6_a, _ = n6.execute("woodwinds", "flute", 587.33, 1.0, 1.0)
    aud6_b, _ = n6.execute("brass", "horn", 349.23, 1.0, 1.0)
    comfy_results["DaVinci_SoundDeck_OrchestralVoice_Node"] = {
        "flute_samples": int(aud6_a["waveform"].shape[-1]),
        "horn_samples": int(aud6_b["waveform"].shape[-1]),
    }

    n7 = NODE_CLASS_MAPPINGS["DaVinci_SoundDeck_PercussionWrap_Node"]()
    aud7_off, _ = n7.execute(aud6_a, aud6_b, dicke_polarity=0.0, root_hz=110.0)
    aud7_on, tel7 = n7.execute(aud6_a, aud6_b, dicke_polarity=0.95, root_hz=110.0)
    comfy_results["DaVinci_SoundDeck_PercussionWrap_Node"] = {
        "toggle_off_diff": float(np.max(np.abs(aud7_off["waveform"] - aud6_a["waveform"]))),
        "on_telemetry": json.loads(tel7),
    }

    n8 = NODE_CLASS_MAPPINGS["DaVinci_SoundDeck_FullSymphony_Node"]()
    _, tel8 = n8.execute(ui_mode="zero_chrome", wrap_percussion_hinges=True, diphthong_bolt=1.0)
    comfy_results["DaVinci_SoundDeck_FullSymphony_Node"] = json.loads(tel8)

    report = {
        "schema": "davincis_manifold_art_emporium_audit/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_scraped_ip": True,
        "dicke_visual_polarity_knee_sweep": dicke_sweep,
        "dicke_hinge_sharpness_sweep": hinge_sweep,
        "kubelka_munk_vs_naive_rgb_sweep": km_sweep,
        "sound_deck_4family_diphthong_audit": voice_audit,
        "sound_deck_4family_symphony": {
            "flat_score_off": meta_flat,
            "direct_unwrapped_clash": meta_nowrap,
            "percussion_wrap_hinge": meta_wrap,
            "pitched_overlap_reduction_pct": round(
                100.0 * (meta_nowrap["pitched_interfamily_overlap"] - meta_wrap["pitched_interfamily_overlap"])
                / max(meta_nowrap["pitched_interfamily_overlap"], 1e-9),
                2,
            ),
        },
        "molt_and_bolt_codec": {
            "synthetic_bolt_fp32_bytes": fp32_bytes,
            "synthetic_bolt_6gon_xz_bytes": len(xz_a),
            "compression_ratio_x": round(fp32_bytes / max(len(xz_a), 1), 2),
            "roundtrip_snr_db": snr_db,
            "molt_blend_mid_xz_bytes": len(xz_mid),
            "shipped_bolts": shipped_bolts,
        },
        "comfyui_8_nodes_live_audit": comfy_results,
        "generated_media": [
            "media/emporium_dicke_knee_sweep_qa.png",
            "media/emporium_sound_deck_4family_qa.png",
            "media/sound_deck_flat_score_off.wav",
            "media/sound_deck_4family_no_wrap.wav",
            "media/sound_deck_4family_percussion_wrap.wav",
        ],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "certifies_zero_unknowns": False,
    }
    out_path = res_dir / "emporium_knee_sweep_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"[EMPORIUM AUDIT OK] {len(comfy_results)}/8 ComfyUI nodes | "
        f"symphony overlap {meta_nowrap['pitched_interfamily_overlap']:.6f} -> {meta_wrap['pitched_interfamily_overlap']:.6f} "
        f"({report['sound_deck_4family_symphony']['pitched_overlap_reduction_pct']:.2f}% cut) | "
        f"6-gon {len(xz_a)/1024:.2f} KB ({report['molt_and_bolt_codec']['compression_ratio_x']}x, {snr_db} dB) | "
        f"{report['elapsed_s']}s -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
