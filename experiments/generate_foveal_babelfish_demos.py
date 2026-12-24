#!/usr/bin/env python3
"""
Generate playable 44.1 kHz WAV demos & visually verifiable PNG showcase for:
  1. Foveal Collision Fusion Gauge (Constructive Metamer vs Dissonant Nogood Clash vs Orthogonal)
  2. Consented-Voice Babel Fish & Audiobook Prosody Deck (English/Spanish/Japanese/French + Dialogue)
"""
from __future__ import annotations

import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from davincis_sound_deck.babel_fish_deck import (
    render_audiobook_dialogue,
    render_babel_fish_utterance,
)
from davincis_sound_deck.foveal_fusion_gauge import gauge_instrument_pair
from davincis_sound_deck.orchestral_manifold import SR


def write_wav(path: Path, sig: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max(float(np.max(np.abs(sig))), 1e-6)
    scaled = np.clip(sig / max(peak, 1.0) * 0.90, -1.0, 1.0)
    pcm = np.round(scaled * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def load_font(sz: int, bold: bool = False):
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main() -> None:
    out_dir = ROOT / "docs" / "media" / "babelfish"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Foveal Collision Fusion Gauge across 4 diagnostic pairs
    pairs = [
        ("Violin x Viola\n(A4 Unison)", "strings", "violin", 440.0, "strings", "viola", 440.0, "foveal_violin_viola_metamer.wav"),
        ("Violin x Horn\n(A4 Orthogonal)", "strings", "violin", 440.0, "brass", "horn", 440.0, "foveal_violin_horn_metamer.wav"),
        ("Trumpet x Oboe\n(A4/Bb4 m2)", "brass", "trumpet", 440.0, "woodwinds", "oboe", 466.16, "foveal_trumpet_oboe_clash.wav"),
        ("Cello x Flute\n(A3 / E5)", "strings", "cello", 220.0, "woodwinds", "flute", 659.25, None),
    ]
    gauge_rows = []
    for label, fa, ia, qa, fb, ib, qb, wname in pairs:
        wav, meta = gauge_instrument_pair(fa, ia, qa, fb, ib, qb, dur_s=1.5, fusion_alpha=0.5)
        if wname:
            write_wav(out_dir / wname, wav)
        gauge_rows.append((label, meta))

    # 2. Babel Fish cross-lingual prosody invariance + two-character dialogue + Toggle-OFF
    langs = ["english", "spanish", "japanese", "french"]
    bf_metas = {}
    for lg in langs:
        w, m = render_babel_fish_utterance("narrator_warm_baritone", lg, "florence_discovery", 0.35, 1.0)
        write_wav(out_dir / f"babelfish_{lg}_discovery.wav", w)
        bf_metas[lg] = m
    w_off, m_off = render_babel_fish_utterance("narrator_warm_baritone", "english", "florence_discovery", 0.35, 0.0)
    write_wav(out_dir / "babelfish_flat_monotone_off.wav", w_off)
    w_dlg, m_dlg = render_audiobook_dialogue("english", "narrator_warm_baritone", "apprentice_bright_alto", 0.40, 1.0)
    write_wav(out_dir / "babelfish_dialogue_two_characters.wav", w_dlg)

    # Cross-lingual F0 prosody preservation correlation vs English scaffold
    f0_en = np.array(bf_metas["english"]["syllable_mean_f0_hz"])
    corrs = {lg: round(float(np.corrcoef(f0_en, np.array(bf_metas[lg]["syllable_mean_f0_hz"]))[0, 1]), 4) for lg in langs}

    # 3. Render crisp 2-panel visual QA PNG
    W, H = 1480, 660
    BG, CARD, BORDER, INK, MUTED, GRID = (248, 246, 240), (255, 255, 255), (210, 206, 198), (26, 30, 38), (95, 102, 114), (232, 230, 224)
    C_TEAL, C_RED, C_BLUE, C_AMBER, C_PURP = (24, 142, 128), (196, 58, 48), (33, 102, 172), (212, 134, 24), (122, 68, 166)
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    f_t, f_s, f_p, f_l, f_sm = load_font(22, True), load_font(14), load_font(17, True), load_font(12, True), load_font(11)

    def tw(s, fn):
        bb = draw.textbbox((0, 0), s, font=fn)
        return bb[2] - bb[0]

    def cen(cx, y, s, fn, col):
        draw.text((cx - tw(s, fn) / 2, y), s, font=fn, fill=col)

    draw.text((28, 16), "Da Vinci's Sound Deck: Foveal Collision Fusion Gauge & Consented-Voice Babel Fish", font=f_t, fill=INK)
    draw.text((28, 46), "Operationalizing Phengaris x Myrmica perceptual metamerism + Plomp-Levelt roughness + Cross-Lingual Prosody Invariance (Toggle-OFF = 0.0)", font=f_s, fill=MUTED)

    # Panel A (Left): Foveal Gauge bars across 4 pairs
    ax0, ay0, ax1, ay1 = 28, 80, 725, 628
    draw.rounded_rectangle([ax0, ay0, ax1, ay1], radius=10, fill=CARD, outline=BORDER, width=2)
    draw.text((ax0 + 18, ay0 + 14), "A. Foveal Collision Fusion Gauge (Lock vs Roughness Nogood)", font=f_p, fill=INK)
    draw.text((ax0 + 18, ay0 + 38), "Predicts coherent fusion vs critical-band beating clash before blending", font=f_sm, fill=MUTED)
    px0, py0, px1, py1 = ax0 + 58, ay0 + 92, ax1 - 24, ay1 - 110
    for tk in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = py1 - tk * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
        draw.text((px0 - 36, yy - 6), f"{tk:.2f}", font=f_sm, fill=MUTED)
    draw.line([(px0, py1), (px1, py1)], fill=INK, width=2)
    draw.line([(px0, py0), (px0, py1)], fill=INK, width=2)
    gw = (px1 - px0) / len(gauge_rows)
    for i, (lbl, m) in enumerate(gauge_rows):
        cx = px0 + (i + 0.5) * gw
        v_lock = m["foveal_lock_score"]
        v_rgh = m["critical_band_roughness_nogood"]
        v_coh = m["fusion_coherence_score"]
        for dx, val, col in [(-30, v_lock, C_BLUE), (0, v_rgh, C_RED), (30, v_coh, C_TEAL)]:
            bh = val * (py1 - py0)
            draw.rectangle([cx + dx - 12, py1 - bh, cx + dx + 12, py1], fill=col, outline=INK, width=1)
            cen(cx + dx, py1 - bh - 15, f"{val:.2f}", f_sm, col)
        for li, ln in enumerate(lbl.split("\n")):
            cen(cx, py1 + 8 + li * 14, ln, f_l if li == 0 else f_sm, INK if li == 0 else MUTED)
        tag = m["verdict"].replace("CONSTRUCTIVE_FOVEAL_", "").replace("DISSONANT_NOGOOD_", "NOGOOD ")
        cen(cx, py1 + 40, tag, f_sm, C_RED if "NOGOOD" in tag else C_TEAL)

    draw.rectangle([ax0 + 24, ay1 - 36, ax0 + 36, ay1 - 24], fill=C_BLUE)
    draw.text((ax0 + 42, ay1 - 37), "Foveal Lock", font=f_sm, fill=INK)
    draw.rectangle([ax0 + 145, ay1 - 36, ax0 + 157, ay1 - 24], fill=C_RED)
    draw.text((ax0 + 163, ay1 - 37), "Roughness Nogood (Plomp-Levelt)", font=f_sm, fill=INK)
    draw.rectangle([ax0 + 380, ay1 - 36, ax0 + 392, ay1 - 24], fill=C_TEAL)
    draw.text((ax0 + 398, ay1 - 37), "Net Fusion Coherence", font=f_sm, fill=INK)

    # Panel B (Right): Cross-Lingual Prosody Scaffold Preservation + 2-Character Separation
    bx0, by0, bx1, by1 = 748, 80, 1452, 628
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=CARD, outline=BORDER, width=2)
    draw.text((bx0 + 18, by0 + 14), "B. Babel Fish: Prosody Invariance Across 4 Language Charts", font=f_p, fill=INK)
    draw.text((bx0 + 18, by0 + 38), "Strict consented/physical voices only | F0 contour preserved while vocal-tract formants swap", font=f_sm, fill=MUTED)
    qx0, qy0, qx1, qy1 = bx0 + 58, by0 + 92, bx1 - 24, by1 - 125
    ymin, ymax = 90.0, 160.0
    for tk in [100, 120, 140, 160]:
        yy = qy1 - ((tk - ymin) / (ymax - ymin)) * (qy1 - qy0)
        draw.line([(qx0, yy), (qx1, yy)], fill=GRID, width=1)
        draw.text((qx0 - 44, yy - 6), f"{tk}Hz", font=f_sm, fill=MUTED)
    draw.line([(qx0, qy1), (qx1, qy1)], fill=INK, width=2)
    draw.line([(qx0, qy0), (qx0, qy1)], fill=INK, width=2)

    # Flat Toggle-OFF=0.0 baseline
    y_flat = qy1 - ((122.0 - ymin) / (ymax - ymin)) * (qy1 - qy0)
    draw.line([(qx0, y_flat), (qx1, y_flat)], fill=(150, 155, 165), width=2)
    draw.text((qx1 - 165, y_flat - 15), "Toggle-OFF=0.0 (122 Hz flat)", font=f_sm, fill=MUTED)

    lang_styles = [("english", C_BLUE, -3), ("spanish", C_TEAL, -1), ("japanese", C_AMBER, 1), ("french", C_PURP, 3)]
    for lg, col, yoff in lang_styles:
        vals = bf_metas[lg]["syllable_mean_f0_hz"]
        pts = []
        for si, fv in enumerate(vals):
            cx = qx0 + 36 + si * ((qx1 - qx0 - 72) / (len(vals) - 1))
            cy = qy1 - ((fv - ymin) / (ymax - ymin)) * (qy1 - qy0) + yoff
            pts.append((cx, cy))
        for j in range(len(pts) - 1):
            draw.line([pts[j], pts[j + 1]], fill=col, width=3)
        for cx, cy in pts:
            draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=col, outline=CARD, width=1)
    for si in range(6):
        cx = qx0 + 36 + si * ((qx1 - qx0 - 72) / 5.0)
        cen(cx, qy1 + 8, f"Syl {si+1}", f_sm, INK)

    # Legend + character separation audit badge
    lx = bx0 + 24
    for lg, col, _ in lang_styles:
        draw.rectangle([lx, by1 - 86, lx + 12, by1 - 74], fill=col)
        draw.text((lx + 16, by1 - 87), f"{lg.title()} (r={corrs[lg]:.3f})", font=f_sm, fill=INK)
        lx += 162

    sep = m_dlg["foveal_character_separation_audit"]
    badge_txt = f"2-Character Dialogue Audit: {sep['verdict']} | Separation={sep['character_separation_clarity']:.2f} | Consent Gate=ENFORCED"
    draw.rounded_rectangle([bx0 + 20, by1 - 44, bx1 - 20, by1 - 16], radius=6, fill=(32, 46, 62))
    draw.text((bx0 + 30, by1 - 36), badge_txt, font=f_sm, fill=(255, 255, 255))

    out_png = ROOT / "docs" / "media" / "foveal_gauge_and_babelfish_showcase.png"
    img.save(out_png, "PNG")
    # Also save structured summary JSON
    summary = {
        "certifies_zero_unknowns": False,
        "foveal_gauge_pairs": {lbl.replace("\n", " "): m for lbl, m in gauge_rows},
        "babelfish_cross_lingual_f0_corr": corrs,
        "audiobook_dialogue_audit": sep,
        "toggle_off_exact": m_off["toggle_off_exact"],
    }
    (ROOT / "results" / "foveal_gauge_and_babelfish_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"GENERATED showcase PNG ({out_png.stat().st_size} B) + 8 WAV demos + summary JSON")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
