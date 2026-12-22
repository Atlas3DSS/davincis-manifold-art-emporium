#!/usr/bin/env python3
"""
Generates Human-First Playable Showcases for Da Vinci's Manifold Art Emporium:
  1. media/etudes/*.wav — All 5 playable 44.1 kHz musical Études (plus Flat-Score A/B comparison for the Full Overture)
  2. media/play_visual_recipes_showcase.png — 4 recognizable painter's subjects x 5 visual looks (Original + 4 mediums)
  3. media/play_sound_etudes_showcase.png — Visual musical scorecard for all 5 Études
  4. results/playable_showcases_manifest.json — Exact durations, note counts, and A/B metrics
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from davincis_sound_deck.etudes import ETUDES, hz, render_etude
from davincis_sound_deck.orchestral_manifold import SR, NoteEvent, render_orchestral_passage_with_percussion_wrap, synth_note_on_manifold
from davincis_sound_deck.phd_instrument_atlas import PHD_INSTRUMENT_ATLAS
from davincis_visual_deck.canvas_scenes import make_painter_scene
from davincis_visual_deck.multi_lens_atlas import apply_multi_lens_medium, render_lens_decomposition_map
from davincis_visual_deck.visual_manifold import apply_curve_style_physical
from experiments.run_knee_sweep_and_sound_deck_audit import stft_mag_image


def _font(name: str, sz: int):
    p = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(p), sz) if p.exists() else ImageFont.load_default()


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    peak = max(float(np.max(np.abs(samples))), 1e-6)
    scaled = np.clip(samples / max(peak, 1.0) * 0.92, -1.0, 1.0)
    pcm = np.round(scaled * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def build_visual_showcase(out_png: Path) -> None:
    scenes = [
        ("sunlit_tuscan_arch", "Sunlit Tuscan\nArchway"),
        ("coastal_wave_lantern", "Midnight Wave &\nPaper Lantern"),
        ("sunday_garden_bouquet", "Sunflowers &\nCobalt Vase"),
        ("candlelit_plaster_bust", "Candlelit\nStudio Amphora"),
    ]
    styles = [
        (None, "Original Subject", "Untouched base canvas"),
        ("impasto_palette_knife", "Thick Oil Knife", "Carved paint ridges along edges"),
        ("ukiyo_woodblock_ink", "Woodblock Ink", "Bold ink lines + flat color planes"),
        ("pointillist_4mat_optical", "Seurat Shimmer", "Micro-color dots that mix optically"),
        ("charcoal_chiaroscuro", "Charcoal Sketch", "Directional graphite shadow hatching"),
    ]
    cell = 224
    left_w = 165
    pad = 12
    hdr = 92
    W = left_w + len(styles) * (cell + pad) + pad
    H = hdr + len(scenes) * (cell + pad) + pad

    canvas = Image.new("RGB", (W, H), (20, 18, 15))
    d = ImageDraw.Draw(canvas)
    f_h1 = _font("DejaVuSans-Bold.ttf", 22)
    f_sub = _font("DejaVuSans.ttf", 13)
    f_col = _font("DejaVuSans-Bold.ttf", 14)
    f_cap = _font("DejaVuSans.ttf", 11)
    f_row = _font("DejaVuSans-Bold.ttf", 14)

    d.text((20, 14), "Da Vinci's Painting Bench — Pick a Subject, Turn One Dial, Feel the Medium", fill=(238, 210, 134), font=f_h1)
    d.text((20, 42), "Every stroke lives on the underlying shape (zero scraped artist datasets, exact 0% Off-Switch).", fill=(185, 175, 156), font=f_sub)

    for ci, (_, title, cap) in enumerate(styles):
        x0 = left_w + ci * (cell + pad)
        d.text((x0 + 2, 64), title, fill=(240, 234, 220), font=f_col)
        d.text((x0 + 2, 80), cap, fill=(162, 152, 134), font=f_cap)

    for ri, (sid, rlabel) in enumerate(scenes):
        y0 = hdr + pad + ri * (cell + pad)
        base = make_painter_scene(sid, size=256)
        d.text((18, y0 + cell // 2 - 20), rlabel, fill=(238, 230, 214), font=f_row)
        for ci, (st_key, _, _) in enumerate(styles):
            x0 = left_w + ci * (cell + pad)
            im = base if st_key is None else apply_multi_lens_medium(base, style=st_key, strength=1.15)[0]
            canvas.paste(Image.fromarray(im).resize((cell, cell), Image.BICUBIC), (x0, y0))
            d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(58, 52, 42), width=1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def build_multi_lens_ablation(out_png: Path) -> None:
    """Side-by-side proof: Monolithic 1-Lens (boxy grid + dead-center noise) vs Non-Monolithic Multi-Lens Atlas."""
    scenes = [
        ("candlelit_plaster_bust", "Candlelit Amphora\n(Charcoal Study)", "charcoal_chiaroscuro"),
        ("sunlit_tuscan_arch", "Sunlit Tuscan Arch\n(Woodblock Ink)", "ukiyo_woodblock_ink"),
        ("coastal_wave_lantern", "Midnight Wave\n(Thick Oil Knife)", "impasto_palette_knife"),
        ("sunday_garden_bouquet", "Sunflowers & Vase\n(Seurat 6-Gon Dots)", "pointillist_4mat_optical"),
    ]
    cols = [
        ("0. Original Subject", "Untouched base"),
        ("1. Old Monolithic 1-Lens", "Boxy XY grid + dead-center noise"),
        ("2. Multi-Lens 6-Face Atlas", "Angled strokes + clean center fovea"),
        ("3. Active Partial Lenses", "Red=Rim | Teal=Fovea | Blue=Shadow"),
    ]
    cell, left_w, pad, hdr = 224, 175, 12, 92
    W = left_w + len(cols) * (cell + pad) + pad
    H = hdr + len(scenes) * (cell + pad) + pad
    img = Image.new("RGB", (W, H), (20, 18, 15))
    d = ImageDraw.Draw(img)
    f_h1 = _font("DejaVuSans-Bold.ttf", 21)
    f_sub = _font("DejaVuSans.ttf", 13)
    f_col = _font("DejaVuSans-Bold.ttf", 14)
    f_cap = _font("DejaVuSans.ttf", 11)
    f_row = _font("DejaVuSans-Bold.ttf", 13)

    d.text((18, 14), "Why Even Dense Cube Maps Cannot Be Monolithic — Partial Lenses Fix Dead-Center Loss", fill=(238, 210, 134), font=f_h1)
    d.text((18, 42), "6-Face Hexagonal Dense Map + Minor Tonal Maps + Center-Fovea & Boundary-Rim Partial Lenses (Toggle-OFF = 0.0).", fill=(185, 175, 156), font=f_sub)
    for ci, (t, c) in enumerate(cols):
        x0 = left_w + ci * (cell + pad)
        d.text((x0 + 2, 64), t, fill=(240, 234, 220), font=f_col)
        d.text((x0 + 2, 80), c, fill=(162, 152, 134), font=f_cap)

    for ri, (sid, rlbl, st_key) in enumerate(scenes):
        y0 = hdr + pad + ri * (cell + pad)
        base = make_painter_scene(sid, size=256)
        old_mono, _ = apply_curve_style_physical(base, style=st_key, strength=1.35)
        new_multi, _ = apply_multi_lens_medium(base, style=st_key, strength=1.15)
        lens_map = render_lens_decomposition_map(base)
        d.text((16, y0 + cell // 2 - 22), rlbl, fill=(238, 230, 214), font=f_row)
        for ci, im in enumerate((base, old_mono, new_multi, lens_map)):
            x0 = left_w + ci * (cell + pad)
            img.paste(Image.fromarray(im).resize((cell, cell), Image.BICUBIC), (x0, y0))
            d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(58, 52, 42), width=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def build_sound_etudes_showcase(etude_dir: Path, out_png: Path) -> Dict[str, object]:
    order = [
        "woodwinds_birdsong",
        "brass_fanfare",
        "strings_nocturne",
        "percussion_clockwork",
        "full_overture",
        "plucked_chamber",
        "reeds_and_low_brass",
        "world_and_extended_physics",
    ]
    rows_meta: Dict[str, object] = {}
    rendered: List[Tuple[str, str, str, np.ndarray]] = []

    for idx, eid in enumerate(order, start=1):
        spec = ETUDES[eid]
        wav_on, meta_on = render_etude(eid, diphthong_bolt=1.0)
        wav_off, meta_off = render_etude(eid, diphthong_bolt=0.0)
        fn_on = f"etude_0{idx}_{eid}_living.wav"
        write_wav(etude_dir / fn_on, wav_on)
        row_info = {
            "wav_living": f"media/etudes/{fn_on}",
            "living_meta": meta_on,
            "flat_off_delta_rms": round(float(np.sqrt(np.mean((wav_on - wav_off) ** 2))), 5),
        }
        if eid == "full_overture":
            fn_off = f"etude_0{idx}_{eid}_flat_score_off.wav"
            write_wav(etude_dir / fn_off, wav_off)
            row_info["wav_flat_score_off"] = f"media/etudes/{fn_off}"
            row_info["flat_score_meta"] = meta_off
        rows_meta[eid] = row_info
        rendered.append((spec.title, spec.family_focus, spec.subtitle, wav_on))

    # Render clean 7-row musical scorecard PNG with generous text column width
    W, row_h, pad, hdr = 1240, 134, 12, 74
    H = hdr + len(rendered) * (row_h + pad) + pad
    img = Image.new("RGB", (W, H), (20, 18, 15))
    d = ImageDraw.Draw(img)
    f_h1 = _font("DejaVuSans-Bold.ttf", 19)
    f_sub = _font("DejaVuSans.ttf", 13)
    f_t = _font("DejaVuSans-Bold.ttf", 13)
    f_f = _font("DejaVuSansMono.ttf", 10)
    f_b = _font("DejaVuSans.ttf", 11)

    d.text((18, 14), "Da Vinci's Sound Deck — Eight Playable PhD-Grounded Etudes (30 Instruments, 6 Families, 44.1 kHz)", fill=(238, 210, 134), font=f_h1)
    d.text((18, 42), "Listen inline on GitHub Pages or open ux_studio/davinci_ux_server.py to A/B Flat MIDI Score (0%) vs Living PhD Instrument (100%).", fill=(185, 175, 156), font=f_sub)

    spec_x, spec_w = 438, W - 456
    for i, (title, fam, sub, wav) in enumerate(rendered):
        y0 = hdr + i * (row_h + pad)
        d.rounded_rectangle([14, y0, W - 14, y0 + row_h], radius=8, fill=(28, 25, 21), outline=(56, 49, 39), width=1)
        d.text((26, y0 + 10), title, fill=(242, 212, 128), font=f_t)
        d.text((26, y0 + 30), fam[:64], fill=(140, 205, 190), font=f_f)
        words, lines, cur = sub.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 58:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            lines.append(cur)
        for li, ln in enumerate(lines[:4]):
            d.text((26, y0 + 50 + li * 16), ln, fill=(214, 206, 190), font=f_b)
        sp = stft_mag_image(wav, max_hz=5800.0)
        img.paste(Image.fromarray(sp).resize((spec_w, row_h - 16), Image.BICUBIC), (spec_x, y0 + 8))
        d.rectangle([spec_x, y0 + 8, spec_x + spec_w - 1, y0 + row_h - 9], outline=(68, 60, 48), width=1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return rows_meta


def build_30_instrument_solo_gallery(inst_dir: Path) -> Dict[str, object]:
    """Generates a solo audition WAV (1.6-2.0s) & acoustic fingerprint for EVERY ONE of the 30 PhD instruments."""
    inst_dir.mkdir(parents=True, exist_ok=True)
    # Musical solo motif per instrument in its natural sweet-spot register
    motifs: Dict[str, List[Tuple[str, float, float, float]]] = {
        "violin": [("A5", 0.0, 0.65, 0.84), ("B5", 0.62, 0.45, 0.86), ("E5", 1.05, 0.70, 0.82)],
        "viola": [("A4", 0.0, 0.65, 0.82), ("G4", 0.62, 0.45, 0.80), ("D4", 1.05, 0.70, 0.82)],
        "cello": [("D3", 0.0, 0.65, 0.84), ("A3", 0.62, 0.50, 0.82), ("F3", 1.10, 0.68, 0.82)],
        "double_bass": [("D2", 0.0, 0.72, 0.84), ("A1", 0.70, 0.52, 0.86), ("D2", 1.20, 0.65, 0.84)],
        "flute": [("D5", 0.0, 0.45, 0.84), ("F#5", 0.44, 0.45, 0.86), ("A5", 0.88, 0.80, 0.88)],
        "clarinet": [("G4", 0.0, 0.50, 0.82), ("C5", 0.48, 0.50, 0.84), ("E4", 0.96, 0.75, 0.82)],
        "oboe": [("A4", 0.0, 0.52, 0.82), ("C5", 0.50, 0.48, 0.84), ("B4", 0.96, 0.75, 0.84)],
        "bassoon": [("D3", 0.0, 0.55, 0.82), ("F3", 0.52, 0.48, 0.84), ("A2", 0.98, 0.75, 0.84)],
        "saxophone": [("C5", 0.0, 0.55, 0.84), ("Bb4", 0.52, 0.45, 0.82), ("G4", 0.96, 0.78, 0.86)],
        "horn": [("F4", 0.0, 0.58, 0.74), ("Bb3", 0.56, 0.52, 0.72), ("D4", 1.06, 0.74, 0.78)],
        "trumpet": [("F4", 0.0, 0.35, 0.88), ("Bb4", 0.36, 0.38, 0.92), ("D5", 0.76, 0.85, 0.95)],
        "trombone": [("Bb2", 0.0, 0.55, 0.84), ("F3", 0.54, 0.48, 0.86), ("D3", 1.00, 0.76, 0.86)],
        "tuba": [("F2", 0.0, 0.65, 0.84), ("Bb1", 0.64, 0.55, 0.86), ("F2", 1.18, 0.65, 0.86)],
        "piano": [("C4", 0.0, 1.10, 0.82), ("E4", 0.25, 1.00, 0.80), ("G4", 0.50, 1.00, 0.84), ("C5", 0.80, 0.95, 0.88)],
        "harp": [("C4", 0.0, 1.15, 0.82), ("E4", 0.20, 1.10, 0.82), ("G4", 0.40, 1.05, 0.84), ("B4", 0.60, 1.05, 0.86), ("D5", 0.80, 1.00, 0.88)],
        "guitar": [("A2", 0.0, 1.10, 0.82), ("E3", 0.30, 0.95, 0.80), ("A3", 0.60, 0.90, 0.82), ("C4", 0.90, 0.90, 0.84)],
        "harpsichord": [("G4", 0.0, 0.42, 0.84), ("F4", 0.32, 0.42, 0.84), ("E4", 0.64, 0.42, 0.84), ("C4", 0.96, 0.82, 0.86)],
        "timpani": [("C3", 0.0, 0.58, 0.88), ("G2", 0.55, 0.58, 0.86), ("C3", 1.10, 0.72, 0.92)],
        "marimba": [("C5", 0.0, 0.35, 0.86), ("E5", 0.28, 0.35, 0.84), ("G5", 0.56, 0.35, 0.88), ("C6", 0.84, 0.70, 0.90)],
        "vibraphone": [("E5", 0.0, 0.85, 0.84), ("G5", 0.40, 0.85, 0.86), ("C6", 0.82, 0.95, 0.88)],
        "tubular_bells": [("C5", 0.0, 1.25, 0.82), ("G4", 0.65, 1.20, 0.84)],
        "snare": [("D4", 0.0, 0.20, 0.76), ("D4", 0.32, 0.20, 0.62), ("D4", 0.64, 0.20, 0.84), ("D4", 0.96, 0.22, 0.88)],
        "cymbal": [("G4", 0.0, 0.95, 0.58), ("C5", 0.75, 1.05, 0.68)],
        "didgeridoo": [("D2", 0.0, 1.85, 0.88)],
        "khoomei_overtone_voice": [("D3", 0.0, 1.85, 0.88)],
        "sitar": [("D3", 0.0, 1.15, 0.86), ("A3", 0.65, 1.15, 0.86)],
        "shakuhachi": [("A4", 0.0, 0.92, 0.84), ("F#4", 0.88, 0.95, 0.84)],
        "kalimba_mbira": [("D4", 0.0, 0.55, 0.82), ("A4", 0.36, 0.55, 0.84), ("F#4", 0.72, 0.55, 0.82), ("D5", 1.08, 0.72, 0.86)],
        "singing_bowl": [("D4", 0.0, 1.90, 0.84)],
        "yodel_register_flip": [("G3", 0.0, 1.75, 0.86)],
    }
    fingerprints: Dict[str, object] = {}
    for inst_name, spec in sorted(PHD_INSTRUMENT_ATLAS.items(), key=lambda kv: (kv[1].family, kv[0])):
        seq = motifs[inst_name]
        evs = [NoteEvent(spec.family, inst_name, hz(p), t0, dur, vel) for p, t0, dur, vel in seq]
        wav, _ = render_orchestral_passage_with_percussion_wrap(evs, wrap_percussion_hinges=False, diphthong_bolt=1.0)
        fn = f"{spec.family}_{inst_name}.wav"
        write_wav(inst_dir / fn, wav)
        # Measure single-note spectral fingerprint at representative frequency
        f_ref = hz(seq[0][0])
        y = synth_note_on_manifold(NoteEvent(spec.family, inst_name, f_ref, 0.0, 0.80, 0.84), diphthong_bolt=1.0).astype(np.float64)
        nfft = 1 << (len(y) - 1).bit_length()
        S = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=nfft)) ** 2
        fr = np.fft.rfftfreq(nfft, 1.0 / SR)
        tot = float(S.sum()) + 1e-18
        cent = float(np.sum(fr * S) / tot)
        lo_sig, hi_sig = spec.signature_band_hz
        fingerprints[inst_name] = {
            "family": spec.family,
            "display_name": spec.display_name,
            "solo_wav": f"media/instruments/{fn}",
            "ref_hz": round(f_ref, 1),
            "centroid_hz": round(cent, 1),
            "pct_below_900hz": round(float(S[fr < 900.0].sum() / tot * 100.0), 1),
            "pct_900_2000hz": round(float(S[(fr >= 900.0) & (fr < 2000.0)].sum() / tot * 100.0), 1),
            "pct_2000_4500hz": round(float(S[(fr >= 2000.0) & (fr < 4500.0)].sum() / tot * 100.0), 1),
            "pct_above_4500hz": round(float(S[fr >= 4500.0].sum() / tot * 100.0), 1),
            "signature_band_pct": round(float(S[(fr >= lo_sig) & (fr < hi_sig)].sum() / tot * 100.0), 1),
            "phd_lineage": list(spec.phd_lineage),
            "key_physics": spec.key_physics,
            "sovereignty_scope": spec.sovereignty_scope,
        }
    return fingerprints


def main() -> None:
    med = REPO_ROOT / "media"
    etude_dir = med / "etudes"
    inst_dir = med / "instruments"
    vis_png = med / "play_visual_recipes_showcase.png"
    ab_png = med / "multi_lens_vs_monolithic_qa.png"
    aud_png = med / "play_sound_etudes_showcase.png"

    build_visual_showcase(vis_png)
    build_multi_lens_ablation(ab_png)
    etudes_meta = build_sound_etudes_showcase(etude_dir, aud_png)
    inst_meta = build_30_instrument_solo_gallery(inst_dir)

    out_json = REPO_ROOT / "results" / "playable_showcases_manifest.json"
    out_json.write_text(
        json.dumps(
            {
                "schema": "davinci_playable_showcases/v2",
                "visual_showcase_png": "media/play_visual_recipes_showcase.png",
                "sound_etudes_showcase_png": "media/play_sound_etudes_showcase.png",
                "etudes": etudes_meta,
                "n_solo_instruments": len(inst_meta),
                "certifies_zero_unknowns": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (REPO_ROOT / "results" / "instrument_atlas_fingerprints.json").write_text(
        json.dumps(
            {
                "schema": "davinci_phd_instrument_atlas/v1",
                "n_instruments": len(inst_meta),
                "n_families": 6,
                "certifies_zero_unknowns": False,
                "instruments": inst_meta,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # Mirror generated audio & showcase plates into docs/media/ so GitHub Pages always stays in lockstep!
    import shutil
    docs_med = REPO_ROOT / "docs" / "media"
    (docs_med / "etudes").mkdir(parents=True, exist_ok=True)
    (docs_med / "instruments").mkdir(parents=True, exist_ok=True)
    for wp in etude_dir.glob("*.wav"):
        shutil.copy2(wp, docs_med / "etudes" / wp.name)
    for wp in inst_dir.glob("*.wav"):
        shutil.copy2(wp, docs_med / "instruments" / wp.name)
    for png in (vis_png, ab_png, aud_png):
        shutil.copy2(png, docs_med / png.name)

    print(f"[PLAYABLE SHOWCASES OK] {len(etudes_meta)} etudes + {len(inst_meta)} solo instruments + 4x5 painter showcase -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
