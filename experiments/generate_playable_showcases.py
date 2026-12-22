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

from davincis_sound_deck.etudes import ETUDES, render_etude
from davincis_sound_deck.orchestral_manifold import SR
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

    # Render clean 5-row musical scorecard PNG
    W, row_h, pad, hdr = 1120, 128, 12, 74
    H = hdr + len(rendered) * (row_h + pad) + pad
    img = Image.new("RGB", (W, H), (20, 18, 15))
    d = ImageDraw.Draw(img)
    f_h1 = _font("DejaVuSans-Bold.ttf", 21)
    f_sub = _font("DejaVuSans.ttf", 13)
    f_t = _font("DejaVuSans-Bold.ttf", 14)
    f_f = _font("DejaVuSansMono.ttf", 11)
    f_b = _font("DejaVuSans.ttf", 11)

    d.text((18, 14), "Da Vinci's Sound Deck — Five Playable Orchestral Etudes (44.1 kHz, Zero Scraped Audio)", fill=(238, 210, 134), font=f_h1)
    d.text((18, 42), "Listen to media/etudes/*.wav or open ux_studio/davinci_ux_server.py to A/B Flat MIDI Score (0%) vs Living Instrument (100%).", fill=(185, 175, 156), font=f_sub)

    spec_x, spec_w = 370, W - 388
    for i, (title, fam, sub, wav) in enumerate(rendered):
        y0 = hdr + i * (row_h + pad)
        d.rounded_rectangle([14, y0, W - 14, y0 + row_h], radius=8, fill=(28, 25, 21), outline=(56, 49, 39), width=1)
        d.text((26, y0 + 12), title, fill=(242, 212, 128), font=f_t)
        d.text((26, y0 + 34), fam, fill=(140, 205, 190), font=f_f)
        # Wrap subtitle cleanly onto 3 lines
        words, lines, cur = sub.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 46:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            lines.append(cur)
        for li, ln in enumerate(lines[:3]):
            d.text((26, y0 + 56 + li * 17), ln, fill=(214, 206, 190), font=f_b)
        sp = stft_mag_image(wav, max_hz=5200.0)
        img.paste(Image.fromarray(sp).resize((spec_w, row_h - 16), Image.BICUBIC), (spec_x, y0 + 8))
        d.rectangle([spec_x, y0 + 8, spec_x + spec_w - 1, y0 + row_h - 9], outline=(68, 60, 48), width=1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return rows_meta


def main() -> None:
    med = REPO_ROOT / "media"
    etude_dir = med / "etudes"
    vis_png = med / "play_visual_recipes_showcase.png"
    ab_png = med / "multi_lens_vs_monolithic_qa.png"
    aud_png = med / "play_sound_etudes_showcase.png"

    build_visual_showcase(vis_png)
    build_multi_lens_ablation(ab_png)
    etudes_meta = build_sound_etudes_showcase(etude_dir, aud_png)

    out_json = REPO_ROOT / "results" / "playable_showcases_manifest.json"
    out_json.write_text(
        json.dumps(
            {
                "schema": "davinci_playable_showcases/v1",
                "visual_showcase_png": "media/play_visual_recipes_showcase.png",
                "sound_etudes_showcase_png": "media/play_sound_etudes_showcase.png",
                "etudes": etudes_meta,
                "certifies_zero_unknowns": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[PLAYABLE SHOWCASES OK] 5 etudes ({len(list(etude_dir.glob('*.wav')))} wavs) + 4x5 painter showcase -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
