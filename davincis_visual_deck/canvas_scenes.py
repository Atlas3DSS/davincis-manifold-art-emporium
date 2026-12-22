#!/usr/bin/env python3
"""
Da Vinci's Visual Deck — Four Human-Grokable Painter's Scenes & Creative Recipes.

Every scene is procedurally painted in pure NumPy (zero scraped imagery, zero external files)
and chosen specifically so artists immediately see what each physical-manifold tool does:
  1. sunlit_tuscan_arch     — Warm stone archway, cobalt sky, cypress trees -> shows Impasto Knife & Chiaroscuro!
  2. coastal_wave_lantern   — Midnight wave crest, ivory foam, crimson paper lantern -> shows Woodblock Ink!
  3. sunday_garden_bouquet  — Sunflowers & poppies in a cobalt vase -> shows Seurat 4-Mat Optical Shimmer & Kubelka-Munk!
  4. candlelit_plaster_bust — Renaissance studio plaster bust in raking light -> shows Charcoal Sketch & Split-Style Fusion!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class PainterRecipe:
    id: str
    title: str
    scene: str
    tool: str
    style_a: str
    style_b: str
    dicke_polarity: float
    hinge_sharpness: float
    strength: float
    prompt_blurb: str


PAINTER_RECIPES: Dict[str, PainterRecipe] = {
    "oil_knife_on_stone": PainterRecipe(
        id="oil_knife_on_stone",
        title="Thick Oil Paint on Tuscan Stone",
        scene="sunlit_tuscan_arch",
        tool="single_style",
        style_a="impasto_palette_knife",
        style_b="ukiyo_woodblock_ink",
        dicke_polarity=0.0,
        hinge_sharpness=0.5,
        strength=1.35,
        prompt_blurb="Carves raking-light palette-knife paint ridges right along the stone archway without shifting a single underlying color.",
    ),
    "woodblock_midnight_wave": PainterRecipe(
        id="woodblock_midnight_wave",
        title="Woodblock Ink Wave & Lantern",
        scene="coastal_wave_lantern",
        tool="single_style",
        style_a="ukiyo_woodblock_ink",
        style_b="impasto_palette_knife",
        dicke_polarity=0.0,
        hinge_sharpness=0.5,
        strength=1.30,
        prompt_blurb="Locks crisp calligraphic black ink contours onto wave edges while smoothing water and sky into flat Japanese woodblock planes.",
    ),
    "seurat_sunflower_shimmer": PainterRecipe(
        id="seurat_sunflower_shimmer",
        title="Sunflowers in Seurat Optical Shimmer",
        scene="sunday_garden_bouquet",
        tool="single_style",
        style_a="pointillist_4mat_optical",
        style_b="impasto_palette_knife",
        dicke_polarity=0.85,
        hinge_sharpness=0.15,
        strength=1.35,
        prompt_blurb="Makes yellow petals and cobalt glaze vibrate with micro-chromatic pointillist dots that blend optically from arm's length.",
    ),
    "charcoal_studio_bust": PainterRecipe(
        id="charcoal_studio_bust",
        title="Candlelit Charcoal Chiaroscuro Sketch",
        scene="candlelit_plaster_bust",
        tool="single_style",
        style_a="charcoal_chiaroscuro",
        style_b="ukiyo_woodblock_ink",
        dicke_polarity=0.0,
        hinge_sharpness=0.5,
        strength=1.35,
        prompt_blurb="Draws directional graphite hatching inside the shadowed half of the bust while keeping sunlit highlights luminous.",
    ),
    "dicke_split_oil_meets_ink": PainterRecipe(
        id="dicke_split_oil_meets_ink",
        title="Dicke Fusion: Oil Impasto Meets Woodblock Ink",
        scene="sunlit_tuscan_arch",
        tool="dicke_fusion",
        style_a="impasto_palette_knife",
        style_b="ukiyo_woodblock_ink",
        dicke_polarity=1.0,
        hinge_sharpness=1.0,
        strength=1.35,
        prompt_blurb="Fuses thick oil paint (left) cleanly into carved woodblock ink (right) across a razor-sharp palette-knife seam with zero muddy crossfade.",
    ),
    "real_paint_vs_muddy_rgb": PainterRecipe(
        id="real_paint_vs_muddy_rgb",
        title="Real Paint vs Muddy Computer RGB",
        scene="sunday_garden_bouquet",
        tool="kubelka_munk",
        style_a="impasto_palette_knife",
        style_b="pointillist_4mat_optical",
        dicke_polarity=0.5,
        hinge_sharpness=0.5,
        strength=1.0,
        prompt_blurb="Mixes Ultramarine Blue + Cadmium Yellow: real Kubelka-Munk pigment physics (left) yields rich forest green instead of muddy gray RGB (right).",
    ),
}


def make_painter_scene(scene_id: str, size: int = 256) -> np.ndarray:
    """Renders one of 4 recognizable procedural painter's canvases (uint8 RGB)."""
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, size), np.linspace(-1.0, 1.0, size), indexing="ij")

    if scene_id == "sunlit_tuscan_arch":
        # Cobalt Mediterranean sky gradient behind the archway
        sky_t = np.clip((yy + 1.0) * 0.5, 0.0, 1.0)
        img = np.stack([
            52.0 + 110.0 * sky_t,
            106.0 + 88.0 * sky_t,
            198.0 + 38.0 * (1.0 - sky_t),
        ], axis=-1)
        # Golden sunlit Tuscan rolling hills in the distance
        hill = yy > (0.28 + 0.14 * np.sin(xx * 3.2 + 0.6))
        img[hill] = np.stack([
            188.0 - 45.0 * (yy[hill] - 0.2),
            152.0 - 42.0 * (yy[hill] - 0.2),
            74.0 - 20.0 * (yy[hill] - 0.2),
        ], axis=-1)
        # Cypress tree silhouettes on hillside
        for cx, cy, h_t in ((-0.26, 0.30, 0.38), (-0.12, 0.34, 0.28), (0.20, 0.32, 0.34)):
            dx = (xx - cx) / 0.045
            dy = (yy - cy) / h_t
            cyp = (dy > -1.0) & (dy < 0.25) & (np.abs(dx) < (1.0 - np.clip((-dy), 0.0, 1.0) ** 1.4))
            img[cyp] = np.array([28.0, 62.0, 38.0])
        # Warm terracotta sunlit stone archway framing the foreground
        arch_open = ((xx * xx + (yy + 0.12) ** 2) < 0.52 ** 2) | ((np.abs(xx) < 0.52) & (yy >= -0.12))
        wall = ~arch_open
        stone_var = 14.0 * np.sin(yy * 28.0) * np.cos(xx * 18.0)
        raking_sun = np.clip(0.88 - 0.38 * xx - 0.18 * yy, 0.38, 1.08)
        img[wall, 0] = np.clip((218.0 + stone_var[wall]) * raking_sun[wall], 35, 250)
        img[wall, 1] = np.clip((152.0 + stone_var[wall] * 0.7) * raking_sun[wall], 28, 220)
        img[wall, 2] = np.clip((98.0 + stone_var[wall] * 0.5) * raking_sun[wall], 20, 175)
        # Deep shadow bevel along inner rim of the arch
        rim = wall & (((xx * xx + (yy + 0.12) ** 2) < 0.58 ** 2) | ((np.abs(xx) < 0.58) & (yy >= -0.12)))
        img[rim] *= 0.62
        # Sunlit travertine steps at bottom
        steps = arch_open & (yy > 0.66)
        step_band = np.floor((yy[steps] - 0.66) * 14.0)
        img[steps, 0] = np.clip(212.0 - 18.0 * step_band, 80, 240)
        img[steps, 1] = np.clip(184.0 - 16.0 * step_band, 65, 220)
        img[steps, 2] = np.clip(138.0 - 14.0 * step_band, 50, 185)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    if scene_id == "coastal_wave_lantern":
        # Deep indigo night sky with parchment horizon mist
        t_sky = np.clip((yy + 1.0) * 0.5, 0.0, 1.0)
        img = np.stack([
            22.0 + 135.0 * (t_sky ** 2.2),
            34.0 + 130.0 * (t_sky ** 2.0),
            68.0 + 95.0 * (t_sky ** 1.6),
        ], axis=-1)
        # Warm ivory crescent moon (top-right)
        d_m = np.sqrt((xx - 0.52) ** 2 + (yy + 0.58) ** 2)
        d_m2 = np.sqrt((xx - 0.58) ** 2 + (yy + 0.61) ** 2)
        moon = (d_m < 0.17) & (d_m2 > 0.145)
        img[moon] = np.array([248.0, 238.0, 205.0])
        # Sweeping Hokusai-inspired Prussian-blue great wave
        wave_y = 0.08 + 0.38 * np.sin((xx + 0.35) * 2.9) - 0.22 * np.exp(-((xx + 0.25) / 0.32) ** 2)
        sea = yy > wave_y
        depth = np.clip((yy[sea] - wave_y[sea]) * 1.6, 0.0, 1.0)
        stripes = 12.0 * np.sin(xx[sea] * 22.0 - yy[sea] * 14.0)
        img[sea, 0] = np.clip(18.0 + 20.0 * (1.0 - depth) + stripes * 0.4, 8, 90)
        img[sea, 1] = np.clip(58.0 + 62.0 * (1.0 - depth) + stripes * 0.7, 20, 175)
        img[sea, 2] = np.clip(118.0 + 78.0 * (1.0 - depth) + stripes, 45, 235)
        # Crisp ivory sea-foam crest along top of wave
        foam = sea & (yy < wave_y + 0.085 + 0.03 * np.sin(xx * 26.0))
        img[foam] = np.array([242.0, 238.0, 224.0])
        # Glowing crimson-gold paper lantern hanging top-left
        d_lan = np.sqrt(((xx + 0.52) / 0.19) ** 2 + ((yy + 0.34) / 0.25) ** 2)
        glow = np.exp(-((xx + 0.52) ** 2 + (yy + 0.34) ** 2) / 0.14)
        img[..., 0] = np.clip(img[..., 0] + glow * 85.0, 0, 255)
        img[..., 1] = np.clip(img[..., 1] + glow * 42.0, 0, 255)
        lan = d_lan < 1.0
        rib = 1.0 - 0.18 * (np.abs(np.sin((yy[lan] + 0.34) * 24.0)) < 0.22)
        img[lan, 0] = np.clip(238.0 * rib, 0, 255)
        img[lan, 1] = np.clip((88.0 + 95.0 * (1.0 - d_lan[lan])) * rib, 0, 255)
        img[lan, 2] = np.clip((32.0 + 45.0 * (1.0 - d_lan[lan])) * rib, 0, 255)
        cord = (np.abs(xx + 0.52) < 0.015) & (yy < -0.58)
        img[cord] = np.array([24.0, 22.0, 20.0])
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    if scene_id == "sunday_garden_bouquet":
        # Warm cream linen wall & oak tabletop
        img = np.stack([
            234.0 - 24.0 * xx - 16.0 * yy,
            222.0 - 22.0 * xx - 18.0 * yy,
            194.0 - 18.0 * xx - 22.0 * yy,
        ], axis=-1)
        table = yy > 0.58
        img[table] = np.array([138.0, 96.0, 62.0])
        # Emerald stems & leaves
        for sx, ex in ((-0.26, -0.04), (0.02, 0.00), (0.28, 0.06)):
            t_st = np.clip((yy + 0.35) / 0.65, 0.0, 1.0)
            cx = sx * (1.0 - t_st) + ex * t_st
            stem = (yy > -0.35) & (yy < 0.30) & (np.abs(xx - cx) < 0.025)
            img[stem] = np.array([42.0, 118.0, 56.0])
        # Glazed ultramarine ceramic vase
        vase_w = 0.26 * (1.0 - 0.35 * np.cos((yy - 0.45) * 4.5))
        vase = (yy > 0.16) & (yy < 0.78) & (np.abs(xx) < vase_w)
        spec = np.exp(-((xx + 0.09) / 0.07) ** 2)
        img[vase, 0] = np.clip(26.0 + 130.0 * spec[vase], 0, 255)
        img[vase, 1] = np.clip(58.0 + 145.0 * spec[vase], 0, 255)
        img[vase, 2] = np.clip(186.0 + 60.0 * spec[vase], 0, 255)
        # Radiant Cadmium-Yellow Sunflowers + Vermilion Poppy
        flowers = [
            (-0.26, -0.28, 0.24, (245, 206, 28), (74, 42, 22)),
            (0.06, -0.44, 0.26, (250, 218, 38), (68, 38, 18)),
            (0.32, -0.18, 0.21, (224, 52, 42), (48, 20, 22)),
        ]
        for fx, fy, rad, petal_c, core_c in flowers:
            dx, dy = xx - fx, yy - fy
            r = np.sqrt(dx * dx + dy * dy)
            ang = np.arctan2(dy, dx)
            petal_r = rad * (0.78 + 0.22 * np.abs(np.cos(6.0 * ang)))
            pet = r < petal_r
            core = r < rad * 0.36
            img[pet] = np.array(petal_c, dtype=np.float64)
            img[core] = np.array(core_c, dtype=np.float64)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    if scene_id == "candlelit_plaster_bust":
        # Warm candlelit Renaissance studio alcove with classic chiaroscuro urn & drapery
        glow = np.exp(-((xx + 0.65) ** 2 + (yy + 0.15) ** 2) / 0.90)
        img = np.stack([
            34.0 + 124.0 * glow,
            26.0 + 88.0 * glow,
            22.0 + 50.0 * glow,
        ], axis=-1)
        # Warm candle flame + wax pillar on far left
        candle = (np.abs(xx + 0.72) < 0.065) & (yy > 0.12) & (yy < 0.85)
        img[candle] = np.array([232.0, 212.0, 174.0])
        flame = (((xx + 0.72) / 0.048) ** 2 + ((yy + 0.02) / 0.12) ** 2) < 1.0
        img[flame] = np.array([255.0, 224.0, 96.0])
        # Sculpted classical terracotta-and-marble amphora / bust study lit strongly left -> right!
        body_w = 0.36 * np.exp(-((yy - 0.16) / 0.44) ** 2) + 0.14 * np.exp(-((yy + 0.46) / 0.18) ** 2)
        urn = (yy > -0.62) & (yy < 0.74) & (np.abs(xx - 0.12) < body_w)
        nx = np.clip((xx - 0.12) / np.maximum(body_w, 0.05), -1.0, 1.0)
        ny = np.clip(yy * 0.5, -0.7, 0.7)
        nz = np.sqrt(np.clip(1.0 - nx * nx * 0.85 - ny * ny * 0.15, 0.05, 1.0))
        lambert = np.clip(-0.82 * nx - 0.18 * ny + 0.54 * nz, 0.0, 1.0)
        shade = 0.12 + 0.88 * (lambert ** 0.80)
        spec = (lambert ** 10) * 55.0
        img[urn, 0] = np.clip(242.0 * shade[urn] + spec[urn], 18, 255)
        img[urn, 1] = np.clip(226.0 * shade[urn] + spec[urn] * 0.8, 16, 248)
        img[urn, 2] = np.clip(198.0 * shade[urn] + spec[urn] * 0.5, 14, 226)
        # Carved horizontal studio plinth & shadow cast to the right
        plinth = yy > 0.74
        img[plinth] = np.array([62.0, 48.0, 38.0])
        cast = plinth & (xx > 0.10) & (xx < 0.82)
        img[cast] *= 0.55
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    raise ValueError(f"Unknown scene_id: {scene_id}")
