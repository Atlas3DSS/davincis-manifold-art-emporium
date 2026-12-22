"""Da Vinci's Visual Deck — Zero-IP-Scraping Physical-Manifold Visual Engine & Painter Scenes."""
from .canvas_scenes import PAINTER_RECIPES, PainterRecipe, make_painter_scene
from .multi_lens_atlas import (
    apply_multi_lens_medium,
    compute_partial_lens_weights,
    render_lens_decomposition_map,
)
from .residual_lattice_gate import (
    residual_lattice_gate_np,
    residual_lattice_loss_torch,
)
from .visual_manifold import (
    apply_curve_style_physical,
    apply_framer_4mat_optical_blend,
    cdf53_2d_fwd,
    cdf53_2d_inv,
    kubelka_munk_mix_rgb,
    rgb_to_ycocg_r,
    ycocg_r_to_rgb,
)

__all__ = [
    "rgb_to_ycocg_r",
    "ycocg_r_to_rgb",
    "cdf53_2d_fwd",
    "cdf53_2d_inv",
    "kubelka_munk_mix_rgb",
    "apply_framer_4mat_optical_blend",
    "apply_curve_style_physical",
    "PAINTER_RECIPES",
    "PainterRecipe",
    "make_painter_scene",
    "residual_lattice_gate_np",
    "residual_lattice_loss_torch",
]
