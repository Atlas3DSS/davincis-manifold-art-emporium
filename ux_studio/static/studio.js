"use strict";

let uiMode = "zero_chrome";
let activeRecipe = "oil_knife_on_stone";
let activeEtude = "full_overture";
let activeBfLang = "english";

const RECIPES = {
  oil_knife_on_stone: {
    scene: "sunlit_tuscan_arch", tool: "single_style", style_a: "impasto_palette_knife", style_b: "ukiyo_woodblock_ink",
    dicke_polarity: 0.0, hinge_sharpness: 0.5, strength: 1.35,
    blurb: "Thick Oil Paint on Tuscan Stone: carves raking-light palette-knife paint ridges along the stone arch without shifting underlying colors."
  },
  woodblock_midnight_wave: {
    scene: "coastal_wave_lantern", tool: "single_style", style_a: "ukiyo_woodblock_ink", style_b: "impasto_palette_knife",
    dicke_polarity: 0.0, hinge_sharpness: 0.5, strength: 1.30,
    blurb: "Woodblock Ink Wave: locks crisp calligraphic black ink lines onto the foam and lantern while smoothing the sea into woodblock planes."
  },
  seurat_sunflower_shimmer: {
    scene: "sunday_garden_bouquet", tool: "single_style", style_a: "pointillist_4mat_optical", style_b: "impasto_palette_knife",
    dicke_polarity: 0.85, hinge_sharpness: 0.15, strength: 1.35,
    blurb: "Sunflowers in Seurat Shimmer: vibrates yellow petals and cobalt glaze with micro-chromatic dots that blend optically at viewing distance."
  },
  charcoal_studio_bust: {
    scene: "candlelit_plaster_bust", tool: "single_style", style_a: "charcoal_chiaroscuro", style_b: "ukiyo_woodblock_ink",
    dicke_polarity: 0.0, hinge_sharpness: 0.5, strength: 1.35,
    blurb: "Candlelit Charcoal Sketch: hatches graphite strokes right along the bust's shadow side while preserving luminous sunlit highlights."
  },
  dicke_split_oil_meets_ink: {
    scene: "sunlit_tuscan_arch", tool: "dicke_fusion", style_a: "impasto_palette_knife", style_b: "ukiyo_woodblock_ink",
    dicke_polarity: 1.0, hinge_sharpness: 1.0, strength: 1.35,
    blurb: "Globalized Dicke Switch Fusion: thick oil paint (left) meets carved woodblock ink (right) across a razor-clean knife hinge with zero mud."
  },
  real_paint_vs_muddy_rgb: {
    scene: "sunday_garden_bouquet", tool: "kubelka_munk", style_a: "impasto_palette_knife", style_b: "pointillist_4mat_optical",
    dicke_polarity: 0.5, hinge_sharpness: 0.5, strength: 1.0,
    blurb: "Real Paint vs Muddy Computer RGB: Ultramarine + Cadmium Yellow gives real forest green (left, Kubelka-Munk) instead of muddy gray RGB (right)."
  }
};

const ETUDE_NOTES = {
  woodwinds_birdsong: "Morning Birdsong (Flute, Clarinet, Oboe, Bassoon): listen for the airy puff of breath ('chiff') at each flute entry and warm woody clarinet overtones.",
  brass_fanfare: "Renaissance Fanfare (Trumpet, French Horn, Trombone): listen to loud trumpet calls physically bloom brighter over time versus soft golden French horn.",
  strings_nocturne: "Florence Rain Nocturne (Violin & Cello): hear the tactile bite of bow rosin catching the string, followed by singing vibrato on held notes.",
  percussion_clockwork: "Clockmaker's Polyrhythm (Marimba, Timpani, Snare, Cymbal): toggle 0% Flat Score vs 100% Living Manifold to hear flat ticks turn into real timpani pitch glides & wooden bars.",
  full_overture: "Da Vinci's Full Overture (All 4 Families): Woodwinds -> Brass -> Strings -> Finale, wrapped cleanly by multi-DOF percussion hinges with zero harmonic clash."
};

function setMode(m) {
  uiMode = m;
  document.body.classList.toggle("power-user", m === "power_user");
  document.getElementById("btn-zero").classList.toggle("active", m === "zero_chrome");
  document.getElementById("btn-power").classList.toggle("active", m === "power_user");
}

function selectRecipe(rid) {
  const r = RECIPES[rid];
  if (!r) return;
  activeRecipe = rid;
  document.querySelectorAll("[data-recipe]").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-recipe") === rid);
  });
  document.getElementById("v-scene").value = r.scene;
  document.getElementById("v-tool").value = r.tool;
  document.getElementById("v-sa").value = r.style_a;
  document.getElementById("v-sb").value = r.style_b;
  document.getElementById("v-pol").value = String(r.dicke_polarity);
  document.getElementById("lbl-pol").textContent = String(r.dicke_polarity);
  document.getElementById("v-hs").value = String(r.hinge_sharpness);
  document.getElementById("lbl-hs").textContent = String(r.hinge_sharpness);
  document.getElementById("v-str").value = String(r.strength);
  document.getElementById("lbl-str").textContent = String(r.strength);
  document.getElementById("v-blurb").textContent = r.blurb;
  renderVisual();
}

function selectEtude(eid) {
  activeEtude = eid;
  document.querySelectorAll("[data-etude]").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-etude") === eid);
  });
  document.getElementById("a-etude").value = eid;
  document.getElementById("a-blurb").textContent = ETUDE_NOTES[eid] || "";
  renderAudio();
}

async function renderVisual() {
  const payload = {
    ui_mode: uiMode,
    scene: document.getElementById("v-scene").value,
    tool: document.getElementById("v-tool").value,
    preset: document.getElementById("v-preset").value,
    style_a: document.getElementById("v-sa").value,
    style_b: document.getElementById("v-sb").value,
    dicke_polarity: parseFloat(document.getElementById("v-pol").value),
    hinge_sharpness: parseFloat(document.getElementById("v-hs").value),
    mix_ratio: parseFloat(document.getElementById("v-mix").value),
    strength: parseFloat(document.getElementById("v-str").value),
  };
  const r = await fetch("/api/visual/render", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (d.ok) {
    document.getElementById("img-base").src = d.scaffold_png_data_url;
    document.getElementById("img-out").src = d.image_png_data_url;
  }
  document.getElementById("v-tel").textContent = JSON.stringify(d.telemetry || d, null, 2);
}

async function renderAudio(overrideDip) {
  if (typeof overrideDip === "number") {
    document.getElementById("a-dip").value = String(overrideDip);
    document.getElementById("lbl-dip").textContent = String(overrideDip);
  }
  const payload = {
    mode: document.getElementById("a-mode").value,
    etude_id: document.getElementById("a-etude").value,
    diphthong_bolt: parseFloat(document.getElementById("a-dip").value),
    family: document.getElementById("a-fam").value,
    instrument: document.getElementById("a-inst").value,
    wrap_percussion_hinges: document.getElementById("a-wrap").value === "true",
  };
  const r = await fetch("/api/audio/render", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (d.ok) {
    const player = document.getElementById("a-player");
    player.src = d.audio_wav_data_url;
  }
  document.getElementById("a-tel").textContent = JSON.stringify(d.telemetry || d, null, 2);
}

async function runFovealGauge() {
  const parts = document.getElementById("f-pair").value.split(":");
  const payload = {
    family_a: parts[0], instrument_a: parts[1], freq_a: parseFloat(parts[2]),
    family_b: parts[3], instrument_b: parts[4], freq_b: parseFloat(parts[5]),
    fusion_alpha: parseFloat(document.getElementById("f-alpha").value),
  };
  const r = await fetch("/api/fusion/gauge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (d.ok) {
    document.getElementById("f-player").src = d.audio_wav_data_url;
  }
  document.getElementById("f-tel").textContent = JSON.stringify(d.telemetry || d, null, 2);
}

async function runBabelFish(dipVal) {
  const payload = {
    mode: document.getElementById("bf-mode").value,
    voice_id: document.getElementById("bf-voice").value,
    language: activeBfLang,
    scaffold_id: document.getElementById("bf-scaf").value,
    dicke_direction: parseFloat(document.getElementById("bf-dicke").value),
    diphthong_bolt: dipVal,
  };
  const r = await fetch("/api/babelfish/render", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (d.ok) {
    document.getElementById("bf-player").src = d.audio_wav_data_url;
  }
  document.getElementById("bf-tel").textContent = JSON.stringify(d.telemetry || d, null, 2);
}

async function loadBolts() {
  const r = await fetch("/api/bolts");
  const d = await r.json();
  document.getElementById("bolts-list").textContent = JSON.stringify(d, null, 2);
}

function bindSlider(inputId, labelId) {
  const el = document.getElementById(inputId);
  const lbl = document.getElementById(labelId);
  if (el && lbl) {
    el.addEventListener("input", () => {
      lbl.textContent = el.value;
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("btn-zero").addEventListener("click", () => setMode("zero_chrome"));
  document.getElementById("btn-power").addEventListener("click", () => setMode("power_user"));
  document.getElementById("btn-render-visual").addEventListener("click", renderVisual);
  document.getElementById("btn-audio-living").addEventListener("click", () => renderAudio(1.0));
  document.getElementById("btn-audio-flat").addEventListener("click", () => renderAudio(0.0));
  document.getElementById("btn-foveal-run").addEventListener("click", runFovealGauge);
  document.getElementById("btn-bf-living").addEventListener("click", () => runBabelFish(1.0));
  document.getElementById("btn-bf-flat").addEventListener("click", () => runBabelFish(0.0));
  document.querySelectorAll("[data-bflang]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeBfLang = btn.getAttribute("data-bflang");
      document.querySelectorAll("[data-bflang]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-bflang") === activeBfLang);
      });
      runBabelFish(1.0);
    });
  });
  bindSlider("f-alpha", "lbl-falpha");
  bindSlider("bf-dicke", "lbl-bfdicke");
  document.querySelectorAll("[data-recipe]").forEach((btn) => {
    btn.addEventListener("click", () => selectRecipe(btn.getAttribute("data-recipe")));
  });
  document.querySelectorAll("[data-etude]").forEach((btn) => {
    btn.addEventListener("click", () => selectEtude(btn.getAttribute("data-etude")));
  });
  document.getElementById("v-scene").addEventListener("change", renderVisual);
  bindSlider("v-pol", "lbl-pol");
  bindSlider("v-hs", "lbl-hs");
  bindSlider("v-mix", "lbl-mix");
  bindSlider("v-str", "lbl-str");
  bindSlider("a-dip", "lbl-dip");
  loadBolts();
  selectRecipe(activeRecipe);
  document.getElementById("a-blurb").textContent = ETUDE_NOTES[activeEtude];
});
