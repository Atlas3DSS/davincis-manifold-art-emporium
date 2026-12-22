"use strict";

let uiMode = "zero_chrome";

function setMode(m) {
  uiMode = m;
  document.body.classList.toggle("power-user", m === "power_user");
  document.getElementById("btn-zero").classList.toggle("active", m === "zero_chrome");
  document.getElementById("btn-power").classList.toggle("active", m === "power_user");
}

async function renderVisual() {
  const payload = {
    ui_mode: uiMode,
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

async function renderAudio() {
  const payload = {
    mode: document.getElementById("a-mode").value,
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
    document.getElementById("a-player").src = d.audio_wav_data_url;
  }
  document.getElementById("a-tel").textContent = JSON.stringify(d.telemetry || d, null, 2);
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
  document.getElementById("btn-render-audio").addEventListener("click", renderAudio);
  bindSlider("v-pol", "lbl-pol");
  bindSlider("v-hs", "lbl-hs");
  bindSlider("v-mix", "lbl-mix");
  bindSlider("v-str", "lbl-str");
  bindSlider("a-dip", "lbl-dip");
  loadBolts();
  renderVisual();
});
