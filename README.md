# Da Vinci's Manifold Art Emporium

**Playable Paint, Woodblock Ink, Optical Color, and Live 4-Family Orchestral Études — Zero Scraped IP, Bit-Exact `0%` Off-Switch, `17–26 KB` Portable Craft Bolts.**

> **Play Live in Your Browser (Zero Install, Inline Audio Etudes + Multi-Lens Visuals):** **[https://atlas3dss.github.io/davincis-manifold-art-emporium/](https://atlas3dss.github.io/davincis-manifold-art-emporium/)**  
> **Read the Manifesto & Invitation:** **[Call to Action for Artists, Musicians, and Craft Guilds: Building an Open Global Cube Map, Local Manifolds, and Dipfolds](CALL_TO_ACTION_GLOBAL_CUBE_MAP_AND_DIPFOLDS.md)** — *why one lab cannot map human craft, why even dense cube maps cannot be monolithic (minor dense maps + partial lenses), and how to preserve weird, otherwise dissonant local fusions.*

---

## 1. Walk Into the Shop & Play (30 Seconds)

You do not need a GPU farm, a math degree, or a multi-gigabyte model trained on scraped artists. Open the local workshop right in your browser:

```bash
git clone https://github.com/Atlas3DSS/davincis-manifold-art-emporium.git
cd davincis-manifold-art-emporium
python3 -B ux_studio/davinci_ux_server.py
# Open http://127.0.0.1:8787  (zero external CDNs, 100% local)
```

Start in **Artist Workshop (Simple)** mode to click recipes and play études immediately; switch to **Power-User Physics Dials** anytime to expose every underlying mathematical knee.

---

### A. The Painting Bench — Pick a Subject, Turn One Dial, Feel the Medium

![Da Vinci's Painting Bench — 4 Painter Subjects x 5 Mediums](media/play_visual_recipes_showcase.png)

**Why Even Dense Cube Maps Cannot Be Monolithic (Partial Lenses Fix Dead-Center Loss):**

![Monolithic 1-Lens vs Non-Monolithic Multi-Lens 6-Face Atlas](media/multi_lens_vs_monolithic_qa.png)

| One-Click Recipe in Studio | Plain-English Effect (What to Watch) | Why It Matters |
|---|---|---|
| **Thick Oil on Tuscan Stone** | Carves raking-light palette-knife paint ridges right along the stone arch edges. | Leaves your original colors & composition untouched (`0%` = exact original). |
| **Woodblock Ink Wave** | Locks bold calligraphic black sumi ink contours onto wave foam and lantern ribs while flattening water into woodblock planes. | Zero AI hallucination or face-warping — lines follow your actual drawing. |
| **Sunflowers in Seurat Shimmer** | Vibrates yellow petals and cobalt glaze with micro-chromatic complementary dots that blend optically at arm's length. | True optical color vibration instead of digital blur. |
| **Candlelit Charcoal Sketch** | Hatches directional graphite strokes into the shadowed half of the amphora while keeping sunlit plaster clean. | Shadow density drives hatching automatically from local light. |
| **Split Canvas: Oil Meets Ink** *(Globalized Dicke Switch)* | Fuses thick oil paint (left) cleanly into carved woodblock ink (right) across a razor-sharp knife hinge. | Lets two incompatible aesthetics meet cleanly without muddy crossfade gray. |
| **Real Paint vs Muddy RGB** *(Kubelka-Munk 1931)* | Mixes Ultramarine Blue + Cadmium Yellow: real pigment physics yields deep forest green (`[35, 63, 50]`) instead of muddy computer gray (`[132, 130, 115]`). | Paints like real studio oil and watercolor, not monitor averages. |

---

### B. Da Vinci's Sound Deck — Five Playable Orchestral Études (`44.1 kHz`)

Hit play inline on our live browser player (**[https://atlas3dss.github.io/davincis-manifold-art-emporium/](https://atlas3dss.github.io/davincis-manifold-art-emporium/)** — GitHub markdown does not render raw `.wav` players inline), download from [`media/etudes/`](media/etudes/), or launch `ux_studio/davinci_ux_server.py` locally to A/B **Flat MIDI Score (`0%`)** against **Living Instrument (`100%`)**:

![Da Vinci's Sound Deck — Five Playable Orchestral Etudes](media/play_sound_etudes_showcase.png)

| Playable Étude | Instruments | What to Listen For (0% Flat Score vs 100% Living Instrument) | Audio File |
|---|---|---|---|
| **Étude I: Morning Birdsong Arpeggio** | Flute, Clarinet, Oboe, Bassoon | Crisp airy breath *"chiff"* at each flute entry, hollow woody clarinet warmth, bright double-reed oboe. | [`etude_01_woodwinds_birdsong_living.wav`](media/etudes/etude_01_woodwinds_birdsong_living.wav) |
| **Étude II: Renaissance Courtyard Fanfare** | Trumpet, French Horn, Trombone | Loud accented trumpet notes physically bloom brighter over time vs soft velvet French horn (Risset brass flare). | [`etude_02_brass_fanfare_living.wav`](media/etudes/etude_02_brass_fanfare_living.wav) |
| **Étude III: Florence Rain Nocturne** | Violin & Cello | Tactile bite of bow rosin catching the string on entry, followed by singing vibrato on long notes. | [`etude_03_strings_nocturne_living.wav`](media/etudes/etude_03_strings_nocturne_living.wav) |
| **Étude IV: Clockmaker's Polyrhythm** | Marimba, Timpani, Brushed Snare, Cymbal | Flat `"x"` score ticks turn into circular-membrane timpani pitch glides, warm wooden bars, crisp snare wires, and silky bronze shimmer. | [`etude_04_percussion_clockwork_living.wav`](media/etudes/etude_04_percussion_clockwork_living.wav) |
| **Étude V: Da Vinci's Workshop Overture** | All 4 Families + Percussion-Wrap Hinges | Hear Woodwinds $\to$ Brass $\to$ Strings $\to$ Finale handed off cleanly across multi-DOF percussion wraps with **zero harmonic clash**. | **Living:** [`etude_05_full_overture_living.wav`](media/etudes/etude_05_full_overture_living.wav) · **Flat OFF A/B:** [`etude_05_full_overture_flat_score_off.wav`](media/etudes/etude_05_full_overture_flat_score_off.wav) |

---

## 2. Under the Hood (For Builders, Toolmakers & Researchers)

Nothing mathematical was removed to make the shop playable. Every recipe and étude runs on exact, verifiable physics and ships with portable `6-gon 3.0-bpw` Bolts and 8 drop-in ComfyUI custom nodes.

### A. Architecture & Modules

| Module | Role | Hard Invariant |
|---|---|---|
| **`davincis_visual_deck/`** | Reversible `YCoCg-R` + 2-level `CDF 5/3` lifting (`ker(LL_2)`), Kubelka-Munk (1931) pigment mixing, Framer's 4-Mat Optical Blending, 4 Curve-Manifold mediums, and 4 procedural painter scenes. | Bit-exact `Toggle-OFF = 0.0`; zero coarse scaffold drift. |
| **`davincis_sound_deck/`** | All 4 orchestral families (13 instruments) at 44.1 kHz using Serra (1989) SMS deterministic+stochastic dipfolds, Cook (1997) PhISM modal percussion wraps, and 5 musical études (`etudes.py`). | `diphthong_bolt = 0.0` recovers exact flat score; percussion wrap cuts inter-family clash by `100%` (`0.000000`). |
| **`davincis_dicke_fusion/`** | **Globalized Dicke Switch Fusion** (`dicke_polarity in [-1.0, +1.0]`): optical micro-alternation, razor palette-knife / percussion hinges (`p > 0`), or counter-phase divergence (`p < 0`). | `dicke_polarity = 0.0` is bit-exact passthrough (`Toggle-OFF = 0.0`). |
| **`molt_and_bolt/`** | Portable `6-gon 3.0-bpw` (`A_2` hexagonal lattice + `lzma`) `.key.xz` codec and simplex Bolt blending (`molt_blend_bolts`). | Ships 5 live-GPU verified Bolts totaling `128 KB` (`17.3–26.2 KB` each). |
| **`comfyui_nodes/`** | **8 drop-in ComfyUI custom nodes** (one per authoring tool + Sound Deck + Globalized Dicke Switch + Molt & Bolt), each supporting `ui_mode: zero_chrome | power_user`. | All 8 nodes live-verified end-to-end with `Toggle-OFF = 0.0`. |
| **`ux_studio/`** | Hardened loopback studio (`http://127.0.0.1:8787`): externalized CSS/JS, strict CSP, `X-Frame-Options: DENY`, loopback Host/Origin/`Sec-Fetch-Site` `403`, `64 KiB` cap (`413`), finite JSON (`400`), `certifies_zero_unknowns: false`. | Pure Python stdlib + NumPy + Pillow; zero external calls. |

### B. Foundational PhD Acoustics, Optics & Wavelet Discourse

| Domain | Foundational Lineage | Extracted Programmatic Structure |
|---|---|---|
| **Woodwinds** | Helmholtz (1863); Fletcher & Rossing (1991); Julius O. Smith III (CCRMA) | Breath-chiff stochastic onset + pitch-settle dipfold + cylindrical odd-harmonic (`clarinet`) vs conical double-reed (`oboe`, `bassoon`) formant curves. |
| **Brass** | Jean-Claude Risset (1969, Bell Labs); Smith (CCRMA) | Lip-buzz pitch-scoop onset dipfold + velocity/swell-coupled delayed higher-harmonic brightness flare ($h_k \propto s^{0.45k} v^{0.25(k-1)}$). |
| **Strings** | Helmholtz (1863); Xavier Serra (1989, CCRMA PhD) | Stick-slip bow-rosin stochastic onset (`SMS`) + wood-body formant weighting + delayed continuous vibrato curve. |
| **Percussion & Blend** | Perry R. Cook (1997 PhISM); John M. Grey (1977, CCRMA); Stephen McAdams (1999, IRCAM) | Circular-membrane Bessel ratios (`1.0, 1.594, 2.136, 2.296`) + metallic inharmonic veil + smooth breath-release window zeroing inter-family harmonic beating. |
| **Pigments, Wavelets & Fusion** | Kubelka & Munk (1931); Dicke (1946); Le Gall & Tabatabai (1988); Sweldens (1996); Malvar & Sullivan (2003); Conway & Sloane (1988) | Exact $K/S$ subtractive mixing, reversible `YCoCg-R` + `CDF 5/3` `ker(LL)` isolation, `6-gon` 3.0-bpw lattice packing, and Globalized Dicke Switch fusion. |

### C. Verified Live-GPU `6-gon` Bolts (`presets_and_bolts/`, `128 KB` Total)

#### Platonic ControlNet Curve-Style Keys (`W10-21F-VIS v2`, RTX 4090 `24 GiB` VRAM, `36.28 s` total / `5.01–6.45 s` train per style, `diag = 4/4`)

*Hardware & precision provenance ([`results/w10_21f_platonic_controlnet_style_4090.json`](results/w10_21f_platonic_controlnet_style_4090.json)):* `NVIDIA GeForce RTX 4090` (`24 GiB` VRAM); per-style training wall time `6.45 s` (impasto), `5.24 s` (ukiyo), `5.01 s` (pointillist), `5.33 s` (charcoal); total sweep `36.28 s`. Compressed model footprint is `23.54–26.16 KB` (`6-gon 3.0-bpw`). Peak runtime VRAM, host RAM, and training floating-point dtype were not logged inside the archived JSON artifact (`[00]`).
*PVF kill criteria & baselines:* Claim is killed if `Toggle-OFF > 0.0`, cross-style diagonal win rate `< 4/4`, `15ch` Curve-LL+Phase fails to beat the `3ch` Flat-LL ablation on unseen Kodak HF L1, or native-`1x` residual lattice gate fails (`z_4fold >= 20.0`). Measured baselines are internal (`3ch` Flat-LL, soft crossfade vs palette-knife hinge); matched-hardware head-to-head runs against external neural style-transfer / ControlNet SDXL/Flux adapters (`~100 MB–2.5 GB`) are not yet measured in this repository (`[00]`).

| Shipped Bolt (`presets_and_bolts/`) | Size | Train (`s`) | Infer (`512x512`) | `Toggle-OFF` | Unseen Kodak HF L1 | Curve-LL+Phase 15ch vs Flat-LL 3ch |
|---|---:|---:|---:|---:|---:|---:|
| `platonic_style_impasto_palette_knife_6gon.key.xz` | **`24.35 KB`** | `6.45 s` | `23.09 ms` | `0.0` | `0.8362` | **`+58.02%` lower error** (`1.9918 -> 0.8362`) |
| `platonic_style_ukiyo_woodblock_ink_6gon.key.xz` | **`23.54 KB`** | `5.24 s` | `17.35 ms` | `0.0` | `1.2023` | `diag 4/4` win |
| `platonic_style_pointillist_4mat_optical_6gon.key.xz` | **`25.64 KB`** | `5.01 s` | `17.34 ms` | `0.0` | `1.0013` | `diag 4/4` win |
| `platonic_style_charcoal_chiaroscuro_6gon.key.xz` | **`26.16 KB`** | `5.33 s` | `17.74 ms` | `0.0` | `1.0507` | **`+47.30%` lower error** (`1.9937 -> 1.0507`) |

![W10-21F-VIS v2 Curve-Style Keys & Palette-Knife Split QA](media/w10_21f_platonic_controlnet_style_qa.png)

#### Symphonic Percussion-Wrap Key (`W10-21F-AUD`, NVIDIA RTX PRO 6000 Blackwell `97,887 MiB` VRAM, `3.03 s` train / `5.55 s` total, `44.1 kHz`, 12 Unseen Transitions)

*Hardware & provenance note ([`results/w10_21f_platonic_percussion_keys_blackwell_pro6000.json`](results/w10_21f_platonic_percussion_keys_blackwell_pro6000.json)):* Executed on `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB` VRAM; host `AMD Ryzen 9 5900XT 16-Core`, `62 GiB` RAM, Ubuntu 24.04 Linux `6.8.0-149-generic`), `train_s = 3.03 s`, `elapsed_s = 5.55 s`, inference `23.63 ms` per `3 s` `44.1 kHz` transition, compressed Bolt size `17.32 KB`. Peak runtime VRAM and tensor precision were not separately logged in the archived JSON (`[00]`). This frozen evidence file was originally committed under the mislabeled filename `w10_21f_platonic_percussion_keys_3090.json` and renamed without altering a single byte (`SHA-256 = 7cae421c1a3327b980a871a97166fb797db696fd6f74497056fd861f577ee45c`) to match its recorded Blackwell GPU.
*PVF kill criteria & baselines:* Claim is killed if `Toggle-OFF > 0.0`, pitched harmonic overlap fails to drop below direct crossfade (`0.02222`), or handoff crest glare exceeds the 1-bit `"x"` score baseline (`8.26`). Measured baselines are direct crossfade, flat 1-bit `"x"` tick, and oracle physical wrap (`0.0` overlap); matched-hardware external neural audio synthesis / diffusion codec baselines remain unmeasured in this repository (`[00]`).

| Shipped Bolt (`presets_and_bolts/`) | Size | Train (`s`) | Infer (`3 s`) | `Toggle-OFF` | Pitched Overlap | Crest Glare vs 1-Bit `"x"` | Broadband Flux vs Crossfade |
|---|---:|---:|---:|---:|---:|---:|---:|
| `platonic_percussion_wrap_6gon.key.xz` | **`17.32 KB`** | `3.03 s` | `23.63 ms` | `0.0` | **`-95.43%`** (`0.02222 -> 0.00102`) | **`-61.37%`** (`8.26 -> 3.19`) | **`0.771x`** (`0.0364` vs `0.0472`) |

![W10-21F-AUD Symphonic Percussion-Wrap Spectrogram QA](media/w10_21f_platonic_percussion_qa.png)

### D. Limitations, Failure Walls & Scope Boundaries

- **Synthetic / Procedural Local Chart:** All 4 painter scenes (`davincis_visual_deck/canvas_scenes.py`) and 30 instrument / 8 étude waveforms (`davincis_sound_deck/`) are deterministic procedural and physical-modeling syntheses (Serra SMS, Cook PhISM, Kubelka–Munk) with zero scraped artist or studio audio datasets; results do not claim perceptual parity with human acoustic recordings or licensed studio sample libraries (`[00]`).
- **Bounded Post-Gamut LL Drift:** Pre-downcast `ker(LL)` edits preserve coarse `LL` exactly, whereas final 8-bit sRGB gamut clamping (`[0, 255]`) introduces bounded coarse `LL` L1 drift (`0.3043–0.7782` across the 4 styles in `results/w10_21f_platonic_controlnet_style_4090.json`).
- **Dissonant Clash & Consent Hard Walls:** Critical-band dissonant pairs (e.g., Trumpet A4 vs Oboe Bb4 minor-2nd, `critical_band_roughness_nogood = 0.307`) cannot be cleanly blended by linear crossfade and require a percussion wrap or abstain; unconsented voice profiles are rejected fail-closed (`PermissionError`).
- **Unlogged Archived GPU Telemetry & Unmeasured External Neural Baselines:** Peak VRAM/RAM and training dtype were not persisted inside the archived `W10-21F` GPU JSON logs, and matched-hardware comparisons against external neural style-transfer / neural audio-synthesis engines are not yet run (`[00]`).
- **Epistemic Tag:** `certifies_zero_unknowns: false`.

---

## 3. One-Command Verification & ComfyUI Setup

```bash
# Full end-to-end verification (SHA256SUMS --strict, 5 Bolts, 5 etudes, 4 painter scenes, 8 ComfyUI nodes, CSP/Origin/NaN/413 UX guards)
python3 -B -W error verify_emporium.py --strict-sums

# Regenerate all playable WAV etudes + visual showcases
python3 -B experiments/generate_playable_showcases.py

# Regenerate quantitative knee sweeps & telemetry JSON
python3 -B experiments/run_knee_sweep_and_sound_deck_audit.py
```

**ComfyUI Installation:** Symlink or copy `comfyui_nodes/` into `ComfyUI/custom_nodes/davincis_manifold_art_emporium` (with this repo on `PYTHONPATH`) to load all 8 nodes (`DaVinci_Framer4Mat_OpticalBlend_Node`, `DaVinci_KubelkaMunk_PigmentMix_Node`, `DaVinci_PlatonicStyleControl_Node`, `DaVinci_DickeSwitch_Fusion_Node`, `DaVinci_MoltAndBolt_KeyManager_Node`, `DaVinci_SoundDeck_OrchestralVoice_Node`, `DaVinci_SoundDeck_PercussionWrap_Node`, `DaVinci_SoundDeck_FullSymphony_Node`).

**Scope Boundary:** `certifies_zero_unknowns: false`. Zero scraped artist/audio datasets; every operator, Bolt, étude, and scene is auditable offline.
