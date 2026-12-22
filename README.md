# Da Vinci's Manifold Art Emporium

**Physical-Manifold Authoring Tools for Visual Craft, Symphonic Sound, and Cross-Modal Fusion — Zero Scraped IP, Sub-30 KB Portable `6-gon` Bolts, Bit-Exact `Toggle-OFF = 0.0`.**

> **Design Principle:** Generative tools do not need multi-gigabyte checkpoints trained by scraping living artists and musicians. Every brush ridge, optical pigment vibration, orchestral attack diphthong, and multi-instrument handoff lives on a compact physical manifold (`ker(LL)` in reversible wavelet space; deterministic+stochastic curve residuals in 44.1 kHz audio) parameterized by **`17–27 KB` `6-gon 3.0-bpw` Bolts**.

---

## 1. Architecture & Components

| Module | What It Builds | Key Invariant |
|---|---|---|
| **`davincis_visual_deck/`** | Reversible `YCoCg-R` + `CDF 5/3` lifting, Kubelka-Munk (1931) subtractive pigment mixing, Framer's 4-Mat Optical Blending, and 4 Curve-Manifold Style operators (`Impasto Palette-Knife`, `Ukiyo Woodblock Ink`, `Pointillist 4-Mat Optical`, `Charcoal Chiaroscuro`). | Strict `ker(LL)` execution; `pre_downcast_ll_drift = 0.0`; `Toggle-OFF = 0.0`. |
| **`davincis_sound_deck/`** | All 4 core orchestral families (**Woodwinds**, **Brass**, **Strings**, **Percussion**; 13 instruments) at 44.1 kHz using SMS (Serra 1989) deterministic + stochastic acoustic diphthongs and PhISM (Cook 1997) multi-DOF percussion-wrap hinges. | `diphthong_bolt = 0.0` recovers exact flat printed-score scaffold; percussion wrap cuts pitched inter-family overlap by `100%` (`0.000000` clash) in 4-family passages. |
| **`davincis_dicke_fusion/`** | **Globalized Dicke Switch Fusion UX Tool** (`dicke_polarity in [-1.0, +1.0]`): replaces muddy linear averaging (`0.5 A + 0.5 B`) with optical micro-alternation, crisp palette-knife / percussion hinges (`p > 0`), or counter-phase divergence extraction (`p < 0`). | `dicke_polarity = 0.0` is bit-exact passthrough (`Toggle-OFF = 0.0`). |
| **`molt_and_bolt/`** | Portable `6-gon 3.0-bpw` (`A_2` hexagonal codebook + `lzma`) `.key.xz` codec (`pack_tensors_6gon_xz`, `unpack_tensors_6gon_xz`) and simplex Bolt interpolation (`molt_blend_bolts`). | Ships 5 live-GPU verified Bolts totaling `128 KB` (`17.3–26.2 KB` each). |
| **`comfyui_nodes/`** | **8 drop-in ComfyUI custom nodes** (one per authoring tool + Sound Deck + Globalized Dicke Switch + Molt & Bolt), each exposing `ui_mode: zero_chrome | power_user`. | All 8 nodes live-verified end-to-end with `Toggle-OFF = 0.0`. |
| **`ux_studio/`** | Local zero-CDN hardened browser studio (`http://127.0.0.1:8787`, externalized CSS/JS, strict CSP, loopback Origin/Host guards) with instant **Zero-Chrome 3-Dial Artist Mode $\leftrightarrow$ Power-User Knee-Dial Mode**, live visual Dicke Switch rendering, and live 44.1 kHz `.wav` Sound Deck playback. | Pure Python stdlib + NumPy + Pillow; zero external network calls; `certifies_zero_unknowns: false`. |

---

## 2. Foundational PhD Acoustics, Optics & Wavelet Discourse

Rather than imitating copyrighted training corpora, each authoring operator encodes an explicit physical theorem:

| Domain | Foundational Literature | Extracted Programmatic Structure in This Repo |
|---|---|---|
| **Woodwinds** (`flute`, `clarinet`, `oboe`, `bassoon`) | Helmholtz (1863); Fletcher & Rossing (1991); Julius O. Smith III (1992/2010, CCRMA) | Breath-chiff stochastic onset + upward pitch-settle diphthong + cylindrical odd-harmonic (`clarinet`) vs conical double-reed formant curves (`oboe`, `bassoon`). |
| **Brass** (`horn`, `trumpet`, `trombone`) | Jean-Claude Risset (1969, Bell Labs); Smith (CCRMA) | Lip-buzz pitch-scoop onset diphthong + velocity/swell-coupled delayed higher-harmonic brightness flare ($h_k(t) \propto s(t)^{0.45 k} v^{0.25(k-1)}$). |
| **Strings** (`violin`, `cello`) | Helmholtz (1863); Xavier Serra (1989, CCRMA PhD) | Stick-slip bow-rosin transient diphthong (`SMS` stochastic component) + wood-body formant weighting + delayed continuous vibrato curve. |
| **Percussion & Orchestral Blend** (`timpani`, `cymbal`, `snare`, `marimba`) | Perry R. Cook (1997 PhISM); John M. Grey (1977, CCRMA); Stephen McAdams (1999, IRCAM) | Circular-membrane Bessel modal ratios (`1.0, 1.594, 2.136, 2.296`) + metallic inharmonic veil + breath-release window eliminating harmonic beating across family handoffs. |
| **Pigments, Wavelets & Fusion** | Kubelka & Munk (1931); Dicke (1946); Le Gall & Tabatabai (1988); Sweldens (1996); Malvar & Sullivan (2003); Conway & Sloane (1988) | Exact $K/S$ subtractive mixing (Ultramarine + Cadmium Yellow $\to$ vivid green, not gray mud), reversible `YCoCg-R` + `CDF 5/3` `ker(LL)` isolation, `6-gon` 3.0-bpw lattice packing, and Globalized Dicke Switch polarity fusion. |

---

## 3. Verified Live-GPU Bolts (`presets_and_bolts/`, `128 KB` Total)

### A. Platonic ControlNet Curve-Style Keys (`W10-21F-VIS v2`, RTX 4090, `36.28 s`)

Adding 4 deterministic local curve-tangent phase coordinates (`sin/cos u_perp`, `sin/cos u_par` $\to$ `15ch` Curve-LL vs `3ch` Flat-LL) resolved translation-equivariance phase erasure (`v1` `diag = 1/4` $\to$ **`v2` `diag = 4/4` cross-style orthogonality**):

| Shipped Bolt (`presets_and_bolts/`) | Size (`6-gon .key.xz`) | Infer (`512x512`) | `Toggle-OFF` | Unseen Kodak HF L1 | Curve-LL+Phase 15ch vs Flat-LL 3ch |
|---|---:|---:|---:|---:|---:|
| `platonic_style_impasto_palette_knife_6gon.key.xz` | **`24.35 KB`** | `23.09 ms` | `0.0` | `0.8362` | **`+58.02%` lower error** (`1.9918 -> 0.8362`) |
| `platonic_style_ukiyo_woodblock_ink_6gon.key.xz` | **`23.54 KB`** | `17.35 ms` | `0.0` | `1.2023` | `diag 4/4` win |
| `platonic_style_pointillist_4mat_optical_6gon.key.xz` | **`25.64 KB`** | `17.34 ms` | `0.0` | `1.0013` | `diag 4/4` win |
| `platonic_style_charcoal_chiaroscuro_6gon.key.xz` | **`26.16 KB`** | `17.74 ms` | `0.0` | `1.0507` | **`+47.30%` lower error** (`1.9937 -> 1.0507`) |

![W10-21F-VIS v2 Curve-Style Keys & Palette-Knife Split QA](media/w10_21f_platonic_controlnet_style_qa.png)

### B. Symphonic Percussion-Wrap Key (`W10-21F-AUD`, 44.1 kHz, 12 Unseen Transitions)

| Shipped Bolt (`presets_and_bolts/`) | Size (`6-gon .key.xz`) | Infer (`3 s` audio) | `Toggle-OFF` | Pitched Harmonic Overlap | Crest Glare vs 1-Bit `"x"` | Broadband Flux vs Crossfade |
|---|---:|---:|---:|---:|---:|---:|
| `platonic_percussion_wrap_6gon.key.xz` | **`17.32 KB`** | `23.63 ms` | `0.0` | **`-95.43%`** (`0.02222 -> 0.00102`) | **`-61.37%`** (`8.26 -> 3.19`) | **`0.771x`** (`0.0364` vs `0.0472`) |

![W10-21F-AUD Symphonic Percussion-Wrap Spectrogram QA](media/w10_21f_platonic_percussion_qa.png)

### C. Globalized Dicke Switch Knee Sweep & 4-Family Sound Deck QA

![Emporium Globalized Dicke Switch Knee Sweep QA](media/emporium_dicke_knee_sweep_qa.png)
![Emporium 4-Family Sound Deck Symphony QA](media/emporium_sound_deck_4family_qa.png)

---

## 4. Quickstart: Verification, ComfyUI Nodes & Local Studio UX

```bash
# 1) Full end-to-end verification (SHA256SUMS --strict, 5 Bolts, 8 ComfyUI nodes, Toggle-OFF=0.0, live HTTP UX smoke test)
python3 -B -W error verify_emporium.py --strict-sums

# 2) Re-run quantitative knee sweeps & regenerate QA plates + 44.1 kHz WAV demos
python3 -B experiments/run_knee_sweep_and_sound_deck_audit.py

# 3) Launch Zero-Chrome <-> Power-User local browser studio (http://127.0.0.1:8787)
python3 -B ux_studio/davinci_ux_server.py --port 8787
```

**ComfyUI Installation:** Symlink or copy `comfyui_nodes/` into `ComfyUI/custom_nodes/davincis_manifold_art_emporium` (with this repo on `PYTHONPATH`) to load all 8 nodes (`DaVinci_Framer4Mat_OpticalBlend_Node`, `DaVinci_KubelkaMunk_PigmentMix_Node`, `DaVinci_PlatonicStyleControl_Node`, `DaVinci_DickeSwitch_Fusion_Node`, `DaVinci_MoltAndBolt_KeyManager_Node`, `DaVinci_SoundDeck_OrchestralVoice_Node`, `DaVinci_SoundDeck_PercussionWrap_Node`, `DaVinci_SoundDeck_FullSymphony_Node`).

**Scope Boundary:** `certifies_zero_unknowns: false`. Zero scraped artist/audio datasets; all physical operators and Bolts are auditable offline.
