# Call to Action for Musical Acoustics PhDs, Ethnomusicologists, & Local Instrument Makers: Building Open Dense Acoustic Cubes for All Non-Restricted Traditions & Unseen Hybrids

**Live 30-Instrument Inline Audio Workbench:** **[https://atlas3dss.github.io/davincis-manifold-art-emporium/](https://atlas3dss.github.io/davincis-manifold-art-emporium/)**  
**Code & Atlas:** `davincis_sound_deck/phd_instrument_atlas.py` (`30` instruments across `6` top-level families, `Toggle-OFF = 0.0`, zero scraped audio)

---

## 1. Why One Lab Cannot Do This — And Why We Learned It the Hard Way

When we first built Da Vinci's Sound Deck with a generic 8-harmonic additive scaffold and 3 generic biquads, **human ears caught immediately that our Violin & Cello sounded like French Horns** (our own Foveal Collision Gauge independently confirmed `Violin x Horn` had collapsed to `foveal_lock = 0.85` because `8` harmonics on cello `D3` stopped dead at `1.17 kHz`!).

Switching from generic filters to the **actual PhD-measured physics** (*Helmholtz 1863* 26-harmonic stick-slip sawtooth + bow-point comb $\beta \approx 1/9$, *Jansson 1997* `2.7 kHz` Bridge Hill, *Mathews & Kohut 1973* `1.18 kHz` mid-box anti-resonance dip, *McIntyre/Schumacher/Woodhouse 1983* bow-hair friction & continuous rosin silk) immediately separated Violin (`centroid 1,945 Hz`, Bridge Hill `41.2%`) from French Horn (`centroid 406–539 Hz`, Bridge Hill `0.1–0.6%`) by **`>65×`**, flipping `Violin x Horn` cleanly to **`ORTHOGONAL_HARMONY` (`clarity = 0.854`)** while `Violin x Viola` locked as a true string metamer (`0.943`).

**That failure taught us the exact law we need to share with researchers and instrument makers:**
> **Generality is the shared sparse pitch/rhythm scaffold (`Toggle-OFF = 0.0`). Fidelity is the dense, species- and maker-specific local acoustic cube.** No monolithic universal synthesizer can guess a luthier's spruce plate tap-tone, a clarinet's Benade tone-hole cutoff, a sitar's parabolic *jawari* bridge bloom, or a local hybrid instrument nobody outside one workshop has ever heard.

---

## 2. Cultural Sovereignty & Refusal Boundary (`CARE / AIATSIS / ICIP`)

**Anything a living culture designates as closed, sacred, ceremonial, or restricted ("not this") is strictly out of scope.**
- For non-Western, Indigenous, and traditional instruments included in our 6th family (`world_and_extended`), we model **strictly open, published physical acoustics equations** (e.g., vocal-tract impedance minima on a conical drone tube from *Tarnopolsky, Fletcher, Hollenberg, Lange, Smith & Wolfe, Nature 2005*; parabolic bridge mechanics from *Burridge, Kappraff & Morshedi, SIAM 1982*; shell doublets from *Terwagne & Bush, MIT 2011*) with original non-ceremonial demonstrations.
- **Zero scraped commercial samples, zero sacred songs, zero clan rhythms, zero unconsented voice clones.** Every contributed local acoustic cube MUST carry an explicit `sovereignty_scope` and consent/stewardship attestation.

---

## 3. Exactly What We Need From Acoustics PhDs & Local Instrument Makers (6-Field Compact Spec)

Researchers often cannot help open tooling because nobody states the exact minimal physical parameters needed. To contribute a faithful **dense local acoustic cube** (`~25 KB` JSON / `6-gon` Bolt) for any instrument, extended vocal style, or **unseen local hybrid**, we need just **6 compact, physically interpretable measurements** (zero giant neural checkpoints required!):

| # | Compact Measurement | What It Captures | Concrete Example from Our PhD Atlas |
|---|---|---|---|
| **1** | **Excitation & Nonlinearity** | How energy enters the resonator (bow $\beta$-point, reed cutoff, lip shock steepening, pluck/hammer $\beta$, vocal-tract coupling) | Clarinet odd-harmonic suppression below Benade `1.5 kHz` cutoff; Gilbert-Campbell brass *cuivré* shock flare; Burridge sitar *jawari* late upper-harmonic bloom |
| **2** | **Body / Bore Peaks *AND* Anti-Resonance Dips** | Measured admittance/radiation peaks `(f0, Q, +dB)` **and** destructive notches `(f0, Q, -dB)` | Violin `A0 (278 Hz)`, `B1+ (545 Hz)`, **dip `1,180 Hz (-8 dB)`**, **Bridge Hill `2,700 Hz (+12 dB)`**; Cello `480 Hz` dip; Didgeridoo vocal-tract impedance minima |
| **3** | **Register Cutoff & Bifurcation Knees** | Exact frequency or loudness where physics changes regime | Clarinet chalumeau/clarion `1.5 kHz` lattice cutoff (*Benade/Wolfe*); Yodel `M1 ↔ M2` glottal jump (*Titze/Herbst*); Flute edge-tone octave overblow (*Fabre/Hirschberg*) |
| **4** | **Attack-Rim vs Sustain-Center Noise** | Separate `0–50 ms` onset transient from continuous sustain friction/air/buzz | Violin attack rosin catch + continuous `3.9 kHz` sustain rosin silk; Shakuhachi *muraiki* edge wind; Mbira sympathetic rattle buzz |
| **5** | **Coupled / Multi-Stage Decay & Modes** | Non-exponential decay, sympathetic strings, or inharmonic modal ratios | Piano Fletcher stiffness $B k^2$ + Weinreich two-stage prompt/aftersound decay; Singing Bowl Terwagne-Bush split doublets (`2.4–4.9 Hz` beat); Kalimba `1 : 6.27 : 17.55` clamped tine |
| **6** | **Sovereignty, Attribution & Hybrid Hook** | Community/maker credit, open-vs-restricted attestation, and which **local fusions/hybrids** it pairs with | Luthier/workshop name, `CARE/AIATSIS/ICIP` open status, plus Foveal Gauge pairing notes (e.g., *bowed sitar*, *bamboo reed-horn*, *microtonal marimba-mbira*) |

---

## 4. Individual Discourse Across All 6 Top-Level Families (`30` Instruments, Dedicated PhD Lineage)

We engage directly with the primary acoustics literature for every single family—and invite each community to critique, break, and sharpen our parameters (`S=0`):

1. **Bowed Strings (`violin`, `viola`, `cello`, `double_bass`):** *Hermann von Helmholtz* (1863), *Max V. Mathews & J. Kohut* (1973), *M. E. McIntyre, R. T. Schumacher & Jim Woodhouse* (1983, *JASA*), *Carleen Maley Hutchins* (1983), *Erik V. Jansson* (1997), *Anders Askenfelt* (1982), *George Bissinger* (2008), *Colin Gough* (2015), *Claudia Fritz* (CNRS).
2. **Woodwinds (`flute`, `clarinet`, `oboe`, `bassoon`, `saxophone`):** *Arthur H. Benade* (1976), *Neville H. Fletcher & Thomas D. Rossing* (1991), *Benoît Fabre & Avraham Hirschberg* (2000), *Joe Wolfe, John Smith, André Almeida & Jer Ming Chen* (UNSW Sydney), *Jean Kergomard & Philippe Guillemain* (CNRS), *Gary Scavone* (McGill), *Jürgen Meyer* (2009).
3. **Brass (`horn`, `trumpet`, `trombone`, `tuba`):** *Jean-Claude Risset* (1969), *Arthur H. Benade* (1976), *Murray Campbell, Clive Greated & Arnold Myers* (Edinburgh), *Joël Gilbert* (CNRS Le Mans), *Jürgen Meyer* (2009).
4. **Plucked & Struck Strings (`piano`, `harp`, `guitar`, `harpsichord`):** *Neville H. Fletcher* (1964, 1977), *Gabriel Weinreich* (1977, *JASA*), *Kevin Karplus & Alex Strong* (1983), *Anders Askenfelt & Erik Jansson* (KTH), *Antoine Chaigne* (ENSTA Paris), *Jean-Loïc Le Carrou & François Gautier* (Sorbonne/CNRS), *Bernard E. Richardson* (Cardiff), *Matti Karjalainen, Vesa Välimäki & Henri Penttinen* (Aalto), *Julius O. Smith III* (CCRMA).
5. **Percussion (`timpani`, `marimba`, `vibraphone`, `tubular_bells`, `snare`, `cymbal`):** *Lord Rayleigh* (1877, 1890), *Thomas D. Rossing, Robert Perrin, I. Bork & R. B. Shepherd* (1976–2000), *Perry R. Cook* (1997, PhISM), *Antoine Chaigne, Vincent Doutaut & Cyril Touzé* (ENSTA Paris).
6. **World, Non-Standard & Extended Vocal Physics (`didgeridoo`, `khoomei_overtone_voice`, `sitar`, `shakuhachi`, `kalimba_mbira`, `singing_bowl`, `yodel_register_flip`):** *C. V. Raman* (1921), *R. Burridge, J. Kappraff & C. Morshedi* (1982, *SIAM*), *Yoshinori Ando* (1986), *Theodore C. Levin & Michael E. Edgerton* (1999, *Sci. Am.*), *Alex Tarnopolsky, Neville Fletcher, Lloyd Hollenberg, Benjamin Lange, John Smith & Joe Wolfe* (2005, *Nature* 436:39), *Octavio Inácio, Luís Henrique & José Antunes* (2006), *Denis Terwagne & John W. M. Bush* (2011, MIT *Nonlinearity*), *Ken-Ichi Sakakibara*, *Johan Sundberg* (KTH), *Ingo R. Titze* (NCVS), *Christian T. Herbst* (Vienna), *Andrew Tracey* & *Paul Berliner*.

---

## 5. Call to Action for Local Instrument Makers & Unseen Hybrids (Not Just Gibson Guitars or Gemeinhardt Flutes!)

We do **not** want a world where digital music only knows standardized factory defaults—**not just Gibson guitars, Gemeinhardt flutes, Steinway grands, or generic orchestral sample libraries**. The world's richest acoustics live in **local workshops, independent luthiers, bamboo cutters, reed-makers, bell-founders, folk builders, and regional hybrids nobody in a big tech lab has ever seen or heard**—hand-carved spruce tops with unusual tap-tones, bowed bamboo tubes, sympathetic-string folk guitars, gourd-resonated brass reeds, regional microtonal marimbas, hand-hammered bronze idiophones, and neighborhood vocal styles.

In Da Vinci's Emporium, **every top-level acoustic family and every individual instrument gets its own dedicated slot**—so our 30 PhD-grounded baselines act strictly as an open starting atlas where local makers can drop their own `~25 KB` variant cube right beside the standard model.

**The Geertzian Topological Principle (Why This Does Not Flatten):**
The point is literally that **no single person, lab, or universal model *can* see every local workshop, acoustic tradition, or unseen hybrid from above** ($\ker(\Pi)$). Rather than pretending to speak for niches we cannot see, we publish compact, sovereign tools (`Toggle-OFF = 0.0`, `~25 KB` local charts) with a plain two-option covenant:
1. **Let us see you on your own terms:** contribute your own local acoustic cube into your instrument's or hybrid's dedicated slot (with full maker/community attribution).
2. **Or tell us `"not this"` / choose to stay closed or forgotten:** community refusal and erasure are absolute (`consent = False -> 0 bits`, `CARE / AIATSIS / ICIP`).

Either choice is honored equally—what breaks is demanding a monolithic outsider model guess every local niche without flattening it. And crucially, **we expect to discover acoustic couplings, micro-resonances, and hybrid structures we cannot anticipate in advance**: opening the slots is how unknown local physics becomes visible (`certifies_zero_unknowns = false`).

Because our Emporium runs on **compact local charts (`~25 KB` Bolts) + our Foveal Collision Fusion Gauge** rather than billion-parameter scraped models:
1. **Your instrument's physics stays yours**—openly documented by measured transfer function, never absorbed into an opaque commercial black box.
2. **You can test unseen hybrids before cutting wood or metal**—drop two local acoustic charts into `DaVinci_FovealCollision_FusionGauge_Node` to see whether their resonances lock constructively, separate orthogonally, or clash in Plomp-Levelt critical bands!
3. **Preserve living acoustic ecology like a seed bank**—pair your instrument's measured transfer curve with its tuning, gesture, and local performance context (respecting all community boundaries on restricted traditions) so future makers and listeners can actually play and hear it cleanly.

*Open a PR or issue on [`Atlas3DSS/davincis-manifold-art-emporium`](https://github.com/Atlas3DSS/davincis-manifold-art-emporium) with a 6-field acoustic chart PR (or point us to an open PhD thesis / impulse-response dataset we missed!).*
