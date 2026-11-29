# Image prompts for the README (Gemini)

The README expects **four illustrations** (1–4; #5 is optional) in `docs/images/`. Generate each with Gemini, check every label, and save it under the exact file name shown.
The **data plots** (`fig3_psd_one_null.png`, `fig6_pareto.png`, `fig7_psd_52_nulls.png`, `fig9_ser.png`, `fig14_ambiguity_B.png`) are **not** AI images. They are generated from the code by `scripts/` and already included in `docs/images/`.
Never let an AI image stand in for a result plot.

| # | File name | Where it appears in the README | Aspect ratio |
|---|---|---|---|
| 1 | `hero_banner.png` | top of the page | 3 : 1 (e.g. 2400 × 800) |
| 2 | `method_loop.png` | §1 How the method works | 16 : 9 |
| 3 | `isac_system.png` | §1, below the loop | 16 : 9 |
| 4 | `pipeline.png` | §5 Pipeline | 21 : 9 (wide) |
| 5 | `repro_levels.png` | §4 Reproduce the paper | 16 : 9 |

---

## Shared style block — paste this at the start of every prompt

> Clean, modern scientific infographic in a flat vector style, like a figure in a high-quality IEEE journal or a polished GitHub README.
> Pure white background, generous whitespace, thin dark-grey (#333333) outlines, rounded rectangles with soft 4-px corner radius, no drop shadows, no gradients, no 3-D effects, no clip-art, no people, no logos.
> Consistent colour palette: chirp / radar = blue #1F77B4; proposed method = green #2CA02C; sensing-oriented solution = red #D62728; linearized baseline = black, dashed; OFDM / data = orange #FF7F0E; neutral boxes = light grey #F2F2F2.
> Sans-serif font (Helvetica / Inter style), all text horizontal, legible at 50 % zoom. Use **only** the text labels I list, spelled exactly as written; add no other words, numbers, or watermarks.

---

## 1 · `hero_banner.png` — the idea in one picture

> [shared style block]
> A wide horizontal banner (3:1). A frequency-domain power spectrum is drawn as a smooth blue curve: a flat-topped band (the spectrum of a linear-frequency-modulated radar chirp) rising from the left, flat across the middle, falling on the right.
> Inside the flat middle section, the blue curve has a regular comb of about 15 deep, narrow, V-shaped notches going far down toward the baseline. Several notches each contain a thin orange vertical bar (an OFDM data subcarrier) that fits neatly inside the notch.
> Above the comb, a small bracket labelled "spectral nulls". Below the baseline, a thin horizontal axis arrow labelled "frequency".
> On the left third, in large dark-grey text: "Beyond First-Order Spectral Nulling". Beneath it in smaller grey text: "Phase-optimized ISAC waveforms".
> Minimal, elegant, lots of whitespace; it should read as a scientific banner, not an advertisement.

**Check before saving:** the title is spelled exactly; the notches look clean and evenly spaced; there are no extra labels.

---

## 2 · `method_loop.png` — the optimization loop (re-draw of paper Fig. 2)

> [shared style block]
> A left-to-right block diagram of a gradient-descent loop that looks like a one-layer neural network.
> Box 1 (light grey): "LFM chirp s(t)". Arrow to Box 2 (blue outline): "Phase modulator  x = s · e^{jφ}".
> Arrow to a tall Box 3 (light grey) titled "Loss" containing five small stacked green pills labelled, top to bottom: "Null depth", "PSLR", "ISLR", "Smoothness + norm", "Null width". To the right of the pills, a large Σ symbol.
> Arrow from Box 3 down and to the left into Box 4 (green outline): "Adam optimizer". A curved feedback arrow labelled "gradient (autograd)" goes from Box 4 back up into a small round green node above Box 2 labelled "φ (trainable phases)". A thin arrow from that node goes down into Box 2.
> At the bottom left, a small dashed-outline box labelled "Initial φ₀: linearized solution" with an arrow into the φ node.
> The loop should read clockwise and be instantly understandable.

**Check:** the formula "x = s · e^{jφ}" is legible; there are exactly five loss pills.

---

## 3 · `isac_system.png` — the ISAC transmitter and evaluation (re-draw of paper Fig. 5)

> [shared style block]
> A block diagram with two horizontal branches that merge.
> **Upper branch (blue, labelled "Sensing precoding")**: Box "s(t) LFM chirp" → Box "Numerical optimizer (β)" → Box "e^{jφ(t)}" → a multiplier circle "×" → small gain box "√(r²/(1+r²))" → into a summation circle "+".
> **Lower branch (orange, labelled "Communication Tx")**: Box "data bits" → Box "QPSK" → Box "IFFT (64 subcarriers)" → small gain box "√(1/(1+r²))" → into the same "+" circle.
> From "+" an arrow goes right, labelled "x(t)", into a grey cloud labelled "AWGN channel", then to a box "OFDM receiver" and finally to a pill "SER".
> From the upper branch, just after the multiplier, a thin branch-off arrow labelled "x_s(t)" goes up-right to a pill "RMSE · PSLR · ISLR · Ambiguity".
> Keep the two branches clearly coloured blue and orange so the reader sees sensing vs communication at a glance.

**Check:** the square-root gain labels are correct; "x(t)" and "x_s(t)" sit on the right arrows.

---

## 4 · `pipeline.png` — repository pipeline (which file feeds which)

> [shared style block]
> A wide left-to-right flowchart in four vertical columns, each with a small grey column header: "Stage 0 · Baseline", "Stage 1 · Pareto search", "Stage 2 · Waveforms", "Stage 3 · Evaluation", and a final column "Paper".
> Use a document icon for code files, a cylinder icon for data files, and a small picture icon for figures. Labels in monospace font.
> Column 1: three document icons stacked: "version1.py", "OFDM_2.py", "helper_functions.py".
> Column 2: document icon "non_linear_eq3.ipynb" → cylinder "optuna_study.db" with a tiny caption "1 344 trials".
> Column 3: document icon "export_waveform.py" → two green cylinders: "simulation_results_1259.npz" with caption "solution A", and "simulation_results_871.npz" with caption "solution B".
> Column 4: two document icons: orange "ser_monte_carlo.py" (caption "SER") and blue "sensing_operation_claude.py" (caption "RMSE · AF · PSLR"). An orange cylinder "SER_results_r1.csv" follows the first.
> Column 5: picture icons labelled "Fig. 6 · Table I", "Fig. 7 · 8 · Table II", "Fig. 9", "Fig. 10 · 14".
> Arrows: column 1 → notebook; notebook → db; db → export_waveform.py → both npz files; both npz files → both evaluation files; ser_monte_carlo → csv → "Fig. 9"; sensing file → "Fig. 10 · 14"; db → "Fig. 6 · Table I"; npz files → "Fig. 7 · 8 · Table II".
> Thin, straight or orthogonal arrows; no crossings if possible.

**Check:** every file name exactly matches the repository (underscores, capitalisation, extensions). If Gemini garbles a file name, fix it in an editor; the Mermaid diagram in the README stays as the always-correct fallback.

---

## 5 · `repro_levels.png` — three reproduction levels

> [shared style block]
> Three tall cards side by side, rising like steps from left to right (the left card shortest, the right card tallest), each with a coloured top band.
> Card 1 (green band) title "Level 1 · Verify", time badge "< 10 min", icon: a magnifying glass over a chart. Body text: "Tables I–II, Fig. 3–9 from code and the Optuna database".
> Card 2 (orange band) title "Level 2 · Re-simulate", time badge "≈ 9 h", icon: a dice (Monte Carlo). Body text: "Full RMSE Monte Carlo, Fig. 10 and 14".
> Card 3 (blue band) title "Level 3 · Re-optimize", time badge "≈ 30 h", icon: a mountain with a descending dotted path (gradient descent). Body text: "Re-run the full Pareto search".
> A thin arrow under the three cards labelled "more compute, fewer assumptions".

**Check:** the time badges read "< 10 min", "≈ 9 h", "≈ 30 h".

---

### Practical tips
* Ask Gemini for **"PNG, white background, at least 1600 px wide"**, then crop the whitespace.
* AI images often misspell technical text. Zoom in on every label. If one is wrong, re-generate with *"keep everything identical, only fix the label X to read Y"*, or fix it in any image editor.
* Keep the five images in one Gemini conversation so the style stays consistent; say *"same style as the previous image"* after the first one.
* Optional: add a dark-mode variant later with `<picture>` tags. Not required for review.
