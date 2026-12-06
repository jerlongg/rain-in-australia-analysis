# Presentation deck — Will it Rain Tomorrow?

A self-contained HTML deck for the INS 605 final project. No build step and no
external JavaScript dependencies: open `index.html` in any modern browser.

## Present

```bash
cd presentation
python3 -m http.server 8000
# open http://localhost:8000
```

Opening `index.html` directly also works, but a local server is more reliable
for the SVG assets.

| Key | Action |
|---|---|
| `→` / `Space` / `PageDown` | Next slide |
| `←` / `PageUp` | Previous slide |
| `Home` / `End` | First / last slide |
| `N` | Toggle speaker notes |
| `F` | Fullscreen |
| `Esc` | Close notes |

The deck is 19 slides: 10 main slides, a Q&A slide, and 8 appendix slides.
To jump directly to a slide, use the URL hash, e.g. `index.html#8`.

The ten content slides are paced for about **9:20**, leaving a 40-second
buffer. Speaker notes for every slide are built in; press `N` to show them.

## Export to PDF

In Chrome: **Print → Save as PDF**, margins **None**, background graphics
**on**, landscape. The print stylesheet puts one slide per page at 16:9.

## Files

```
index.html              # the deck (CSS + JS inline)
assets/*.svg            # figures generated from the analysis
assets/metrics.json     # exact numbers used in the slides
make_assets.py          # regenerates the assets from the cached Kaggle data
deck.pdf                # 19-page 16:9 fallback export
```

The figures and metrics come from the same cleaning, split and modeling code as
`notebook/data_analysis_2.ipynb`. The deck uses the **local re-run** numbers
(test ROC-AUC 0.8913, PR-AUC 0.7598, threshold 0.562); the Colab/local
comparison is on appendix slide 17.

## Regenerate the figures

From the `presentation/` folder, using the project environment:

```bash
../.venv/bin/python make_assets.py
```

This reads the cached Kaggle `weatherAUS.csv` (or downloads it), reproduces the
split and final models, and rewrites `assets/*.svg` and `assets/metrics.json`.
The deck itself has no build step.

## Notes

- The notebook is the source of truth; if you change the model, regenerate the
  figures and update `metrics.json` and the numbers on slides 7–9.
- The per-station table is on appendix slide 16; the full 49-row table is in
  `assets/metrics.json`.
- The title slide is the only dark slide; all content slides use the same
  64 px grid and type scale.
