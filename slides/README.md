# Slides — Group 1

The current presentation deck for **Will it Rain Tomorrow?**

Open `index.html` in a browser, or serve the folder:

```bash
cd slides
python3 -m http.server 8000
# http://localhost:8000
```

The deck is 36 slides: title, contents, 26 main slides, conclusion, references,
Q&A, and five appendix slides (including a visible formula sheet). It is designed for 16:9 (1280 × 720) and scales
to the browser window.

Every figure from the notebook is included. Tall figures (the 49-station
panels) are split into two side-by-side panels so all stations are visible;
click any figure to open it full size and scroll around it.

## Controls

| Key | Action |
|---|---|
| `→` / `Space` / `PageDown` | Next slide |
| `←` / `PageUp` | Previous slide |
| `Home` / `End` | First / last slide |
| `N` | Toggle speaker notes |
| `F` | Fullscreen |
| `Esc` | Close notes |

The contents slide links to each part. Formulas are hidden by default; click
**Show formula** on the slides that have one. Click any figure to enlarge it;
close with the × button or `Esc`.

## Files

```
index.html              # deck (CSS + JS inline)
assets/*.svg            # figures generated from the notebook
assets/metrics.json     # numbers used on the slides
make_assets.py          # regenerates the figures from the cached Kaggle data
```

## Regenerate the figures

From the project root, using the project environment:

```bash
.venv/bin/python slides/make_assets.py
```

This reads the cached Kaggle `weatherAUS.csv`, reproduces the notebook split,
recomputes the threshold curve, and rewrites all full, split and summary
figures in `assets/` plus `assets/metrics.json`.

## Deploy

`.github/workflows/pages.yml` publishes this folder to GitHub Pages on every
push to `main` that touches `slides/`.

Expected URL: <https://jerlongg.github.io/rain-in-australia-analysis/>

In the repository settings, set **Pages → Build and deployment → Source** to
**GitHub Actions** once.

The old `presentation/` folder is kept for history; it is not published.

## Notes

- MathJax is loaded from a pinned CDN (`mathjax@3.2.2`). If the venue has no
  internet, vendor MathJax locally and update the script tag.
- The notebook is the source of truth. If the model changes, regenerate the
  assets and update the numbers on slides 18–28.
- The deck uses the local re-run numbers: test ROC-AUC 0.8913, PR-AUC 0.7598,
  threshold 0.562. The Colab comparison is on appendix slide 32.
