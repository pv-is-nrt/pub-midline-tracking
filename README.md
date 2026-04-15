# Midline Tracking Demo (Publication Companion)

Minimal, self-contained demo notebook showing the midline detection pipeline on a single multi-frame TIFF and its Cellpose mask stack.

## Contents
- `pipeline-demo.ipynb` — run end-to-end on the demo movie
- `utils.py` — helper library used by the notebook
- `demo_movie.tif` — example multi-frame TIFF
- `demo_movie_mask.npz` — Cellpose mask stack for the demo movie

## Setup
```bash
cd pub-midline-tracking
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
jupyter notebook pipeline-demo.ipynb
```
