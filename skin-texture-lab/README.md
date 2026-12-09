# Skin Texture Lab

Standalone research tool for visual skin-texture analysis with Difference of Gaussians (DoG). It is isolated from RetouchStudio and does not modify source photos.

## What it does

- Loads a portrait and an optional skin mask.
- Uses a supplied mask when available; otherwise offers a clearly marked rough YCrCb/HSV skin-mask estimate for exploration only.
- Computes two DoG bands: fine texture (pores) and medium texture (spots/relief).
- Reports mean squared fine-band response ("pore energy") and a robust descriptive threshold for the medium band.
- Displays the mask, both signed response maps, absolute medium-band response, and candidate regions.

## Run

Python 3.10+ recommended.

```bash
cd skin-texture-lab
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Mask input

A supplied grayscale mask is preferred: white = include skin, black = exclude. It must match the photo dimensions; the app resizes it if needed. Exclude eyes, eyebrows, lips, hair, nostrils, and background.

The automatic mask is only a starting point. It is not a face parser and must not be treated as ground truth.

## Interpretation limits

DoG responses are texture measurements, not diagnoses or confirmed acne/blemish detections. Pores, freckles, moles, hair, makeup, specular highlights, shadows, compression and sensor noise can all produce responses. The threshold is for visualization and comparison only.

This project is analysis-only: it does not heal, retouch, smooth, or write over the original image.
