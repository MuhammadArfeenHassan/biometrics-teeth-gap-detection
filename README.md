# Teeth Gap Detection

Biometrics course assignment (Purdue University Indianapolis, Spring 2026).

Dental features can be used for identification, and the first step is finding where teeth separate. This script takes a photo of a set of teeth and finds both the gap between the upper and lower jaw and the gaps between individual teeth, using intensity projections (gaps are darker than enamel).

How it works:
1. Boost contrast with CLAHE, then smooth (bilateral + Gaussian).
2. Find the jaw gap: split the image into vertical strips, find the darkest row in each strip near a running estimate, and fit a quadratic curve through those points.
3. Find gaps between teeth: average intensity in a band just above and just below that curve for every column, smooth it, and pick local minima.
4. Refine each gap's x position and draw a line from the jaw curve out to the image border.

## What's in here

| File | What it is |
|---|---|
| `main.py` | The full detection pipeline |
| `teeth_sample.png` | Input image |
| `teeth_gaps_overlay.png` | Result with the jaw curve and tooth gap lines drawn on |

## Results

| Input | Detected gaps |
|---|---|
| ![](teeth_sample.png) | ![](teeth_gaps_overlay.png) |

## Running it

```bash
pip install numpy opencv-python
python main.py
```

Run it from this folder; it reads `teeth_sample.png` and writes `teeth_gaps_overlay.png`.
