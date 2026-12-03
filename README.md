# Color Detection Project

An interactive OpenCV app that identifies the colour of any pixel in an image (name, RGB, HSV),
lets you isolate colours with HSV sliders, and an analysis of how reliable nearest-colour naming is.

**Skills shown:** colour spaces (RGB/HSV), pixel operations, mouse callbacks, UI sliders (trackbars).

## Dataset
- **Source:** the 148 W3C CSS4 named colours, shipped with matplotlib (`matplotlib.colors.CSS4_COLORS`).
  No external download was needed.
- **Cleaning (`build_dataset.py`):** validated hex codes, converted to integer RGB (0-255), removed
  duplicate names and duplicate RGB aliases (e.g. `gray`/`grey`, `aqua`/`cyan`) -> **139 unique colours**,
  no missing values, added HSV columns (OpenCV convention H 0-179, S/V 0-255).
- Output: `colors.csv`.

## Files
| File | Purpose |
|---|---|
| `build_dataset.py` | builds and cleans `colors.csv` |
| `color_detection.py` | the app: click to detect, HSV sliders, headless `--demo` |
| `make_sample.py` | generates `sample.png` (six colour patches + hue strip, with noise) |
| `analysis.py` | accuracy-vs-noise experiment, confusable pairs, charts |
| `outputs/` | screenshots, charts and CSV tables |

## How to run
```bash
pip install opencv-python numpy pandas matplotlib seaborn
python build_dataset.py
python make_sample.py
python color_detection.py --image sample.png          # interactive (needs a display)
python color_detection.py --image sample.png --demo   # headless, writes outputs/
python analysis.py
```
Interactive controls: left-click / drag on the image to read a colour; use the six sliders in the
"HSV Mask" window to filter by hue/saturation/value; `s` saves the mask, `q` or Esc quits.
You can pass any photo with `--image your_photo.jpg`.

## Method
1. **Pixel read:** `img[y, x]` gives BGR; converted to RGB and to HSV with `cv2.cvtColor`.
2. **Naming:** nearest neighbour in RGB (Euclidean distance) over the 139 named colours.
3. **Mouse callback:** `cv2.setMouseCallback` updates the banner on click/drag.
4. **Sliders:** `cv2.createTrackbar` sets lower/upper HSV bounds; `cv2.inRange` builds the mask and
   `cv2.bitwise_and` shows only matching pixels.
5. **Evaluation:** every colour is perturbed with Gaussian noise (sigma 0-30, 20 trials each) and
   re-named with (a) RGB distance and (b) HSV distance with circular hue; top-1 and top-3 accuracy reported.

## Results (see `outputs/`)
- `click_1..6.png` - detector on six patches. All six were named correctly:
  crimson, gold, forestgreen, dodgerblue, darkviolet, darkorange (distance 5-13 from the dataset colour).
- `hsv_masks.png` - red / green / blue / yellow masks from slider ranges.
- `dataset_overview.png`, `accuracy_vs_noise.png`, `confusable_pairs.png`, plus CSV tables.

| Noise sigma | RGB top-1 | HSV top-1 | RGB top-3 |
|---|---|---|---|
| 0 | 100% | 100% | 100% |
| 5 | 87.5% | 80.0% | 97.3% |
| 10 | 75.2% | 66.7% | 90.5% |
| 20 | 48.2% | 42.5% | 76.1% |
| 30 | 31.7% | 27.9% | 58.9% |

## Insights
- **Exact naming is fragile, nearby naming is robust.** With realistic camera noise (sigma ~10) the exact
  name is right 75% of the time, but the true name is in the top 3 about 90% of the time - many CSS
  names are near-duplicates.
- **RGB distance beat my HSV distance at every noise level.** HSV separates hue well but is unstable for
  dark or desaturated pixels (hue is ill-defined near grey/black), so noise there causes large jumps.
  HSV is still the better space for *filtering* a colour range with sliders, RGB for *naming*.
- **Red wraps around the hue circle.** In OpenCV's 0-179 scale red sits at both ~0-10 and ~170-179.
  A single range captured 0.6% of the sample image; combining two ranges captured 16.2%.
- **Hardest colour pairs** are almost-identical whites and greens (chartreuse/lawngreen, floralwhite/ivory,
  snow/white, RGB distance 4-7); no method could reliably separate them.
- **Limitations:** the dataset is the 139 CSS names, not a full colour naming survey; the sample image is
  synthetic; interactive mode was not exercised here because the build environment has no display
  (the same functions were run through the headless `--demo`).
