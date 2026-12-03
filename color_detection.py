"""Interactive Color Detection app (OpenCV + NumPy + pandas).

Interactive mode (needs a display):
    python color_detection.py --image sample.png
  * Left-click (or drag with the button held) on the image -> shows the closest
    color name, RGB and HSV of the clicked pixel in a banner at the top.
  * Window "HSV Mask" has six sliders (H/S/V min and max); it shows only the
    pixels inside the chosen range. Press 's' to save the mask, 'q'/Esc to quit.

Headless demo (no display, creates the screenshots in outputs/):
    python color_detection.py --image sample.png --demo
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

COLORS = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "colors.csv"))
_RGB = COLORS[["R", "G", "B"]].to_numpy(dtype=np.int32)


def closest_color(r: int, g: int, b: int):
    """Return the dataset row whose RGB is nearest (Euclidean distance)."""
    d = np.sqrt(((_RGB - np.array([r, g, b], dtype=np.int32)) ** 2).sum(axis=1))
    i = int(d.argmin())
    return COLORS.iloc[i], float(d[i])


def pixel_info(img_bgr: np.ndarray, x: int, y: int) -> dict:
    """Colour information for the pixel at (x, y) - a basic pixel operation."""
    b, g, r = (int(v) for v in img_bgr[y, x])
    h, s, v = (int(c) for c in cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0])
    row, dist = closest_color(r, g, b)
    return {"x": x, "y": y, "R": r, "G": g, "B": b, "H": h, "S": s, "V": v,
            "name": row["name"], "distance": round(dist, 1)}


def hsv_mask(img_bgr, lo, hi):
    """Binary mask of pixels inside [lo, hi] in HSV space."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))


def draw_banner(img_bgr, info):
    """Return a copy of the image with an info banner drawn on top."""
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), (info["B"], info["G"], info["R"]), -1)
    # choose a readable text colour from perceived luminance
    lum = 0.299 * info["R"] + 0.587 * info["G"] + 0.114 * info["B"]
    txt = (0, 0, 0) if lum > 140 else (255, 255, 255)
    label = f'{info["name"]}  RGB({info["R"]},{info["G"]},{info["B"]})  HSV({info["H"]},{info["S"]},{info["V"]})'
    cv2.putText(out, label, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt, 2, cv2.LINE_AA)
    cv2.drawMarker(out, (info["x"], info["y"]), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
    return out


def run_interactive(img):
    state = {"info": None}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                state["info"] = pixel_info(img, x, y)

    cv2.namedWindow("Color Detection")
    cv2.setMouseCallback("Color Detection", on_mouse)
    cv2.namedWindow("HSV Mask")
    cv2.imshow("HSV Mask", img)  # show something first so the window really exists
    cv2.waitKey(1)
    for name, init, mx in [("H min", 0, 179), ("H max", 179, 179), ("S min", 0, 255),
                           ("S max", 255, 255), ("V min", 0, 255), ("V max", 255, 255)]:
        cv2.createTrackbar(name, "HSV Mask", init, mx, lambda _: None)

    while True:
        view = draw_banner(img, state["info"]) if state["info"] else img
        cv2.imshow("Color Detection", view)
        g = lambda n: cv2.getTrackbarPos(n, "HSV Mask")
        try:
            mask = hsv_mask(img, (g("H min"), g("S min"), g("V min")),
                            (g("H max"), g("S max"), g("V max")))
        except cv2.error:
            break  # a window was closed with the X button
        cv2.imshow("HSV Mask", cv2.bitwise_and(img, img, mask=mask))
        k = cv2.waitKey(30) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord("s"):
            os.makedirs("outputs", exist_ok=True)
            cv2.imwrite("outputs/mask_saved.png", cv2.bitwise_and(img, img, mask=mask))
            print("saved outputs/mask_saved.png")
    cv2.destroyAllWindows()


def run_demo(img):
    """Headless: simulate clicks + slider ranges and save the results."""
    os.makedirs("outputs", exist_ok=True)
    h, w = img.shape[:2]
    clicks = [(w // 6, h // 4), (w // 2, h // 4), (5 * w // 6, h // 4),
              (w // 6, 3 * h // 4), (w // 2, 3 * h // 4), (5 * w // 6, 3 * h // 4)]
    records = []
    for i, (x, y) in enumerate(clicks):
        info = pixel_info(img, x, y)
        records.append(info)
        cv2.imwrite(f"outputs/click_{i + 1}.png", draw_banner(img, info))
        print(f'click {i + 1}: {info["name"]:>14} RGB=({info["R"]},{info["G"]},{info["B"]}) '
              f'HSV=({info["H"]},{info["S"]},{info["V"]}) dist={info["distance"]}')
    pd.DataFrame(records).to_csv("outputs/click_results.csv", index=False)

    # red wraps around the hue circle (H ~0-10 and ~170-179), so it needs two ranges
    ranges = {"red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
              "green": [((40, 80, 50), (85, 255, 255))],
              "blue": [((100, 120, 50), (130, 255, 255))],
              "yellow": [((20, 100, 100), (35, 255, 255))]}
    tiles = []
    for name, parts in ranges.items():
        m = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in parts:
            m = cv2.bitwise_or(m, hsv_mask(img, lo, hi))
        res = cv2.bitwise_and(img, img, mask=m)
        cv2.putText(res, f"{name}: {100 * np.count_nonzero(m) / m.size:.1f}% px", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(res)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite("outputs/hsv_masks.png", grid)
    print("saved outputs/click_*.png, outputs/hsv_masks.png, outputs/click_results.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="sample.png")
    ap.add_argument("--demo", action="store_true", help="headless run that saves outputs")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"could not read image: {a.image}")
    run_demo(img) if a.demo else run_interactive(img)


if __name__ == "__main__":
    main()