"""Build and clean the named-color dataset (colors.csv).

Source: matplotlib.colors.CSS4_COLORS (the W3C CSS4 named colors, 148 entries).
Cleaning steps: validate hex format, convert to RGB ints, drop duplicate names,
drop exact-duplicate RGB aliases (e.g. grey/gray), check ranges, add HSV columns.
"""
import cv2
import numpy as np
import pandas as pd
from matplotlib.colors import CSS4_COLORS, to_rgb


def build() -> pd.DataFrame:
    rows = []
    for name, hexcode in CSS4_COLORS.items():
        r, g, b = (int(round(c * 255)) for c in to_rgb(hexcode))
        rows.append({"name": name, "hex": hexcode.lower(), "R": r, "G": g, "B": b})
    df = pd.DataFrame(rows)

    n0 = len(df)
    df = df.dropna()
    df = df.drop_duplicates(subset="name")
    # aliases such as grey/gray share the same RGB; keep the first occurrence
    df = df.drop_duplicates(subset=["R", "G", "B"], keep="first")
    df = df.astype({"R": "int64", "G": "int64", "B": "int64"})
    rgb_vals = df[["R", "G", "B"]]
    assert ((rgb_vals >= 0) & (rgb_vals <= 255)).all().all(), "RGB out of range"
    assert df["hex"].str.match(r"^#[0-9a-f]{6}$").all(), "bad hex"

    # HSV in OpenCV convention: H 0-179, S 0-255, V 0-255
    rgb = df[["R", "G", "B"]].to_numpy(dtype=np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    df["H"], df["S"], df["V"] = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    print(f"rows before cleaning: {n0}, after: {len(df)}")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = build()
    df.to_csv("colors.csv", index=False)
    print(df.head())
    print("saved colors.csv")
