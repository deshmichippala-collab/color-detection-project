"""Analysis: how accurate is nearest-colour naming, and how does colour space matter?

Experiments (all on the cleaned colors.csv):
  1. Dataset overview: hue distribution and saturation/value scatter.
  2. Accuracy vs. noise: add Gaussian noise to every colour's RGB, name it again
     and measure how often the original name is recovered (RGB distance vs.
     HSV-based distance). Top-1 and top-3 accuracy are reported.
  3. Hardest-to-distinguish colour pairs (smallest RGB distance).
Outputs go to outputs/ (PNG charts + CSV tables).
"""
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid")
df = pd.read_csv("colors.csv")
rgb = df[["R", "G", "B"]].to_numpy(float)
hsv = df[["H", "S", "V"]].to_numpy(float)
rng = np.random.default_rng(0)
print(f"{len(df)} colours loaded; missing values: {int(df.isna().sum().sum())}")


def to_hsv(arr_rgb):
    a = np.clip(arr_rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(a, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)


def hsv_dist(q, ref):
    """Distance in HSV with circular hue (OpenCV hue range is 0-179)."""
    dh = np.abs(q[:, None, 0] - ref[None, :, 0])
    dh = np.minimum(dh, 180 - dh) * (255 / 90)  # rescale hue to ~0-255
    ds = q[:, None, 1] - ref[None, :, 1]
    dv = q[:, None, 2] - ref[None, :, 2]
    return np.sqrt(dh ** 2 + ds ** 2 + dv ** 2)


def rgb_dist(q, ref):
    return np.sqrt(((q[:, None, :] - ref[None, :, :]) ** 2).sum(-1))


# ---- 1. dataset overview ---------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df["H"] * 2, bins=36, ax=ax[0], color="#4c72b0")
ax[0].set(title="Hue distribution of the 139 named colours", xlabel="Hue (degrees)", ylabel="Count")
ax[1].scatter(df["S"], df["V"], c=df[["R", "G", "B"]].to_numpy() / 255, s=60, edgecolor="k", linewidth=0.3)
ax[1].set(title="Saturation vs value (points show the real colour)", xlabel="Saturation", ylabel="Value")
plt.tight_layout()
plt.savefig("outputs/dataset_overview.png", dpi=150)
plt.close()

# ---- 2. accuracy vs noise --------------------------------------------------
sigmas = [0, 2, 5, 10, 15, 20, 30]
trials = 20
rows = []
for s in sigmas:
    hits = {"RGB top-1": 0, "RGB top-3": 0, "HSV top-1": 0, "HSV top-3": 0}
    n = 0
    for _ in range(trials):
        noisy = np.clip(rgb + rng.normal(0, s, rgb.shape), 0, 255)
        d_rgb = rgb_dist(noisy, rgb)
        d_hsv = hsv_dist(to_hsv(noisy), hsv)
        truth = np.arange(len(df))
        for tag, d in (("RGB", d_rgb), ("HSV", d_hsv)):
            order = np.argsort(d, axis=1)[:, :3]
            hits[f"{tag} top-1"] += int((order[:, 0] == truth).sum())
            hits[f"{tag} top-3"] += int((order == truth[:, None]).any(axis=1).sum())
        n += len(df)
    for k, v in hits.items():
        rows.append({"noise_sigma": s, "metric": k, "accuracy_pct": round(100 * v / n, 2)})
acc = pd.DataFrame(rows)
acc.to_csv("outputs/accuracy_vs_noise.csv", index=False)
print(acc.pivot(index="noise_sigma", columns="metric", values="accuracy_pct"))

plt.figure(figsize=(8, 5))
sns.lineplot(data=acc, x="noise_sigma", y="accuracy_pct", hue="metric", marker="o")
plt.title("Colour naming accuracy under pixel noise")
plt.xlabel("Gaussian noise sigma (per RGB channel)")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 102)
plt.tight_layout()
plt.savefig("outputs/accuracy_vs_noise.png", dpi=150)
plt.close()

# ---- 3. closest (most confusable) pairs ------------------------------------
d = rgb_dist(rgb, rgb)
np.fill_diagonal(d, np.inf)
iu = np.triu_indices(len(df), 1)
order = np.argsort(d[iu])[:10]
pairs = pd.DataFrame({"color_a": df["name"].to_numpy()[iu[0][order]],
                      "color_b": df["name"].to_numpy()[iu[1][order]],
                      "rgb_distance": d[iu][order].round(1)})
pairs.to_csv("outputs/closest_pairs.csv", index=False)
print("\nMost confusable colour pairs:\n", pairs)

plt.figure(figsize=(8, 4.5))
sns.barplot(data=pairs.assign(pair=pairs.color_a + " / " + pairs.color_b), y="pair", x="rgb_distance", color="#dd8452")
plt.title("10 most confusable colour pairs (smaller = harder)")
plt.xlabel("RGB distance")
plt.ylabel("")
plt.tight_layout()
plt.savefig("outputs/confusable_pairs.png", dpi=150)
plt.close()
print("\nsaved charts + tables in outputs/")