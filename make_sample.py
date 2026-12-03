"""Create sample.png: six colour patches with a little noise, plus a gradient strip."""
import cv2
import numpy as np

rng = np.random.default_rng(42)
h, w = 400, 600
img = np.zeros((h, w, 3), np.uint8)
# RGB colours of the six patches
patches = [(220, 20, 60), (255, 215, 0), (34, 139, 34),
           (30, 144, 255), (148, 0, 211), (255, 140, 0)]
pw, ph = w // 3, (h - 40) // 2
for i, (r, g, b) in enumerate(patches):
    x, y = (i % 3) * pw, 40 + (i // 3) * ph
    img[y:y + ph, x:x + pw] = (b, g, r)
# hue gradient strip at the top (rows 0-40)
hsv = np.zeros((40, w, 3), np.uint8)
hsv[..., 0] = np.linspace(0, 179, w, dtype=np.uint8)
hsv[..., 1] = hsv[..., 2] = 255
img[:40] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
noise = rng.normal(0, 6, img.shape)
img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
cv2.imwrite("sample.png", img)
print("saved sample.png", img.shape)
