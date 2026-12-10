"""Controlled image degradations for Experiment D (image robustness).

``degrade(img, kind, severity, rng)``: BGR uint8 image -> degraded copy. ``severity`` 1 = mild, 2 = strong. The
settings imitate everyday capture problems; they are not calibrated against a real-world distribution.
"""
from __future__ import annotations

import cv2
import numpy as np

KINDS = {
    "rotation": "image rotated by 4 / 10 degrees",
    "perspective": "camera tilt: one edge shortened by 6 / 14 %",
    "blur": "Gaussian blur, sigma 1.5 / 3.5 px (at ~8 px per mm)",
    "shadow": "linear shadow darkening one side to 55 / 25 % brightness",
    "wrinkles": "paper folds: sinusoidal warp of amplitude 4 / 10 px",
    "noise": "Gaussian pixel noise, sigma 12 / 30 grey levels",
    "lighting": "dim exposure: gamma 1.8 / 3.0 and lower contrast",
}


def degrade(img: np.ndarray, kind: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    s = severity - 1
    if kind == "rotation":
        ang = [4, 10][s] * rng.choice([-1, 1])
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
    if kind == "perspective":
        d = [0.06, 0.14][s] * w / 2
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[d, 0], [w - d, 0], [w, h], [0, h]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(255, 255, 255))
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), [1.5, 3.5][s])
    if kind == "shadow":
        lo = [0.55, 0.25][s]
        ramp = np.linspace(lo, 1.0, w)[None, :, None] if rng.random() < 0.5 else np.linspace(1.0, lo, w)[None, :, None]
        return np.clip(img * ramp, 0, 255).astype(np.uint8)
    if kind == "wrinkles":
        a, period = [4, 10][s], rng.uniform(0.15, 0.3) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_y = yy + a * np.sin(2 * np.pi * xx / period).astype(np.float32)
        map_x = xx + a * np.sin(2 * np.pi * yy / period).astype(np.float32)
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    if kind == "noise":
        return np.clip(img + rng.normal(0, [12, 30][s], img.shape), 0, 255).astype(np.uint8)
    if kind == "lighting":
        g = [1.8, 3.0][s]
        out = 255 * (img / 255.0) ** g
        return np.clip(out * [0.85, 0.7][s] + 10, 0, 255).astype(np.uint8)
    raise ValueError(kind)
