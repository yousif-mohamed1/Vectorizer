"""Draws the test images, so tests do not depend on anyone's real files."""
from pathlib import Path
import cv2
import numpy as np

here = Path(__file__).parent

logo = np.full((300 * 4, 400 * 4, 3), 255, np.uint8)
cv2.circle(logo, (600, 600), 440, (160, 70, 20), -1, cv2.LINE_AA)
cv2.circle(logo, (600, 600), 240, (255, 255, 255), -1, cv2.LINE_AA)
cv2.fillPoly(logo, [np.array([[600, 260], [900, 860], [300, 860]])], (40, 40, 220), cv2.LINE_AA)
cv2.rectangle(logo, (1120, 300), (1400, 900), (30, 180, 250), -1)
cv2.line(logo, (1080, 1000), (1440, 1000), (0, 0, 0), 16, cv2.LINE_AA)
cv2.imwrite(str(here / "logo.png"), cv2.resize(logo, (400, 300), interpolation=cv2.INTER_AREA))

rng = np.random.default_rng(1)
paper = np.tile(np.linspace(250, 170, 700), (500, 1))[..., None].repeat(3, 2).astype(np.uint8).copy()
t = np.linspace(0, 4 * np.pi, 400)
wave = np.stack([60 + t * 45, 130 + 60 * np.sin(t)], 1).astype(np.int32)
cv2.polylines(paper, [wave], False, (50, 40, 40), 5, cv2.LINE_AA)
cv2.circle(paper, (180, 350), 90, (50, 40, 40), 5, cv2.LINE_AA)
cv2.line(paper, (350, 260), (350, 450), (50, 40, 40), 5, cv2.LINE_AA)
cv2.line(paper, (260 + 20, 350), (450, 350), (50, 40, 40), 5, cv2.LINE_AA)
cv2.rectangle(paper, (520, 270), (650, 440), (50, 40, 40), 5, cv2.LINE_AA)
noisy = np.clip(paper + rng.normal(0, 6, paper.shape), 0, 255).astype(np.uint8)
cv2.imwrite(str(here / "sketch.png"), noisy)

emblem = np.full((1200, 1200, 3), 255, np.uint8)
half = np.array([[600, 120], [700, 330], [930, 300], [860, 520], [1010, 700], [800, 740], [760, 980], [600, 880]])
cv2.fillPoly(emblem, [np.vstack([half, [[1200 - x, y] for x, y in half[::-1]]])], (60, 60, 200), cv2.LINE_AA)
for x in (470, 730):
    cv2.ellipse(emblem, (x, 520), (60, 90), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
cv2.ellipse(emblem, (600, 700), (110, 60), 0, 0, 180, (30, 30, 30), -1, cv2.LINE_AA)
emblem = cv2.resize(emblem, (300, 300), interpolation=cv2.INTER_AREA)
noisy = np.clip(emblem + rng.normal(0, 5, emblem.shape), 0, 255).astype(np.uint8)
cv2.imwrite(str(here / "emblem.png"), noisy)
