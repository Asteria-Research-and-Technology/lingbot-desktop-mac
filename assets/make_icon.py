# Copyright 2026 Don Allen III
# Licensed under the Apache License, Version 2.0. See the LICENSE file.
"""Generate AppIcon.png (1024) for Lingbot Studio: a point-cloud cube on a deep
indigo gradient with a macOS-style rounded-rect silhouette."""

import math
import random

from PIL import Image, ImageDraw, ImageFilter

S = 1024
random.seed(7)

# Gradient background.
bg = Image.new("RGB", (S, S))
top, bot = (24, 26, 48), (44, 52, 110)
for y in range(S):
    t = y / (S - 1)
    bg.paste(tuple(int(a + (b - a) * t) for a, b in zip(top, bot)), (0, y, S, y + 1))

# Soft radial glow behind the cube.
glow = Image.new("L", (S, S), 0)
gd = ImageDraw.Draw(glow)
gd.ellipse((212, 212, 812, 812), fill=70)
glow = glow.filter(ImageFilter.GaussianBlur(120))
bg = Image.composite(Image.new("RGB", (S, S), (90, 140, 255)), bg, glow.point(lambda v: v // 2))

draw = ImageDraw.Draw(bg, "RGBA")

# Cube vertex layout (from the app's empty-state glyph), scaled about center.
def pt(x, y, k=0.60):
    c = S / 2
    return (c + (x * S / 72 - c) * k, c + (y * S / 72 - c) * k)

V = {
    "t": pt(36, 10), "ur": pt(62, 24), "ul": pt(10, 24), "m": pt(36, 38),
    "lr": pt(62, 48), "ll": pt(10, 48), "b": pt(36, 62),
}
EDGES = [("t", "ur"), ("t", "ul"), ("ur", "lr"), ("ul", "ll"), ("lr", "b"),
         ("ll", "b"), ("ul", "m"), ("ur", "m"), ("m", "b")]

# Faint edges.
for a, b in EDGES:
    draw.line([V[a], V[b]], fill=(255, 255, 255, 42), width=7)

# Point-cloud dots scattered along each edge.
for a, b in EDGES:
    (x1, y1), (x2, y2) = V[a], V[b]
    n = 26
    for i in range(n):
        t = i / (n - 1)
        x = x1 + (x2 - x1) * t + random.uniform(-9, 9)
        y = y1 + (y2 - y1) * t + random.uniform(-9, 9)
        r = random.uniform(3.0, 7.5)
        blue = random.random() < 0.55
        col = (120, 176, 255, random.randint(120, 220)) if blue else (245, 247, 255, random.randint(110, 200))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=col)

# Bright vertices.
for key in V:
    x, y = V[key]
    for r, alpha in ((16, 60), (10, 140), (6, 255)):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(140, 190, 255, alpha))

# Rounded-rect mask (macOS squircle approximation).
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, S, S), radius=int(S * 0.225), fill=255)
out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
out.paste(bg, (0, 0), mask)
out.save("assets/AppIcon.png")
print("wrote assets/AppIcon.png")
