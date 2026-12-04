"""Color legends drawn as images: a title, the color bar with labelled ticks, and swatches for special colors.

A legend spec comes from a run's manifest (see README, "map_legends" and debug "image_legends"):
    {"title": str, "colorbar": Path to a 1-pixel-high PNG (left = 0), "ticks": [[position 0-1, label], ...],
     "special": [[[r, g, b], label], ...], "note": str}
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, FG = (40, 40, 40), (230, 230, 230)
PAD, BAR_H, LINE_H = 12, 18, 19


def font(size: int = 14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        return ImageFont.load_default()


def legend_image(spec: dict, width: int, height: int | None = None) -> np.ndarray:
    """Renders the legend; with height=None the image is as tall as its content."""
    fnt = font()
    special = spec.get("special", [])
    natural = PAD + LINE_H + 4 + BAR_H + 4 + LINE_H + len(special) * LINE_H + PAD
    img = Image.new("RGB", (width, height or natural), BG)
    draw = ImageDraw.Draw(img)
    y = PAD if height is None else max(PAD, (height - natural) // 2 + PAD)
    draw.text((PAD, y), spec.get("title", ""), fill=FG, font=fnt)
    y += LINE_H + 4

    x0, x1 = PAD + 4, width - PAD - 4
    path = spec.get("colorbar")
    if path is not None and Path(path).exists():
        bar = Image.open(path).convert("RGB").resize((x1 - x0, BAR_H), Image.BILINEAR)
        img.paste(bar, (x0, y))
    y += BAR_H
    for pos, label in spec.get("ticks", []):
        x = x0 + float(pos) * (x1 - x0)
        draw.line([(x, y), (x, y + 4)], fill=FG, width=1)
        w = draw.textlength(label, font=fnt)
        # Keep the end labels inside the image: anchor left at 0, right at 1, centred in between.
        tx = x0 if pos <= 0.02 else (x1 - w if pos >= 0.98 else x - w / 2)
        draw.text((tx, y + 5), label, fill=FG, font=fnt)
    y += 4 + LINE_H

    for rgb, label in special:
        draw.rectangle([x0, y + 3, x0 + 14, y + 15], fill=tuple(rgb), outline=FG)
        draw.text((x0 + 22, y + 1), label, fill=FG, font=fnt)
        y += LINE_H
    return np.asarray(img)
