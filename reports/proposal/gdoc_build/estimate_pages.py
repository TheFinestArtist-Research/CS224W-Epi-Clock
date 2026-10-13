"""Rough page estimate for the proposal in NeurIPS geometry (5.5 x 9 in text area, Times 10 pt).

Wraps every paragraph with real Times New Roman metrics (PIL) and adds up heights. Two line
heights: 11 pt (LaTeX NeurIPS) and 11.5 pt (Google Docs single spacing for Times). Body pages only
(references excluded), as the course counts them.
"""

import importlib
import os
import sys

from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pylib"))
sys.path.insert(0, HERE)
import build_docx as B  # noqa: E402

content = importlib.import_module("content")
FONTS = {(False, False): "times.ttf", (True, False): "timesbd.ttf", (False, True): "timesi.ttf",
         (True, True): "timesbi.ttf"}
WIDTH = 5.5 * 72


def font(size, bold, italic):
    return ImageFont.truetype(os.path.join("C:/Windows/Fonts", FONTS[(bool(bold), bool(italic))]), int(size * 20))


def lines_of(text, size, width=WIDTH):
    """Greedy word wrap using mixed-style runs; returns the number of lines."""
    runs = B.parse(B.resolve_cites(text))
    words = []
    for t, st in runs:
        f = font(size * (0.7 if st["script"] else 1), st["bold"], st["italic"])
        for k, piece in enumerate(t.split(" ")):
            w = f.getlength(piece) / 20
            space = font(size, False, False).getlength(" ") / 20
            words.append((w, k > 0 or not words))
    n, cur = 1, 0.0
    for w, new_word in words:
        add = w + (font(size, False, False).getlength(" ") / 20 if new_word and cur > 0 else 0)
        if cur + add > width and cur > 0:
            n += 1
            cur = w
        else:
            cur += add
    return n


def estimate(lh_ratio):
    B.order.clear()
    h = 0.0
    parts = []
    for block in content.BLOCKS:
        k = block[0]
        if k == "title":
            n = lines_of(block[1], 17)
            dh = n * 17 * 1.15 + 24 + 14
        elif k == "authors":
            dh = 3 * 11 + 12
        elif k == "h":
            dh = 8 + 12 * 1.2 + 4
        elif k == "p":
            n = lines_of(block[1], 10)
            dh = n * 10 * lh_ratio + 5.5
        elif k == "eq":
            dh = 10 * lh_ratio + 4
        elif k == "figure":
            n = lines_of(block[2], 9)
            dh = 2.2 * 72 + 4 + n * 9 * lh_ratio + 8
        elif k == "table":
            _, cap, header, rows, notes = block
            dh = lines_of(cap, 9) * 9 * lh_ratio + 3 + (len(rows) + 1) * 8 * 1.4 + lines_of(notes, 8) * 8 * lh_ratio + 11
        elif k == "refs":
            break
        h += dh
        parts.append((k, round(dh)))
    return h, parts


for name, ratio in (("LaTeX-like (11pt lines)", 1.1), ("Google Docs (11.5pt lines)", 1.15)):
    h, parts = estimate(ratio)
    print(f"{name}: {h:.0f} pt = {h / 648:.2f} pages of 9 in")
print(parts)
