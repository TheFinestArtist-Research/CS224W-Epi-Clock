#!/usr/bin/env python3
"""Render the article's two pinned equations for pasting into Medium.

No model/data imports, result calculations, network access or GPU work are used.
Run from any directory with a Python environment providing matplotlib and Pillow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs224w-medium-cards-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import PIL
from PIL import Image


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_ARTICLE = HERE.parent / "reader_article_tutorial_ac_20261208.md"
EXPECTED_EQUATION_HASHES = (
    "5cdfa8dfa20c414b40e52b4a469622eb2f158d61564723b3382fb6eda1901add",
    "a423993669079513d8f72a3ce7a9512e630de8a4473be11b423a1935e6288bc0",
)
CARD_SPECS = (
    {
        "stem": "equation_01_node_update",
        "title": "Node initialization and residual message passing",
        "footer": r"$b$: participant    $i$: CpG    $\ell$: layer    $E$: shared edges",
        "font_sizes": (33, 26),
        "caption": (
            "Each CpG begins with its standardized methylation value projected into a learned "
            "vector, plus a CpG identity embedding. The GCN branch passes messages over the "
            "shared graph; normalization, activation and dropout precede the residual addition."
        ),
        "alt_text": (
            "Two equations. Initial node state h at participant b and CpG i equals the "
            "standardized value x times learned vector v, plus identity embedding e. "
            "The next layer equals the current state plus dropout of ReLU of layer "
            "normalization of GCNConv on the current state and shared edges E."
        ),
    },
    {
        "stem": "equation_02_readout_age",
        "title": "Site-specific readout and age conversion",
        "footer": r"$F$: age transform    $\mu_F,\,\sigma_F$: fitting-set statistics",
        "font_sizes": (31, 33),
        "caption": (
            "A learned readout for each CpG combines the final node states, while a linear "
            "skip uses the standardized measurements directly. The fitting-set mean and "
            "standard deviation restore transformed-age units before the inverse age "
            "transform converts the prediction to years."
        ),
        "alt_text": (
            "Two equations. Predicted standardized transformed age q is the sum of "
            "site-specific readout vectors dotted with final node states, plus a linear "
            "skip and its intercept. Predicted age is F inverse of mu F plus sigma F "
            "times predicted q."
        ),
    },
)


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def relative(path: Path) -> str:
    return os.path.relpath(path, REPO)


def fit_text(fig, artist, max_width_fraction: float = 0.91, minimum_size: float = 22) -> None:
    """Keep all formula glyphs within generous card margins without changing LaTeX."""
    while True:
        fig.canvas.draw()
        bounds = artist.get_window_extent(fig.canvas.get_renderer())
        if bounds.width <= max_width_fraction * fig.bbox.width:
            return
        size = artist.get_fontsize() - 0.5
        if size < minimum_size:
            raise RuntimeError("Equation is too wide at the minimum readable font size")
        artist.set_fontsize(size)


def render_card(raw_equation: str, spec: dict, output_dir: Path) -> dict:
    # Only replace the source's horizontal-space separator with a line break.
    # Both mathematical expressions, including punctuation, remain byte-identical.
    lines = raw_equation.split("\\qquad\n")
    if len(lines) != 2:
        raise ValueError("Expected exactly two expressions separated by the source's \\qquad")
    assert "\\qquad\n".join(lines) == raw_equation

    fig = plt.figure(figsize=(12, 4), dpi=300, facecolor="white")
    fig.text(0.055, 0.88, spec["title"], ha="left", va="center",
             fontsize=20, fontweight="normal", color="#17283D")
    fig.add_artist(Line2D([0.055, 0.945], [0.79, 0.79],
                          transform=fig.transFigure, color="#B8C9D5", linewidth=1))
    artists = []
    for line, y, size in zip(lines, (0.64, 0.38), spec["font_sizes"]):
        artist = fig.text(0.5, y, "$" + line + "$", ha="center", va="center",
                          fontsize=size, color="#102137")
        fit_text(fig, artist)
        artists.append(artist)
    fig.text(0.5, 0.115, spec["footer"], ha="center", va="center",
             fontsize=15, color="#435568")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.texts:
        box = artist.get_window_extent(renderer)
        assert box.x0 >= 0.025 * fig.bbox.width
        assert box.x1 <= 0.975 * fig.bbox.width
        assert box.y0 >= 0.025 * fig.bbox.height
        assert box.y1 <= 0.975 * fig.bbox.height

    png = output_dir / (spec["stem"] + ".png")
    svg = output_dir / (spec["stem"] + ".svg")
    fig.savefig(png, dpi=300, facecolor="white", metadata={"Software": "Matplotlib " + matplotlib.__version__})
    fig.savefig(svg, facecolor="white", metadata={"Date": None, "Creator": "CS224W equation-card generator"})
    sizes = [artist.get_fontsize() for artist in artists]
    plt.close(fig)
    with Image.open(png) as image:
        assert image.size == (3600, 1200)
        image.load()
        image_size = list(image.size)
    return {"png": relative(png), "png_sha256": sha256_file(png),
            "svg": relative(svg), "svg_sha256": sha256_file(svg),
            "pixels": image_size, "dpi": 300, "formula_font_sizes_pt": sizes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--article", type=Path, default=DEFAULT_ARTICLE)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    article = args.article.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_bytes = article.read_bytes()
    source = source_bytes.decode("utf-8")
    matches = list(re.finditer(r"\$\$\n(.*?)\n\$\$", source, re.DOTALL))
    if len(matches) != 2:
        raise ValueError(f"Expected the article's two display equations; found {len(matches)}")
    for match, expected in zip(matches, EXPECTED_EQUATION_HASHES):
        if sha256_bytes(match[1].encode()) != expected:
            raise ValueError("Source equation changed; review it before updating the pinned equation hash")

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
                         "svg.fonttype": "path", "svg.hashsalt": "cs224w-medium-equations-20261208"})
    cards = []
    for index, (match, spec) in enumerate(zip(matches, CARD_SPECS), start=1):
        result = render_card(match[1], spec, output_dir)
        source_line = source[:match.start()].count("\n") + 1
        caption_path = output_dir / (spec["stem"] + ".caption.md")
        latex_path = output_dir / (spec["stem"] + ".tex")
        latex_path.write_text(match[1] + "\n", encoding="utf-8")
        caption_path.write_text(
            f"# Equation card {index}: {spec['title']}\n\n"
            f"**Caption:** {spec['caption']}\n\n"
            f"**Alt text:** {spec['alt_text']}\n\n"
            f"**Source:** `{relative(article)}`, display equation {index}, "
            f"starting at line {source_line} in the pinned article.\n\n"
            "The PNG changes presentation only. Its two mathematical expressions are taken "
            "directly from that display block; the source's horizontal spacer becomes a line break.\n",
            encoding="utf-8")
        cards.append({"equation_number": index, "source_start_line": source_line,
                      "source_end_line": source[:match.end()].count("\n") + 1,
                      "raw_source_equation": match[1],
                      "raw_source_equation_sha256": sha256_bytes(match[1].encode()),
                      "source_anchor": "A clock that exchanges messages / T07",
                      "caption": relative(caption_path), "caption_sha256": sha256_file(caption_path),
                      "latex": relative(latex_path), "latex_sha256": sha256_file(latex_path), **result})
    font_records = []
    for family in ("DejaVu Sans", "STIXGeneral"):
        font = Path(font_manager.findfont(family))
        font_records.append({"family": family, "filename": font.name, "sha256": sha256_file(font)})
    provenance = {
        "purpose": "Medium presentation copies of the article's exact two display equations",
        "scientific_changes": False, "new_results_or_metrics": False, "gpu_work": False,
        "article": relative(article), "article_sha256": sha256_bytes(source_bytes),
        "generator": relative(Path(__file__).resolve()), "generator_sha256": sha256_file(Path(__file__)),
        "render_environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                               "pillow": PIL.__version__, "backend": matplotlib.get_backend(),
                               "fonts": font_records},
        "checks": {"two_source_equation_hashes_match": True,
                   "expressions_round_trip_to_exact_source": True,
                   "all_text_within_card_margins": True, "png_decode_and_dimensions": True},
        "cards": cards,
    }
    path = output_dir / "provenance.json"
    path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"provenance": relative(path), "cards": [
        {k: card[k] for k in ("png", "png_sha256", "pixels", "source_start_line")} for card in cards
    ]}, indent=2))


if __name__ == "__main__":
    main()
