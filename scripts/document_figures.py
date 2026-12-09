"""Generate reproducible explanatory diagrams for the report, guide, and slides."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


TEAL = "#006C64"
DARK = "#17293D"
MUTED = "#475A70"
CARD = "#E8F3F2"
CARD_ALT = "#EDF2F6"
ZONE_FILL = "#F1DFC4"
ZONE_EDGE = "#B96B27"


def _box(ax, x, y, w, h, title, subtitle, *, face=CARD, edge=TEAL, title_size=10.2, sub_size=7.6):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=face, edgecolor=edge, linewidth=1.4,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=DARK, family="DejaVu Sans")
    ax.text(x + w / 2, y + h * 0.31, subtitle, ha="center", va="center",
            fontsize=sub_size, color=TEAL, family="DejaVu Sans")


def _arrow(ax, x0, y0, x1, y1):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=12,
        linewidth=1.5, color=TEAL,
    )
    ax.add_patch(arr)


def draw_pipeline_flow(out_dir: Path):
    fig, ax = plt.subplots(figsize=(7.95, 2.23), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("Kamera / dosya", "OpenCV decode"),
        ("YOLO26n", "Letterbox → inference"),
        ("Kutu ve skor", "Sınıfa özel confidence"),
        ("Zone kararı", "Bottom-center → polygon"),
    ]
    w, h, y = 0.215, 0.46, 0.40
    xs = [0.02, 0.268, 0.516, 0.764]
    for i, (x, (title, sub)) in enumerate(zip(xs, steps)):
        _box(ax, x, y, w, h, title, sub, face=CARD if i % 2 == 0 else CARD_ALT)
        if i < len(xs) - 1:
            _arrow(ax, x + w + 0.004, y + h / 2, xs[i + 1] - 0.004, y + h / 2)

    ax.text(0.5, 0.14, "Kare çıktısı  •  Kutular, sayımlar, inference FPS ve SAFE / WARNING",
            ha="center", va="center", fontsize=9.2, color=DARK, family="DejaVu Sans")
    fig.savefig(out_dir / "pipeline_flow.png", dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def draw_split_flow(out_dir: Path):
    fig, ax = plt.subplots(figsize=(7.53, 2.31), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("Train · 294", "SGD ve augmentation"),
        ("Validation · 83", "Checkpoint ve eşik seçimi"),
        ("Test · 42", "Sabit model ve eşik ile ölçüm"),
    ]
    w, h, y = 0.275, 0.46, 0.42
    xs = [0.03, 0.362, 0.694]
    for i, (x, (title, sub)) in enumerate(zip(xs, steps)):
        _box(ax, x, y, w, h, title, sub, face=CARD if i != 1 else CARD_ALT)
        if i < 2:
            _arrow(ax, x + w + 0.006, y + h / 2, xs[i + 1] - 0.006, y + h / 2)

    ax.text(0.5, 0.15, "Test sonuçları model ve eşik seçimine geri beslenmez.",
            ha="center", va="center", fontsize=9.3, color=DARK, family="DejaVu Sans")
    fig.savefig(out_dir / "split_flow.png", dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def draw_architecture_flow(out_dir: Path, arch_path: Path):
    arch = json.loads(arch_path.read_text(encoding="utf-8"))["transfer"]
    size = arch["input"][2]
    total_anchors = arch["training_output"]["one2one"]["boxes"][2]

    fig, ax = plt.subplots(figsize=(7.95, 3.84), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.16, 0.92, f"[B, 3, {size}, {size}]", ha="center", va="center",
            fontsize=9.6, color=DARK, family="DejaVu Sans")

    _box(ax, 0.03, 0.66, 0.27, 0.20, "Backbone • 0–10", "Conv · C3k2 · SPPF · C2PSA", face=CARD)
    _box(ax, 0.36, 0.66, 0.27, 0.20, "Neck • 11–22", "Upsample · Concat · C3k2", face=CARD_ALT)
    _box(ax, 0.69, 0.66, 0.27, 0.20, "Detect • 23", f"{total_anchors:,}".replace(",", ".") + " grid noktası", face=CARD)
    _arrow(ax, 0.305, 0.76, 0.355, 0.76)
    _arrow(ax, 0.635, 0.76, 0.685, 0.76)

    scales = [
        ("P3  ·  64 × 52 × 52  ·  blok 16", 0.50),
        ("P4  ·  128 × 26 × 26  ·  blok 19", 0.35),
        ("P5  ·  256 × 13 × 13  ·  blok 22", 0.20),
    ]
    hub = (0.58, 0.35)
    for label, yy in scales:
        ax.text(0.43, yy, label, ha="right", va="center", fontsize=8.8, color=DARK, family="DejaVu Sans")
        ax.plot([0.445, hub[0]], [yy, hub[1]], color=TEAL, lw=1.4)
    ax.scatter([hub[0]], [hub[1]], color=TEAL, s=22, zorder=4)

    _box(ax, 0.69, 0.42, 0.27, 0.16, "One-to-many", "Eğitimde ortak özellikler", face=CARD, title_size=9.8, sub_size=8.1)
    _box(ax, 0.69, 0.20, 0.27, 0.16, "One-to-one", "Detach → head → top-k", face=CARD_ALT, title_size=9.8, sub_size=8.1)
    _arrow(ax, hub[0], hub[1], 0.685, 0.50)
    _arrow(ax, hub[0], hub[1], 0.685, 0.28)

    ax.text(0.50, 0.06, f"Dal başına [B, 4, {total_anchors}] kutu mesafesi + [B, 2, {total_anchors}] class logit",
            ha="center", va="center", fontsize=8.9, color=DARK, family="DejaVu Sans")
    fig.savefig(out_dir / "architecture_flow.png", dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def draw_zone_geometry(out_dir: Path):
    fig, ax = plt.subplots(figsize=(5.76, 3.68), dpi=200)
    poly_pts = np.array([[85, 232], [158, 113], [322, 113], [398, 232]], dtype=float)
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor=ZONE_FILL, edgecolor=ZONE_EDGE, lw=1.3))
    ax.text(358, 214, "Zone", color=ZONE_EDGE, fontsize=9.5, ha="center", va="center", family="DejaVu Sans")

    # Outside person box
    b1 = (50, 35, 50, 110)  # x, y, w, h -> bottom-center (75, 145)
    ax.add_patch(Rectangle((b1[0], b1[1]), b1[2], b1[3], fill=False, edgecolor=TEAL, lw=1.8))
    ax.scatter([75], [145], color=TEAL, s=30, zorder=5)
    ax.annotate("Dışarıda", xy=(75, 147), xytext=(75, 173),
                ha="center", va="center", fontsize=8.8, color=DARK, family="DejaVu Sans",
                arrowprops=dict(arrowstyle="->", color=DARK, lw=1.0))

    # Inside person box
    b2 = (190, 48, 55, 128)  # bottom-center (217.5, 176)
    ax.add_patch(Rectangle((b2[0], b2[1]), b2[2], b2[3], fill=False, edgecolor=TEAL, lw=1.8))
    ax.scatter([217.5], [176], color=TEAL, s=30, zorder=5)
    ax.annotate("İçeride", xy=(217.5, 178), xytext=(217.5, 203),
                ha="center", va="center", fontsize=8.8, color=DARK, family="DejaVu Sans",
                arrowprops=dict(arrowstyle="->", color=DARK, lw=1.0))

    ax.set_xlim(0, 440)
    ax.set_ylim(260, 0)
    ax.set_xlabel("x • piksel", fontsize=9.2, color=DARK, family="DejaVu Sans")
    ax.set_ylabel("y • piksel", fontsize=9.2, color=DARK, family="DejaVu Sans")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(DARK)
    ax.spines["bottom"].set_color(DARK)
    ax.tick_params(colors=DARK, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "zone_geometry.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--arch", type=Path, default=Path("results/architecture.json"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw_pipeline_flow(args.out)
    draw_split_flow(args.out)
    draw_architecture_flow(args.out, args.arch)
    draw_zone_geometry(args.out)
    print(f"Generated figures in {args.out}")


if __name__ == "__main__":
    main()
