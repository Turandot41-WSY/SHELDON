"""Render the editable ProcessOn diagrams in figures/ with Matplotlib.

Call tree:
main()
+-- draw -> label or patch -> save PNG
"""

import json
from html import unescape
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, Rectangle


def rgb(text):
    """Convert the three integer color channels to fractions.

    Processing flow:
    comma separated channels -> color tuple
    """
    r, g, b = text.split(",")
    return int(r) / 255, int(g) / 255, int(b) / 255


def label(ax, obj, box):
    """Draw a single centered label with its original text and size.

    Processing flow:
    native font -> available serif family -> centered label
    """
    font = obj["fontStyle"]
    family = font["fontFamily"]
    try:
        findfont(FontProperties(family=family), fallback_to_default=False)
    except ValueError:
        family = "DejaVu Serif"
    weight = "normal"
    if font["bold"]:
        weight = "bold"
    return ax.text(
        box["x"] + box["w"] / 2,
        box["y"] + box["h"] / 2,
        unescape(obj["textBlock"][0]["text"]),
        fontsize=font["size"],
        fontfamily=family,
        fontweight=weight,
        color=rgb(font["color"]),
        ha="center",
        va="center",
    )


def patch(ax, obj, box):
    """Draw a straight arrow or a rectangular node.

    Processing flow:
    native coordinates -> endpoints or boundary -> Matplotlib patch
    """
    line = obj["lineStyle"]
    style = {"linewidth": line["lineWidth"], "edgecolor": rgb(line["lineColor"])}
    if obj["name"] == "linker":
        start = obj["from"]
        end = obj["to"]
        element = FancyArrowPatch(
            (start["x"], start["y"]),
            (end["x"], end["y"]),
            arrowstyle="-|>",
            mutation_scale=26,
            shrinkA=0,
            shrinkB=0,
            facecolor=style["edgecolor"],
            **style,
        )
    elif obj["name"] == "rectangle":
        element = Rectangle(
            (box["x"], box["y"]),
            box["w"],
            box["h"],
            facecolor=rgb(obj["fillStyle"]["color"]),
            **style,
        )
    else:
        raise ValueError(f"Unsupported shape {obj['name']}")
    ax.add_patch(element)


def draw(path):
    """Regenerate one preview from its editable source.

    Processing flow:
    native page -> shapes and text -> check text width -> output at double resolution
    """
    data = json.loads(path.read_text(encoding="utf-8"))["diagram"]["elements"]
    page = data["page"]
    width, height = page["width"], page["height"]
    fig = Figure(figsize=(width / 72, height / 72), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    labels = []
    for obj in data["elements"].values():
        box = obj["props"]
        if obj["name"] == "text":
            labels.append((label(ax, obj, box), box["w"]))
        else:
            patch(ax, obj, box)
    fig.draw_without_rendering()
    for artist, available in labels:
        if artist.get_window_extent().width > available:
            raise ValueError(
                f"{path.name} | label exceeds its width | {artist.get_text()}"
            )
    fig.savefig(path.with_suffix(".png"), dpi=144)


def main():
    """Render the four local figures.

    Processing flow:
    ProcessOn source files -> PNG previews
    """
    for path in sorted(Path(__file__).with_name("figures").glob("*.pos")):
        draw(path)


if __name__ == "__main__":
    main()
