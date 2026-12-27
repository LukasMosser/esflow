"""Produce a portable scientific figure from the archived, pointwise quantiles."""

import argparse
import gzip
import json
import math
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

from egg_runs import END, HISTORY, ROOT

INK = "#142c3d"
MUTED = "#486071"
PRIOR = "#bd6329"
POST = "#007d78"


def add(parent, tag, **attrs):
    return SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def figure(curves):
    svg = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1120 1020",
        width="1120",
        height="1020",
        role="img",
        attrib={"font-family": "Arial, sans-serif"},
    )
    add(svg, "title").text = "Egg field oil and producer water cuts over 3,600 days"
    add(svg, "desc").text = (
        "The dashed divider marks the end of history. Curves show the standard "
        "model, prior and posterior medians, and pointwise central 80% bands."
    )
    add(svg, "rect", width=1120, height=1020, fill="#ffffff")

    def text(x, y, s, size=15, color=MUTED, align="start", weight=400):
        add(
            svg, "text", x=x, y=y, fill=color, text_anchor=align, font_size=size, font_weight=weight
        ).text = str(s)

    def line(x1, y1, x2, y2, color, width=1, dash="none"):
        add(
            svg,
            "line",
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stroke=color,
            stroke_width=width,
            stroke_dasharray=dash,
        )

    text(40, 45, "Egg waterflood", 29, INK, weight=700)
    text(
        40, 75, "100 realizations   /   ES-MDA through day 360   /   108 monthly forecast dates", 17
    )
    for x, color, dash, label in [
        (40, INK, "none", "Reference"),
        (220, PRIOR, "7 4", "Prior median"),
        (430, POST, "none", "Posterior median"),
    ]:
        if color != INK:
            add(svg, "rect", x=x, y=96, width=42, height=18, fill=color, opacity=".16")
        line(x, 105, x + 42, 105, color, 2.5, dash)
        text(x + 51, 110, label, 16, INK)
    text(1080, 110, "Bands show the 10th–90th percentiles", 15, align="end")

    def panel(series, left, top, width, height, title, scale, ticks, large=False):
        def x(d):
            return left + d * width / END

        def y(v):
            return top + height - v * scale * height / ticks[-1]

        text(left, top - 23, title, 18, INK, weight=700)
        for t in ticks:
            line(left, y(t / scale), left + width, y(t / scale), "#d9e2e6")
            text(left - 12, y(t / scale) + 5, f"{t:,}", 14, align="end")
        for t in range(0, END + 1, 600 if large else 900):
            text(x(t), top + height + 22, f"{t:,}", 14, align="middle")
        line(x(HISTORY), top - 5, x(HISTORY), top + height, MUTED, 1.3, "4 4")
        if large:
            text(left + width, top - 23, "Dashed vertical line marks day 360", 15, align="end")

        def points(k, key):
            return [f"{x(r['day']):.2f},{y(r[k][key] if key else r[k]):.2f}" for r in series]

        for name, color in (("prior", PRIOR), ("posterior", POST)):
            shape = points(name, "q10") + points(name, "q90")[::-1]
            add(svg, "polygon", points=" ".join(shape), fill=color, fill_opacity=".17")
        for name, color, dash in (
            ("prior", PRIOR, "7 4"),
            ("posterior", POST, "none"),
            ("truth", INK, "none"),
        ):
            curve = points(name, "median" if name != "truth" else None)
            add(
                svg,
                "polyline",
                points=" ".join(curve),
                stroke=color,
                stroke_width=2.3,
                fill="none",
                stroke_linejoin="round",
                stroke_dasharray=dash,
            )

    oil = curves["field"]["oil"]
    maximum = max(max(p["truth"], p["prior"]["q90"], p["posterior"]["q90"]) for p in oil)
    panel(
        oil,
        88,
        183,
        974,
        233,
        "Field oil production  ·  STB/day",
        1,
        list(range(0, math.ceil(maximum / 1000) * 1000 + 1, 1000)),
        True,
    )
    for i in range(4):
        well = f"PROD{i + 1}"
        panel(
            curves[well]["water_cut"],
            88 + 527 * (i % 2),
            503 + 241 * (i // 2),
            446,
            164,
            f"{well}  ·  Water cut (%)",
            100,
            [0, 25, 50, 75, 100],
        )
    text(560, 980, "Simulation day", 16, INK, align="middle")
    return tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/egg-life/curves.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(figure(json.loads(gzip.decompress(args.input.read_bytes()))))
