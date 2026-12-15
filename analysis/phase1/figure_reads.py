"""Read corpus values from vector figures: Yolandani et al. 2024 Fig. 2 and Spellman et al. 2009
Figs. 1-3.

Both figures are vector drawings, so values come from path coordinates, not pixels. Each axis is
calibrated by a least-squares line through its tick marks (Spellman, labels read as text) or its
gridlines (Yolandani, labels drawn as glyph outlines and checked to sit on each line). The output
lists every value in data units with the calibration residual, which bounds the reading error
together with the rounding of the drawing.

Yolandani Fig. 2: bar tops are filled rectangles; the one-sided error bar ends at the centre of
its 0.68 pt cap. Spellman: markers are diamonds (Alcalase 2.4L, open; Prolyve + GE, filled),
squares (Prolyve 1000), triangles (Corolase 7089, open; subtilisin, filled); each value is the
marker's box centre and each error bar is two segments that meet at it.

    uv run --with pymupdf python analysis/phase1/figure_reads.py [papers directory]

The papers directory defaults to data/restricted/papers.
"""

import contextlib
import sys
from pathlib import Path

import numpy as np
import pymupdf

from bitterload import paths

PAPERS = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RESTRICTED / "papers"


def fit(positions: list[float], values: list[float]) -> tuple[np.poly1d, float]:
    """Linear page-to-data map and its largest residual in data units."""
    to_data = np.poly1d(np.polyfit(positions, values, 1))
    residual = max(abs(to_data(p) - v) for p, v in zip(positions, values, strict=True))
    return to_data, residual


def numeric_words(page: pymupdf.Page) -> list[tuple[float, float, float, float, float]]:
    """(x0, y0, x1, y1, value) of every word that is a plain number."""
    found = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        with contextlib.suppress(ValueError):
            found.append((x0, y0, x1, y1, float(text)))
    return found


# Yolandani et al. 2024 Fig. 2 -------------------------------------------------------------

YOLANDANI_SERIES = {  # bar fill (RGB, 3 decimals) -> enzyme, from the legend
    (0.773, 0.58, 0.306): "Bromelain",
    (0.463, 0.024, 0.604): "Papain",
    (0.0, 0.753, 0.0): "Flavorzyme",
    (0.0, 0.0, 1.0): "Protamex",
    (0.627, 0.0, 0.0): "Alcalase",
}
DH_LEVELS = (3, 6, 9, 12, 15)


def yolandani() -> None:
    page = pymupdf.open(PAPERS / "yolandani2024-foodchem.pdf")[3]
    drawings = page.get_drawings()

    # Dotted gridlines span the plot; each is a row of dots whose centre is the gridline.
    grid = sorted(
        (
            (d["rect"].y0 + d["rect"].y1) / 2
            for d in drawings
            if d["rect"].width > 300 and d["rect"].height < 1 and len(d["items"]) > 100
        ),
        reverse=True,
    )
    # The x axis is a 2.04 pt band; bars start at its centre line.
    axis = next(
        d["rect"]
        for d in drawings
        if d["rect"].width > 300 and d["items"][0][0] == "re" and d["fill"] == (0.0, 0.0, 0.0)
    )
    baseline = axis.y0 + 2.04 / 2
    # Tick labels are glyph outlines, not text: check that one label row sits on each line.
    glyph_centres = sorted(
        (
            (d["rect"].y0 + d["rect"].y1) / 2
            for d in drawings
            if d.get("fill") == (0.0, 0.0, 0.0)
            and axis.x0 - 12 < d["rect"].x1 < axis.x0
            and 6 < d["rect"].height < 7
        ),
        reverse=True,
    )
    glyph_rows = [y for i, y in enumerate(glyph_centres) if i == 0 or glyph_centres[i - 1] - y > 1]
    positions = [baseline, *grid]
    values = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]  # printed labels, bottom to top
    assert len(glyph_rows) == len(positions), glyph_rows
    assert all(abs(g - p) < 0.6 for g, p in zip(glyph_rows, positions, strict=True))
    to_data, residual = fit(positions, values)
    scale = abs(to_data(0) - to_data(1))  # data units per point
    print(f"Yolandani Fig. 2: ticks {values}; max residual {residual:.4f}")
    print(f"one point is {scale:.4f} units\n")

    bars = {}
    for d in drawings:
        fill = tuple(round(c, 3) for c in (d.get("fill") or ()))
        r = d["rect"]
        if fill in YOLANDANI_SERIES and r.y1 > baseline - 1 and r.height > 5:
            bars.setdefault(YOLANDANI_SERIES[fill], []).append(r)
    # Error bars are closed outlines of a stem and a cap; the cap is 0.68 pt thick.
    caps = [
        d["rect"]
        for d in drawings
        if d.get("fill") == (0.0, 0.0, 0.0) and len(d["items"]) == 10 and d["rect"].width < 6
    ]
    print(f"{'enzyme':12s} {'DH':>3s} {'bitterness':>10s} {'error':>6s}")
    for enzyme in YOLANDANI_SERIES.values():
        for dh, bar in zip(DH_LEVELS, sorted(bars[enzyme], key=lambda r: r.x0), strict=True):
            centre = (bar.x0 + bar.x1) / 2
            cap = next(c for c in caps if abs((c.x0 + c.x1) / 2 - centre) < 0.5)
            assert abs(cap.y1 - bar.y0) < 0.01, "stem does not start at the bar top"
            top = to_data(bar.y0)
            error = to_data(cap.y0 + 0.34) - top
            print(f"{enzyme:12s} {dh:3d} {top:10.3f} {error:6.3f}")
    print()


# Spellman et al. 2009 Figs. 1-3 ------------------------------------------------------------

SPELLMAN_SERIES = {
    ("diamond", "open"): "Alcalase 2.4L",
    ("square", "open"): "Prolyve 1000",
    ("triangle", "open"): "Corolase 7089",
    ("triangle", "filled"): "subtilisin",
    ("diamond", "filled"): "Prolyve 1000 + GE",
}
SPELLMAN_PANELS = {  # (page index, panel) in reading order
    (3, "Fig. 1a"): (55, 425, 300, 546),
    (3, "Fig. 1b"): (55, 560, 300, 692),
    (3, "Fig. 2a"): (325, 403, 565, 527),
    (3, "Fig. 2b"): (325, 550, 565, 675),
    (4, "Fig. 3a"): (315, 398, 550, 530),
    (4, "Fig. 3b"): (315, 545, 550, 672),
}


def shape(drawing: dict) -> str | None:
    kinds = "".join(item[0] for item in drawing["items"])
    return {"llll": "diamond", "re": "square", "lll": "triangle"}.get(kinds)


def spellman_panel(page: pymupdf.Page, name: str, box: tuple) -> None:
    region = pymupdf.Rect(*box)
    drawings = [
        d
        for d in page.get_drawings()
        if d["rect"].x1 >= region.x0
        and d["rect"].x0 <= region.x1
        and d["rect"].y1 >= region.y0
        and d["rect"].y0 <= region.y1
    ]  # Rect.intersects is false for zero-width lines
    lines = [
        (item[1], item[2])
        for d in drawings
        if d["type"] == "s"
        for item in d["items"]
        if item[0] == "l"
    ]
    vertical = [(a, b) for a, b in lines if abs(a.x - b.x) < 0.01 and abs(a.y - b.y) > 60]
    axis_x = min(a.x for a, _ in vertical)
    axis_top, axis_bottom = (
        min(min(a.y, b.y) for a, b in vertical),
        max(max(a.y, b.y) for a, b in vertical),
    )
    y_ticks = sorted(
        {
            round(a.y, 3)
            for a, b in lines
            if abs(a.y - b.y) < 0.01
            and abs(max(a.x, b.x) - axis_x) < 0.05
            and 1.5 < abs(a.x - b.x) < 2.5
        }
    )
    x_ticks = sorted(
        {
            round(a.x, 3)
            for a, b in lines
            if abs(a.x - b.x) < 0.01
            and abs(min(a.y, b.y) - axis_bottom) < 0.05
            and 1.5 < abs(a.y - b.y) < 2.5
        }
    )
    words = [w for w in numeric_words(page) if region.contains(pymupdf.Point(w[0], w[1]))]

    def calibrate(ticks: list[float], label_pos, distance) -> tuple[np.poly1d, float, list]:
        pairs = []
        for t in ticks:
            near = [w for w in words if label_pos(w) and distance(w, t) < 4]
            if near:
                pairs.append((t, min(near, key=lambda w: distance(w, t))[4]))
        to_data, residual = fit([p for p, _ in pairs], [v for _, v in pairs])
        return to_data, residual, pairs

    y_map, y_res, y_pairs = calibrate(
        y_ticks,
        lambda w: w[2] < axis_x and w[2] > axis_x - 15,
        lambda w, t: abs((w[1] + w[3]) / 2 - t),
    )
    x_map, x_res, x_pairs = calibrate(
        x_ticks,
        lambda w: w[1] > axis_bottom and w[1] < axis_bottom + 15,
        lambda w, t: abs((w[0] + w[2]) / 2 - t),
    )
    print(
        f"{name}: y ticks {[v for _, v in y_pairs]} residual {y_res:.4f}; "
        f"x ticks {[v for _, v in x_pairs]} residual {x_res:.4f}; "
        f"one point is {abs(y_map(1) - y_map(0)):.4f} y units"
    )

    markers = {}
    for d in drawings:
        kind = shape(d)
        r = d["rect"]
        if d["type"] not in ("f", "fs") or kind is None or not 4.5 < r.width < 5.5:
            continue
        if not (axis_top - 3 < (r.y0 + r.y1) / 2 < axis_bottom + 3):
            continue
        fill = "filled" if d["fill"][0] < 0.5 else "open"
        centre = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        markers[(kind, fill, round(centre[0], 1), round(centre[1], 1))] = centre
    # Error-bar stems: vertical segments that meet at a marker centre, one above and one below.
    # A stem of another marker can end near this centre too, so the most symmetric pair wins.
    # Markers of two series drawn at one centre make their stems unattributable.
    stems = [
        (min(a.y, b.y), max(a.y, b.y), a.x)
        for a, b in lines
        if abs(a.x - b.x) < 0.01 and 0.02 < abs(a.y - b.y) < 60 and max(a.y, b.y) < axis_bottom
    ]

    rows = []
    for key, (cx, cy) in markers.items():
        t = x_map(cx)
        if t < 0.5:
            continue  # the 0 h point, plotted at DH 0 and bitterness 0
        shared = [
            SPELLMAN_SERIES[other[:2]]
            for other, (ox, oy) in markers.items()
            if other[:2] != key[:2] and abs(ox - cx) < 0.2 and abs(oy - cy) < 0.2
        ]
        here = [(top, bottom) for top, bottom, x in stems if abs(x - cx) < 0.2]
        ups = [y_map(top) - y_map(cy) for top, bottom in here if abs(bottom - cy) < 0.06]
        downs = [y_map(cy) - y_map(bottom) for top, bottom in here if abs(top - cy) < 0.06]
        pairs = sorted((abs(u - d), u, d) for u in ups for d in downs)
        if shared:
            listed = "; ".join(
                f"{label} " + (", ".join(f"{v:.2f}" for v in values) or "-")
                for label, values in (("up", ups), ("down", downs))
            )
            shown = f"shares its centre with {', '.join(shared)}; stems {listed}"
        elif pairs:
            _, up, down = pairs[0]
            shown = f"{(up + down) / 2:.2f} ({up:.2f} / {down:.2f})"
        else:
            shown = "none drawn"
        rows.append((SPELLMAN_SERIES[key[:2]], t, y_map(cy), shown))
    print(f"  {'series':18s} {'h':>5s} {'value':>7s}  error bar: mean of halves (up / down)")
    for series, t, value, shown in sorted(rows):
        print(f"  {series:18s} {t:5.2f} {value:7.2f}  {shown}")
    print()


def spellman() -> None:
    document = pymupdf.open(PAPERS / "spellman2009-foodchem.pdf")
    for (index, name), box in SPELLMAN_PANELS.items():
        spellman_panel(document[index], name, box)


if __name__ == "__main__":
    yolandani()
    spellman()
