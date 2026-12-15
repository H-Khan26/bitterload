"""Build the curated Butre 2014 tables from the thesis PDF and print the consistency checks.

Source: Butre, Introducing enzyme selectivity as a quantitative parameter to describe the
effects of substrate concentration on protein hydrolysis (PhD thesis, Wageningen, 2014),
https://edepot.wur.nl/311399. Glu/Asp-specific Bacillus licheniformis protease (BLP) on whey
protein isolate; peptide concentrations of beta-lactoglobulin in uM.

Every table value is read from the PDF text layer and placed in its cell by position:
  Annex 3 (PDF pp. 184-185) is a landscape table set as rotated text: a value's x picks its
    peptide row and its top edge (the right end of the rotated, right-aligned number) its column.
  Annex 4 (PDF pp. 186-187) is upright: a value's y picks its row and its right edge its column.
  Annex 1-2 (PDF pp. 181-183) give each peptide's sequence and theoretical mass, rotated; a word
    belongs to the label whose column window contains its x.
Column clusters are counted against the expected number, so a shifted cell stops the build.

    uv run --with pymupdf python analysis/phase3/extract_butre.py [pdf] [output directory]

The PDF defaults to data/restricted/papers/wur_311399.pdf (git-ignored), the output to
data/curated/butre2014/.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf

from bitterload import chem, paths, substrate

PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RESTRICTED / "papers" / "wur_311399.pdf"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else paths.CURATED / "butre2014"

PRINTED_OFFSET = 8  # printed page number = PDF page - 8
PROTEIN = "beta-lactoglobulin"
ACCESSION = "P02754"
SIGNAL = 16  # mature residue n is precursor residue n + 16
VARIANT_A = {64: ("G", "D"), 118: ("A", "V")}  # canonical P02754 is variant B
C0_NOMINAL_UM = 37.0  # dotted line of ch4 Fig. 6A and ch5 Fig. 3A/B, read from the figures

# Printed cells that other parts of the thesis contradict; the printed value is kept.
SOURCE_CONFLICTS = {
    ("wpi1_ph7_dh4.5", "[1-162]"): (
        "thesis conflict: ch6 Table 1 gives intact beta-lg 275 mg/L (15.0 uM) and its uM total "
        "fits 15.2 uM; Annex 4 prints 18.7"
    ),
    ("wpi1_ph8_dh4.5", "[1-45]"): (
        "thesis conflict: ch4 Fig. 7A plots about 7 uM and the ch6 Table 1 uM and mg/L totals "
        "imply 7.0 uM; Annex 4 prints 12.8"
    ),
    ("wpi1_ph8_dh6", "[1-45]"): (
        "thesis conflict: ch4 Fig. 7A plots about 3.3 uM and the ch6 Table 1 uM and mg/L totals "
        "imply 2.7-3.4 uM; Annex 4 prints 7.32"
    ),
}

NUMBER = re.compile(r"^\d+(\.\d+)?$")
LABEL = re.compile(r"^\[(\d+)-(\d+)\]([AB]?)(\*?)$")
SEQUENCE = re.compile(r"^(\(([A-Z])\)-)?([A-Z]+)(\*?)$")

LICENCE = (
    "Thesis, copyright retained: transcribed for analysis in this private repository, "
    "not for redistribution."
)
THESIS = "Butre 2014 PhD thesis, Wageningen University, https://edepot.wur.nl/311399"


def page_ref(pdf_page: int) -> str:
    return f"PDF p. {pdf_page} (printed {pdf_page - PRINTED_OFFSET})"


def words(doc: pymupdf.Document, pdf_page: int) -> list[tuple[float, float, float, float, str]]:
    return [(w[0], w[1], w[2], w[3], w[4]) for w in doc[pdf_page - 1].get_text("words")]


def text_rows(doc: pymupdf.Document, pdf_page: int, tol: float = 2.5) -> list[list]:
    """Upright words grouped into lines by top edge: [[(x0, x1, text), ...], ...]."""
    ordered = sorted(words(doc, pdf_page), key=lambda w: (w[1], w[0]))
    lines: list[list] = []
    anchor = -1e9
    for x0, y0, x1, _, text in ordered:
        if y0 - anchor > tol:
            lines.append([])
            anchor = y0
        lines[-1].append((x0, x1, text))
    return [sorted(line) for line in lines]


def clusters(values: list[float], tol: float) -> list[float]:
    """Centres of 1-D clusters whose members lie within tol of their neighbour."""
    ordered = sorted(values)
    groups: list[list[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def nearest(centres: list[float], v: float, tol: float) -> int:
    index = min(range(len(centres)), key=lambda i: abs(centres[i] - v))
    if abs(centres[index] - v) > tol:
        raise ValueError(f"value at {v:.1f} is {abs(centres[index] - v):.1f} from any column")
    return index


# ---- protein -------------------------------------------------------------------------------


def proteins() -> tuple[dict[str, str], int]:
    entry = substrate.fetch_entry(ACCESSION)
    precursor = entry["sequence"]["value"]
    version = int(entry["entryAudit"]["sequenceVersion"])
    chain = next(f for f in entry["features"] if f["type"] == "Chain")
    start, end = chain["location"]["start"]["value"], chain["location"]["end"]["value"]
    if (start, end) != (SIGNAL + 1, SIGNAL + 162):
        raise ValueError(f"{ACCESSION}: mature chain is {start}-{end}, expected 17-178")
    mature_b = precursor[start - 1 : end]
    mature_a = list(mature_b)
    for position, (canonical, variant) in VARIANT_A.items():
        if mature_b[position - 1] != canonical:
            raise ValueError(f"{ACCESSION}: residue {position} is not {canonical}")
        mature_a[position - 1] = variant
    return {"B": mature_b, "A": "".join(mature_a)}, version


# ---- Annex 3: rotated table, 0.1-10 % WPI ------------------------------------------------------

ANNEX3_SERIES = ["wpi0.1_ph8", "wpi0.5_ph8", "wpi1_ph8", "wpi5_ph8", "wpi10_ph8"]
ANNEX3_DH = [1.5, 3.0, 4.5, 6.0, 7.0]


def annex3_page(doc: pymupdf.Document, pdf_page: int) -> dict:
    """{"labels": row labels, "cells": {(label, sample_id): printed value}} for one page."""
    all_words = words(doc, pdf_page)
    labels = [(x0, text) for x0, y0, _, _, text in all_words if LABEL.match(text) and y0 > 640]
    label_x = [x for x, _ in labels]
    values = [
        (x0, y0, text)
        for x0, y0, _, _, text in all_words
        if NUMBER.match(text) and x0 >= 165 and y0 < 640
    ]
    columns = clusters([y0 for _, y0, _ in values], 3.0)
    if len(columns) != 25:
        raise ValueError(f"Annex 3 p. {pdf_page}: {len(columns)} value columns, expected 25")
    # Landscape left to right is portrait bottom to top: 0.1 % DH 1.5 has the largest y.
    columns.sort(reverse=True)
    samples = [f"{s}_dh{dh:g}" for s in ANNEX3_SERIES for dh in ANNEX3_DH]
    cells: dict[tuple[str, str], str] = {}
    for x0, y0, text in values:
        label = labels[nearest(label_x, x0, 2.5)][1]
        sample = samples[nearest(columns, y0, 2.0)]
        if (label, sample) in cells:
            raise ValueError(f"Annex 3 p. {pdf_page}: two values for {label} {sample}")
        cells[(label, sample)] = text
    return {"labels": [t for _, t in sorted(labels)], "cells": cells}


# ---- Annex 4: upright table, 1 % WPI at pH 7, 8, 9 ---------------------------------------------

ANNEX4_COLUMNS = (
    [("wpi1_ph7", dh) for dh in (1.5, 3.0, 4.5, 6.0)]
    + [("wpi1_ph8", dh) for dh in ANNEX3_DH]
    + [("wpi1_ph9", dh) for dh in ANNEX3_DH]
)


def annex4_page(doc: pymupdf.Document, pdf_page: int) -> tuple[list[str], dict]:
    all_words = words(doc, pdf_page)
    labels = [(y0, text) for x0, y0, _, _, text in all_words if LABEL.match(text) and x0 < 130]
    label_y = [y for y, _ in labels]
    values = [
        (x1, y0, text)
        for x0, y0, x1, _, text in all_words
        if NUMBER.match(text) and x0 > 150 and min(label_y) - 3 < y0 < max(label_y) + 3
    ]
    columns = clusters([x1 for x1, _, _ in values], 3.0)
    if len(columns) != len(ANNEX4_COLUMNS):
        raise ValueError(f"Annex 4 p. {pdf_page}: {len(columns)} columns, expected 14")
    cells = {}
    for x1, y0, text in values:
        label = labels[nearest(label_y, y0, 3.0)][1]
        series, dh = ANNEX4_COLUMNS[nearest(columns, x1, 2.5)]
        key = (label, f"{series}_dh{dh:g}")
        if key in cells:
            raise ValueError(f"Annex 4 p. {pdf_page}: two values for {key}")
        cells[key] = text
    return [t for _, t in sorted(labels)], cells


# ---- Annex 1-2: sequences and theoretical masses -----------------------------------------------


PEPTIDE_LISTS = {181: "Annex 1", 182: "Annex 1", 183: "Annex 2", 72: "ch4 Table 1"}


def peptide_lists(doc: pymupdf.Document) -> dict[str, dict]:
    """{label: {sequence, before, mass, where, asterisk}} from the rotated peptide lists.

    Annex 1 (pp. 181-182) and 2 (p. 183) come first; ch4 Table 1 (p. 72) fills labels they lack.
    """
    found: dict[str, dict] = {}
    for pdf_page, name in PEPTIDE_LISTS.items():
        all_words = words(doc, pdf_page)
        theo_y = next(y0 for _, y0, _, _, t in all_words if t == "theoretical")
        labels = sorted((x0, t) for x0, y0, _, _, t in all_words if LABEL.match(t) and y0 > 600)
        label_top = min(y0 for _, y0, _, _, t in all_words if LABEL.match(t) and y0 > 600)
        bounds = [x - 4 for x, _ in labels] + [600.0]
        for i, (_, label) in enumerate(labels):
            lo, hi = bounds[i], bounds[i + 1]
            inside = [(x0, y0, t) for x0, y0, _, _, t in all_words if lo <= x0 < hi]
            masses = [
                float(t)
                for _, y0, t in inside
                if abs(y0 - theo_y) <= 6 and re.match(r"^\d+\.\d+$", t)
            ]
            parts = [
                (x0, t)
                for x0, y0, t in inside
                if theo_y + 25 < y0 < label_top - 2 and SEQUENCE.match(t) and len(t) > 2
            ]
            sequence, before, asterisk = "", "", False
            for _, part in sorted(parts):
                match = SEQUENCE.match(part)
                assert match is not None
                before = before or (match.group(2) or "")
                sequence += match.group(3)
                asterisk = asterisk or bool(match.group(4))
            match = LABEL.match(label)
            assert match is not None
            key = f"[{match.group(1)}-{match.group(2)}]{match.group(3)}"
            if key in found:
                continue
            found[key] = {
                "sequence": sequence,
                "before": before,
                "mass": masses[0] if len(masses) == 1 else None,
                "where": f"{name} {page_ref(pdf_page)}",
                "asterisk": asterisk or bool(match.group(4)),
            }
    return found


def a_specific_table(doc: pymupdf.Document) -> dict[str, dict]:
    """Sequences of a-specific peptides cut from their printed parent in ch5 Table 1 (p. 94)."""
    found: dict[str, dict] = {}
    for row in text_rows(doc, 94):
        texts = [(x0, t) for x0, _, t in row]
        if not texts or not LABEL.match(texts[0][1]) or texts[0][0] > 125:
            continue
        parent = LABEL.match(texts[0][1])
        assert parent is not None
        pieces = [t for x, t in texts if 190 <= x < 320 and t != "\u2013"]  # en dash separator
        printed = "".join(pieces)
        cuts = {int(parent.group(1)) - 1}
        for piece in pieces:
            cuts.add(max(cuts) + len(piece))
        for x, t in texts:
            child = LABEL.match(t)
            if x < 320 or child is None:
                continue
            start, end = int(child.group(1)), int(child.group(2))
            offset = int(parent.group(1))
            aligned = start - 1 in cuts and end in cuts
            found.setdefault(
                f"[{start}-{end}]",
                {
                    "sequence": printed[start - offset : end - offset + 1] if aligned else "?",
                    "before": "",
                    "mass": None,
                    "where": f"ch5 Table 1 {page_ref(94)} (cut from printed parent {texts[0][1]})",
                    "asterisk": True,
                },
            )
    return found


# ---- small tables ------------------------------------------------------------------------------

CH5_GROUPS = {
    "Glu with high selectivity": [45, 55, 62, 134],
    "Glu with intermediate selectivity": [74, 89, 108, 127, 158],
    "Glu with low selectivity": [51, 65, 114, 157],
    "Glu with very low selectivity": [112, 131],
    "Asp residues": [11, 28, 33, 85, 96, 129, 137],
    "non-hydrolyzed Glu": [44],
    "non-hydrolyzed Asp": [53, 64, 98, 130],
}
CH6_GROUPS = {
    "increase": [45],
    "up and stable": [134, 158],
    "up and down": [55, 62, 96],
    "down and stable": [74, 127, 131, 157, 129, 44],
    "down and up (Glu)": [89, 108, 51, 65, 114],
    "down and up (Asp)": [11, 28, 33, 85, 137],
}


def site_rows(doc: pymupdf.Document, pdf_page: int, site_x: tuple[float, float]) -> dict:
    """{site: [printed values]} for a table whose site numbers sit in the x range given."""
    table = {}
    for line in text_rows(doc, pdf_page):
        row = [(x0, text) for x0, _, text in line]
        sites = [t for x, t in row if site_x[0] <= x <= site_x[1] and re.match(r"^(A-)?\d+$", t)]
        if not sites:
            continue
        values = [t for x, t in row if x > site_x[1] and (NUMBER.match(t) or t == "n.d.")]
        table[int(sites[0].replace("A-", ""))] = values
    return table


def ch6_table1(doc: pymupdf.Document) -> list[dict]:
    """Rows of ch6 Table 1 (PDF p. 110): per pH and DH, mass and molar totals."""
    names = {
        ("Concentration", "intact"): "intact_beta_lg_mg_per_l",
        ("Concentration", "specific"): "specific_peptides_mg_per_l",
        ("Concentration", "a-specific"): "a_specific_peptides_mg_per_l",
        ("Total", "concentration"): "",
        ("Calculated", "DH"): "dh_calculated_beta_lg_percent",
        ("Annotated", "UV"): "annotated_uv_area_au_min",
        ("Annotated", "β-lactoglobulin"): "annotated_beta_lg_uv_area_au_min",
    }
    out = []
    ph, dh_centres = 0, []
    for row in text_rows(doc, 110):
        texts = [t for _, _, t in row]
        if texts[:1] == ["pH"] and len(texts) > 1 and texts[1] in "789":
            ph = int(texts[1])
            continue
        if ph and texts and texts[0] == "0" and all(NUMBER.match(t) for t in texts):
            dh_centres = [((a + b) / 2, float(t)) for a, b, t in row]
            continue
        if not ph or not dh_centres or tuple(texts[:2]) not in names:
            continue
        quantity = names[(texts[0], texts[1])]
        if texts[0] == "Total":
            quantity = "total_umol_per_l" if texts[2] == "(μmol/L)" else "total_mg_per_l"
        numbers = [(a, b, t) for a, b, t in row if NUMBER.match(t) and a > 260]
        centres = [c for c, _ in dh_centres]
        for a, b, t in numbers:
            dh = dh_centres[nearest(centres, (a + b) / 2, 8.0)][1]
            out.append({"ph": ph, "dh": dh, "quantity": quantity, "value": float(t)})
    return out


# ---- assembly ----------------------------------------------------------------------------------


def a_specific(start: int, end: int, sequence: str) -> bool:
    before = sequence[start - 2] if start > 1 else ""
    return (start > 1 and before not in "ED") or (end < 162 and sequence[end - 1] not in "ED")


def peptide_record(label: str, mature: dict[str, str], listed: dict[str, dict]) -> dict:
    match = LABEL.match(label)
    assert match is not None
    start, end, variant = int(match.group(1)), int(match.group(2)), match.group(3)
    sequence = mature[variant or "B"][start - 1 : end]
    flags = []
    if (start, end) == (1, 162):
        flags.append("intact protein (A and B together)")
    spans = [p for p in VARIANT_A if start <= p <= end]
    if spans and not variant and (start, end) != (1, 162):
        flags.append(f"spans variant site {'/'.join(map(str, spans))}; variant not stated: B used")
    if a_specific(start, end, mature[variant or "B"]):
        flags.append("a-specific")
    entry = listed.get(f"[{start}-{end}]{variant}") or listed.get(f"[{start}-{end}]")
    if (start, end) == (1, 162):
        check = "intact protein: whole mature sequence"
    elif entry is None:
        check = "no printed sequence or mass in Annex 1-2, ch4 Table 1 or ch5 Table 1"
    else:
        where = entry["where"]
        notes = []
        if entry["sequence"] == sequence:
            notes.append("printed sequence matches")
        else:
            notes.append(f"MISMATCH printed sequence {entry['sequence']}")
        if entry["before"]:
            preceding = mature[variant or "B"][start - 2]
            if entry["before"] != preceding:
                notes.append(f"MISMATCH printed preceding residue {entry['before']} vs {preceding}")
        if entry["mass"] is None:
            notes.append("no mass printed")
        else:
            computed = chem.peptide_mass(sequence)
            ppm = (computed - entry["mass"]) / entry["mass"] * 1e6
            verdict = "matches" if abs(ppm) <= 20 else "MISMATCH"
            notes.append(f"theoretical mass {entry['mass']} {verdict} ({ppm:+.0f} ppm)")
        if entry["asterisk"] != ("a-specific" in flags):
            notes.append("thesis a-specific mark differs from the computed one")
        check = f"{where}: " + "; ".join(notes)
    return {
        "protein": PROTEIN,
        "accession": ACCESSION,
        "variant": variant or None,
        "start": start,
        "end": end,
        "label": label,
        "sequence": sequence,
        "flags": "; ".join(flags) or None,
        "sequence_check": check,
    }


def cell_status(text: str | None, label: str) -> tuple[float | None, str, str | None]:
    if text is None:
        return None, "not_reported", None
    value = float(text)
    if value == 0:
        return value, "quantified", "printed as 0"
    if value > C0_NOMINAL_UM and label != "[1-162]":
        return value, "quantified", f"above nominal C0 of {C0_NOMINAL_UM:g} uM; printed as is"
    return value, "quantified", None


def main() -> None:
    doc = pymupdf.open(PDF)
    mature, version = proteins()
    listed = peptide_lists(doc)
    listed |= {k: v for k, v in a_specific_table(doc).items() if k not in listed}

    p184, p185 = annex3_page(doc, 184), annex3_page(doc, 185)
    identical = p184 == p185
    annex3 = p185
    labels4_a, cells4_a = annex4_page(doc, 186)
    labels4_b, cells4_b = annex4_page(doc, 187)
    labels4 = labels4_a + labels4_b
    cells4 = {**cells4_a, **cells4_b}
    page4 = {label: 186 for label in labels4_a} | {label: 187 for label in labels4_b}

    # The 1 % column of Annex 3 is the pH 8 series of Annex 4.
    overlap = [
        (label, sample)
        for label in annex3["labels"]
        for sample in [f"wpi1_ph8_dh{dh:g}" for dh in ANNEX3_DH]
        if annex3["cells"].get((label, sample)) != cells4.get((label, sample))
    ]

    records = {
        label: peptide_record(label, mature, listed)
        for label in set(labels4) | set(annex3["labels"])
    }
    rows = []
    for series in ANNEX3_SERIES:
        if series == "wpi1_ph8":
            continue
        for dh in ANNEX3_DH:
            sample = f"{series}_dh{dh:g}"
            for label in annex3["labels"]:
                value, status, note = cell_status(annex3["cells"].get((label, sample)), label)
                record = dict(records[label])
                record["flags"] = "; ".join(f for f in (record["flags"], note) if f) or None
                rows.append(
                    {
                        "sample_id": sample,
                        **record,
                        "concentration_um": value,
                        "status": status,
                        "source": f"Annex 3 {page_ref(184)} and {page_ref(185)} (same body)",
                    }
                )
    for series, dh in ANNEX4_COLUMNS:
        sample = f"{series}_dh{dh:g}"
        for label in labels4:
            value, status, note = cell_status(cells4.get((label, sample)), label)
            record = dict(records[label])
            conflict = SOURCE_CONFLICTS.get((sample, label))
            record["flags"] = "; ".join(f for f in (record["flags"], note, conflict) if f) or None
            source = f"Annex 4 {page_ref(page4[label])}"
            if series == "wpi1_ph8" and label in annex3["labels"]:
                source += f"; same value in Annex 3 1 % WPI {page_ref(184)}"
            rows.append(
                {
                    "sample_id": sample,
                    **record,
                    "concentration_um": value,
                    "status": status,
                    "source": source,
                }
            )
    peptides = pd.DataFrame(rows)

    # ---- conditions
    concentrations = {
        "wpi0.1_ph8": 1.0,
        "wpi0.5_ph8": 5.0,
        "wpi1_ph8": 10.0,
        "wpi5_ph8": 50.0,
        "wpi10_ph8": 100.0,
    }
    naoh = {
        "wpi0.1_ph8": 0.02,
        "wpi0.5_ph8": 0.1,
        "wpi1_ph8": 0.2,
        "wpi5_ph8": 1.0,
        "wpi10_ph8": 2.0,
    }
    alpha = {7: "3", 8: "1.20", 9: "1.02"}
    condition_rows = []
    samples = [(s, dh) for s in ANNEX3_SERIES for dh in ANNEX3_DH] + [
        (s, dh) for s, dh in ANNEX4_COLUMNS if s != "wpi1_ph8"
    ]
    for series, dh in samples:
        ph = int(series.split("_ph")[1])
        grams = concentrations.get(series, 10.0)
        if series.endswith("ph8") and series != "wpi1_ph8":
            pages = f"ch5 methods {page_ref(87)}-{page_ref(88)}; Annex 3 {page_ref(184)}"
        elif series == "wpi1_ph8":
            pages = (
                f"ch4 methods {page_ref(66)}; ch5 methods {page_ref(87)}; "
                f"ch6 methods {page_ref(103)}; "
                f"Annex 4 {page_ref(186)}; Annex 3 {page_ref(184)} (1 % WPI)"
            )
        else:
            pages = f"ch6 methods {page_ref(103)}; Annex 4 {page_ref(186)}"
        detail = (
            f"pH-stat with {naoh.get(series, 0.2)} M NaOH; 1/alpha = {alpha[ph]} at 40 C; "
            "h_tot of WPI 8.5 mmol/g; DH is the nominal sampling point"
        )
        if series in {"wpi0.1_ph8", "wpi0.5_ph8"}:
            detail += "; samples freeze dried and redissolved at 1 % (w/v) before analysis"
        condition_rows.append(
            {
                "sample_id": f"{series}_dh{dh:g}",
                "series_id": series,
                "replicate": 1,
                "enzyme": "Bacillus licheniformis glutamyl endopeptidase (BLP), Glu-X and Asp-X",
                "enzyme_source": (
                    "Novozymes NS-37005, soluble fraction freeze dried: 60 % protein (Nx6.25), "
                    "78 % BLP (23.6 kDa) and 14 % propeptide (6.9 kDa) by UV214, 3.9 AU/mg/min"
                ),
                "substrate": "whey protein isolate (Bipro, Davisco)",
                "substrate_detail": (
                    "74.0 % beta-lactoglobulin (A:B 60:40), 12.5 % alpha-lactalbumin, 5.5 % BSA, "
                    "5.5 % immunoglobulin by weight; powder 93.4 % protein (Nx6.32); dispersed at "
                    "45 %, centrifuged, supernatant diluted by UV280; supernatant analysed"
                ),
                "substrate_g_per_l": grams,
                "concentration_basis": "protein",
                "analysed_g_per_l": 1.0,
                "injected_c0_um": C0_NOMINAL_UM,
                "e_s": "0.30 uL of 5 % (w/v) BLP preparation per mg protein (15 ug preparation/mg)",
                "ph": float(ph),
                "temperature_c": 40.0,
                "dh_percent": dh,
                "time_s": None,
                "dh_method": "pH-stat",
                "h_tot_mmol_per_g": 8.5,
                "dh_detail": detail,
                # Annex 3 lacks its first half in the PDF: those series hold 39 peptides only.
                "peptides_complete": series.startswith("wpi1_"),
                "source": pages,
            }
        )
    conditions = pd.DataFrame(condition_rows)

    # ---- sites
    ch4 = site_rows(doc, 81, (200, 206))
    ch5 = site_rows(doc, 98, (183, 190))
    ch6 = site_rows(doc, 114, (174, 180))
    ch4_vs_ch5 = {
        s: (ch4.get(s), [v[2]] if v else None) for s, v in ch5.items() if ch4.get(s) != [v[2]]
    }
    site_records = []
    ch5_bound = {"wpi0.1_ph8": 0, "wpi0.5_ph8": 1, "wpi1_ph8": 2, "wpi5_ph8": 3, "wpi10_ph8": 4}
    group5 = {s: g for g, ss in CH5_GROUPS.items() for s in ss}
    group6 = {s: g for g, ss in CH6_GROUPS.items() for s in ss}
    if set(ch5) != set(group5) or set(ch6) != set(group6):
        raise ValueError("site tables: sites differ from the group lists")
    for series, column in ch5_bound.items():
        for site, values in ch5.items():
            text = values[column]
            variant = "A" if site == 64 else None
            category = group5[site] + ("; n.d. (< 0.001 %)" if text == "n.d." else "")
            source = f"ch5 Table 2 {page_ref(98)}"
            if series == "wpi1_ph8":
                source += f"; same values in ch4 Table 2 {page_ref(81)}"
            site_records.append((series, "ch5 Table 2", site, variant, text, category, source))
    for column, series in enumerate(["wpi1_ph7", "wpi1_ph8", "wpi1_ph9"]):
        for site, values in ch6.items():
            text = values[column]
            category = group6[site] + ("; n.d. (< 0.003 %)" if text == "n.d." else "")
            site_records.append(
                (series, "ch6 Table 2", site, None, text, category, f"ch6 Table 2 {page_ref(114)}")
            )
    sites = pd.DataFrame(
        [
            {
                "series_id": series,
                "table": table,
                "protein": PROTEIN,
                "accession": ACCESSION,
                "variant": variant,
                "p1_position": site,
                "p1_residue": mature[variant or "B"][site - 1],
                "selectivity_percent": None if text == "n.d." else float(text),
                "selectivity_se": None,
                "rate_constant": None,
                "rate_constant_se": None,
                "rate_unit": None,
                "category": category,
                "source": source,
            }
            for series, table, site, variant, text, category, source in site_records
        ]
    )

    # ---- quality
    quality = []
    for row in ch6_table1(doc):
        series = f"wpi1_ph{row['ph']}"
        scope = f"{series}_dh{row['dh']:g}" if row["dh"] else series
        quantity = row["quantity"] + ("" if row["dh"] else "_dh0")
        unit = quantity.split("_")[-2] if quantity.endswith("_dh0") else quantity.split("_")[-1]
        unit = {"l": "mg/L", "min": "AU.min", "percent": "%"}.get(unit, unit)
        if "umol" in quantity:
            unit = "umol/L"
        elif "mg_per_l" in quantity:
            unit = "mg/L"
        quality.append(
            {
                "scope": scope,
                "quantity": quantity,
                "value": row["value"],
                "se": None,
                "unit": unit,
                "source": f"ch6 Table 1 {page_ref(110)}",
            }
        )
    stated = [
        (
            "wpi1_ph8",
            "molar_sequence_coverage_beta_lg_mean_percent",
            75.0,
            15.0,
            f"ch4 text {page_ref(77)}",
        ),
        (
            "wpi1_ph8",
            "molar_sequence_coverage_alpha_la_mean_percent",
            65.0,
            15.0,
            f"ch4 text {page_ref(77)}",
        ),
        (
            "wpi1_ph8",
            "peptide_sequence_coverage_mean_percent",
            94.0,
            4.0,
            f"ch4 text {page_ref(74)}",
        ),
        ("wpi1_ph8", "soluble_protein_mean_percent", 95.0, 2.0, f"ch4 text {page_ref(70)}"),
        (
            "wpi1_ph8_dh4.5",
            "intact_alpha_la_remaining_percent",
            40.0,
            None,
            f"ch4 text {page_ref(69)}",
        ),
        (
            "wpi1_ph8_dh4.5",
            "intact_beta_lg_remaining_percent",
            0.0,
            None,
            f"ch4 text {page_ref(69)}: none above DH 4.5 %",
        ),
        ("ch5_all", "molar_sequence_coverage_mean_percent", 70.0, 10.0, f"ch5 text {page_ref(93)}"),
        (
            "ch5_all",
            "peptide_sequence_coverage_mean_percent",
            95.0,
            3.0,
            f"ch5 text {page_ref(90)}",
        ),
        ("ch5_all", "soluble_protein_mean_percent", 96.0, 5.0, f"ch5 text {page_ref(92)}"),
        (
            "ch6_all",
            "molar_sequence_coverage_mean_percent",
            76.0,
            10.0,
            f"ch6 text {page_ref(109)}",
        ),
        (
            "ch6_all",
            "peptide_sequence_coverage_mean_percent",
            96.0,
            3.0,
            f"ch6 text {page_ref(106)}",
        ),
    ]
    for series in ("wpi5_ph8", "wpi10_ph8"):
        for dh in (6, 7):
            stated.append(
                (
                    f"{series}_dh{dh}",
                    "amino_acid_sequence_coverage_percent",
                    95.0,
                    None,
                    f"ch5 text {page_ref(90)}; 100 % for the other ch5 samples",
                )
            )
    for scope, quantity, value, se, source in stated:
        unit = "%"
        quality.append(
            {
                "scope": scope,
                "quantity": quantity,
                "value": value,
                "se": se,
                "unit": unit,
                "source": source,
            }
        )
    quality_frame = pd.DataFrame(quality)

    protein_frame = pd.DataFrame(
        [
            {
                "protein": PROTEIN,
                "accession": ACCESSION,
                "variant": "B",
                "default_variant": True,
                "uniprot_sequence_version": version,
                "precursor_start": SIGNAL + 1,
                "precursor_end": SIGNAL + 162,
                "substitutions": None,
                "sequence": mature["B"],
            },
            {
                "protein": PROTEIN,
                "accession": ACCESSION,
                "variant": "A",
                "default_variant": False,
                "uniprot_sequence_version": version,
                "precursor_start": SIGNAL + 1,
                "precursor_end": SIGNAL + 162,
                "substitutions": "G64D;A118V",
                "sequence": mature["A"],
            },
        ]
    )

    write(OUT, conditions, peptides, sites, quality_frame, protein_frame)
    report(identical, overlap, ch4_vs_ch5, listed, peptides, conditions, sites, quality_frame)


# ---- output ------------------------------------------------------------------------------------

HEADERS = {
    "conditions.csv": [
        (
            f"Source: {THESIS}. Methods of ch4 (PDF pp. 66-69), ch5 (pp. 87-91) and ch6 (pp. "
            "103-107); printed page = PDF page - 8."
        ),
        (
            "One row per hydrolysis sampling point of Annex 3 and 4. Series wpi1_ph8 is reported "
            "in both annexes (same values); it is the 1 % WPI run of ch4-6."
        ),
        (
            "substrate_g_per_l: protein in the hydrolysis (WPI diluted by UV280). "
            "analysed_g_per_l: every sample was diluted to 0.1 % (w/v) before RP-UPLC, so all uM "
            "refer to 1 g/L WPI protein."
        ),
        (
            "injected_c0_um: nominal beta-lactoglobulin concentration in the analysed sample, "
            "read from the dotted line of ch4 Fig. 6A and ch5 Fig. 3A/B (about 37 uM; figure "
            "read, not stated as a number). Measured intact beta-lg at DH 0 in ch6 Table 1 is 35,"
            " 30 and 32 uM at pH 7, 8, 9 (quality.csv)."
        ),
        (
            "e_s: as stated; 15 ug of the freeze-dried preparation per mg protein, of which about"
            " 0.60 x 0.78 is BLP (computed, not stated)."
        ),
        (
            "DH: pH-stat, h_tot(WPI) 8.5 mmol/g, nominal sampling DH. ch5 and ch6 analyse the "
            "supernatant after 5 min at 19000 g; ch4 reports solubility 95 +/- 2 %."
        ),
        (
            "peptides_complete: True for the 1 % WPI series at pH 7, 8, 9 (Annex 4, every "
            "tabulated peptide). False for 0.1, 0.5, 5 and 10 % WPI: Annex 3 in the PDF lacks its "
            "first half, so only 39 peptides within residues 90-162 are present; a peptide absent "
            "from these series is missing from the source, not absent from the hydrolysate."
        ),
    ],
    "peptides.csv": [
        (
            f"Source: {THESIS}. Annex 3 (PDF pp. 184-185, printed 176-177): uM of peptides in "
            "0.1-10 % (w/v) WPI by BLP at pH 8 (ch5). Annex 4 (PDF pp. 186-187, printed 178-179):"
            " uM in 1 % WPI at pH 7, 8, 9 (ch6)."
        ),
        (
            "concentration_um: uM in the analysed sample (diluted to 0.1 % w/v); single "
            "hydrolysis per condition. Typical SE 6 % for repeated injection of one sample (ch5, "
            "PDF p. 91)."
        ),
        (
            "Annex 4 has 84 rows (83 peptides and intact [1-162]); Annex 3 adds [109-129]B, "
            "[113-157]A and [138-162] (blank at 1 % WPI). The 39 Annex 3 rows at 1 % WPI equal "
            "Annex 4 pH 8 cell for cell, so wpi1_ph8 is taken from Annex 4."
        ),
        (
            "Annex 3 in this PDF prints the same body (peptides [90-127]A to [159-162]) on both "
            "pages: the first part of the table ([1-11] to [86-96]) is missing from the PDF. For "
            "0.1, 0.5, 5 and 10 % WPI only these 39 peptides are available; the 1 % series is "
            "complete in Annex 4 (pH 8). No openly readable source of the missing rows was found "
            "(2026-12-15): the ch5 paper, J. Agric. Food Chem. 2014, doi 10.1021/jf503151f, and its"
            " supporting information are closed to automated access."
        ),
        (
            "status: quantified (value printed, 0 kept as printed) | not_reported (blank cell; "
            "neither annex says whether blank means not detected or not annotated). No cell is "
            "marked not detected in the source."
        ),
        (
            "Only beta-lactoglobulin peptides are tabulated. sequence: mature UniProt P02754 "
            "(canonical = variant B; variant A = G64D, A118V); A/B from the printed label; "
            "unmarked peptides spanning 64 or 118 use B."
        ),
        (
            "flags a-specific: computed from the sequence (preceding residue or C-terminal "
            "residue not E or D). sequence_check: compares the derived sequence with the "
            "sequence, preceding residue and theoretical monoisotopic mass printed in Annex 1 "
            "(PDF pp. 181-182), Annex 2 (p. 183) or ch4 Table 1 (p. 72), or with the parent "
            "sequence split in ch5 Table 1 (p. 94). flags printed as 0: the cell shows 0."
        ),
        (
            "flags thesis conflict: 3 Annex 4 cells disagree with ch6 Table 1 (PDF p. 110) and ch4"
            " Fig. 7A (p. 78); the 11 other Annex 4 samples match the Table 1 uM and mg/L totals "
            "within rounding. Treat the flagged cells as uncertain."
        ),
    ],
    "sites.csv": [
        (
            f"Source: {THESIS}. ch5 Table 2 (PDF p. 98, printed 90): selectivity_beta-lg (%) per "
            "cleavage site at 0.1-10 % WPI, sums to 100 % per column; the 1 % column equals ch4 "
            "Table 2 (PDF p. 81)."
        ),
        (
            "ch6 Table 2 (PDF p. 114, printed 106): 'relative selectivity (%)' at pH 7, 8, 9 "
            "(table 'ch6 Table 2'). Each column sums to 100 %, so the values "
            "are selectivities, not the ratio to the highest pH that ch6 PDF p. 107 (printed 99) "
            "defines. The pH 8 "
            "column differs from the ch5 1 % column although Annex 4 pH 8 equals Annex 3 1 %."
        ),
        (
            "p1_position: mature residue after which BLP cuts (Glu or Asp). Variant A only for "
            "D64. n.d.: no peptide found up to DH 7 %; selectivity < 0.001 % (ch5) or < 0.003 % "
            "(ch4, ch6). Selectivity SE: typical 15 % (ch5 PDF p. 91, printed 83); no per-site SE"
            " printed. ch6 Table 2 omits the sites without cleavage (112, 53, A-64, 98, 130)."
        ),
        (
            "Rate constants per site are shown only as figures (ch4 Fig. 9, ch5 Fig. 6, ch6 Fig. "
            "6), not tabulated."
        ),
    ],
    "quality.csv": [
        (
            f"Source: {THESIS}. ch6 Table 1 (PDF p. 110, printed 102) per pH and DH; averages "
            "stated in the text of ch4-ch6 (pages in source)."
        ),
        (
            "scope: a sample_id, a series_id (quantities ending _dh0 are the DH 0 sample of that "
            "series), ch5_all (all ch5 hydrolysates) or ch6_all."
        ),
    ],
    "proteins.csv": [
        (
            "Mature beta-lactoglobulin from UniProt P02754 (canonical = genetic variant B); "
            "variant A by G64D and A118V (mature numbering, precursor + 16)."
        ),
        ("Bipro WPI holds variants A and B at 60:40 of total beta-lactoglobulin (ch4, PDF p. 68)."),
    ],
}


SECOND_READING = {
    "conditions.csv": (
        "every field compared with the methods of ch4 (PDF pp. 66-69), ch5 (pp. 87-88) and ch6 "
        "(pp. 103-107) and with ch4 Fig. 6A (C0 line); 0 values corrected"
    ),
    "peptides.csv": (
        "every label and cell of Annex 3 (PDF pp. 184-185) and Annex 4 (pp. 186-187) compared "
        "with the rendered pages, labels with the Annex 1-2 masses, sums with ch6 Table 1; 0 values"
        " corrected, 3 cells flagged as thesis conflicts"
    ),
    "proteins.csv": (
        "mature numbering and G64D, A118V checked against UniProt P02754 and the Annex 1-2 masses;"
        " 0 values corrected"
    ),
    "sites.csv": (
        "ch5 Table 2 (PDF p. 98) and ch6 Table 2 (p. 114) compared cell by cell with the rendered "
        "pages; 0 values corrected, 2 page references in this header corrected"
    ),
    "quality.csv": (
        "ch6 Table 1 (PDF p. 110) and the stated averages (pp. 69-109) compared with the rendered "
        "pages; 0 values corrected"
    ),
}


def write(out: Path, conditions, peptides, sites, quality, protein_frame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    frames = {
        "conditions.csv": conditions,
        "peptides.csv": peptides[
            [
                "sample_id",
                "protein",
                "accession",
                "variant",
                "start",
                "end",
                "label",
                "sequence",
                "concentration_um",
                "status",
                "flags",
                "sequence_check",
                "source",
            ]
        ],
        "sites.csv": sites,
        "quality.csv": quality,
        "proteins.csv": protein_frame,
    }
    for name, frame in frames.items():
        lines = [f"# {h}" for h in HEADERS[name]]
        lines += [f"# {LICENCE}", f"# second reading 2026-12-15: {SECOND_READING[name]}"]
        (out / name).write_text("\n".join(lines) + "\n" + frame.to_csv(index=False))


def report(identical, overlap, ch4_vs_ch5, listed, peptides, conditions, sites, quality) -> None:
    print(f"Annex 3 p. 184 body equals p. 185 body: {identical}")
    print(f"Annex 3 1 % vs Annex 4 pH 8 cells that differ: {overlap or 'none'}")
    print(f"ch4 Table 2 vs ch5 Table 2 1 % column, differing sites: {ch4_vs_ch5 or 'none'}")
    massless = [k for k, v in listed.items() if v["mass"] is None]
    print(f"printed peptide entries: {len(listed)}; without a single mass: {massless}")
    q = peptides[peptides.status == "quantified"]
    blank = (peptides.status == "not_reported").sum()
    print(f"peptide rows {len(peptides)}, quantified {len(q)}, not_reported {blank}")
    print(f"samples {conditions.sample_id.nunique()}, series {conditions.series_id.nunique()}")
    print(f"distinct peptides {peptides.label.nunique()}")
    bad = peptides[peptides.sequence_check.str.contains("MISMATCH|no printed|no mass|differs")]
    for label, check in bad.drop_duplicates("label")[["label", "sequence_check"]].itertuples(
        index=False
    ):
        print(f"  check: {label}: {check}")
    over = q[(q.concentration_um > C0_NOMINAL_UM) & (q.label != "[1-162]")]
    print("values above nominal C0 37 uM:")
    for row in over.itertuples(index=False):
        print(f"  {row.sample_id} {row.label} {row.concentration_um}")
    # Sum per sample against ch6 Table 1 total umol/L.
    totals = quality[quality.quantity == "total_umol_per_l"].set_index("scope")["value"]
    sums = q.groupby("sample_id")["concentration_um"].sum()
    print("sum of Annex 4 values vs ch6 Table 1 total umol/L:")
    for scope, value in totals.items():
        print(f"  {scope}: annex sum {sums.get(scope, float('nan')):.1f} vs table {value}")
    # Residue coverage C_n for complete series.
    print("mean and max residue concentration C_n (uM) per Annex 4 sample:")
    for sample, group in q[q.sample_id.str.startswith("wpi1_")].groupby("sample_id"):
        cn = [0.0] * 163
        for row in group.itertuples(index=False):
            for n in range(row.start, row.end + 1):
                cn[n] += row.concentration_um
        print(f"  {sample}: mean {sum(cn[1:]) / 162:.1f}, max {max(cn):.1f}")
    chosen = sites[sites.selectivity_percent.notna()]
    for (series_id, table), group in chosen.groupby(["series_id", "table"]):
        print(f"selectivity sum {series_id} {table}: {group.selectivity_percent.sum():.2f}")
    # Trends along DH.
    print("peptides whose concentration falls then rises again by > 50 % within a series:")
    conds = conditions.set_index("sample_id")
    full = peptides.join(conds[["series_id", "dh_percent"]], on="sample_id")
    for (series, label), group in full.groupby(["series_id", "label"]):
        values = group.sort_values("dh_percent").concentration_um.fillna(0).tolist()
        falls = [i for i in range(1, len(values)) if values[i] < values[i - 1]]
        if falls and any(
            values[j] > 1.5 * values[falls[0]] and values[j] > 1.0
            for j in range(falls[0] + 1, len(values))
        ):
            print(f"  {series} {label}: {values}")


if __name__ == "__main__":
    main()
