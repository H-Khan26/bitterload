"""Build the curated Vreeke et al. peptide release tables from their fetched supplements.

Inputs are the open datasets vreeke2023-pepsin-source, vreeke2023-chymotrypsin-source and
vreeke2022-trypsin-source (`bitterload data fetch <name>`), checked against their pinned
SHA-256. Every concentration and rate constant is read by code from the xlsx/docx supplement or
from the PDF text layer; condition constants are quoted from the methods with their page.

    uv run --with openpyxl --with python-docx --with pymupdf python analysis/phase3/build_vreeke.py

Writes data/curated/vreeke2023-pepsin/, vreeke2023-chymotrypsin/ and vreeke2022-trypsin/ and
prints the consistency checks.
"""

from __future__ import annotations

import re
from pathlib import Path

import docx
import openpyxl
import pandas as pd
import pymupdf

from bitterload import chem, registry, substrate, thesis
from bitterload.paths import CURATED

LICENCE = {
    "pepsin": (
        "Source CC BY 4.0; values read from the supplement by analysis/phase3/build_vreeke.py."
    ),
    "chymotrypsin": (
        "Source CC BY-NC-ND 4.0: values read from the supplement by analysis/phase3/"
        "build_vreeke.py for analysis in this private repository, not for redistribution."
    ),
    "trypsin": (
        "Source CC BY-NC-ND 4.0: values read from the supplement by analysis/phase3/"
        "build_vreeke.py for analysis in this private repository, not for redistribution."
    ),
}
SECOND_READING = {
    "pepsin": {
        "conditions": "every field compared with sections 2.1-2.1.3, Table 1 (PDF pp. 2-3) and "
        "the Fig. 1 caption (p. 4); 0 values corrected",
        "peptides": "all 7556 cells of mmc1.xlsx read independently and compared (values, zeros, "
        "blanks, duplicate and time), and the 114 rows from the sheet notes; 0 values corrected",
        "proteins": "P00711 mature chain checked; 0 values corrected",
        "sites": "all 40 sites x 5 pH of Table 3 compared with the rendered PDF p. 8; 0 values "
        "corrected",
        "quality": "Table 1 and section 2.2.12 compared; 1 scope corrected (560 uM C0 holds for "
        "every pH, was pepsin-ph2)",
    },
    "chymotrypsin": {
        "conditions": "every field compared with sections 2.1-2.2.2 and Table 2 (PDF pp. 2-3); 0 "
        "values corrected; C0 lines rewritten from the stated protein recoveries",
        "peptides": "all 9036 cells of Tables A1-A3 read independently at XML level and compared;"
        " 0 values corrected",
        "proteins": "P00711, P02754, P02666 mature chains checked; 0 values corrected",
        "sites": "all 491 rows of Table B read independently and compared; 0 values corrected",
        "quality": "Table 2 compared; stated recoveries (Table 3, PDF p. 5) and the C0 they "
        "imply added; 0 values corrected",
    },
    "trypsin": {
        "conditions": "every field compared with sections 2.2-2.3 and Table 1 (PDF pp. 3-4); 0 "
        "values corrected; h_tot source and the C0 unit note corrected",
        "peptides": "all 153 rows of Tables S1-S3 read independently and compared; 0 values "
        "corrected",
        "proteins": "P00711, P02754, P02666 mature chains checked; 0 values corrected",
        "sites": "empty table; nothing to compare",
        "quality": "Table 1 DHstat compared; 0 values corrected",
    },
}

# protein: (accession, first mature residue in the UniProt precursor, default variant)
PROTEINS = {
    "alpha-lactalbumin": ("P00711", 20, "B"),
    "beta-lactoglobulin": ("P02754", 17, "B"),
    "beta-casein": ("P02666", 16, "A2"),
}
BLG_VARIANT_A = {64: ("G", "D"), 118: ("A", "V")}  # canonical P02754 is variant B
# Protein names as Table B prints them (Greek alpha and beta).
SHORT = {
    "\u03b1-LA": "alpha-lactalbumin",
    "\u03b2-LG": "beta-lactoglobulin",
    "\u03b2-cas": "beta-casein",
}
SERIES_SHORT = {"alpha-lactalbumin": "ala", "beta-lactoglobulin": "blg", "beta-casein": "bcas"}
POSITIONS = re.compile(r"\[\s*(\d+)\s*-\s*(\d+)\s*\]")


# ---- shared -----------------------------------------------------------------------------------


def source(name: str, file_name: str) -> Path:
    return registry.require(name, file_name)


def protein_frame(names: list[str]) -> pd.DataFrame:
    rows = []
    for protein in names:
        accession, first, default = PROTEINS[protein]
        entry = substrate.fetch_entry(accession)
        chain = next(f for f in entry["features"] if f["type"] == "Chain")
        start, end = chain["location"]["start"]["value"], chain["location"]["end"]["value"]
        if start != first:
            raise ValueError(f"{accession}: mature chain starts at {start}, expected {first}")
        mature = entry["sequence"]["value"][start - 1 : end]
        base = {
            "protein": protein,
            "accession": accession,
            "uniprot_sequence_version": entry["entryAudit"]["sequenceVersion"],
            "precursor_start": start,
            "precursor_end": end,
        }
        rows.append(base | {"variant": default, "default_variant": True, "substitutions": None})
        rows[-1]["sequence"] = mature
        if protein == "beta-lactoglobulin":
            residues = list(mature)
            for position, (old, new) in BLG_VARIANT_A.items():
                if residues[position - 1] != old:
                    raise ValueError(f"P02754 residue {position} is not {old}")
                residues[position - 1] = new
            substitutions = ";".join(f"{o}{p}{n}" for p, (o, n) in BLG_VARIANT_A.items())
            rows.append(
                base
                | {"variant": "A", "default_variant": False, "substitutions": substitutions}
                | {"sequence": "".join(residues)}
            )
    return pd.DataFrame(rows)


def clean(printed: str) -> str:
    """Printed sequence without the preceding-residue prefix, phospho marks and spaces."""
    text = re.sub(r"^\([A-Z ]?\)", "", printed.strip())
    return re.sub(r"[^A-Z]", "", text)


def resolve(
    proteins: pd.DataFrame, protein: str, start: int, end: int, printed: str, marked: str | None
) -> tuple[str | None, str, str, list[str]]:
    """(variant, sequence, sequence_check, flags) for a peptide given by positions.

    A marked variant is used as given. An unmarked peptide takes the default variant unless the
    printed sequence matches only another variant's slice.
    """
    rows = proteins[proteins["protein"] == protein]
    slices = {r.variant: r.sequence[start - 1 : end] for r in rows.itertuples()}
    default = rows.loc[rows["default_variant"], "variant"].iloc[0]
    flags: list[str] = []
    wanted = clean(printed)
    variant = marked
    if marked is None:
        matching = [v for v, s in slices.items() if s == wanted]
        if default not in matching and len(matching) == 1:
            variant = matching[0]
            flags.append(f"variant {variant} inferred from the printed sequence")
    sequence = slices[variant or default]
    if len(sequence) != end - start + 1:
        return variant, sequence, f"MISMATCH: [{start}-{end}] runs past the chain", flags
    wildcards = [start + i for i, c in enumerate(wanted) if c == "X"]
    if sequence == wanted:
        check = "printed sequence matches the positions"
    elif (
        wildcards
        and set(wildcards) <= set(BLG_VARIANT_A)
        and len(wanted) == len(sequence)
        and all(c in {"X", r} for c, r in zip(wanted, sequence, strict=True))
    ):
        sites = ", ".join(str(w) for w in wildcards)
        check = f"printed sequence matches the positions; X printed at variant site {sites}"
        flags.append(f"X at variant site {sites} (A/B mixture): canonical B used")
    else:
        check = f"MISMATCH: printed {wanted} differs from positions"
        flags.append("printed sequence differs from positions")
    unmarked = protein == "beta-lactoglobulin" and marked is None and variant is None
    if unmarked and not wildcards and any(start <= p <= end for p in BLG_VARIANT_A):
        flags.append("spans variant site 64 or 118 without a variant mark: canonical B used")
    return variant, sequence, check, flags


def residue_profile(peptides: pd.DataFrame, length: int) -> tuple[float, float]:
    """Mean and max over residues of summed uM of the quantified peptides covering each one."""
    totals = [0.0] * length
    for r in peptides.itertuples():
        if r.status == "quantified" and pd.notna(r.concentration_um):
            for i in range(r.start - 1, min(r.end, length)):
                totals[i] += r.concentration_um
    return sum(totals) / length, max(totals)


def write(out: Path, tables: dict[str, pd.DataFrame], headers: dict[str, list[str]], kind: str):
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        ordered = frame[[c.name for c in thesis.TABLES[name].columns]]
        reading = f"# second reading 2026-12-15: {SECOND_READING[kind][name]}"
        lines = [f"# {h}" for h in headers[name]] + [f"# {LICENCE[kind]}", reading]
        (out / f"{name}.csv").write_text("\n".join(lines) + "\n" + ordered.to_csv(index=False))


def empty_sites() -> pd.DataFrame:
    columns = [
        "series_id",
        "table",
        "protein",
        "accession",
        "variant",
        "p1_position",
        "p1_residue",
        "selectivity_percent",
        "selectivity_se",
        "rate_constant",
        "rate_constant_se",
        "rate_unit",
        "category",
        "source",
    ]
    return pd.DataFrame(columns=columns)


def pdf_lines(path: Path, page: int) -> list[list[tuple[float, str]]]:
    """Words of one PDF page grouped into lines by top edge: [[(x0, text), ...], ...]."""
    words = sorted(pymupdf.open(path)[page - 1].get_text("words"), key=lambda w: (w[1], w[0]))
    lines: list[list[tuple[float, str]]] = []
    anchor = -1e9
    for x0, y0, _, _, text, *_ in words:
        if y0 - anchor > 2.5:
            lines.append([])
            anchor = y0
        lines[-1].append((x0, text))
    return [sorted(line) for line in lines]


def report_checks(name: str, peptides, conditions, proteins) -> None:
    print(f"\n==== {name}")
    distinct = peptides.groupby(["protein", "start", "end", "variant"], dropna=False).ngroups
    print(
        f"series {conditions.series_id.nunique()}, samples {len(conditions)}, "
        f"peptides {distinct},"
        f" quantified values {int((peptides.status == 'quantified').sum())}, "
        f"not detected {int((peptides.status == 'not_detected').sum())}, "
        f"not reported {int((peptides.status == 'not_reported').sum())}"
    )
    bad = peptides[peptides.sequence_check.str.startswith("MISMATCH")]
    print(f"sequence mismatches: {bad.drop_duplicates(['protein', 'label']).shape[0]}")
    for r in bad.drop_duplicates(["protein", "label"]).itertuples():
        print(f"  {r.protein} {r.label}: {r.sequence_check}")
    lengths = {r.protein: len(r.sequence) for r in proteins[proteins.default_variant].itertuples()}
    joined = peptides.merge(conditions[["sample_id", "injected_c0_um"]], on="sample_id")
    joined["injected_c0_um"] = pd.to_numeric(joined["injected_c0_um"])
    above = joined[joined.concentration_um > joined.injected_c0_um]
    print(f"values above injected C0: {len(above)}")
    for r in above.sort_values("concentration_um", ascending=False).head(12).itertuples():
        print(f"  {r.sample_id} {r.label}: {r.concentration_um:.1f} > {r.injected_c0_um}")
    print("mean and max residue concentration per sample (uM) against C0:")
    for sample, group in peptides.groupby("sample_id", sort=False):
        protein = group.protein.iloc[0]
        c0 = conditions.set_index("sample_id").loc[sample, "injected_c0_um"]
        mean, top = residue_profile(group[group.protein == protein], lengths[protein])
        print(f"  {sample}: mean {mean:.1f}, max {top:.1f}, C0 {c0}")


# ---- pepsin (Process Biochem 2023) ------------------------------------------------------------

PEPSIN_SOURCE = "vreeke2023-pepsin-source"
PEPSIN_PDF_OFFSET = 350  # journal page = PDF page + 350


def pepsin_table1(pdf: Path) -> dict[int, dict[str, float]]:
    """pH -> HCl molarity, alpha, DHstat max and its SD, from Table 1 (PDF p. 3)."""
    text = pymupdf.open(pdf)[2].get_text()
    block = text[text.index("pH dependent conditions") :]
    block = block[block.index("max (%)") + len("max (%)") :]
    dash = "\u2010"  # the PDF prints some minus signs as a hyphen character
    numbers = re.findall(rf"[-{dash}]?\s?\d+(?:\.\d+)?", block.split("G.J.C. Vreeke")[0])
    values = [float(n.replace(" ", "").replace(dash, "-")) for n in numbers]
    rows = {}
    for i in range(5):
        ph, hcl, alpha, _, _, dh, sd = values[i * 7 : i * 7 + 7]
        if ph != i + 1:
            raise ValueError(f"pepsin Table 1: row {i} reads pH {ph}")
        rows[int(ph)] = {"hcl": hcl, "alpha": alpha, "dh_max": dh, "dh_sd": sd}
    return rows


def pepsin_table3(pdf: Path) -> list[dict]:
    """Rate constants per cleavage site and pH from Table 3 (PDF p. 8), placed by column x."""
    columns = {1: 92, 2: 137, 3: 182, 4: 227, 5: 272}
    rows = []
    for line in pdf_lines(pdf, 8):
        site = re.match(r"^([A-Z])(\d+)(\*?)$", line[0][1])
        if not site or line[0][0] > 50:
            continue
        cluster = next(t for x, t in line if t in {"HSS", "ISS", "LSS", "VLSS"})
        cells: dict[int, str] = {}
        for x, text in line[1:]:
            if not re.match(r"^(\d\.\dE-\d\d|X)$", text):
                continue
            ph = min(columns, key=lambda p: abs(columns[p] - (x - (11 if text == "X" else 0))))
            if ph in cells:
                raise ValueError(f"pepsin Table 3 {line[0][1]}: two values for pH {ph}")
            cells[ph] = text
        residues = [t for x, t in line if x > 360]
        rows.append(
            {
                "residue": site.group(1),
                "position": int(site.group(2)),
                "demasking": bool(site.group(3)),
                "cluster": cluster,
                "cells": cells,
                "binding_site": "".join(residues),
            }
        )
    if len(rows) != 40:
        raise ValueError(f"pepsin Table 3: {len(rows)} sites, expected 40")
    return rows


def build_pepsin() -> None:
    xlsx, pdf = source(PEPSIN_SOURCE, "mmc1.xlsx"), source(PEPSIN_SOURCE, "article.pdf")
    proteins = protein_frame(["alpha-lactalbumin"])
    table1 = pepsin_table1(pdf)
    conditions, peptides = [], []
    workbook = openpyxl.load_workbook(xlsx, data_only=True)
    for sheet in workbook.worksheets:
        ph = int(sheet.title.split("_")[1])
        rows = list(sheet.iter_rows(values_only=True))
        blocks, times = rows[0], rows[1]
        replicate, columns = 0, {}
        for j in range(2, len(times)):
            if blocks[j] and str(blocks[j]).startswith("Duplicate"):
                replicate = int(str(blocks[j]).split()[1])
            if times[j]:
                columns[j] = (replicate, float(str(times[j]).replace(" s", "")))
        # A note under some sheets names samples without any peptide: all not detected.
        empty = []
        for row in rows[2:]:
            if row[0] and "did not contain any peptides" in str(row[0]):
                for m in re.finditer(r"([\d,\s]+?)\s*s?\s*\(duplicate (\d)\)", str(row[0])):
                    empty += [(int(m.group(2)), float(t)) for t in re.findall(r"\d+", m.group(1))]
        for k, (replicate, time_s) in enumerate(empty):
            columns[f"empty{k}"] = (replicate, time_s)
        series = f"pepsin-ph{ph}"
        for replicate, time_s in columns.values():
            sample = f"{series}-r{replicate}-t{time_s:g}"
            conditions.append(
                {
                    "sample_id": sample,
                    "series_id": series,
                    "replicate": replicate,
                    "time_s": time_s,
                    "dh_percent": None,
                    "ph": float(ph),
                    "dh_detail": (
                        f"pH-stat titrating {table1[ph]['hcl']:g} M HCl; alpha "
                        f"{table1[ph]['alpha']} at 37 C (Table 1); DHstat,max "
                        f"{table1[ph]['dh_max']} +/- {table1[ph]['dh_sd']} %; "
                        "DH per sample not given in the supplement"
                    ),
                }
            )
        for row in rows[2:]:
            found = POSITIONS.search(str(row[1]))
            if not row[0] or not found:
                continue
            start, end = int(found.group(1)), int(found.group(2))
            variant, sequence, check, flags = resolve(
                proteins, "alpha-lactalbumin", start, end, str(row[0]), None
            )
            for j, (replicate, time_s) in columns.items():
                value = 0 if isinstance(j, str) else row[j]
                extra = []
                if isinstance(j, str):
                    extra = ["sheet note: sample contained no peptides"]
                if value is None or (isinstance(j, str) and (start, end) == (1, 123)):
                    status, conc = "not_reported", None
                    if isinstance(j, str):
                        extra.append("intact protein not given for this sample")
                elif float(value) == 0:
                    status, conc = "not_detected", None
                    if not isinstance(j, str):
                        extra = ["printed 0"]
                else:
                    status, conc = "quantified", round(float(value), 4)
                peptides.append(
                    {
                        "sample_id": f"{series}-r{replicate}-t{time_s:g}",
                        "protein": "alpha-lactalbumin",
                        "accession": "P00711",
                        "variant": variant,
                        "start": start,
                        "end": end,
                        "label": f"[{start}-{end}]",
                        "sequence": sequence,
                        "concentration_um": conc,
                        "status": status,
                        "flags": "; ".join(flags + extra) or None,
                        "sequence_check": check,
                        "source": f"supplementary xlsx sheet {sheet.title}",
                    }
                )
    common = {
        "enzyme": "pepsin",
        "enzyme_source": "porcine stomach mucosa, Promega V1959, 89 % protein (Dumas)",
        "substrate": "apo alpha-lactalbumin",
        "substrate_detail": (
            "Davisco, EDTA-treated; 93 % protein (Dumas), of which ~90 % alpha-LA and ~10 % beta-LG"
        ),
        "substrate_g_per_l": 10.0,
        "concentration_basis": "powder",
        "analysed_g_per_l": 1.0,
        "injected_c0_um": 56.0,
        "e_s": "1:100 (w/w): 20 uL of 50 mg/mL pepsin, 1 mg pepsin per solution",
        "temperature_c": 37.0,
        "dh_method": "pH-stat (acid titration)",
        "h_tot_mmol_per_g": 8.6,
        "peptides_complete": True,
        "source": "article pp. 352-353 (sections 2.1-2.1.3, Table 1), p. 354 (Fig. 1: 56 uM)",
    }
    conditions_frame = pd.DataFrame([common | c for c in conditions])
    peptides_frame = pd.DataFrame(peptides)

    site_rows = []
    sequence = proteins.loc[proteins.default_variant, "sequence"].iloc[0]
    for site in pepsin_table3(pdf):
        if sequence[site["position"] - 1] != site["residue"]:
            raise ValueError(f"pepsin Table 3: {site['residue']}{site['position']} not in P00711")
        for ph in range(1, 6):
            text = site["cells"].get(ph)
            note = {None: "blank: no k given", "X": "X: products formed, k not established"}
            category = site["cluster"] + ("" if text not in note else f"; {note[text]}")
            if site["demasking"]:
                category += "; demasking kinetics"
            site_rows.append(
                {
                    "series_id": f"pepsin-ph{ph}",
                    "table": "Table 3",
                    "protein": "alpha-lactalbumin",
                    "accession": "P00711",
                    "variant": None,
                    "p1_position": site["position"],
                    "p1_residue": site["residue"],
                    "selectivity_percent": None,
                    "selectivity_se": None,
                    "rate_constant": None if text in note else float(text),
                    "rate_constant_se": None,
                    "rate_unit": "s-1, first order, mean of duplicates"
                    if text not in note
                    else None,
                    "category": category,
                    "source": f"article Table 3, PDF p. 8 (journal p. {8 + PEPSIN_PDF_OFFSET})",
                }
            )
    sites_frame = pd.DataFrame(site_rows)
    quality = [
        {
            "scope": f"pepsin-ph{ph}",
            "quantity": "dh_stat_max_percent",
            "value": row["dh_max"],
            "se": row["dh_sd"],
            "unit": "%",
            "source": "article Table 1, PDF p. 3 (journal p. 353); se column holds the stated +/-",
        }
        for ph, row in table1.items()
    ]
    quality.append(
        {
            "scope": "pepsin_all",
            "quantity": "c0_during_hydrolysis_um",
            "value": 560.0,
            "se": None,
            "unit": "uM",
            "source": "article section 2.2.12, PDF p. 5 (journal p. 355)",
        }
    )
    headers = {
        "conditions": [
            "Source: Vreeke, Vincken, Wierenga, Process Biochem. 134 (2023) 351-362, doi "
            "10.1016/j.procbio.2023.10.021 (dataset vreeke2023-pepsin-source).",
            "One row per sample: pH series pepsin-ph1..5, duplicate hydrolyses as replicate 1 and "
            "2, sampled by time (time_s); the supplement gives no DH per sample.",
            "Sampling times differ between sheets and duplicates as in the supplement (e.g. pH 3 "
            "duplicate 2 lacks 180 and 600 s; pH 4 duplicate 1 starts at 180 s).",
            "injected_c0_um 56: stated in the Fig. 1 caption (PDF p. 4). Hydrolysate 10 g/L "
            "mixed 1:1 with DTT buffer and diluted 5x: 1 g/L powder injected.",
        ],
        "peptides": [
            "Source: supplementary data 1 (mmc1.xlsx), one sheet per pH: 'Measured peptide "
            "concentrations with LC-MS [uM]'.",
            "Only alpha-lactalbumin peptides are listed. status: quantified | not_detected "
            "(the supplement prints 0) | not_reported (empty cell).",
            "sequence: mature UniProt P00711 sliced at the printed positions; sequence_check "
            "compares it with the printed sequence. No masses are printed.",
        ],
        "sites": [
            "Source: article Table 3 (PDF p. 8), read from the PDF text layer and placed by "
            "column. Mean first-order k of the duplicates.",
            "category: cluster as printed; 'X' means products formed but k not established; "
            "blank means no k at that pH; * in the article (demasking kinetics) is in category.",
            "Selectivity per site is in supplementary Table S1, which is not in the fetched files.",
        ],
        "quality": [
            "Source: article Table 1 (PDF p. 3) and section 2.2.12 (PDF p. 5). scope pepsin_all: "
            "every pH series."
        ],
        "proteins": ["Mature alpha-lactalbumin from UniProt P00711 (canonical, variant B)."],
    }
    tables = {
        "conditions": conditions_frame,
        "peptides": peptides_frame,
        "proteins": proteins,
        "sites": sites_frame,
        "quality": pd.DataFrame(quality),
    }
    write(CURATED / "vreeke2023-pepsin", tables, headers, "pepsin")
    report_checks("vreeke2023-pepsin", peptides_frame, conditions_frame, proteins)
    for ph in range(1, 6):
        series = sites_frame[sites_frame.series_id == f"pepsin-ph{ph}"]
        print(f"  Table 3 pH {ph}: {series.rate_constant.notna().sum()} k values")


# ---- chymotrypsin (Food Res Int 2023) and trypsin (Anal Chim Acta 2022) ------------------------

CHYMO_SOURCE = "vreeke2023-chymotrypsin-source"
TRYPSIN_SOURCE = "vreeke2022-trypsin-source"


def docx_rows(path: Path, index: int) -> list[list[str]]:
    table = docx.Document(path).tables[index]
    return [[c.text.strip() for c in row.cells] for row in table.rows]


def build_chymotrypsin() -> None:
    supplement = source(CHYMO_SOURCE, "mmc1.docx")
    proteins = protein_frame(list(PROTEINS))
    table_names = {
        0: ("alpha-lactalbumin", "ala", 8.6, 8.4, 0.3),
        1: ("beta-lactoglobulin", "blg", 8.8, 10.9, 0.1),
        2: ("beta-casein", "bcas", 8.7, 8.2, 0.3),
    }
    conditions, peptides = [], []
    for index, (protein, short, h_tot, dh_max, dh_sd) in table_names.items():
        rows = docx_rows(supplement, index)
        series = f"chymo-{short}"
        columns = {}
        for j in range(2, len(rows[0])):
            replicate = int(rows[0][j].split()[1])
            time_text = rows[1][j]
            injection = re.search(r"\((\d)\)", time_text)
            time_s = float(time_text.split()[0])
            tag = f"-i{injection.group(1)}" if injection else ""
            columns[j] = (f"{series}-r{replicate}-t{time_s:g}{tag}", replicate, time_s)
        for sample, replicate, time_s in columns.values():
            conditions.append(
                {
                    "sample_id": sample,
                    "series_id": series,
                    "replicate": replicate,
                    "time_s": time_s,
                    "substrate": protein,
                    "h_tot_mmol_per_g": h_tot,
                    "dh_detail": (
                        f"pH-stat 0.2 M NaOH, 1/alpha 1.3; DHmax at E:S 1:25 {dh_max} +/- {dh_sd}"
                        " % (Table 2); DH per sample not given in the supplement"
                        + ("; endpoint injected three times (i1-i3)" if "-i" in sample else "")
                    ),
                }
            )
        accession = PROTEINS[protein][0]
        for row in rows[2:]:
            match = POSITIONS.search(row[0])
            if not match:
                continue
            start, end = int(match.group(1)), int(match.group(2))
            mark = re.search(r"\]\s*([AB])$", row[0])
            marked = mark.group(1) if mark else None
            variant, sequence, check, flags = resolve(proteins, protein, start, end, row[1], marked)
            twin = row[0][:-1] + {"A": "B", "B": "A"}[marked] if marked else None
            if twin and any(r[0] == twin and r[2:] == row[2:] for r in rows[2:]):
                flags.append(f"values identical to {twin} row")
            for j, (sample, _, _) in columns.items():
                text = row[j]
                extra = []
                if not re.match(r"^\d+(\.\d+)?$", text):
                    status, conc = "not_reported", None
                    if text:
                        # The CSV reader treats # as a comment, so the printed marks are named.
                        extra = [f"cell prints {text.replace('#', 'hash sign ')}".rstrip()]
                elif float(text) == 0:
                    status, conc = "not_detected", None
                    extra = ["printed 0.0"]
                else:
                    status, conc = "quantified", float(text)
                peptides.append(
                    {
                        "sample_id": sample,
                        "protein": protein,
                        "accession": accession,
                        "variant": variant,
                        "start": start,
                        "end": end,
                        "label": row[0].replace(" ", ""),
                        "sequence": sequence,
                        "concentration_um": conc,
                        "status": status,
                        "flags": "; ".join(flags + extra) or None,
                        "sequence_check": check,
                        "source": f"supplementary Table A{index + 1}",
                    }
                )
    common = {
        "enzyme": "alpha-chymotrypsin",
        "enzyme_source": "bovine, Sigma C-3142, TLCK-treated, 86 % protein (Dumas)",
        "substrate_detail": (
            "alpha-LA: Davisco, EDTA-treated (apo), 93 % protein, 90 % pure; beta-LG: Sigma "
            "L0130, 96 % protein, 100 % pure; beta-casein: Sigma C6905, 90 % protein, 90 % pure"
        ),
        "substrate_g_per_l": 10.0,
        "concentration_basis": "powder",
        "analysed_g_per_l": None,
        "injected_c0_um": None,
        "e_s": "1:25 (w/w)",
        "ph": 8.0,
        "temperature_c": 37.0,
        "dh_percent": None,
        "dh_method": "pH-stat",
        "peptides_complete": True,
        "source": "article pp. 2-3 (Table 2, sections 2.1-2.2.2)",
    }
    conditions_frame = pd.DataFrame([common | c for c in conditions])
    peptides_frame = pd.DataFrame(peptides)

    site_rows = []
    for row in docx_rows(supplement, 3)[1:]:
        cluster, protein_short, site = row[0], row[1], row[2]
        protein = SHORT[protein_short]
        match = re.match(r"^([A-Z])(\d+)$", site)
        if not match:
            raise ValueError(f"chymotrypsin Table B: site {site}")
        residue, position = match.group(1), int(match.group(2))
        note = ""
        if residue == "X" and position in BLG_VARIANT_A:
            residue = BLG_VARIANT_A[position][0]
            note = f"; printed X{position} (A/B variant site): canonical B residue given"
        numbers = [None if not v else float(v) for v in row[3:7]]
        site_rows.append(
            {
                "series_id": "chymo-" + SERIES_SHORT[protein],
                "table": "Table B",
                "protein": protein,
                "accession": PROTEINS[protein][0],
                "variant": None,
                "p1_position": position,
                "p1_residue": residue,
                "selectivity_percent": numbers[2],
                "selectivity_se": numbers[3],
                "rate_constant": numbers[0],
                "rate_constant_se": numbers[1],
                "rate_unit": "k*C0 as printed in Table B (unit not stated); se columns hold stdev"
                if numbers[0] is not None
                else None,
                "category": cluster + note,
                "source": "supplementary Table B",
            }
        )
    sites_frame = pd.DataFrame(site_rows)
    proteins_seq = {r.protein: r.sequence for r in proteins[proteins.default_variant].itertuples()}
    bad_sites = [
        f"{r.protein} {r.p1_residue}{r.p1_position}"
        for r in sites_frame.itertuples()
        if proteins_seq[r.protein][r.p1_position - 1] != r.p1_residue
    ]
    # Protein recovery per protein from article Table 3 (PDF p. 5): mean, stdev, min, max (%).
    recovery = {"ala": (94, 10, 70, 110), "blg": (82, 14, 58, 111), "bcas": (71, 13, 55, 105)}
    lengths = {r.protein: len(r.sequence) for r in proteins[proteins.default_variant].itertuples()}
    quality = []
    for protein, short, _, dh_max, dh_sd in table_names.values():
        mean, sd, low, high = recovery[short]
        group = peptides_frame[peptides_frame.sample_id.str.startswith(f"chymo-{short}-")]
        residue_means = [
            residue_profile(samples, lengths[protein])[0]
            for _, samples in group.groupby("sample_id")
        ]
        implied = sum(residue_means) / len(residue_means) / (mean / 100)
        table3 = "article Table 3 (PDF p. 5)"
        quality += [
            {
                "scope": f"chymo-{short}",
                "quantity": "dh_max_percent",
                "value": dh_max,
                "se": dh_sd,
                "unit": "%",
                "source": "article Table 2 (p. 2); se holds the stated +/-",
            },
            {
                "scope": f"chymo-{short}",
                "quantity": "protein_recovery_mean_percent",
                "value": mean,
                "se": sd,
                "unit": "%",
                "source": f"{table3}; se holds the stated stdev over samples",
            },
            {
                "scope": f"chymo-{short}",
                "quantity": "protein_recovery_min_percent",
                "value": low,
                "se": None,
                "unit": "%",
                "source": table3,
            },
            {
                "scope": f"chymo-{short}",
                "quantity": "protein_recovery_max_percent",
                "value": high,
                "se": None,
                "unit": "%",
                "source": table3,
            },
            {
                "scope": f"chymo-{short}",
                "quantity": "c0_implied_by_recovery_um",
                "value": round(implied),
                "se": None,
                "unit": "uM",
                "source": (
                    "computed, not stated: mean over samples of the mean residue concentration of "
                    f"the quantified peptides divided by the {table3} mean recovery"
                ),
            },
        ]
    headers = {
        "conditions": [
            "Source: Vreeke et al., Food Res. Int. 165 (2023) 112485, doi "
            "10.1016/j.foodres.2023.112485 (dataset vreeke2023-chymotrypsin-source).",
            "One row per sample at E:S 1:25 (the 1:100 runs have no peptide data): series per "
            "protein, duplicate hydrolyses as replicate 1 and 2, sampled by time (time_s).",
            "injected_c0_um is empty: the article does not state it. Hydrolysates (10 g/L "
            "powder) were mixed 1:1 with DTT buffer and diluted 3x (section 2.2.2): 1.67 g/L, "
            "about 98, 87 and 56 uM of alpha-LA, beta-LG and beta-casein.",
            "The stated protein recoveries (Table 3: 94, 82, 71 % on average) instead imply an "
            "injected C0 of about 230, 204 and 162 uM (quality.csv, c0_implied_by_recovery_um), a"
            " dilution of about 2.1-2.6 from the hydrolysis rather than 6. The authors' figures "
            "fit that C0, not the stated dilution; no simple reading of section 2.2.2 gives it.",
            "The article's Table 2 lists beta-LG as UniProt P02752; P02754 is used here.",
        ],
        "peptides": [
            "Source: supplementary data A, Tables A1 (alpha-LA), A2 (beta-LG), A3 (beta-casein): "
            "absolute concentrations in uM per time point and duplicate.",
            "status: quantified | not_detected (the supplement prints 0.0) | not_reported (empty).",
            "sequence: mature UniProt sequence sliced at the printed positions (beta-LG variant B "
            "unless the printed sequence matches only variant A); sequence_check compares it with "
            "the printed sequence. No masses are printed.",
        ],
        "sites": [
            "Source: supplementary Table B: per cleavage site k*C0 and selectivity with stdev "
            "(se columns), clustered HSS/ISS/LSS/NH as printed.",
            "Table B mixes magnitudes (e.g. alpha-LA F9 k*C0 4.0E+03 and L12 6.7E-04 both HSS); "
            "values are kept as printed and should not be used as site weights without checking.",
            "Selectivity sums to 100, 70 and 51 % for alpha-LA, beta-LG and beta-casein; beta-LG "
            "W61 does not scale with its k*C0; HSS includes K, Q, N, D and A sites. Rates come "
            "from a second-order fit with C0 fitted per site (Eq. 10-13): not usable as site "
            "rates.",
        ],
        "quality": [
            "Source: article Table 2 (p. 2): DHmax at E:S 1:25; Table 3 (p. 5): protein recovery "
            "per protein over all samples; c0_implied_by_recovery_um is computed (see conditions).",
        ],
        "proteins": [
            "Mature UniProt P00711 (alpha-LA, variant B), P02754 (beta-LG, canonical B; A by "
            "G64D, A118V), P02666 (beta-casein, canonical A2).",
        ],
    }
    tables = {
        "conditions": conditions_frame,
        "peptides": peptides_frame,
        "proteins": proteins,
        "sites": sites_frame,
        "quality": pd.DataFrame(quality),
    }
    write(CURATED / "vreeke2023-chymotrypsin", tables, headers, "chymotrypsin")
    report_checks("vreeke2023-chymotrypsin", peptides_frame, conditions_frame, proteins)
    print(f"Table B rows {len(sites_frame)}, residue mismatches {bad_sites or 'none'}")
    for protein, group in sites_frame.groupby("protein"):
        sel = group.selectivity_percent.dropna()
        k = group.rate_constant.dropna()
        small = group[group.category.str.startswith("HSS") & (group.rate_constant < 1)]
        names = sorted(small.p1_residue + small.p1_position.astype(str))
        print(
            f"  Table B {protein}: selectivity sum {sel.sum():.3g} %, k*C0 range "
            f"{k.min():.2g}..{k.max():.2g}, HSS with k*C0 below 1: {names}"
        )
    duplicates = peptides_frame.drop_duplicates(["protein", "start", "end"])
    same = duplicates[duplicates.duplicated(["protein", "sequence"], keep=False)]
    for r in same.itertuples():
        print(f"  same derived sequence for two labels: {r.protein} {r.label}")


def build_trypsin() -> None:
    supplement = source(TRYPSIN_SOURCE, "mmc1.docx")
    proteins = protein_frame(list(PROTEINS))
    specs = {
        0: ("alpha-lactalbumin", "ala", 86.0, 5.6, 0.1, 8.6),
        1: ("beta-lactoglobulin", "blg", 78.0, 7.7, 0.2, 8.8),
        2: ("beta-casein", "bcas", 50.0, 6.2, 0.1, 8.7),
    }
    conditions, peptides = [], []
    for index, (protein, short, c0, dh, dh_sd, h_tot) in specs.items():
        rows = docx_rows(supplement, index)
        header = rows[0]
        col = {name: i for i, name in enumerate(header)}
        conc_col = next(i for i, h in enumerate(header) if h.lower().startswith("average conc"))
        sd_col = conc_col + 1
        mw_col = next(i for i, h in enumerate(header) if h.startswith("Mw"))
        seq_col = col["Sequence"]
        class_col = len(header) - 1
        sample_col = col["Sample"]
        sample = f"trypsin-{short}-end"
        conditions.append(
            {
                "sample_id": sample,
                "series_id": f"trypsin-{short}",
                "substrate": protein,
                "injected_c0_um": c0,
                "dh_percent": dh,
                "h_tot_mmol_per_g": h_tot,
                "dh_detail": (
                    f"pH-stat 0.2 M NaOH, 1/alpha 1.3; endpoint after 2 h, DHstat {dh} +/- "
                    f"{dh_sd} % (Table 1); h_tot not stated in this article: taken from Table 2 "
                    "of the same group's chymotrypsin article (Food Res. Int. 165, 112485), "
                    "computed from the UniProt sequences"
                ),
            }
        )
        for row in rows[1:]:
            match = POSITIONS.search(row[0])
            if not match:
                continue
            start, end = int(match.group(1)), int(match.group(2))
            marked = None
            if "Variant" in col and row[col["Variant"]] in {"A", "B"}:
                marked = row[col["Variant"]]
            variant, sequence, check, flags = resolve(
                proteins, protein, start, end, row[seq_col], marked
            )
            printed_mw = float(row[mw_col]) if row[mw_col] else None
            if printed_mw is not None:
                # The printed Mw is the unmodified average mass (phosphates not included).
                average = chem.peptide_mass(sequence, monoisotopic=False)
                check += f"; printed Mw {printed_mw:g} Da, computed {average:.1f} Da"
                if abs(printed_mw - average) > 1.5:
                    others = proteins[proteins.protein == protein]
                    fits = [
                        r.variant
                        for r in others.itertuples()
                        if abs(
                            chem.peptide_mass(r.sequence[start - 1 : end], monoisotopic=False)
                            - printed_mw
                        )
                        <= 1.5
                    ]
                    note = f"printed Mw differs by {printed_mw - average:+.1f} Da"
                    if fits:
                        note += f"; it fits variant {'/'.join(fits)}"
                    check += f" ({note})"
                    flags.append(note)
            flags.append(f"stdev {row[sd_col]} uM over 4 injections")
            flags.append(f"annotation class: {row[class_col]}")
            if row[sample_col] != "Single":
                flags.append(f"quantified in sample: {row[sample_col]}")
            if row[class_col] == "False positive":
                flags.append("FALSE POSITIVE per supplement: exclude from fits")
            peptides.append(
                {
                    "sample_id": sample,
                    "protein": protein,
                    "accession": PROTEINS[protein][0],
                    "variant": variant,
                    "start": start,
                    "end": end,
                    "label": row[0].replace(" ", "") + (marked or ""),
                    "sequence": sequence,
                    "concentration_um": float(row[conc_col]),
                    "status": "quantified",
                    "flags": "; ".join(flags),
                    "sequence_check": check,
                    "source": f"supplementary Table S{index + 1}",
                }
            )
    common = {
        "enzyme": "trypsin",
        "enzyme_source": "bovine, Sigma T1426, TPCK-treated, 80 % protein, 10000 BAEE U/mg",
        "substrate_detail": (
            "alpha-LA: Davisco, EDTA-treated (apo), 93 % protein, 90 % pure; beta-LG: Sigma "
            "L0130, 96 %, 100 % pure, variants A and B; beta-casein: Sigma C6905, 90 %, 90 % pure"
        ),
        "substrate_g_per_l": 10.0,
        "concentration_basis": "powder",
        "analysed_g_per_l": None,
        "replicate": 1,
        "time_s": 7200.0,
        "e_s": "1:100 (w/w)",
        "ph": 8.0,
        "temperature_c": 37.0,
        "dh_method": "pH-stat",
        "peptides_complete": True,
        "source": "article section 2.2-2.3 and Table 1 (PDF p. 3-4)",
    }
    conditions_frame = pd.DataFrame([common | c for c in conditions])
    peptides_frame = pd.DataFrame(peptides)
    quality = [
        {
            "scope": f"trypsin-{short}",
            "quantity": "dh_stat_endpoint_percent",
            "value": dh,
            "se": dh_sd,
            "unit": "%",
            "source": "article Table 1; se holds the stated +/-",
        }
        for protein, short, c0, dh, dh_sd, _ in specs.values()
    ]
    headers = {
        "conditions": [
            "Source: Vreeke et al., Anal. Chim. Acta 1201 (2022) 339616, doi "
            "10.1016/j.aca.2022.339616 (dataset vreeke2022-trypsin-source).",
            "One endpoint sample per protein (2 h, duplicate hydrolysis; the supplement gives the"
            " average of four injections of the single-protein hydrolysate).",
            "injected_c0_um: 'Injected hydrolysate concentration' of Table 1, printed in uM (the "
            "PDF text layer renders the micro sign as m). It follows from 10 g/L, 1:1 DTT, 1:2 "
            "dilution, protein content, purity and 7.8 % loss (90.7, 80.5, 51.9 uM computed).",
        ],
        "peptides": [
            "Source: supplementary Tables S1 (alpha-LA), S2 (beta-LG, with variant column), S3 "
            "(beta-casein, * = phosphoserine): average concentration in uM.",
            "flags carry the stdev, the annotation class (Above LOA, Between LOD and LOA, False "
            "positive) and the sample when it is a mixture; false positives should be excluded.",
            "sequence_check: printed sequence against the positions and printed Mw against the "
            "computed average mass (phosphoserines from the printed *).",
        ],
        "sites": ["The article has no per-site rate constants; this table is empty."],
        "quality": ["Source: article Table 1."],
        "proteins": [
            "Mature UniProt P00711 (alpha-LA, variant B), P02754 (beta-LG, canonical B; A by "
            "G64D, A118V), P02666 (beta-casein, canonical A2).",
        ],
    }
    tables = {
        "conditions": conditions_frame,
        "peptides": peptides_frame,
        "proteins": proteins,
        "sites": empty_sites(),
        "quality": pd.DataFrame(quality),
    }
    write(CURATED / "vreeke2022-trypsin", tables, headers, "trypsin")
    report_checks("vreeke2022-trypsin", peptides_frame, conditions_frame, proteins)


if __name__ == "__main__":
    build_pepsin()
    build_chymotrypsin()
    build_trypsin()
